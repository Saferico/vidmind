"""Regression tests for bugs fixed in the review pass.

Each test names the behaviour that used to be wrong.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from app import db, pipeline
from app.analysis import analyze, mindmap as mindmap_module
from app.chat import answer
from app.llm import parse_json_block
from app.utils import find_timestamps, parse_timestamp


# --------------------------------------------------------------------------
# timestamps
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("from 0:30-1:15", [30, 75]),
        ("at 1:00 2:00 and 3:00", [60, 120, 180]),
        ("[0:06][0:13]", [6, 13]),
        ("at 1:03:20 then 1:04:00", [3800, 3840]),
    ],
)
def test_adjacent_timestamps_are_all_found(text, expected):
    # The old patterns consumed the separator, so the second of two timestamps
    # joined by one character was silently dropped.
    assert find_timestamps(text) == expected


def test_out_of_range_minutes_are_not_timestamps():
    assert parse_timestamp("4:75") is None
    assert find_timestamps("the score was 12:99") == []


# --------------------------------------------------------------------------
# mind map / JSON
# --------------------------------------------------------------------------
def test_a_bare_list_of_themes_is_kept():
    # normalize() used to replace a list with an empty map.
    raw = [
        {"title": "Grind", "timestamp": "0:06"},
        {"title": "Ratio", "timestamp": "0:20"},
        {"title": "Heat", "timestamp": "0:34"},
    ]
    result = mindmap_module.normalize(raw, 184, fallback_title="Coffee")
    assert result["title"] == "Coffee"
    assert [node["title"] for node in result["children"]] == ["Grind", "Ratio", "Heat"]


def test_a_wrapped_list_of_themes_is_kept():
    raw = {"title": "Coffee", "mindmap": [{"title": "Grind", "timestamp": 6}]}
    result = mindmap_module.normalize(raw, 184)
    assert [node["title"] for node in result["children"]] == ["Grind"]


def test_a_json_array_in_prose_is_returned_whole():
    # The scanner used to look for "{" first and return only the first object.
    raw = 'Here you go:\n[{"title": "a"}, {"title": "b"}]\nDone.'
    assert parse_json_block(raw) == [{"title": "a"}, {"title": "b"}]


# --------------------------------------------------------------------------
# analysis keeps the model summary when only the map fails
# --------------------------------------------------------------------------
def test_a_failed_map_keeps_the_model_summary(segments, ollama_settings, fake_client):
    client = fake_client(["**In short.** Written by the model.", "not json", "still not json"])
    result = analyze(
        segments,
        title="Coffee",
        channel="Test",
        duration_seconds=segments[-1]["end"],
        settings=ollama_settings,
        client=client,
    )
    assert result.mode == "llm"
    assert result.summary_markdown.startswith("**In short.** Written by the model.")
    assert result.mindmap["children"], "the extractive map stands in for the failed one"


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------
@pytest.fixture()
def database(settings):
    db.init_db()
    return db


def test_retry_through_the_api_path_reuses_the_transcript(database, segments, monkeypatch):
    # retry() resets the status to "queued", which used to disable the resume.
    video_id = db.create_video("https://example.test/v", "other", "https://example.test/v")
    db.update_video(
        video_id,
        status="failed",
        transcript_json=json.dumps(segments),
        title="Coffee",
        duration_seconds=184,
    )
    submitted = []
    monkeypatch.setattr(pipeline, "enqueue", lambda *a, **k: submitted.append((a, k)))
    pipeline.retry(video_id)
    assert db.get_video(video_id)["status"] == "queued"

    def fetch(*args, **kwargs):
        raise AssertionError("a retry with a transcript must not download again")

    monkeypatch.setattr(pipeline, "fetch_video", fetch)
    pipeline._run_job(video_id, "https://example.test/v", False)
    assert db.get_video(video_id)["status"] == "ready"


def test_retry_keeps_video_download_for_non_embeddable_sources(database, monkeypatch):
    video_id = db.create_video("https://example.test/v", "other", "https://example.test/v")
    db.update_video(video_id, status="failed")
    calls = []
    monkeypatch.setattr(pipeline, "enqueue", lambda *a, **k: calls.append(k))
    pipeline.retry(video_id)
    assert calls == [{"want_video": True}]


def test_retry_refuses_a_job_that_is_still_running(database, monkeypatch):
    video_id = db.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    db.update_video(video_id, status="transcribing")
    monkeypatch.setattr(pipeline, "enqueue", lambda *a, **k: pytest.fail("must not enqueue"))
    with pytest.raises(pipeline.JobBusyError):
        pipeline.retry(video_id)


def test_queued_jobs_are_recovered_after_a_restart(database):
    # The queue lives in memory; a "queued" row used to stay queued forever.
    video_id = db.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    assert db.recover_interrupted_job_ids() == [video_id]
    assert db.get_video(video_id)["status"] == "failed"


def test_a_failed_job_removes_its_partial_download(database, settings, monkeypatch):
    video_id = db.create_video("https://example.test/v", "other", "https://example.test/v")
    workdir = settings.media_dir / video_id
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "abc.mp3.part").write_bytes(b"partial")

    from app.ingest import IngestError

    def boom(*args, **kwargs):
        raise IngestError("network went away")

    monkeypatch.setattr(pipeline, "fetch_video", boom)
    pipeline._run_job(video_id, "https://example.test/v", False)
    assert db.get_video(video_id)["status"] == "failed"
    assert list(workdir.iterdir()) == []


# --------------------------------------------------------------------------
# ingest: refuse long videos before downloading them
# --------------------------------------------------------------------------
def test_a_too_long_video_is_refused_before_the_download(settings, tmp_path, monkeypatch):
    downloads = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            assert download is False
            return {"id": "x", "title": "Long", "duration": 10 * 3600}

        def download(self, urls):
            downloads.append(urls)

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    from app.ingest import IngestError, fetch_video

    with pytest.raises(IngestError, match="minutes long"):
        fetch_video("https://youtu.be/abcdefghijk", settings, tmp_path / "w")
    assert downloads == []


# --------------------------------------------------------------------------
# chat
# --------------------------------------------------------------------------
def test_a_model_failure_is_not_reported_as_no_model(segments, ollama_settings, fake_client):
    result = answer(
        question="How hot should the water be?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=ollama_settings,
        client=fake_client(fail=True),
    )
    assert result["mode"] == "retrieval"
    assert "No language model is configured" not in result["answer"]
    assert result["note"]
