"""Tests for storage and for the job that stitches the pipeline together."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import db, pipeline


@pytest.fixture()
def database(settings):
    db.init_db()
    return db


def test_create_and_read_a_video(database):
    video_id = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    video = database.get_video(video_id)
    assert video["status"] == "queued"
    assert video["progress"] == 0
    assert video["platform"] == "youtube"


def test_updates_only_touch_known_columns(database):
    video_id = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    database.update_video(video_id, title="Hello", progress=40, not_a_column="ignored")
    video = database.get_video(video_id)
    assert video["title"] == "Hello"
    assert video["progress"] == 40


def test_lookup_by_platform_id_prevents_duplicate_work(database):
    first = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    second = database.create_video("https://www.youtube.com/watch?v=abcdefghijk", "youtube", "abcdefghijk")
    found = database.get_video_by_platform_id("youtube", "abcdefghijk")
    assert found["id"] == second
    assert first != second


def test_messages_round_trip_with_citations(database):
    video_id = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    database.add_message(video_id, "user", "what about the grind?")
    database.add_message(
        video_id, "assistant", "coarse [0:13]", citations=[{"seconds": 13, "timestamp": "0:13", "text": "grind"}]
    )
    messages = database.list_messages(video_id)
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["citations"][0]["seconds"] == 13


def test_events_are_recorded(database):
    video_id = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    database.set_status(video_id, "transcribing", 40, "Transcribing the audio")
    events = database.list_events(video_id)
    assert any(event["stage"] == "transcribing" for event in events)


def test_delete_removes_rows_and_media(database, settings):
    video_id = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    media = settings.media_dir / video_id
    media.mkdir(parents=True, exist_ok=True)
    (media / "video.mp4").write_bytes(b"fake")
    database.delete_video(video_id)
    assert database.get_video(video_id) is None
    assert not media.exists()


def test_interrupted_jobs_are_marked_failed(database):
    video_id = database.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")
    database.update_video(video_id, status="transcribing", progress=50)
    count = database.recover_interrupted_jobs()
    assert count >= 1
    assert database.get_video(video_id)["status"] == "failed"


# --------------------------------------------------------------------------
# the job itself, with the network and the model stubbed out
# --------------------------------------------------------------------------
def test_run_job_end_to_end(settings, segments, monkeypatch, sample_transcript):
    db.init_db()
    video_id = db.create_video("https://example.test/v", "other", "https://example.test/v")

    audio = settings.media_dir / video_id / "audio.mp3"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"not really audio")

    class Fetched:
        title = sample_transcript["title"]
        channel = sample_transcript["channel"]
        duration_seconds = sample_transcript["duration_seconds"]
        thumbnail_url = ""
        audio_path = audio
        video_path = None
        language = "en"

    monkeypatch.setattr(pipeline, "fetch_video", lambda *a, **k: Fetched())
    monkeypatch.setattr(
        pipeline,
        "transcribe",
        lambda *a, **k: {
            "segments": segments,
            "text": " ".join(segment["text"] for segment in segments),
            "language": "en",
            "backend": "stub",
            "duration_seconds": 184,
        },
    )

    pipeline._run_job(video_id, "https://example.test/v", False)

    video = db.get_video(video_id)
    assert video["status"] == "ready", video["error"]
    assert video["title"] == sample_transcript["title"]
    assert video["word_count"] > 50
    assert video["analysis_mode"] == "extractive"
    assert json.loads(video["mindmap_json"])["children"]
    assert video["summary_markdown"].startswith("**In short.**")
    assert not audio.exists(), "the audio file is removed once the job is done"


def test_run_job_reports_a_failed_fetch(settings, monkeypatch):
    db.init_db()
    video_id = db.create_video("https://example.test/v", "other", "https://example.test/v")

    from app.ingest import IngestError

    def boom(*args, **kwargs):
        raise IngestError("That video is private, so it cannot be downloaded.")

    monkeypatch.setattr(pipeline, "fetch_video", boom)
    pipeline._run_job(video_id, "https://example.test/v", False)

    video = db.get_video(video_id)
    assert video["status"] == "failed"
    assert "private" in video["error"]


def test_retry_reuses_the_transcript(settings, segments, monkeypatch):
    db.init_db()
    video_id = db.create_video("https://example.test/v", "other", "https://example.test/v")
    db.update_video(
        video_id,
        status="analyzing",
        transcript_json=json.dumps(segments),
        title="Coffee",
        duration_seconds=184,
    )

    called = {"fetch": False}

    def fetch(*args, **kwargs):
        called["fetch"] = True
        raise AssertionError("a retry after analysis must not download again")

    monkeypatch.setattr(pipeline, "fetch_video", fetch)
    pipeline._run_job(video_id, "https://example.test/v", False)

    assert called["fetch"] is False
    assert db.get_video(video_id)["status"] == "ready"
