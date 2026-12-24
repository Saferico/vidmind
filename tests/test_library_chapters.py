"""Uploader chapters, the database migration and the library-wide search."""

from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import db
from app.export import build_export
from app.ingest import normalize_chapters


def test_chapters_are_sorted_cleaned_and_closed():
    raw = [
        {"start_time": 120, "end_time": 0, "title": "Grinding"},
        {"start_time": 0, "end_time": 60, "title": " Intro "},
        {"start_time": "bad", "title": "Broken"},
        {"start_time": 60, "title": ""},
        {"start_time": 60, "end_time": 500, "title": "Beans"},
        "not a dict",
    ]
    assert normalize_chapters(raw, duration=300) == [
        {"start": 0.0, "end": 60.0, "title": "Intro"},
        {"start": 60.0, "end": 120.0, "title": "Beans"},
        {"start": 120.0, "end": 300.0, "title": "Grinding"},
    ]
    assert normalize_chapters(None) == []


def test_an_old_database_gets_the_new_column(settings):
    # A database created before chapters existed.
    with sqlite3.connect(settings.db_path) as conn:
        conn.execute("CREATE TABLE videos (id TEXT PRIMARY KEY, url TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',"
                     " progress INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL)")
    db.init_db()
    db.init_db()  # running twice must be harmless
    with sqlite3.connect(settings.db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(videos)")}
    assert "chapters_json" in columns


def test_markdown_export_lists_chapters_first():
    video = {"title": "Coffee", "url": "https://www.youtube.com/watch?v=abc",
             "chapters_json": json.dumps([{"start": 0, "end": 60, "title": "Intro"}, {"start": 95, "end": 200, "title": "Beans"}]),
             "summary_markdown": "## Summary\nGood.", "transcript_json": json.dumps([{"start": 0, "end": 2, "text": "hi"}])}
    md = build_export(video, "md").content
    assert md.index("## Chapters") < md.index("## Summary")
    assert "- [1:35](https://www.youtube.com/watch?v=abc&t=95s) Beans" in md
    assert json.loads(build_export(video, "json").content)["chapters"][1]["title"] == "Beans"


@pytest.fixture()
def client(settings, monkeypatch):
    from app import pipeline
    from app.main import app

    monkeypatch.setattr(pipeline, "start_workers", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "enqueue", lambda *a, **k: None)
    with TestClient(app) as test_client:
        yield test_client


def _ready(title, lines, channel=""):
    video_id = db.create_video(f"https://example.test/{title}", "other", title)
    segments = [{"start": i * 5, "end": i * 5 + 5, "text": t} for i, t in enumerate(lines)]
    db.update_video(video_id, title=title, channel=channel, status="ready", transcript_json=json.dumps(segments),
                    chapters_json=json.dumps([{"start": 0, "end": 10, "title": "Start"}]))
    return video_id


def test_library_search_ranks_title_hits_then_most_mentions(client):
    a = _ready("Espresso basics", ["water first", "no grinder here"])
    b = _ready("Morning talk", ["the grinder matters", "a burr grinder", "clean the grinder"])
    c = _ready("Grinder reviews", ["three models compared", "the best grinder"])
    _ready("Unrelated", ["nothing about it"])
    pending = db.create_video("https://example.test/p", "other", "p")
    db.update_video(pending, title="Grinder pending", transcript_json=json.dumps([{"start": 0, "end": 1, "text": "grinder"}]))

    results = client.get("/api/search", params={"q": "grinder"}).json()["results"]
    assert [r["video"]["id"] for r in results] == [c, b, a]  # title first, then 3 mentions, then 1
    assert results[1]["total"] == 3 and len(results[1]["matches"]) == 3
    assert results[0]["title_match"] is True
    assert client.get("/api/search", params={"q": "  "}).json()["results"] == []


def test_video_payload_carries_chapters(client):
    video_id = _ready("Chaptered", ["one line"])
    payload = client.get(f"/api/videos/{video_id}").json()
    assert payload["chapters"] == [{"start": 0, "end": 10, "title": "Start"}]
