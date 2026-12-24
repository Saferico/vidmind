"""Pasting a whole YouTube playlist."""

from __future__ import annotations

import sys
import types

import pytest
from fastapi.testclient import TestClient

from app import db, pipeline
from app.utils import playlist_id

PLAYLIST = "https://www.youtube.com/playlist?list=PLabcdefghij123"


def test_only_playlist_pages_count_as_playlists():
    assert playlist_id(PLAYLIST) == "PLabcdefghij123"
    assert playlist_id("youtube.com/playlist?list=PLabcdefghij123") == "PLabcdefghij123"
    # a watch link inside a playlist is still the one video that was clicked
    assert playlist_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabcdefghij123") is None
    assert playlist_id("https://www.youtube.com/playlist?list=x") is None
    assert playlist_id("https://example.com/playlist?list=PLabcdefghij123") is None


def _fake_ydl(entries, seen_options):
    class FakeYDL:
        def __init__(self, options):
            seen_options.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            assert download is False
            return {"title": "Coffee school", "entries": entries}

    return FakeYDL


@pytest.fixture()
def client(settings, monkeypatch):
    from app.main import app

    monkeypatch.setattr(pipeline, "start_workers", lambda *a, **k: None)
    queued = []
    monkeypatch.setattr(pipeline, "enqueue", lambda video_id, url, **k: queued.append(url))
    with TestClient(app) as test_client:
        test_client.queued = queued
        yield test_client


def test_a_playlist_queues_each_public_video_once(client, monkeypatch):
    options = []
    entries = [
        {"id": "dQw4w9WgXcQ", "url": "dQw4w9WgXcQ", "title": "Lesson 1"},
        {"id": "aaaaaaaaaaa", "title": "[Private video]"},
        {"id": "bbbbbbbbbbb", "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb", "title": "Lesson 2"},
        "junk",
    ]
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_fake_ydl(entries, options)))
    body = client.post("/api/playlists", json={"url": PLAYLIST, "limit": 10}).json()
    assert body["title"] == "Coffee school" and body["count"] == 2
    assert client.queued == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://www.youtube.com/watch?v=bbbbbbbbbbb"]
    assert options[0]["extract_flat"] == "in_playlist"

    # pasting it again does not start the same jobs twice
    body = client.post("/api/playlists", json={"url": PLAYLIST}).json()
    assert body["count"] == 2 and len(client.queued) == 2


def test_the_limit_is_respected(client, monkeypatch):
    entries = [{"id": f"vid{i:08d}", "url": f"vid{i:08d}", "title": f"L{i}"} for i in range(30)]
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_fake_ydl(entries, [])))
    assert client.post("/api/playlists", json={"url": PLAYLIST, "limit": 3}).json()["count"] == 3
    assert client.post("/api/playlists", json={"url": PLAYLIST, "limit": 500}).status_code == 422


def test_wrong_links_are_explained(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_fake_ydl([], [])))
    assert client.post("/api/playlists", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).status_code == 400
    assert "playlist" in client.post("/api/videos", json={"url": PLAYLIST}).json()["detail"]
    empty = client.post("/api/playlists", json={"url": PLAYLIST})
    assert empty.status_code == 422 and "no public videos" in empty.json()["detail"]
    assert db.list_videos() == []
