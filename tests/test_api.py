"""HTTP tests: the routes, the guards and the shapes the UI depends on."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import db, pipeline


@pytest.fixture()
def client(settings, monkeypatch):
    monkeypatch.setattr(pipeline, "enqueue", lambda *args, **kwargs: None)
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_what_is_configured(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["llm_configured"] is False
    assert "transcriber" in body


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "VidMind" in response.text


def test_create_video_accepts_a_youtube_link(client):
    response = client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert response.status_code == 201
    body = response.json()
    assert body["platform"] == "youtube"
    assert body["status"] == "queued"
    assert body["player"]["kind"] == "youtube"
    assert body["player"]["video_id"] == "dQw4w9WgXcQ"


def test_create_video_rejects_an_unsupported_link(client):
    response = client.post("/api/videos", json={"url": "https://vimeo.com/76979871"})
    assert response.status_code == 400
    assert "YouTube" in response.json()["detail"]


def test_the_same_link_is_not_processed_twice(client):
    first = client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).json()
    second = client.post("/api/videos", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}).json()
    assert first["id"] == second["id"]


def test_unknown_video_is_a_404(client):
    assert client.get("/api/videos/doesnotexist").status_code == 404


def test_chat_before_the_video_is_ready_is_a_409(client):
    video = client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).json()
    response = client.post(f"/api/videos/{video['id']}/chat", json={"question": "what is it about?"})
    assert response.status_code == 409


def test_a_ready_video_serves_summary_map_transcript_and_chat(client, segments, monkeypatch):
    video = client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).json()
    map_data = {
        "title": "Coffee",
        "timestamp": 0,
        "children": [
            {"title": "Grind", "timestamp": 6, "children": [{"title": "Match it", "timestamp": 13, "children": []}]},
            {"title": "Ratio", "timestamp": 20, "children": [{"title": "60 g/l", "timestamp": 24, "children": []}]},
            {"title": "Heat", "timestamp": 34, "children": [{"title": "93 C", "timestamp": 41, "children": []}]},
        ],
    }
    db.update_video(
        video["id"],
        status="ready",
        progress=100,
        title="Coffee",
        duration_seconds=184,
        transcript_json=json.dumps(segments),
        transcript_text=" ".join(segment["text"] for segment in segments),
        summary_markdown="**In short.** A recipe.\n\n## Grind\n- [0:06] match it",
        mindmap_json=json.dumps(map_data),
        analysis_mode="extractive",
        word_count=400,
    )

    detail = client.get(f"/api/videos/{video['id']}").json()
    assert detail["status"] == "ready"
    assert detail["summary_markdown"].startswith("**In short.**")
    assert len(detail["mindmap"]["children"]) == 3

    transcript = client.get(f"/api/videos/{video['id']}/transcript").json()
    assert len(transcript["segments"]) == len(segments)

    chat = client.post(
        f"/api/videos/{video['id']}/chat", json={"question": "What temperature should the water be?"}
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["message"]["role"] == "assistant"
    assert body["message"]["citations"]

    messages = client.get(f"/api/videos/{video['id']}/messages").json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]

    cleared = client.delete(f"/api/videos/{video['id']}/messages")
    assert cleared.status_code == 200
    assert client.get(f"/api/videos/{video['id']}/messages").json()["messages"] == []


def test_delete_video(client):
    video = client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).json()
    assert client.delete(f"/api/videos/{video['id']}").status_code == 200
    assert client.get(f"/api/videos/{video['id']}").status_code == 404


def test_media_is_a_404_when_nothing_is_stored(client):
    video = client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).json()
    assert client.get(f"/api/videos/{video['id']}/media").status_code == 404


def test_list_videos(client):
    client.post("/api/videos", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    client.post("/api/videos", json={"url": "https://www.facebook.com/watch/?v=1234567890"})
    body = client.get("/api/videos").json()
    assert len(body["videos"]) == 2
    platforms = {video["platform"] for video in body["videos"]}
    assert platforms == {"youtube", "facebook"}


def test_facebook_player_is_an_embed(client):
    video = client.post("/api/videos", json={"url": "https://www.facebook.com/watch/?v=1234567890"}).json()
    assert video["player"]["kind"] == "facebook"


def test_export_and_search_endpoints(client):
    import json as _json

    video_id = db.create_video("https://youtu.be/dQw4w9WgXcQ", "youtube", "dQw4w9WgXcQ")
    assert client.get(f"/api/videos/{video_id}/export?format=srt").status_code == 409
    segments = [
        {"start": 0, "end": 3, "text": "We roast the beans"},
        {"start": 3, "end": 6, "text": "then grind them fine"},
        {"start": 6, "end": 9, "text": "and brew slowly"},
    ]
    db.update_video(video_id, title="Coffee", status="ready", transcript_json=_json.dumps(segments),
                    summary_markdown="## Summary\nBrew slowly.")
    response = client.get(f"/api/videos/{video_id}/export?format=srt")
    assert response.status_code == 200
    assert response.headers["content-disposition"] == 'attachment; filename="coffee.srt"'
    assert response.text.startswith("1\n00:00:00,000 --> 00:00:03,000\nWe roast the beans")
    md = client.get(f"/api/videos/{video_id}/export?format=md")
    assert md.headers["content-type"].startswith("text/markdown") and "Brew slowly." in md.text
    assert client.get(f"/api/videos/{video_id}/export?format=pdf").status_code == 400

    hits = client.get(f"/api/videos/{video_id}/search", params={"q": "beans grind"}).json()["matches"]
    assert [h["start"] for h in hits] == [0]  # the phrase spans two caption lines
    assert client.get(f"/api/videos/{video_id}/search", params={"q": "BREW"}).json()["matches"][0]["start"] == 6
    assert client.get(f"/api/videos/{video_id}/search", params={"q": ""}).json()["matches"] == []
