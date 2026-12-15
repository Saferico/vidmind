"""Tests for the pure helpers: timestamps, links, chunking."""

from __future__ import annotations

import pytest

from app.utils import (
    UnsupportedURLError,
    chunk_segments,
    embed_url_for,
    extract_video,
    find_timestamps,
    format_timestamp,
    normalize_segments,
    parse_timestamp,
    segments_to_text,
    split_sentences,
)


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0, "0:00"),
        (9, "0:09"),
        (59, "0:59"),
        (60, "1:00"),
        (754, "12:34"),
        (3600, "1:00:00"),
        (3725, "1:02:05"),
        (None, "0:00"),
        (-5, "0:00"),
    ],
)
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1:02:05", 3725),
        ("12:34", 754),
        ("0:07", 7),
        ("90", 90),
        (42, 42),
        ("", None),
        ("nonsense", None),
    ],
)
def test_parse_timestamp(value, expected):
    assert parse_timestamp(value) == expected


def test_find_timestamps_keeps_order_and_drops_duplicates():
    text = "At [4:12] he starts, then 1:02:05 later, and again at 4:12."
    assert find_timestamps(text) == [252, 3725]


@pytest.mark.parametrize(
    "url,platform,video_id",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "youtube", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=30", "youtube", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=dQw4w9WgXcQ", "youtube", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "youtube", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "youtube", "dQw4w9WgXcQ"),
        ("youtube.com/watch?v=dQw4w9WgXcQ", "youtube", "dQw4w9WgXcQ"),
        ("https://www.facebook.com/watch/?v=1234567890", "facebook", "1234567890"),
        ("https://www.facebook.com/somepage/videos/987654321/", "facebook", "987654321"),
        ("https://fb.watch/abcdef/", "facebook", "abcdef"),
    ],
)
def test_extract_video(url, platform, video_id):
    ref = extract_video(url)
    assert ref.platform == platform
    assert ref.video_id == video_id


@pytest.mark.parametrize(
    "url",
    [
        "",
        "https://vimeo.com/76979871",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/",
        "not a link at all",
    ],
)
def test_extract_video_rejects(url):
    with pytest.raises(UnsupportedURLError):
        extract_video(url)


def test_embed_url_carries_the_start_time():
    ref = extract_video("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert "start=42" in embed_url_for(ref, 42)
    assert "start=" not in embed_url_for(ref)
    facebook = extract_video("https://www.facebook.com/watch/?v=1234567890")
    assert "t=42" in embed_url_for(facebook, 42)


def test_normalize_segments_sorts_and_drops_empty():
    raw = [
        {"start": 10, "end": 12, "text": " second "},
        {"start": 0, "end": 2, "text": "first"},
        {"start": 3, "end": 4, "text": "   "},
        {"start": "bad", "end": 1, "text": "broken"},
    ]
    cleaned = normalize_segments(raw)
    assert [item["text"] for item in cleaned] == ["first", "second"]


def test_segments_to_text_has_timestamps(segments):
    text = segments_to_text(segments[:2])
    assert text.startswith("[0:00] ")
    assert "[0:06]" in text


def test_chunk_segments_respects_the_budget(segments):
    blocks = chunk_segments(segments, max_chars=400)
    assert len(blocks) > 1
    for block in blocks:
        assert len(block["text"]) <= 400 + 120
        assert block["segments"]
    assert blocks[0]["start"] == segments[0]["start"]
    assert blocks[-1]["end"] == segments[-1]["end"]


def test_split_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("") == []
