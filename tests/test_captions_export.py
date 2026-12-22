"""Platform captions instead of transcription, and the export formats."""

from __future__ import annotations

import json
import sys
import types

import pytest

from app import captions, db, pipeline
from app.export import ExportError, build_export, timestamp_url
from app.utils import segments_to_srt, segments_to_vtt

ROLLING_VTT = """WEBVTT
Kind: captions
Language: en

00:00:00.000 --> 00:00:02.500 align:start position:0%
welcome<00:00:00.400><c> to</c><00:00:00.800><c> the</c><00:00:01.200><c> show</c>

00:00:02.500 --> 00:00:02.510 align:start position:0%
welcome to the show

00:00:02.510 --> 00:00:05.000 align:start position:0%
welcome to the show
today we talk about coffee &amp; tea

00:00:05.000 --> 00:00:07.000
today we talk about coffee &amp; tea
and why the grind matters
"""


def test_rolling_auto_captions_are_not_doubled():
    segs = captions.parse_captions(ROLLING_VTT)
    assert [s["text"] for s in segs] == [
        "welcome to the show",
        "today we talk about coffee & tea",
        "and why the grind matters",
    ]
    assert segs[0]["start"] == 0.0 and segs[1]["start"] == 2.51 and segs[2]["end"] == 7.0


def test_srt_is_parsed_too():
    srt = "1\r\n00:00:01,000 --> 00:00:03,250\r\nHello <i>there</i>\r\n\r\n2\r\n00:01:02,5 --> 00:01:04,000\r\nSecond line\r\n"
    segs = captions.parse_captions(srt)
    assert segs == [
        {"start": 1.0, "end": 3.25, "text": "Hello there"},
        {"start": 62.5, "end": 64.0, "text": "Second line"},
    ]


def _track(ext="vtt", url="https://example.test/cap"):
    return [{"ext": "json3", "url": url + ".json"}, {"ext": ext, "url": url + "." + ext}]


def test_human_subtitles_win_over_automatic_captions():
    info = {
        "language": "en",
        "subtitles": {"en-US": _track(url="https://h/en"), "fr": _track(url="https://h/fr")},
        "automatic_captions": {"en-orig": _track(url="https://a/en")},
    }
    track = captions.choose_track(info)
    assert track == {"language": "en-US", "kind": "manual", "ext": "vtt", "url": "https://h/en.vtt"}


def test_machine_translations_are_never_used():
    # Only translated automatic tracks: transcribing is better.
    info = {"language": "ar", "automatic_captions": {"en": _track(), "fr": _track()}}
    assert captions.choose_track(info) is None
    info["automatic_captions"]["ar-orig"] = _track(url="https://a/ar")
    track = captions.choose_track(info)
    assert track["language"] == "ar" and track["kind"] == "automatic" and track["url"] == "https://a/ar.vtt"


def test_live_chat_is_not_a_caption_track():
    assert captions.choose_track({"subtitles": {"live_chat": _track("json")}}) is None


def _fake_ydl(info, caption_text, downloads):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            if isinstance(caption_text, Exception):
                raise caption_text
            return caption_text.encode()

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            return dict(info)

        def urlopen(self, url):
            return Resp()

        def download(self, urls):
            downloads.append(urls)
            target = self.options["outtmpl"].replace("%(id)s", info["id"]).replace("%(ext)s", "mp3")
            open(target, "wb").write(b"audio")

    return FakeYDL


LONG_VTT = "WEBVTT\n\n" + "\n".join(
    f"00:00:{i:02d}.000 --> 00:00:{i + 1:02d}.000\nline number {i} has a few words in it\n" for i in range(10)
)
INFO = {"id": "abc", "title": "T", "duration": 60, "language": "en",
        "subtitles": {"en": [{"ext": "vtt", "url": "https://h/en.vtt"}]}}


def test_captions_skip_the_download(settings, tmp_path, monkeypatch):
    downloads = []
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_fake_ydl(INFO, LONG_VTT, downloads)))
    from app.ingest import fetch_video

    fetched = fetch_video("https://youtu.be/abcdefghijk", settings, tmp_path / "w")
    assert downloads == []
    assert fetched.audio_path is None
    assert fetched.caption_kind == "manual" and fetched.caption_language == "en"
    assert len(fetched.caption_segments) == 10


@pytest.mark.parametrize("caption", [OSError("blocked"), "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n[Music]\n"])
def test_unreadable_or_thin_captions_fall_back_to_audio(settings, tmp_path, monkeypatch, caption):
    downloads = []
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_fake_ydl(INFO, caption, downloads)))
    from app.ingest import fetch_video

    fetched = fetch_video("https://youtu.be/abcdefghijk", settings, tmp_path / "w")
    assert len(downloads) == 1
    assert fetched.audio_path is not None and fetched.caption_segments is None


def test_captions_can_be_switched_off(settings, tmp_path, monkeypatch):
    settings.use_platform_captions = False
    downloads = []
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_fake_ydl(INFO, LONG_VTT, downloads)))
    from app.ingest import fetch_video

    fetched = fetch_video("https://youtu.be/abcdefghijk", settings, tmp_path / "w")
    assert len(downloads) == 1 and fetched.caption_segments is None


def test_job_with_captions_never_transcribes(settings, monkeypatch, sample_transcript):
    db.init_db()
    video_id = db.create_video("https://youtu.be/abcdefghijk", "youtube", "abcdefghijk")

    class Fetched:
        title = sample_transcript["title"]
        channel = sample_transcript["channel"]
        duration_seconds = sample_transcript["duration_seconds"]
        thumbnail_url = ""
        audio_path = None
        video_path = None
        language = "en"
        caption_segments = sample_transcript["segments"]
        caption_language = "en"
        caption_kind = "manual"

    monkeypatch.setattr(pipeline, "fetch_video", lambda *a, **k: Fetched())

    def no_transcribe(*a, **k):
        raise AssertionError("captions were available, transcription must be skipped")

    monkeypatch.setattr(pipeline, "transcribe", no_transcribe)
    pipeline._run_job(video_id, "https://youtu.be/abcdefghijk", False)
    video = db.get_video(video_id)
    assert video["status"] == "ready", video.get("error")
    assert json.loads(video["transcript_json"])
    events = [e["message"] for e in db.list_events(video_id)]
    assert any("manual captions" in m for m in events)


# --------------------------------------------------------------------------
# exports
# --------------------------------------------------------------------------
SEGS = [
    {"start": 0, "end": 2.5, "text": "first"},
    {"start": 2.0, "end": 2.0, "text": "second --> arrow"},
    {"start": 3661.25, "end": 3663, "text": "third"},
]


def test_srt_cues_are_numbered_and_never_overlap():
    out = segments_to_srt(SEGS)
    assert out.startswith("1\n00:00:00,000 --> 00:00:02,000\nfirst\n")
    assert "2\n00:00:02,000 --> 01:01:01,250\nsecond --> arrow" in out
    assert "3\n01:01:01,250 --> 01:01:03,000\nthird" in out


def test_vtt_header_and_escaped_arrow():
    out = segments_to_vtt(SEGS)
    assert out.startswith("WEBVTT\n")
    assert "second -> arrow" in out and "00:00:00.000 --> 00:00:02.000" in out


def test_timestamp_links_only_for_youtube():
    assert timestamp_url("https://www.youtube.com/watch?v=abc&t=10s", 75.9) == "https://www.youtube.com/watch?v=abc&t=75s"
    assert timestamp_url("https://youtu.be/abc", 3) == "https://youtu.be/abc?t=3s"
    assert timestamp_url("https://www.facebook.com/watch?v=1", 3) is None


def test_build_export_formats():
    video = {"title": "Coffee: the Basics!", "channel": "Bean", "url": "https://youtu.be/abc",
             "duration_seconds": 184, "summary_markdown": "## Summary\nGrind matters.",
             "transcript_json": json.dumps(SEGS)}
    md = build_export(video, "md")
    assert md.filename == "coffee-the-basics.md"
    assert "# Coffee: the Basics!" in md.content and "Grind matters." in md.content
    assert "[0:00](https://youtu.be/abc?t=0s) first" in md.content
    assert build_export(video, "srt").content.startswith("1\n")
    assert json.loads(build_export(video, "json").content)["segments"][0]["text"] == "first"
    with pytest.raises(ExportError, match="Unknown"):
        build_export(video, "docx")
    with pytest.raises(ExportError, match="no transcript"):
        build_export({"title": "x"}, "srt")
