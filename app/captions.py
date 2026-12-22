"""Using the captions a platform already has instead of transcribing.

YouTube (and many other sites yt-dlp supports) publish caption tracks next to
the video.  When a track in the video's own language exists, reading it takes
a second, while downloading the audio and running Whisper takes minutes.  So
VidMind tries the captions first and only falls back to transcription when
there are none, or they are too thin to be useful.

Human-made subtitles are preferred over automatic captions, and automatic
captions are only used in the video's original language: yt-dlp also lists
machine *translations* of the automatic track into dozens of languages, and
those are much worse than transcribing the audio.
"""

from __future__ import annotations

import html
import re
from typing import Any

_TIME = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")

# A caption track with fewer words than this is treated as missing (some
# videos carry a track that only says "[Music]").
MIN_CAPTION_WORDS = 20

# Formats yt-dlp can return for a track, best first for our parser.
_FORMATS = ("vtt", "srt")


def _seconds(match: re.Match[str]) -> float:
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    fraction = match.group(4)
    millis = int(fraction.ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def _clean(line: str) -> str:
    line = _TAG.sub("", line)
    line = html.unescape(line)
    return _SPACE.sub(" ", line).strip()


def parse_captions(text: str) -> list[dict[str, Any]]:
    """Parse WebVTT or SRT into ``[{start, end, text}]`` segments.

    YouTube's automatic captions are "rolling": each cue repeats the line
    before it and adds a new one, so a naive parse doubles every sentence.
    A line that repeats the line emitted just before it is dropped.
    """
    if not text:
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    segments: list[dict[str, Any]] = []
    last_line = None
    for block in re.split(r"\n\s*\n", text):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        timing_index = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing_index is None:
            continue  # header, NOTE, STYLE or a bare cue number
        left, _, right = lines[timing_index].partition("-->")
        start_match = _TIME.search(left)
        end_match = _TIME.search(right)
        if not start_match or not end_match:
            continue
        start, end = _seconds(start_match), _seconds(end_match)
        if end < start:
            end = start
        for raw in lines[timing_index + 1:]:
            line = _clean(raw)
            if not line or line == last_line:
                continue
            segments.append({"start": round(start, 2), "end": round(end, 2), "text": line})
            last_line = line
    return segments


def _base_language(code: str) -> str:
    return (code or "").lower().split("-")[0].split("_")[0]


def _pick_format(entries: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    for wanted in _FORMATS:
        for entry in entries or []:
            if (entry.get("ext") or "").lower() == wanted and entry.get("url"):
                return entry
    return None


def choose_track(info: dict[str, Any], preferred: str = "") -> dict[str, Any] | None:
    """Pick the best caption track from yt-dlp's metadata, or ``None``.

    Returns ``{"language", "kind", "ext", "url"}`` where ``kind`` is
    ``"manual"`` or ``"automatic"``.
    """
    original = _base_language(info.get("language") or "")
    wanted = [lang for lang in (_base_language(preferred), original) if lang]

    manual = info.get("subtitles") or {}
    # live_chat is a JSON stream of chat messages, not captions.
    manual = {k: v for k, v in manual.items() if k != "live_chat"}
    automatic = info.get("automatic_captions") or {}

    def from_table(table: dict[str, Any], keys: list[str], kind: str) -> dict[str, Any] | None:
        for key in keys:
            entry = _pick_format(table.get(key))
            if entry:
                return {"language": key, "kind": kind, "ext": entry["ext"], "url": entry["url"]}
        return None

    # 1. human subtitles in the wanted language (exact code, then regional
    #    variants such as en-US), then any human track when the video's
    #    language is unknown.
    for lang in wanted:
        keys = [k for k in manual if _base_language(k) == lang]
        keys.sort(key=lambda k: (k.lower() != lang, k))
        found = from_table(manual, keys, "manual")
        if found:
            return found
    if not original and len(manual) == 1:
        found = from_table(manual, list(manual), "manual")
        if found:
            return found

    # 2. automatic captions, but only in the original spoken language. yt-dlp
    #    marks the untranslated track "<lang>-orig" when it can.
    orig_keys = [k for k in automatic if k.endswith("-orig")]
    if orig_keys:
        found = from_table(automatic, orig_keys, "automatic")
        if found:
            found["language"] = found["language"][: -len("-orig")]
            return found
    if original and original in automatic:
        found = from_table(automatic, [original], "automatic")
        if found:
            return found
    return None


def usable(segments: list[dict[str, Any]]) -> bool:
    words = sum(len(seg["text"].split()) for seg in segments)
    return words >= MIN_CAPTION_WORDS
