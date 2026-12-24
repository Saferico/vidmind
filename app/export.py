"""Exporting a processed video: notes as Markdown, the transcript as subtitles.

Every format is built from what is already stored, so an export never calls a
model or the network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .utils import format_timestamp, segments_to_srt, segments_to_text, segments_to_vtt, slugify

FORMATS = ("md", "srt", "vtt", "txt", "json")


@dataclass
class Export:
    content: str
    media_type: str
    filename: str


class ExportError(ValueError):
    """The video cannot be exported in the requested format (yet)."""


def _segments(video: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        segments = json.loads(video.get("transcript_json") or "[]")
    except json.JSONDecodeError:
        return []
    return [s for s in segments if isinstance(s, dict) and str(s.get("text", "")).strip()]


def timestamp_url(url: str, seconds: float) -> str | None:
    """A link that opens the video at ``seconds``, for platforms that support it."""
    parts = urlsplit(url or "")
    host = parts.netloc.lower()
    if not (host.endswith("youtube.com") or host == "youtu.be"):
        return None
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "t"]
    query.append(("t", f"{max(0, int(seconds))}s"))
    return urlunsplit((parts.scheme or "https", parts.netloc, parts.path, urlencode(query), ""))


def to_markdown(video: dict[str, Any]) -> str:
    title = (video.get("title") or "Untitled video").strip()
    lines = [f"# {title}", ""]
    meta = []
    if video.get("channel"):
        meta.append(f"**Channel:** {video['channel']}")
    if video.get("duration_seconds"):
        meta.append(f"**Length:** {format_timestamp(video['duration_seconds'])}")
    if video.get("url"):
        meta.append(f"**Source:** {video['url']}")
    if meta:
        lines += ["  \n".join(meta), ""]
    try:
        chapters = json.loads(video.get("chapters_json") or "[]")
    except json.JSONDecodeError:
        chapters = []
    if chapters:
        lines += ["## Chapters", ""]
        for chapter in chapters:
            stamp = format_timestamp(chapter.get("start"))
            link = timestamp_url(video.get("url") or "", float(chapter.get("start") or 0))
            label = f"[{stamp}]({link})" if link else f"`{stamp}`"
            lines.append(f"- {label} {str(chapter.get('title', '')).strip()}")
        lines.append("")
    summary = (video.get("summary_markdown") or "").strip()
    if summary:
        lines += [summary, ""]
    segments = _segments(video)
    if segments:
        lines += ["## Transcript", ""]
        for seg in segments:
            stamp = format_timestamp(seg.get("start"))
            link = timestamp_url(video.get("url") or "", float(seg.get("start") or 0))
            label = f"[{stamp}]({link})" if link else f"`{stamp}`"
            lines.append(f"- {label} {seg['text'].strip()}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_export(video: dict[str, Any], fmt: str) -> Export:
    fmt = (fmt or "").lower().lstrip(".")
    if fmt not in FORMATS:
        raise ExportError(f"Unknown export format {fmt!r}. Use one of: {', '.join(FORMATS)}.")
    base = slugify(video.get("title") or "") or "video"
    segments = _segments(video)
    if fmt != "md" and not segments:
        raise ExportError("This video has no transcript yet.")
    if fmt == "md" and not segments and not (video.get("summary_markdown") or "").strip():
        raise ExportError("This video has no notes yet.")

    if fmt == "md":
        return Export(to_markdown(video), "text/markdown; charset=utf-8", f"{base}.md")
    if fmt == "srt":
        return Export(segments_to_srt(segments), "application/x-subrip; charset=utf-8", f"{base}.srt")
    if fmt == "vtt":
        return Export(segments_to_vtt(segments), "text/vtt; charset=utf-8", f"{base}.vtt")
    if fmt == "txt":
        return Export(segments_to_text(segments) + "\n", "text/plain; charset=utf-8", f"{base}.txt")
    payload = {
        "title": video.get("title") or "",
        "channel": video.get("channel") or "",
        "url": video.get("url") or "",
        "duration_seconds": video.get("duration_seconds") or 0,
        "language": video.get("language") or "",
        "chapters": json.loads(video.get("chapters_json") or "[]") if video.get("chapters_json") else [],
        "summary_markdown": video.get("summary_markdown") or "",
        "segments": segments,
    }
    return Export(json.dumps(payload, ensure_ascii=False, indent=2), "application/json; charset=utf-8", f"{base}.json")
