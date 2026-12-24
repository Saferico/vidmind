"""Small pure helpers: timestamps, video URL parsing, transcript chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

FACEBOOK_HOSTS = {
    "facebook.com",
    "www.facebook.com",
    "m.facebook.com",
    "web.facebook.com",
    "mbasic.facebook.com",
    "fb.watch",
    "www.fb.watch",
}

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


# --------------------------------------------------------------------------
# timestamps
# --------------------------------------------------------------------------
def format_timestamp(seconds: float | int | None) -> str:
    """Seconds -> ``h:mm:ss`` (or ``m:ss`` under an hour)."""
    if seconds is None:
        return "0:00"
    total = int(round(float(seconds)))
    if total < 0:
        total = 0
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


# Lookarounds (not consuming groups) so two timestamps separated by a single
# character, e.g. "0:30-1:15" or "1:00 2:00", are both found.
_TS_PATTERNS = [
    re.compile(r"(?<![0-9:])(\d{1,2}):([0-5]\d):([0-5]\d)(?![0-9])"),
    re.compile(r"(?<![0-9:])(\d{1,3}):([0-5]\d)(?![0-9:])"),
]


def parse_timestamp(value: str | int | float | None) -> int | None:
    """Parse ``h:mm:ss`` / ``m:ss`` / plain seconds into an int number of seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0, int(value))
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    try:
        parts = [int(p) for p in parts]
    except ValueError:
        return None
    if any(p < 0 for p in parts) or any(p > 59 for p in parts[1:]):
        return None
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return None


def find_timestamps(text: str) -> list[int]:
    """Return every timestamp mentioned in a block of text, in order."""
    found: list[int] = []
    seen: set[tuple[int, int]] = set()
    for pattern, hours in ((_TS_PATTERNS[0], True), (_TS_PATTERNS[1], False)):
        for match in pattern.finditer(text or ""):
            span = match.span(1)
            if span in seen:
                continue
            seen.add(span)
            if hours:
                found.append(
                    int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3))
                )
            else:
                found.append(int(match.group(1)) * 60 + int(match.group(2)))
    return sorted(set(found))


# --------------------------------------------------------------------------
# video URLs
# --------------------------------------------------------------------------
@dataclass
class VideoRef:
    platform: str  # "youtube" | "facebook"
    video_id: str
    canonical_url: str
    embed_url: str


class UnsupportedURLError(ValueError):
    pass


def _host(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower()
    except ValueError:
        return ""


def extract_video(url: str) -> VideoRef:
    """Turn a pasted link into a platform + id, or raise UnsupportedURLError."""
    raw = (url or "").strip()
    if not raw:
        raise UnsupportedURLError("Paste a YouTube or Facebook video link.")
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw
    host = _host(raw)
    parsed = urlparse(raw)
    path = parsed.path or ""
    query = parse_qs(parsed.query)

    if host in YOUTUBE_HOSTS:
        video_id = ""
        if host.endswith("youtu.be"):
            video_id = path.strip("/").split("/")[0]
        elif path.startswith(("/shorts/", "/embed/", "/live/", "/v/")):
            video_id = path.strip("/").split("/")[1]
        else:
            video_id = (query.get("v") or [""])[0]
        if not _YOUTUBE_ID_RE.match(video_id or ""):
            raise UnsupportedURLError("That does not look like a YouTube video link.")
        return VideoRef(
            platform="youtube",
            video_id=video_id,
            canonical_url=f"https://www.youtube.com/watch?v={video_id}",
            embed_url=f"https://www.youtube.com/embed/{video_id}?enablejsapi=1&rel=0",
        )

    if host in FACEBOOK_HOSTS:
        video_id = ""
        if host.endswith("fb.watch"):
            video_id = path.strip("/").split("/")[0]
        elif "/videos/" in path:
            tail = path.split("/videos/", 1)[1].strip("/")
            video_id = tail.split("/")[0]
        elif path.startswith("/reel/"):
            video_id = path.split("/reel/", 1)[1].strip("/").split("/")[0]
        elif path.startswith("/share/"):
            video_id = path.strip("/")
        else:
            video_id = (query.get("v") or [""])[0]
        if not video_id:
            raise UnsupportedURLError("That does not look like a Facebook video link.")
        canonical = raw
        embed = (
            "https://www.facebook.com/plugins/video.php?"
            f"href={_quote(raw)}&show_text=false&width=734"
        )
        return VideoRef(
            platform="facebook",
            video_id=video_id,
            canonical_url=canonical,
            embed_url=embed,
        )

    raise UnsupportedURLError(
        "Only public YouTube and Facebook video links are supported. "
        "Paste a link like https://www.youtube.com/watch?v=... or https://www.facebook.com/watch/?v=..."
    )


def playlist_id(url: str) -> str | None:
    """The YouTube playlist id when ``url`` is a playlist page, else ``None``.

    A watch link that merely carries ``&list=`` is a single video (that is
    what the person clicked), so only /playlist links count.
    """
    raw = (url or "").strip()
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw
    if _host(raw) not in YOUTUBE_HOSTS:
        return None
    parsed = urlparse(raw)
    if parsed.path.rstrip("/") != "/playlist":
        return None
    value = (parse_qs(parsed.query).get("list") or [""])[0]
    return value if re.fullmatch(r"[A-Za-z0-9_-]{10,64}", value) else None


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")


def embed_url_for(ref: VideoRef, start_seconds: int | None = None) -> str:
    """Embed URL, optionally starting at a timestamp."""
    if ref.platform == "youtube":
        url = f"https://www.youtube.com/embed/{ref.video_id}?enablejsapi=1&rel=0"
        if start_seconds:
            url += f"&start={int(start_seconds)}"
        return url
    url = (
        "https://www.facebook.com/plugins/video.php?"
        f"href={_quote(ref.canonical_url)}&show_text=false&width=734"
    )
    if start_seconds:
        url += f"&t={int(start_seconds)}"
    return url


# --------------------------------------------------------------------------
# transcript helpers
# --------------------------------------------------------------------------
def normalize_segments(segments: list[dict]) -> list[dict]:
    """Keep only well formed segments, sorted by start time."""
    cleaned: list[dict] = []
    for seg in segments or []:
        try:
            start = float(seg.get("start", 0))
            end = float(seg.get("end", start))
        except (TypeError, ValueError):
            continue
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        if end < start:
            end = start
        cleaned.append({"start": round(start, 2), "end": round(end, 2), "text": text})
    cleaned.sort(key=lambda s: s["start"])
    return cleaned


def segments_to_text(segments: list[dict], with_timestamps: bool = True) -> str:
    lines = []
    for seg in segments:
        if with_timestamps:
            lines.append(f"[{format_timestamp(seg['start'])}] {seg['text']}")
        else:
            lines.append(seg["text"])
    return "\n".join(lines)


def _cue_time(seconds: float, separator: str) -> str:
    millis = max(0, int(round(float(seconds or 0) * 1000)))
    hours, rest = divmod(millis, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def _cue_end(segments: list[dict], index: int) -> float:
    """A cue's end, never before its start and never past the next cue."""
    seg = segments[index]
    start = float(seg["start"])
    end = float(seg.get("end") or start)
    following = float(segments[index + 1]["start"]) if index + 1 < len(segments) else None
    if end <= start:
        end = following if following and following > start else start + 2
    if following is not None and end > following > start:
        end = following
    return end


def segments_to_srt(segments: list[dict]) -> str:
    """SubRip subtitles, accepted by every video player and editor."""
    blocks = []
    for i, seg in enumerate(segments):
        start = _cue_time(seg["start"], ",")
        end = _cue_time(_cue_end(segments, i), ",")
        blocks.append(f"{i + 1}\n{start} --> {end}\n{seg['text']}\n")
    return "\n".join(blocks)


def segments_to_vtt(segments: list[dict]) -> str:
    """WebVTT subtitles, the format browsers' <track> element reads."""
    blocks = ["WEBVTT\n"]
    for i, seg in enumerate(segments):
        start = _cue_time(seg["start"], ".")
        end = _cue_time(_cue_end(segments, i), ".")
        # "-->" inside cue text would end the cue early.
        text = str(seg["text"]).replace("-->", "->")
        blocks.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def chunk_segments(segments: list[dict], max_chars: int = 12000) -> list[dict]:
    """Group consecutive segments into blocks of at most ``max_chars`` characters.

    Each block keeps the start/end time of its first/last segment so the model can
    cite real timestamps.
    """
    blocks: list[dict] = []
    current: list[dict] = []
    size = 0
    for seg in segments:
        line_len = len(seg["text"]) + 12
        if current and size + line_len > max_chars:
            blocks.append(_make_block(current))
            current, size = [], 0
        current.append(seg)
        size += line_len
    if current:
        blocks.append(_make_block(current))
    return blocks


def _make_block(segments: list[dict]) -> dict:
    return {
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "text": segments_to_text(segments, with_timestamps=True),
        "segments": segments,
    }


def split_sentences(text: str) -> list[str]:
    """Very small sentence splitter that keeps the text intact for quoting."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if p.strip()]


def truncate(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def slugify(text: str, limit: int = 60) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:limit] or "video"
