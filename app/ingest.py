"""Fetching the video with yt-dlp.

yt-dlp is used as a library so the same code serves the CLI, the worker threads
and the API.  Audio is always extracted; the video file itself is only kept when
the app has to play the video back itself (sources without an embeddable player,
or ``STORE_VIDEO=true``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import captions
from .config import Settings

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, str], None]


class IngestError(RuntimeError):
    """A human-readable reason why the video could not be fetched."""


@dataclass
class FetchedVideo:
    title: str
    channel: str
    duration_seconds: float
    thumbnail_url: str
    audio_path: Path | None
    video_path: Path | None = None
    webpage_url: str = ""
    description: str = ""
    language: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    # Set when the platform's own caption track was good enough to use, so
    # the audio does not need to be transcribed.
    # The uploader's own chapters (YouTube "0:00 Intro" lines), when present.
    chapters: list[dict[str, Any]] = field(default_factory=list)
    caption_segments: list[dict[str, Any]] | None = None
    caption_language: str = ""
    caption_kind: str = ""


def _ydl_options(settings: Settings, target: Path, want_video: bool) -> dict[str, Any]:
    options: dict[str, Any] = {
        "outtmpl": str(target / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "retries": 3,
        "socket_timeout": 30,
        "format": "bestvideo[height<=720]+bestaudio/best" if want_video else settings.yt_dlp_format,
    }
    if settings.yt_dlp_cookies_file:
        options["cookiefile"] = settings.yt_dlp_cookies_file
    if settings.yt_dlp_proxy:
        options["proxy"] = settings.yt_dlp_proxy
    if not want_video:
        options["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "96",
            }
        ]
    else:
        options["merge_output_format"] = "mp4"
        options["postprocessors"] = [
            {"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"},
        ]
    return options


def _friendly_error(exc: Exception) -> str:
    text = str(exc)
    lowered = text.lower()
    if "sign in to confirm" in lowered or "not a bot" in lowered:
        return (
            "YouTube asked this server to prove it is not a bot. This happens on datacenter "
            "and cloud IPs. Run VidMind from a home connection, or point YT_DLP_COOKIES_FILE "
            "at a cookies.txt exported from a browser where you are signed in."
        )
    if "private" in lowered:
        return "That video is private, so it cannot be downloaded."
    if "age" in lowered and "restrict" in lowered:
        return "That video is age restricted and cannot be downloaded without cookies."
    if "unavailable" in lowered:
        return "That video is unavailable (removed, region blocked, or a live stream that has not ended)."
    if "login" in lowered or "cookies" in lowered:
        return (
            "This video needs a signed-in session. Set YT_DLP_COOKIES_FILE to a cookies.txt "
            "exported from your browser."
        )
    return f"Could not fetch the video: {text[:400]}"


def fetch_video(
    url: str,
    settings: Settings,
    workdir: Path,
    *,
    want_video: bool = False,
    progress: ProgressFn | None = None,
) -> FetchedVideo:
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise IngestError("yt-dlp is not installed. Run `pip install yt-dlp`.") from exc

    workdir.mkdir(parents=True, exist_ok=True)
    options = _ydl_options(settings, workdir, want_video)

    def hook(status: dict[str, Any]) -> None:
        if not progress:
            return
        if status.get("status") == "downloading":
            total = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
            done = status.get("downloaded_bytes") or 0
            if total:
                percent = min(90, int(85 * done / total))
                progress(percent, "Downloading the video")
        elif status.get("status") == "finished":
            progress(92, "Download finished")

    options["progress_hooks"] = [hook]

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            # Read the metadata first and check the length *before* downloading,
            # so a 10-hour video is refused in a second instead of after a long
            # download.
            info = ydl.extract_info(url, download=False)
            info = _single_entry(info)
            _check_duration(info, settings)
            caption = _read_captions(ydl, info, settings) if settings.use_platform_captions else None
            if caption and progress:
                progress(90, "Using the video's own captions")
            if not caption or want_video:
                if progress:
                    progress(1, "Downloading the video")
                ydl.download([info.get("webpage_url") or url])
    except IngestError:
        raise
    except Exception as exc:  # noqa: BLE001 - yt-dlp raises many types
        raise IngestError(_friendly_error(exc)) from exc

    info = _single_entry(info)
    duration = float(info.get("duration") or 0)
    _check_duration(info, settings)

    audio_path = None
    if not caption or want_video:
        audio_path = _find_output(workdir, info.get("id", ""), ("mp3", "m4a", "webm", "opus", "wav"))
    if audio_path is None and not caption:
        raise IngestError("The audio track could not be extracted. Is ffmpeg installed?")

    video_path = None
    if want_video:
        video_path = _find_output(workdir, info.get("id", ""), ("mp4", "mkv", "webm"))

    return FetchedVideo(
        title=(info.get("title") or "Untitled video").strip(),
        channel=(info.get("channel") or info.get("uploader") or "").strip(),
        duration_seconds=duration,
        thumbnail_url=info.get("thumbnail") or "",
        audio_path=audio_path,
        video_path=video_path,
        webpage_url=info.get("webpage_url") or url,
        description=(info.get("description") or "")[:4000],
        language=info.get("language") or "",
        extra={"extractor": info.get("extractor_key") or info.get("extractor") or ""},
        chapters=normalize_chapters(info.get("chapters"), duration),
        caption_segments=caption["segments"] if caption else None,
        caption_language=caption["language"] if caption else "",
        caption_kind=caption["kind"] if caption else "",
    )


def normalize_chapters(raw: Any, duration: float = 0) -> list[dict[str, Any]]:
    """yt-dlp's ``chapters`` as ``[{start, end, title}]``, sorted, with gaps filled."""
    chapters: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        try:
            start = float(item.get("start_time"))
        except (TypeError, ValueError):
            continue
        if not title or start < 0:
            continue
        try:
            end = float(item.get("end_time"))
        except (TypeError, ValueError):
            end = 0.0
        chapters.append({"start": round(start, 2), "end": round(end, 2), "title": title[:200]})
    chapters.sort(key=lambda c: c["start"])
    for i, chapter in enumerate(chapters):
        following = chapters[i + 1]["start"] if i + 1 < len(chapters) else (duration or chapter["end"])
        if not chapter["end"] or chapter["end"] <= chapter["start"] or chapter["end"] > following > chapter["start"]:
            chapter["end"] = round(max(following, chapter["start"]), 2)
    return chapters


def _read_captions(ydl: Any, info: dict[str, Any], settings: Settings) -> dict[str, Any] | None:
    """Fetch and parse the best caption track, or ``None`` to transcribe instead.

    Any failure here only means the slower path is taken, so it is logged and
    swallowed rather than failing the job.
    """
    track = captions.choose_track(info, settings.whisper_language)
    if not track:
        return None
    try:
        with ydl.urlopen(track["url"]) as response:
            raw = response.read()
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        segments = captions.parse_captions(text)
    except Exception:  # noqa: BLE001 - captions are an optimisation only
        logger.info("caption track %s could not be read; transcribing instead", track.get("language"), exc_info=True)
        return None
    if not captions.usable(segments):
        return None
    return {"segments": segments, "language": track["language"], "kind": track["kind"]}


def _single_entry(info: dict[str, Any] | None) -> dict[str, Any]:
    if not info:
        raise IngestError("yt-dlp returned no information for that link.")
    if info.get("_type") == "playlist":
        entries = [entry for entry in info.get("entries") or [] if entry]
        if not entries:
            raise IngestError("That link points to an empty playlist.")
        info = entries[0]
    if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming"}:
        raise IngestError("That is a live stream that has not ended yet. Try again once it is over.")
    return info


def _check_duration(info: dict[str, Any], settings: Settings) -> None:
    duration = float(info.get("duration") or 0)
    if duration and duration > settings.max_video_minutes * 60:
        raise IngestError(
            f"That video is {int(duration // 60)} minutes long. The limit is "
            f"{settings.max_video_minutes} minutes (raise MAX_VIDEO_MINUTES to change it)."
        )


def _find_output(directory: Path, video_id: str, extensions: tuple[str, ...]) -> Path | None:
    candidates: list[Path] = []
    for extension in extensions:
        candidates.extend(directory.glob(f"*.{extension}"))
    if not candidates:
        candidates = [
            p for p in directory.iterdir() if p.is_file() and not p.name.endswith((".part", ".ytdl"))
        ]
    if not candidates:
        return None
    if video_id:
        preferred = [p for p in candidates if video_id in p.name]
        if preferred:
            return max(preferred, key=lambda p: p.stat().st_size)
    return max(candidates, key=lambda p: p.stat().st_size)


def list_playlist(url: str, settings: Settings, limit: int = 25) -> dict[str, Any]:
    """The videos of a playlist, without downloading any of them.

    Returns ``{"title", "entries": [{"url", "title"}]}`` with at most ``limit``
    entries, in playlist order; private and deleted entries are skipped.
    """
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise IngestError("yt-dlp is not installed. Run `pip install yt-dlp`.") from exc
    options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "playlistend": max(1, int(limit)) + 10,  # room for skipped entries
        "socket_timeout": 30,
    }
    if settings.yt_dlp_cookies_file:
        options["cookiefile"] = settings.yt_dlp_cookies_file
    if settings.yt_dlp_proxy:
        options["proxy"] = settings.yt_dlp_proxy
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False) or {}
    except Exception as exc:  # noqa: BLE001
        raise IngestError(_friendly_error(exc)) from exc
    entries = []
    for entry in info.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        title = (entry.get("title") or "").strip()
        if title in {"[Private video]", "[Deleted video]"}:
            continue
        video_id = entry.get("id") or ""
        link = entry.get("url") or entry.get("webpage_url") or ""
        if video_id and not str(link).startswith("http"):
            link = f"https://www.youtube.com/watch?v={video_id}"
        if not link:
            continue
        entries.append({"url": link, "title": title})
        if len(entries) >= limit:
            break
    if not entries:
        raise IngestError("That playlist has no public videos.")
    return {"title": (info.get("title") or "Playlist").strip(), "entries": entries}


def probe_metadata(url: str, settings: Settings) -> dict[str, Any]:
    """Cheap metadata-only pass, used to show a title before the download starts."""
    try:
        import yt_dlp

        options: dict[str, Any] = {"quiet": True, "no_warnings": True, "skip_download": True}
        if settings.yt_dlp_cookies_file:
            options["cookiefile"] = settings.yt_dlp_cookies_file
        if settings.yt_dlp_proxy:
            options["proxy"] = settings.yt_dlp_proxy
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
        if info and info.get("_type") == "playlist":
            entries = [entry for entry in info.get("entries") or [] if entry]
            info = entries[0] if entries else None
        if not info:
            return {}
        return {
            "title": info.get("title") or "",
            "channel": info.get("channel") or info.get("uploader") or "",
            "duration_seconds": float(info.get("duration") or 0),
            "thumbnail_url": info.get("thumbnail") or "",
        }
    except Exception as exc:  # noqa: BLE001 - metadata is best effort
        logger.info("metadata probe failed for %s: %s", url, exc)
        return {}
