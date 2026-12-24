"""The ingestion pipeline: fetch -> transcribe -> analyse.

Runs on a small thread pool inside the web process, so there is no broker, no
Redis and no separate worker to deploy.  Progress is written to SQLite on every
stage change, which is what the UI polls.
"""

from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import db
from .analysis.analyzer import analyze
from .config import Settings, get_settings
from .ingest import IngestError, fetch_video
from .transcribe import TranscriptionError, transcribe
from .utils import normalize_segments, segments_to_text

logger = logging.getLogger(__name__)

_executor: ThreadPoolExecutor | None = None


def start_workers(settings: Settings | None = None) -> None:
    global _executor
    settings = settings or get_settings()
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=max(1, settings.worker_threads), thread_name_prefix="vidmind"
        )


def shutdown_workers() -> None:
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
        _executor = None


def enqueue(video_id: str, url: str, *, want_video: bool = False) -> None:
    start_workers()
    assert _executor is not None
    _executor.submit(_run_job, video_id, url, want_video)


ACTIVE_STATUSES = frozenset({"queued", "fetching", "transcribing", "analyzing"})


class JobBusyError(RuntimeError):
    """The video already has a job queued or running."""


def retry(video_id: str) -> None:
    video = db.get_video(video_id)
    if not video:
        raise KeyError(video_id)
    if video.get("status") in ACTIVE_STATUSES:
        # A second job for the same video would race the first one.
        raise JobBusyError("This video is already being processed.")
    settings = get_settings()
    want_video = (
        bool(video.get("has_media"))
        or settings.store_video
        or video.get("platform") not in {"youtube", "facebook"}
    )
    db.update_video(
        video_id,
        status="queued",
        progress=0,
        stage_message="Queued again",
        error=None,
        finished_at=None,
    )
    enqueue(video_id, video["url"], want_video=want_video)


def _progress(video_id: str, base: int, span: int, status: str):
    def report(percent: int, message: str) -> None:
        value = max(0, min(100, base + int(span * percent / 100)))
        db.update_video(video_id, progress=value, stage_message=message, status=status)

    return report


def _run_job(video_id: str, url: str, want_video: bool) -> None:
    settings = get_settings()
    workdir = settings.media_dir / video_id
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        existing = db.get_video(video_id) or {}
        # A transcript is only stored once transcription succeeded, so its
        # presence means a retry can skip the download and the transcription.
        # (retry() resets the status to "queued", so the status cannot be used.)
        resumable = bool(existing.get("transcript_json"))

        if resumable:
            # A retry after a failed model step reuses the transcript instead of
            # downloading and transcribing the video again.
            _analyse_stage(video_id, existing, settings, existing["transcript_json"])
            return

        db.set_status(video_id, "fetching", 2, "Fetching the video")
        fetched = fetch_video(
            url,
            settings,
            workdir,
            want_video=want_video,
            progress=_progress(video_id, 2, 33, "fetching"),
        )
        if db.get_video(video_id) is None:
            _discard(workdir)  # deleted while downloading
            return
        db.update_video(
            video_id,
            title=fetched.title,
            channel=fetched.channel,
            duration_seconds=fetched.duration_seconds,
            thumbnail_url=fetched.thumbnail_url,
            chapters_json=json.dumps(getattr(fetched, "chapters", None) or [], ensure_ascii=False),
        )
        media_file = ""
        if fetched.video_path and fetched.video_path.exists():
            media_file = fetched.video_path.name
            db.update_video(video_id, has_media=1, media_file=media_file)

        caption_segments = getattr(fetched, "caption_segments", None)
        if caption_segments:
            # The platform's own captions were good enough: no transcription.
            segments = normalize_segments(caption_segments)
            transcription = {
                "segments": segments,
                "text": segments_to_text(segments, with_timestamps=False),
                "language": getattr(fetched, "caption_language", ""),
                "backend": f"{getattr(fetched, 'caption_kind', '')} captions".strip(),
                "duration_seconds": segments[-1]["end"] if segments else 0,
            }
        else:
            db.set_status(video_id, "transcribing", 35, "Transcribing the audio")
            transcription = transcribe(
                fetched.audio_path,
                settings,
                progress=_progress(video_id, 35, 45, "transcribing"),
                duration_seconds=fetched.duration_seconds,
            )
        segments = transcription["segments"]
        if db.get_video(video_id) is None:
            _discard(workdir)  # deleted while transcribing
            return
        db.update_video(
            video_id,
            transcript_json=json.dumps(segments, ensure_ascii=False),
            transcript_text=transcription["text"],
            language=transcription.get("language") or fetched.language or "",
            word_count=len(transcription["text"].split()),
        )
        db.log_event(
            video_id,
            "transcribing",
            f"Transcribed {len(segments)} segments with {transcription.get('backend', 'unknown')}",
        )

        _analyse_stage(
            video_id,
            {
                "title": fetched.title,
                "channel": fetched.channel,
                "duration_seconds": fetched.duration_seconds
                or transcription.get("duration_seconds", 0),
            },
            settings,
            json.dumps(segments, ensure_ascii=False),
        )
        _cleanup(workdir, settings, keep_video=bool(media_file))

    except (IngestError, TranscriptionError) as exc:
        logger.warning("job %s failed: %s", video_id, exc)
        _cleanup_quietly(workdir, settings)
        db.update_video(
            video_id,
            status="failed",
            error=str(exc),
            stage_message="Failed",
            finished_at=db.now(),
        )
        db.log_event(video_id, "failed", str(exc))
    except Exception as exc:  # noqa: BLE001 - the job must never take the process down
        logger.exception("job %s crashed", video_id)
        _cleanup_quietly(workdir, settings)
        db.update_video(
            video_id,
            status="failed",
            error=f"Unexpected error: {type(exc).__name__}: {exc}"[:800],
            stage_message="Failed",
            finished_at=db.now(),
        )
        db.log_event(video_id, "failed", f"{type(exc).__name__}: {exc}")


def _analyse_stage(
    video_id: str,
    video: dict[str, Any],
    settings: Settings,
    transcript_json: str,
) -> None:
    segments = json.loads(transcript_json or "[]")
    if not segments:
        raise TranscriptionError("There is no transcript to analyse.")
    db.set_status(video_id, "analyzing", 82, "Writing the summary and the mind map")
    analysis = analyze(
        segments,
        title=video.get("title") or "",
        channel=video.get("channel") or "",
        duration_seconds=float(video.get("duration_seconds") or 0),
        settings=settings,
        progress=_progress(video_id, 82, 16, "analyzing"),
    )
    db.update_video(
        video_id,
        summary_markdown=analysis.summary_markdown,
        mindmap_json=json.dumps(analysis.mindmap, ensure_ascii=False),
        analysis_mode=analysis.mode,
        llm_provider=settings.llm_provider if analysis.mode == "llm" else "",
        llm_model=analysis.model if analysis.mode == "llm" else "",
        finished_at=db.now(),
    )
    db.set_status(video_id, "ready", 100, "Ready")


def _discard(workdir: Path) -> None:
    shutil.rmtree(workdir, ignore_errors=True)


def _cleanup_quietly(workdir: Path, settings: Settings) -> None:
    """After a failure, drop the partial download so failed jobs do not fill the disk.

    A video file that is already being served (``has_media``) is kept.
    """
    try:
        if workdir.exists():
            video = db.get_video(workdir.name) or {}
            _cleanup(workdir, settings, keep_video=bool(video.get("has_media")))
    except Exception:  # noqa: BLE001 - cleanup must never mask the real error
        logger.debug("cleanup of %s failed", workdir, exc_info=True)


def _cleanup(workdir: Path, settings: Settings, keep_video: bool) -> None:
    """Delete the downloaded audio (and the video unless it is being served)."""
    keep: set[str] = set()
    if keep_video:
        video = db.get_video(workdir.name) or {}
        if video.get("media_file"):
            keep.add(video["media_file"])
        else:
            for path in workdir.iterdir():
                if path.suffix.lower() in {".mp4", ".mkv", ".webm"}:
                    keep.add(path.name)
    for path in list(workdir.iterdir()):
        if path.is_file() and path.name not in keep:
            try:
                path.unlink()
            except OSError:  # pragma: no cover - best effort
                pass


def media_path(video: dict[str, Any]) -> Path | None:
    if not video.get("has_media") or not video.get("media_file"):
        return None
    settings = get_settings()
    path = settings.media_dir / video["id"] / video["media_file"]
    return path if path.exists() else None
