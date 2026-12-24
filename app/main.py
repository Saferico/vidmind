"""FastAPI app: the HTTP surface and the static UI."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, pipeline
from .chat import answer as answer_question
from .config import get_settings
from .export import ExportError, build_export
from .ingest import IngestError, list_playlist
from .utils import UnsupportedURLError, extract_video, playlist_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    db.init_db()
    interrupted = db.recover_interrupted_job_ids()
    if interrupted:
        logger.warning("marked %s interrupted jobs as failed", len(interrupted))
    pipeline.start_workers(settings)
    if interrupted and settings.retry_failed_on_startup:
        for video_id in interrupted:
            try:
                pipeline.retry(video_id)
            except Exception:  # noqa: BLE001 - one bad row must not stop the boot
                logger.exception("could not re-queue %s", video_id)
        logger.info("re-queued %s interrupted jobs (RETRY_FAILED_ON_STARTUP)", len(interrupted))
    logger.info(
        "VidMind ready - transcriber=%s model=%s llm=%s",
        settings.transcriber,
        settings.whisper_model,
        settings.provider_note,
    )
    yield
    pipeline.shutdown_workers()


app = FastAPI(title="VidMind", version="1.0.0", lifespan=lifespan)


# --------------------------------------------------------------------------
# request bodies
# --------------------------------------------------------------------------
class CreateVideoRequest(BaseModel):
    url: str = Field(..., min_length=4, max_length=2000)
    force: bool = False


class CreatePlaylistRequest(BaseModel):
    url: str = Field(..., min_length=4, max_length=2000)
    limit: int = Field(25, ge=1, le=50)
    force: bool = False


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


# --------------------------------------------------------------------------
# serialisation
# --------------------------------------------------------------------------
def player_for(video: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    platform = video.get("platform") or ""
    if video.get("has_media") and (settings.store_video or platform not in {"youtube", "facebook"}):
        return {
            "kind": "html5",
            "src": f"/api/videos/{video['id']}/media",
            "poster": video.get("thumbnail_url") or "",
        }
    try:
        ref = extract_video(video["url"])
    except UnsupportedURLError:
        return {"kind": "none"}
    if ref.platform == "youtube":
        return {"kind": "youtube", "video_id": ref.video_id}
    if ref.platform == "facebook":
        return {"kind": "facebook", "url": video["url"], "video_id": ref.video_id}
    return {"kind": "none"}


def serialise(video: dict[str, Any], *, include_transcript: bool = False) -> dict[str, Any]:
    try:
        chapters = json.loads(video.get("chapters_json") or "[]")
    except json.JSONDecodeError:
        chapters = []
    mindmap = None
    if video.get("mindmap_json"):
        try:
            mindmap = json.loads(video["mindmap_json"])
        except json.JSONDecodeError:
            mindmap = None
    payload: dict[str, Any] = {
        "id": video["id"],
        "url": video["url"],
        "platform": video.get("platform"),
        "platform_video_id": video.get("platform_video_id"),
        "title": video.get("title") or "Untitled video",
        "channel": video.get("channel") or "",
        "duration_seconds": video.get("duration_seconds") or 0,
        "thumbnail_url": video.get("thumbnail_url") or "",
        "language": video.get("language") or "",
        "status": video.get("status"),
        "progress": video.get("progress") or 0,
        "stage_message": video.get("stage_message") or "",
        "error": video.get("error"),
        "analysis_mode": video.get("analysis_mode"),
        "llm_provider": video.get("llm_provider"),
        "llm_model": video.get("llm_model"),
        "summary_markdown": video.get("summary_markdown") or "",
        "mindmap": mindmap,
        "chapters": chapters if isinstance(chapters, list) else [],
        "word_count": video.get("word_count") or 0,
        "created_at": video.get("created_at"),
        "finished_at": video.get("finished_at"),
        "player": player_for(video),
    }
    if include_transcript:
        try:
            payload["transcript"] = json.loads(video.get("transcript_json") or "[]")
        except json.JSONDecodeError:
            payload["transcript"] = []
    return payload


def _require_video(video_id: str) -> dict[str, Any]:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="No such video.")
    return video


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "ok": True,
        "version": app.version,
        "transcriber": settings.transcriber,
        "whisper_model": settings.whisper_model if settings.transcriber == "local" else settings.asr_model,
        "llm_configured": settings.llm_configured,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model if settings.llm_configured else "",
        "llm_note": settings.provider_note,
        "allow_any_url": settings.allow_any_url,
        "store_video": settings.store_video,
        "max_video_minutes": settings.max_video_minutes,
    }


@app.get("/api/videos")
def list_videos(limit: int = 30) -> dict[str, Any]:
    videos = db.list_videos(limit=max(1, min(100, limit)))
    return {"videos": [serialise(video) for video in videos]}


@app.post("/api/videos", status_code=201)
def create_video(body: CreateVideoRequest) -> dict[str, Any]:
    if playlist_id(body.url):
        raise HTTPException(
            status_code=400,
            detail="That is a playlist. Send it to /api/playlists to map every video in it.",
        )
    return _start_video(body.url, body.force)


@app.post("/api/playlists", status_code=201)
def create_playlist(body: CreatePlaylistRequest) -> dict[str, Any]:
    """Queue every video of a YouTube playlist (up to ``limit``) at once.

    Videos already mapped are returned as they are, so pasting the same
    playlist again only queues the new ones.
    """
    if not playlist_id(body.url):
        raise HTTPException(status_code=400, detail="That is not a YouTube playlist link.")
    try:
        playlist = list_playlist(body.url.strip(), get_settings(), limit=body.limit)
    except IngestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    videos, skipped = [], []
    for entry in playlist["entries"]:
        try:
            videos.append(_start_video(entry["url"], body.force))
        except UnsupportedURLError:
            skipped.append(entry["url"])
    return {"title": playlist["title"], "count": len(videos), "videos": videos, "skipped": skipped}


def _start_video(raw_url: str, force: bool) -> dict[str, Any]:
    settings = get_settings()
    url = raw_url.strip()
    try:
        ref = extract_video(url)
        platform, platform_id, canonical = ref.platform, ref.video_id, ref.canonical_url
        want_video = settings.store_video
    except UnsupportedURLError:
        if not settings.allow_any_url:
            raise
        platform, platform_id, canonical = "other", url, url
        want_video = True

    existing = db.get_video_by_platform_id(platform, platform_id)
    if existing:
        if existing["status"] in pipeline.ACTIVE_STATUSES:
            # Never start a second job for a video that is already in flight,
            # even with force=true.
            return serialise(existing)
        if existing["status"] == "ready" and not force:
            return serialise(existing)

    video_id = db.create_video(canonical, platform, platform_id)
    pipeline.enqueue(video_id, canonical, want_video=want_video)
    video = db.get_video(video_id)
    assert video is not None
    return serialise(video)


@app.get("/api/videos/{video_id}")
def get_video(video_id: str, transcript: bool = False) -> dict[str, Any]:
    video = _require_video(video_id)
    return serialise(video, include_transcript=transcript)


@app.get("/api/videos/{video_id}/transcript")
def get_transcript(video_id: str) -> dict[str, Any]:
    video = _require_video(video_id)
    try:
        segments = json.loads(video.get("transcript_json") or "[]")
    except json.JSONDecodeError:
        segments = []
    return {"id": video_id, "segments": segments, "text": video.get("transcript_text") or ""}


@app.get("/api/videos/{video_id}/export")
def export_video(video_id: str, format: str = "md") -> Response:  # noqa: A002 - query name
    """Download the notes (md, json) or the transcript as subtitles (srt, vtt) or text (txt)."""
    video = _require_video(video_id)
    try:
        result = build_export(video, format)
    except ExportError as exc:
        raise HTTPException(status_code=400 if "Unknown" in str(exc) else 409, detail=str(exc)) from exc
    return Response(
        content=result.content,
        media_type=result.media_type,
        headers={"Content-Disposition": f'attachment; filename="{result.filename}"'},
    )


def _find_moments(segments: list[dict[str, Any]], q: str, limit: int) -> list[dict[str, Any]]:
    """Moments where every word of ``q`` is said, in order of time.

    A phrase often spans two caption lines, so each line is looked at together
    with the next one; the line itself must contain at least one of the words.
    """
    terms = [t for t in q.casefold().split() if t]
    if not terms:
        return []
    matches: list[dict[str, Any]] = []
    for index, seg in enumerate(segments):
        own = str(seg.get("text", "")).casefold()
        window = " ".join(str(s.get("text", "")) for s in segments[index:index + 2]).casefold()
        whole = all(term in own for term in terms)
        if whole or (any(term in own for term in terms) and all(term in window for term in terms)):
            if not whole and matches and matches[-1]["index"] == index - 1:
                continue  # the rest of a phrase already found on the line before
            matches.append({"index": index, "start": seg.get("start", 0), "end": seg.get("end", 0), "text": seg.get("text", "")})
            if len(matches) >= limit:
                break
    return matches


def _load_segments(video: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        segments = json.loads(video.get("transcript_json") or "[]")
    except json.JSONDecodeError:
        return []
    return segments if isinstance(segments, list) else []


@app.get("/api/videos/{video_id}/search")
def search_transcript(video_id: str, q: str = "", limit: int = 50) -> dict[str, Any]:
    """Find the moments where every word of ``q`` is said, in order of time."""
    video = _require_video(video_id)
    limit = max(1, min(int(limit or 50), 200))
    return {"query": q, "matches": _find_moments(_load_segments(video), q, limit)}


@app.get("/api/search")
def search_library(q: str = "", limit: int = 20) -> dict[str, Any]:
    """Search every ready video at once: which videos talk about ``q``, and where.

    Videos whose title matches come first, then the ones that say it most.
    """
    query = q.strip()
    if not query:
        return {"query": q, "results": []}
    terms = [t for t in query.casefold().split() if t]
    limit = max(1, min(int(limit or 20), 100))
    results = []
    for video in db.list_videos(limit=1000, status="ready"):
        moments = _find_moments(_load_segments(video), query, 1000)
        title = f"{video.get('title') or ''} {video.get('channel') or ''}".casefold()
        title_hit = all(term in title for term in terms)
        if not moments and not title_hit:
            continue
        results.append({
            "video": {
                "id": video["id"],
                "title": video.get("title") or "Untitled video",
                "channel": video.get("channel") or "",
                "thumbnail_url": video.get("thumbnail_url") or "",
                "duration_seconds": video.get("duration_seconds") or 0,
            },
            "title_match": title_hit,
            "total": len(moments),
            "matches": moments[:5],
        })
    results.sort(key=lambda r: (not r["title_match"], -r["total"]))
    return {"query": q, "results": results[:limit]}


@app.get("/api/videos/{video_id}/messages")
def get_messages(video_id: str) -> dict[str, Any]:
    _require_video(video_id)
    return {"messages": db.list_messages(video_id)}


@app.post("/api/videos/{video_id}/chat")
def chat(video_id: str, body: ChatRequest) -> dict[str, Any]:
    video = _require_video(video_id)
    if video["status"] != "ready":
        raise HTTPException(status_code=409, detail="This video is still being processed.")
    try:
        segments = json.loads(video.get("transcript_json") or "[]")
    except json.JSONDecodeError:
        segments = []
    if not segments:
        raise HTTPException(status_code=409, detail="This video has no transcript.")

    history = db.list_messages(video_id)
    try:
        result = answer_question(
            question=body.question,
            segments=segments,
            title=video.get("title") or "",
            duration_seconds=float(video.get("duration_seconds") or 0),
            history=history,
            settings=get_settings(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Store the question only once there is an answer, so a failed request does
    # not leave an unanswered question in the history.
    db.add_message(video_id, "user", body.question)
    message = db.add_message(
        video_id, "assistant", result["answer"], citations=result.get("citations", [])
    )
    return {
        "message": message,
        "mode": result.get("mode"),
        "note": result.get("note", ""),
    }


@app.delete("/api/videos/{video_id}/messages")
def clear_messages(video_id: str) -> dict[str, Any]:
    _require_video(video_id)
    db.clear_messages(video_id)
    return {"ok": True}


@app.post("/api/videos/{video_id}/retry")
def retry_video(video_id: str) -> dict[str, Any]:
    _require_video(video_id)
    try:
        pipeline.retry(video_id)
    except pipeline.JobBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    video = db.get_video(video_id)
    assert video is not None
    return serialise(video)


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: str) -> dict[str, Any]:
    _require_video(video_id)
    db.delete_video(video_id)
    return {"ok": True}


@app.get("/api/videos/{video_id}/media")
def get_media(video_id: str):
    video = _require_video(video_id)
    path = pipeline.media_path(video)
    if not path:
        raise HTTPException(status_code=404, detail="No stored media for this video.")
    media_type = "video/mp4"
    if path.suffix.lower() == ".webm":
        media_type = "video/webm"
    elif path.suffix.lower() == ".mkv":
        media_type = "video/x-matroska"
    return FileResponse(path, media_type=media_type, filename=path.name)


@app.get("/api/videos/{video_id}/events")
def get_events(video_id: str) -> dict[str, Any]:
    _require_video(video_id)
    return {"events": db.list_events(video_id)}


@app.exception_handler(UnsupportedURLError)
def unsupported_url_handler(request: Request, exc: UnsupportedURLError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# --------------------------------------------------------------------------
# static UI
# --------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
