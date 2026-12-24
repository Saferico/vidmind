"""SQLite storage.

One file, no server.  Every public function opens its own short-lived connection
so the FastAPI request threads and the background worker threads never share one.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id                TEXT PRIMARY KEY,
    url               TEXT NOT NULL,
    platform          TEXT,
    platform_video_id TEXT,
    title             TEXT,
    channel           TEXT,
    duration_seconds  REAL,
    thumbnail_url     TEXT,
    language          TEXT,
    status            TEXT NOT NULL DEFAULT 'queued',
    progress          INTEGER NOT NULL DEFAULT 0,
    stage_message     TEXT,
    error             TEXT,
    analysis_mode     TEXT,
    llm_provider      TEXT,
    llm_model         TEXT,
    summary_markdown  TEXT,
    mindmap_json      TEXT,
    transcript_json   TEXT,
    transcript_text   TEXT,
    word_count        INTEGER,
    has_media         INTEGER NOT NULL DEFAULT 0,
    media_file        TEXT,
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL,
    finished_at       REAL,
    chapters_json     TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id          TEXT PRIMARY KEY,
    video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    citations   TEXT,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id  TEXT NOT NULL,
    stage     TEXT,
    message   TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_videos_created ON videos(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_video ON messages(video_id, created_at);
CREATE INDEX IF NOT EXISTS idx_events_video ON events(video_id, created_at);
"""

_write_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Columns added after the first release. CREATE TABLE IF NOT EXISTS leaves an
# existing database as it was, so they are added here when missing.
_ADDED_COLUMNS = {"videos": {"chapters_json": "TEXT"}}


def init_db() -> None:
    with connection() as conn:
        conn.executescript(SCHEMA)
        for table, columns in _ADDED_COLUMNS.items():
            have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, kind in columns.items():
                if name not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


def now() -> float:
    return time.time()


# --------------------------------------------------------------------------
# videos
# --------------------------------------------------------------------------
def create_video(
    url: str,
    platform: str,
    platform_video_id: str,
    title: str | None = None,
    duration_seconds: float | None = None,
) -> str:
    video_id = uuid.uuid4().hex[:16]
    timestamp = now()
    with _write_lock, connection() as conn:
        conn.execute(
            """INSERT INTO videos (id, url, platform, platform_video_id, title,
                                   duration_seconds, status, progress, stage_message,
                                   created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, 'queued', 0, 'Queued', ?, ?)""",
            (video_id, url, platform, platform_video_id, title, duration_seconds,
             timestamp, timestamp),
        )
    return video_id


def get_video(video_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    return dict(row) if row else None


def get_video_by_platform_id(platform: str, platform_video_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            """SELECT * FROM videos WHERE platform = ? AND platform_video_id = ?
               ORDER BY created_at DESC LIMIT 1""",
            (platform, platform_video_id),
        ).fetchone()
    return dict(row) if row else None


def list_videos(limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM videos"
    params: list[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def update_video(video_id: str, **fields: Any) -> None:
    if not fields:
        return
    allowed = {
        "title", "channel", "duration_seconds", "thumbnail_url", "language",
        "status", "progress", "stage_message", "error", "analysis_mode",
        "llm_provider", "llm_model", "summary_markdown", "mindmap_json",
        "transcript_json", "transcript_text", "word_count", "finished_at",
        "has_media", "media_file", "chapters_json",
    }
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return
    updates["updated_at"] = now()
    assignments = ", ".join(f"{key} = ?" for key in updates)
    values = list(updates.values()) + [video_id]
    with _write_lock, connection() as conn:
        conn.execute(f"UPDATE videos SET {assignments} WHERE id = ?", values)


def set_status(video_id: str, status: str, progress: int, message: str = "") -> None:
    update_video(video_id, status=status, progress=progress, stage_message=message)
    log_event(video_id, status, message)


def delete_video(video_id: str) -> None:
    with _write_lock, connection() as conn:
        conn.execute("DELETE FROM messages WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    settings = get_settings()
    media = settings.media_dir / video_id
    if media.is_dir() and media.resolve().parent == settings.media_dir.resolve():
        shutil.rmtree(media, ignore_errors=True)


def log_event(video_id: str, stage: str, message: str) -> None:
    with _write_lock, connection() as conn:
        conn.execute(
            "INSERT INTO events (video_id, stage, message, created_at) VALUES (?, ?, ?, ?)",
            (video_id, stage, message[:2000], now()),
        )


def list_events(video_id: str, limit: int = 50) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT stage, message, created_at FROM events WHERE video_id = ? ORDER BY id DESC LIMIT ?",
            (video_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def recover_interrupted_jobs() -> int:
    """Jobs that were queued or running when the process died are marked failed on boot.

    The job queue lives in memory, so a "queued" job is lost on restart just like
    a running one; left alone it would show "Queued" forever and block a resubmit.
    """
    return len(recover_interrupted_job_ids())


def recover_interrupted_job_ids() -> list[str]:
    with _write_lock, connection() as conn:
        rows = conn.execute(
            """SELECT id FROM videos
               WHERE status IN ('queued', 'fetching', 'transcribing', 'analyzing')"""
        ).fetchall()
        ids = [row["id"] for row in rows]
        if ids:
            conn.executemany(
                """UPDATE videos SET status = 'failed', error = ?, stage_message = 'Failed',
                   updated_at = ? WHERE id = ?""",
                [("Interrupted by a server restart. Retry the video.", now(), vid) for vid in ids],
            )
    return ids


# --------------------------------------------------------------------------
# chat messages
# --------------------------------------------------------------------------
def add_message(
    video_id: str,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message_id = uuid.uuid4().hex[:16]
    timestamp = now()
    payload = json.dumps(citations or [], ensure_ascii=False)
    with _write_lock, connection() as conn:
        conn.execute(
            "INSERT INTO messages (id, video_id, role, content, citations, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (message_id, video_id, role, content, payload, timestamp),
        )
    return {
        "id": message_id,
        "video_id": video_id,
        "role": role,
        "content": content,
        "citations": citations or [],
        "created_at": timestamp,
    }


def list_messages(video_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE video_id = ? ORDER BY created_at ASC LIMIT ?",
            (video_id, limit),
        ).fetchall()
    messages = []
    for row in rows:
        item = dict(row)
        try:
            item["citations"] = json.loads(item.get("citations") or "[]")
        except json.JSONDecodeError:
            item["citations"] = []
        messages.append(item)
    return messages


def clear_messages(video_id: str) -> None:
    with _write_lock, connection() as conn:
        conn.execute("DELETE FROM messages WHERE video_id = ?", (video_id,))
