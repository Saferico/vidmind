"""Answering questions about one video.

Retrieval first, then the model if there is one.  Answers always come with the
moments they were taken from, so every sentence can be checked by clicking it.
"""

from __future__ import annotations

import logging
from typing import Any

from .config import Settings
from .llm import LLMClient, LLMError, build_client
from .retrieval import TranscriptIndex, format_moments
from .utils import find_timestamps, format_timestamp

logger = logging.getLogger(__name__)

MAX_HISTORY_TURNS = 4


def build_citations(
    answer: str, moments: list[dict[str, Any]], segments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Map the timestamps mentioned in an answer back to transcript moments."""
    by_start = {int(segment["start"]): segment for segment in segments}
    citations: list[dict[str, Any]] = []
    seen: set[int] = set()

    def nearest(seconds: int) -> dict[str, Any] | None:
        if not segments:
            return None
        return min(segments, key=lambda segment: abs(float(segment["start"]) - seconds))

    for seconds in find_timestamps(answer):
        if seconds in seen:
            continue
        segment = by_start.get(seconds) or nearest(seconds)
        if segment is None:
            continue
        # Always land on a real segment: a model can cite a time that is not in
        # the transcript, and the button has to seek somewhere that exists.
        actual = int(float(segment["start"]))
        if actual in seen:
            continue
        seen.add(actual)
        citations.append(
            {
                "seconds": actual,
                "timestamp": format_timestamp(actual),
                "text": (segment.get("text") or "")[:280],
            }
        )
        if len(citations) >= 8:
            break

    if not citations:
        for moment in moments[:3]:
            seconds = int(moment["start"])
            if seconds in seen:
                continue
            seen.add(seconds)
            citations.append(
                {
                    "seconds": seconds,
                    "timestamp": format_timestamp(seconds),
                    "text": (moment.get("text") or "")[:280],
                }
            )
    return citations


def answer(
    *,
    question: str,
    segments: list[dict[str, Any]],
    title: str,
    duration_seconds: float,
    history: list[dict[str, Any]] | None = None,
    settings: Settings,
    client: LLMClient | None = None,
) -> dict[str, Any]:
    question = (question or "").strip()
    if not question:
        raise ValueError("Ask a question first.")
    if len(question) > 2000:
        question = question[:2000]

    index = TranscriptIndex(segments)
    moments = index.search(question, k=settings.chat_top_k)
    if not moments:
        return {
            "answer": "I could not find anything about that in this video. "
            "Try different words, or ask about a topic the speaker actually covers.",
            "citations": [],
            "mode": "none",
        }

    client = client or build_client(settings)
    if not client.configured:
        return _retrieval_only(moments, reason=NO_MODEL_NOTE)

    history_block = _history_block(history or [])
    try:
        text = client.complete(
            _system_prompt(segments),
            _user_prompt(title, duration_seconds, moments, question, history_block),
            max_tokens=min(1200, settings.llm_max_tokens),
            temperature=0.2,
        )
    except LLMError as exc:
        logger.warning("chat model failed, returning retrieval only: %s", exc)
        result = _retrieval_only(moments, reason=MODEL_FAILED_NOTE)
        result["note"] = f"The model was unavailable ({str(exc)[:160]})."
        return result

    answer_text = (text or "").strip()
    if not answer_text:
        return _retrieval_only(moments, reason=MODEL_FAILED_NOTE)
    return {
        "answer": answer_text,
        "citations": build_citations(answer_text, moments, segments),
        "mode": "llm",
        "model": client.label,
    }


def _system_prompt(segments: list[dict[str, Any]]) -> str:
    from .analysis import prompts

    return prompts.CHAT_SYSTEM


def _user_prompt(
    title: str,
    duration_seconds: float,
    moments: list[dict[str, Any]],
    question: str,
    history_block: str,
) -> str:
    from .analysis import prompts

    return prompts.chat_user(
        title=title,
        duration=duration_seconds,
        moments=format_moments(moments),
        question=question,
        history_block=history_block,
    )


def _history_block(history: list[dict[str, Any]]) -> str:
    turns = [item for item in history if item.get("role") in {"user", "assistant"}]
    if not turns:
        return ""
    recent = turns[-MAX_HISTORY_TURNS * 2 :]
    lines = ["Earlier in this conversation:"]
    for item in recent:
        speaker = "User" if item["role"] == "user" else "You"
        content = " ".join(str(item.get("content", "")).split())
        lines.append(f"{speaker}: {content[:400]}")
    lines.append("")
    return "\n".join(lines) + "\n"


NO_MODEL_NOTE = (
    "(No language model is configured, so this is the transcript search rather than a written answer. "
    "Start the app with a model - Ollama by default - to get prose answers.)"
)
MODEL_FAILED_NOTE = (
    "(The language model did not answer this time, so this is the transcript search "
    "rather than a written answer. Ask again in a moment.)"
)


def _retrieval_only(moments: list[dict[str, Any]], reason: str = NO_MODEL_NOTE) -> dict[str, Any]:
    lines = ["Here are the moments where this comes up:"]
    for moment in moments[:5]:
        text = " ".join(str(moment["text"]).split())
        lines.append(f"- [{format_timestamp(moment['start'])}] {text[:320]}")
    lines.append("")
    lines.append(reason)
    return {
        "answer": "\n".join(lines),
        "citations": [
            {
                "seconds": int(moment["start"]),
                "timestamp": format_timestamp(moment["start"]),
                "text": (moment.get("text") or "")[:280],
            }
            for moment in moments[:5]
        ],
        "mode": "retrieval",
    }
