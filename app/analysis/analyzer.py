"""Summary + mind map, with the model when there is one and without it when not."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import Settings
from ..llm import LLMClient, LLMError, build_client
from ..utils import chunk_segments, segments_to_text, word_count
from . import mindmap as mindmap_module
from . import prompts
from .extractive import extractive_mindmap, extractive_summary

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, str], None]


@dataclass
class AnalysisResult:
    summary_markdown: str
    mindmap: dict[str, Any]
    mode: str  # "llm" | "extractive"
    model: str = ""
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def analyze(
    segments: list[dict[str, Any]],
    *,
    title: str,
    channel: str,
    duration_seconds: float,
    settings: Settings,
    progress: ProgressFn | None = None,
    client: LLMClient | None = None,
) -> AnalysisResult:
    client = client or build_client(settings)
    if not client.configured:
        if progress:
            progress(20, "Writing the summary locally (no model configured)")
        return _extractive(segments, title, settings, note=settings.provider_note)

    try:
        return _with_model(
            client, segments, title, channel, duration_seconds, settings, progress
        )
    except LLMError as exc:
        logger.warning("model analysis failed, falling back to extractive: %s", exc)
        return _extractive(
            segments,
            title,
            settings,
            note=f"The model could not be used ({str(exc)[:200]}), so this is the offline extract.",
        )


def _extractive(
    segments: list[dict[str, Any]],
    title: str,
    settings: Settings,
    note: str = "",
) -> AnalysisResult:
    summary = extractive_summary(segments, title)
    map_data = _extractive_map(segments, title, 0.0, settings)
    return AnalysisResult(
        summary_markdown=summary,
        mindmap=map_data,
        mode="extractive",
        model="",
        note=note or "No language model was used: this summary is an extract of the transcript.",
    )


def _with_model(
    client: LLMClient,
    segments: list[dict[str, Any]],
    title: str,
    channel: str,
    duration_seconds: float,
    settings: Settings,
    progress: ProgressFn | None,
) -> AnalysisResult:
    transcript = segments_to_text(segments, with_timestamps=True)
    condensed = False

    if len(transcript) > settings.llm_context_chars:
        condensed = True
        if progress:
            progress(5, "Reading the transcript in parts")
        transcript = _condense(client, segments, settings, progress)

    if progress:
        progress(45, "Writing the summary")
    summary = client.complete(
        prompts.SUMMARY_SYSTEM,
        prompts.summary_user(
            title, channel, duration_seconds, transcript, settings.summary_max_words
        ),
        max_tokens=settings.llm_max_tokens,
        temperature=0.2,
    )
    summary = _tidy_summary(summary, settings.summary_max_words)
    if not summary:
        raise LLMError("The model returned an empty summary.")

    if progress:
        progress(75, "Drawing the mind map")
    try:
        map_data = _mindmap_with_model(
            client, transcript, title, duration_seconds, settings, segments
        )
    except LLMError as exc:
        # The summary is already written; a failed map must not throw it away.
        logger.info("model mind map failed (%s), using the extractive map", exc)
        map_data = _extractive_map(segments, title, duration_seconds, settings)

    return AnalysisResult(
        summary_markdown=summary,
        mindmap=map_data,
        mode="llm",
        model=client.label,
        note="Condensed the transcript in parts before summarising." if condensed else "",
        extra={"condensed": condensed},
    )


def _condense(
    client: LLMClient,
    segments: list[dict[str, Any]],
    settings: Settings,
    progress: ProgressFn | None,
) -> str:
    blocks = chunk_segments(segments, max_chars=settings.llm_context_chars // 2)
    notes: list[str] = []
    for index, block in enumerate(blocks, start=1):
        if progress:
            percent = min(40, 5 + int(35 * index / max(1, len(blocks))))
            progress(percent, f"Reading the transcript in parts ({index}/{len(blocks)})")
        note = client.complete(
            prompts.NOTES_SYSTEM,
            prompts.notes_user(index, len(blocks), block["start"], block["end"], block["text"]),
            max_tokens=min(900, settings.llm_max_tokens),
            temperature=0.1,
        )
        notes.append(note.strip())
    return "\n\n".join(notes)


def _mindmap_with_model(
    client: LLMClient,
    transcript: str,
    title: str,
    duration_seconds: float,
    settings: Settings,
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    user = prompts.mindmap_user(
        title, duration_seconds, transcript, settings.mindmap_max_children
    )
    try:
        raw = client.complete_json(
            prompts.MINDMAP_SYSTEM, user, max_tokens=settings.llm_max_tokens
        )
    except LLMError:
        # One retry with an explicit "JSON only" nudge; small local models often
        # wrap their answer in prose the first time.
        raw = client.complete_json(
            prompts.MINDMAP_SYSTEM + "\nOutput raw JSON only, starting with { and ending with }.",
            user,
            max_tokens=settings.llm_max_tokens,
        )

    normalized = mindmap_module.normalize(
        raw,
        duration_seconds=duration_seconds,
        max_depth=settings.mindmap_max_depth,
        max_children=settings.mindmap_max_children,
        fallback_title=title,
    )
    if not normalized["children"]:
        raise LLMError("The model returned a mind map with no nodes.")
    if not mindmap_module.is_usable(normalized, duration_seconds):
        # Small local models often return a flat chain without timestamps.
        # A correct extract beats a broken map.
        logger.info("model mind map was unusable, using the extractive map instead")
        return _extractive_map(segments, title, duration_seconds, settings)
    return normalized


def _extractive_map(
    segments: list[dict[str, Any]],
    title: str,
    duration_seconds: float,
    settings: Settings,
) -> dict[str, Any]:
    return mindmap_module.normalize(
        extractive_mindmap(
            segments,
            title,
            max_depth=settings.mindmap_max_depth,
            max_children=settings.mindmap_max_children,
        ),
        duration_seconds=duration_seconds or float(segments[-1].get("end") or 0),
        max_depth=settings.mindmap_max_depth,
        max_children=settings.mindmap_max_children,
        fallback_title=title,
    )


def _tidy_summary(summary: str, max_words: int) -> str:
    text = (summary or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    if word_count(text) > max_words * 2:
        paragraphs: list[str] = []
        count = 0
        for block in text.split("\n\n"):
            block_words = word_count(block)
            if count + block_words > max_words * 1.5:
                break
            paragraphs.append(block)
            count += block_words
        text = "\n\n".join(paragraphs).strip()
    return text
