"""The offline analyser: a summary and a mind map with no model at all.

This is the fallback used when no language model is reachable, and it is what
makes the app useful on a laptop with nothing installed.  It is deliberately
simple: score sentences with TF-IDF, then lay them out in time order.

It reads like an automatic extract, not like a written summary, and the UI says
so.  That is the honest trade: no model, no prose.
"""

from __future__ import annotations

from typing import Any

from ..retrieval import TranscriptIndex, sentences_with_times, tokenize
from ..utils import format_timestamp

MAX_SECTIONS = 8
MIN_SECTIONS = 3


def _clean_sentence(text: str) -> str:
    text = " ".join((text or "").split()).strip()
    return text


def _short_title(text: str, words: int = 9) -> str:
    text = _clean_sentence(text)
    text = text.split("،")[0].split(",")[0]
    parts = text.split()
    if len(parts) > words:
        text = " ".join(parts[:words])
    return text.rstrip(".,;:!?").strip()


def _section_count(duration: float, segments: int) -> int:
    if duration <= 0:
        return MIN_SECTIONS
    estimate = int(duration // 180) + 2
    return max(MIN_SECTIONS, min(MAX_SECTIONS, estimate, max(1, segments // 4)))


def _band(sentences: list[dict[str, Any]], count: int) -> list[list[dict[str, Any]]]:
    if not sentences:
        return []
    if count <= 1:
        return [sentences]
    start = sentences[0]["start"]
    end = max(sentences[-1]["start"], start + 1)
    width = (end - start) / count or 1
    bands: list[list[dict[str, Any]]] = [[] for _ in range(count)]
    for sentence in sentences:
        index = min(count - 1, int((sentence["start"] - start) / width))
        bands[index].append(sentence)
    return [band for band in bands if band]


def extractive_summary(segments: list[dict[str, Any]], title: str = "") -> str:
    index = TranscriptIndex(segments)
    sentences = sentences_with_times(segments)
    if not sentences:
        return "No speech was found in this video."

    duration = float(segments[-1].get("end") or 0)
    bands = _band(sentences, _section_count(duration, len(segments)))
    scored = index.top_sentences(limit=max(12, len(bands) * 3))
    scored_keys = {item["text"][:50] for item in scored}

    lines: list[str] = []
    opener = next((item for item in scored[:2]), sentences[0])
    lines.append(
        f"**In short.** {_clean_sentence(opener['text'])} "
        f"[{format_timestamp(opener['start'])}]"
    )
    lines.append("")

    for band in bands:
        picks = [item for item in band if item["text"][:50] in scored_keys] or band[:2]
        picks = picks[:3]
        if not picks:
            continue
        heading = _short_title(picks[0]["text"], words=7) or "Section"
        lines.append(f"## {heading}")
        for item in picks:
            lines.append(
                f"- [{format_timestamp(item['start'])}] {_clean_sentence(item['text'])}"
            )
        lines.append("")
    return "\n".join(lines).strip()


def extractive_mindmap(
    segments: list[dict[str, Any]],
    title: str = "",
    *,
    max_depth: int = 3,
    max_children: int = 7,
) -> dict[str, Any]:
    index = TranscriptIndex(segments)
    sentences = sentences_with_times(segments)
    if not sentences:
        return {"title": title or "Video", "timestamp": 0, "children": []}

    duration = float(segments[-1].get("end") or 0)
    band_count = min(max_children, _section_count(duration, len(segments)))
    bands = _band(sentences, band_count)
    scored = index.top_sentences(limit=max(16, band_count * 5))
    scored_by_band: dict[int, list[dict[str, Any]]] = {}
    band_bounds = [
        (band[0]["start"], band[-1]["start"]) for band in bands
    ]
    for item in scored:
        for position, (start, end) in enumerate(band_bounds):
            if start <= item["start"] <= end:
                scored_by_band.setdefault(position, []).append(item)
                break

    children: list[dict[str, Any]] = []
    for position, band in enumerate(bands):
        picks = scored_by_band.get(position) or band[:3]
        picks = sorted(picks, key=lambda item: item["start"])[: max_children]
        if not picks:
            continue
        root = picks[0]
        node = {
            "title": _short_title(root["text"]) or f"Part {position + 1}",
            "timestamp": int(root["start"]),
            "children": [],
        }
        for item in picks[1:]:
            if max_depth < 2:
                break
            child = {
                "title": _short_title(item["text"]) or "Point",
                "timestamp": int(item["start"]),
                "children": [],
            }
            node["children"].append(child)
        children.append(node)

    children.sort(key=lambda node: node["timestamp"])
    return {"title": title or "Video", "timestamp": 0, "children": children[:max_children]}


def keyword_list(segments: list[dict[str, Any]], limit: int = 8) -> list[str]:
    index = TranscriptIndex(segments)
    scores: dict[str, float] = {}
    for tokens in index.tokens:
        for token in set(tokens):
            scores[token] = scores.get(token, 0.0) + index.idf.get(token, 0.0)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [token for token, _ in ordered[:limit]]
