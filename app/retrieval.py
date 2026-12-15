"""Cheap, dependency-free retrieval over a transcript.

Used by the chat to find the moments worth showing the model, and by the offline
fallback to pick the sentences that carry the most information.  No embeddings,
no vector database: a small TF-IDF scorer over segments, plus neighbour merging
so an answer is not stitched from isolated lines.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .utils import format_timestamp, split_sentences

_TOKEN_RE = re.compile(r"[^\W\d_]{2,}|\d+", re.UNICODE)

STOPWORDS = {
    # English
    "the", "and", "for", "that", "with", "this", "from", "have", "has", "had",
    "was", "were", "are", "you", "your", "they", "them", "their", "there",
    "what", "when", "where", "which", "who", "how", "why", "not", "but", "all",
    "can", "will", "would", "could", "should", "about", "into", "than", "then",
    "just", "like", "some", "more", "most", "much", "very", "also", "because",
    "been", "being", "does", "did", "doing", "get", "got", "going", "gonna",
    "know", "think", "want", "really", "actually", "thing", "things", "stuff",
    "one", "two", "out", "off", "over", "under", "again", "any", "each", "our",
    "his", "her", "its", "him", "she", "he", "we", "us", "me", "my", "it",
    "is", "in", "on", "at", "to", "of", "a", "an", "as", "be", "by", "or", "if",
    "so", "do", "no", "up", "we", "yes", "now", "here", "way", "well", "make",
    "made", "say", "said", "says", "see", "seen", "come", "came", "take", "took",
    # Arabic (the product is used on Arabic videos too)
    "في", "من", "على", "إلى", "عن", "أن", "إن", "هذا", "هذه", "التي", "الذي",
    "كان", "كانت", "هو", "هي", "ما", "لا", "مع", "كل", "بعد", "قبل", "بين",
    "أو", "ثم", "كما", "قد", "لكن", "هناك", "حتى", "عند", "نحن", "هم",
}


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall((text or "").lower()) if token not in STOPWORDS]


def sentences_with_times(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split the transcript into sentences, each with the second it starts at.

    Word timestamps are used when the transcriber provided them, otherwise the
    segment's start plus a proportional offset inside the segment.
    """
    sentences: list[dict[str, Any]] = []
    for segment in segments:
        text = (segment.get("text") or "").strip()
        if not text:
            continue
        words = segment.get("words") or []
        if words:
            buffer: list[str] = []
            start: float | None = None
            for word in words:
                if start is None:
                    start = float(word.get("start", segment["start"]))
                buffer.append(str(word.get("word", "")))
                joined = "".join(buffer).strip()
                if joined.endswith((".", "?", "!", "۔", "؟")):
                    sentences.append({"start": start, "text": joined})
                    buffer, start = [], None
            if buffer:
                joined = "".join(buffer).strip()
                if joined:
                    sentences.append(
                        {"start": start if start is not None else segment["start"], "text": joined}
                    )
            continue

        parts = split_sentences(text) or [text]
        span = max(0.0, float(segment.get("end", segment["start"])) - float(segment["start"]))
        total_chars = sum(len(part) for part in parts) or 1
        consumed = 0
        for part in parts:
            offset = span * (consumed / total_chars)
            sentences.append({"start": float(segment["start"]) + offset, "text": part})
            consumed += len(part)
    return sentences


class TranscriptIndex:
    def __init__(self, segments: list[dict[str, Any]]):
        self.segments = segments
        self.tokens = [tokenize(segment.get("text", "")) for segment in segments]
        document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))
        total = max(1, len(segments))
        self.idf = {
            token: math.log(1 + total / (1 + count)) for token, count in document_frequency.items()
        }
        self.lengths = [max(1, len(tokens)) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))

    def score(self, query: str) -> list[tuple[int, float]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_counts = Counter(query_tokens)
        results: list[tuple[int, float]] = []
        for index, tokens in enumerate(self.tokens):
            if not tokens:
                continue
            counts = Counter(tokens)
            score = 0.0
            for token, weight in query_counts.items():
                frequency = counts.get(token, 0)
                if not frequency:
                    continue
                idf = self.idf.get(token, 0.0)
                saturation = frequency * 2.2 / (frequency + 1.2 * self.lengths[index] / self.average_length)
                score += weight * idf * saturation
            if score > 0:
                results.append((index, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def search(self, query: str, k: int = 8, merge_neighbours: bool = True) -> list[dict[str, Any]]:
        ranked = self.score(query)
        if not ranked:
            return []
        chosen: list[int] = []
        for index, _ in ranked:
            if len(chosen) >= k:
                break
            if merge_neighbours and any(abs(index - other) <= 1 for other in chosen):
                continue
            chosen.append(index)
        chosen.sort()
        moments: list[dict[str, Any]] = []
        for index in chosen:
            window = self.segments[max(0, index - 1) : index + 2]
            moments.append(
                {
                    "start": self.segments[index]["start"],
                    "text": " ".join(segment["text"] for segment in window).strip(),
                }
            )
        return moments

    def top_sentences(self, limit: int = 12) -> list[dict[str, Any]]:
        sentences = sentences_with_times(self.segments)
        if not sentences:
            return []
        scored: list[tuple[float, dict[str, Any]]] = []
        for sentence in sentences:
            tokens = tokenize(sentence["text"])
            if len(tokens) < 4:
                continue
            score = sum(self.idf.get(token, 0.5) for token in set(tokens))
            score /= math.sqrt(len(tokens))
            scored.append((score, sentence))
        scored.sort(key=lambda item: item[0], reverse=True)
        picked: list[dict[str, Any]] = []
        seen: set[str] = set()
        for _, sentence in scored:
            key = sentence["text"].lower()[:60]
            if key in seen:
                continue
            seen.add(key)
            picked.append(sentence)
            if len(picked) >= limit:
                break
        picked.sort(key=lambda item: item["start"])
        return picked


def format_moments(moments: list[dict[str, Any]]) -> str:
    lines = []
    for moment in moments:
        lines.append(f"[{format_timestamp(moment['start'])}] {moment['text']}")
    return "\n".join(lines)
