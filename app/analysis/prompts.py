"""Prompt text for the summary, mind map and chat steps.

Kept in one module so they are easy to read, translate and tune.  Every prompt
asks for timestamps taken from the transcript markers, which is what makes the
output clickable in the UI.
"""

from __future__ import annotations

from ..utils import format_timestamp

SUMMARY_SYSTEM = """You are a careful analyst who turns video transcripts into short, useful notes.
You only use what the transcript says. You never invent facts, numbers or names.
You write in the same language the speaker used."""

SUMMARY_USER = """Video: {title}
Channel: {channel}
Length: {duration}

Transcript (each line starts with the timestamp in square brackets):
{transcript}

Write a summary of this video for someone deciding whether to watch it and what to take away.

Rules:
- Markdown. Start with a 2-3 sentence "In short" paragraph, no heading.
- Then 4-8 sections with `## ` headings that follow the video in order.
- Under each heading, 2-5 bullets. Each bullet starts with a timestamp in square brackets like [4:12] or [1:03:20] for the moment that point is made.
- Timestamps must come from the transcript and must be in order within a section.
- Keep the whole thing under {max_words} words. Short sentences. No filler, no "in this video the speaker".
- Do not add a conclusion section that repeats what you already said."""

NOTES_SYSTEM = """You take notes on part of a video transcript. You stay strictly factual and keep timestamps."""

NOTES_USER = """This is part {index} of {total} of a video transcript ({start} to {end}).

{transcript}

List the main points in this part as bullets. Every bullet starts with the timestamp of the moment it is made, in square brackets. 5-12 bullets. Facts and claims only, no commentary."""

MINDMAP_SYSTEM = """You build mind maps from video transcripts. You output strict JSON and nothing else.
Every node must point at a real moment in the video."""

MINDMAP_USER = """Video: {title}
Length: {duration}

Transcript (timestamped lines):
{transcript}

Build a mind map of this video as JSON with exactly this shape:

{{"title": "short title of the whole video",
  "children": [
    {{"title": "theme", "timestamp": "0:12",
      "children": [{{"title": "point", "timestamp": "0:40", "children": []}}]}}
  ]}}

Rules:
- 3 to {max_children} top-level themes, in the order they appear in the video.
- Each theme has 2 to {max_children} points; a point may have up to {max_children} sub-points, or none.
- A node title is at most 8 words, concrete, no trailing punctuation.
- "timestamp" is the moment the node's idea is first said, copied from the transcript, formatted m:ss or h:mm:ss.
- Never repeat the same idea in two nodes. Do not invent content that is not in the transcript.
- Output the JSON object only. No explanation, no code fence."""

CHAT_SYSTEM = """You answer questions about one video using only its transcript.
You are precise, brief and honest about gaps. You write in the language of the question."""

CHAT_USER = """The user is asking about this video: {title} ({duration}).

Relevant moments from the transcript (each starts with its timestamp):
{moments}

{history_block}Question: {question}

Answer using only the moments above.
Rules:
- 1-4 short paragraphs or a short bullet list. Plain prose is fine.
- Put the timestamp of the moment you are drawing on in square brackets right after the sentence that uses it, like [7:24].
- Use the timestamps exactly as they appear above.
- If the transcript does not answer the question, say so in one sentence and point at the closest moment you did find.
- Never guess. Never use knowledge from outside the transcript."""


def summary_user(
    title: str,
    channel: str,
    duration: float,
    transcript: str,
    max_words: int,
) -> str:
    return SUMMARY_USER.format(
        title=title or "Untitled",
        channel=channel or "unknown",
        duration=format_timestamp(duration),
        transcript=transcript,
        max_words=max_words,
    )


def notes_user(index: int, total: int, start: float, end: float, transcript: str) -> str:
    return NOTES_USER.format(
        index=index,
        total=total,
        start=format_timestamp(start),
        end=format_timestamp(end),
        transcript=transcript,
    )


def mindmap_user(title: str, duration: float, transcript: str, max_children: int) -> str:
    return MINDMAP_USER.format(
        title=title or "Untitled",
        duration=format_timestamp(duration),
        transcript=transcript,
        max_children=max_children,
    )


def chat_user(
    title: str,
    duration: float,
    moments: str,
    question: str,
    history_block: str = "",
) -> str:
    return CHAT_USER.format(
        title=title or "Untitled",
        duration=format_timestamp(duration),
        moments=moments,
        history_block=history_block,
        question=question.strip(),
    )
