"""Tests for the chat: retrieval, citations, model answers, fallbacks."""

from __future__ import annotations

from app.chat import answer, build_citations


def test_retrieval_only_answer_without_a_model(segments, settings):
    result = answer(
        question="What temperature should the water be?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=settings,
    )
    assert result["mode"] == "retrieval"
    assert "[0:" in result["answer"] or "[1:" in result["answer"]
    assert result["citations"]
    assert all("seconds" in citation and "timestamp" in citation for citation in result["citations"])


def test_unknown_topic_says_so(segments, settings):
    result = answer(
        question="What does he say about the moons of Jupiter?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=settings,
    )
    assert result["mode"] == "none"
    assert result["citations"] == []
    assert "could not find" in result["answer"].lower()


def test_model_answer_keeps_its_timestamps(segments, ollama_settings, fake_client):
    client = fake_client(["Use ninety three degrees, not boiling water [0:41]. Let the kettle rest first [0:48]."])
    result = answer(
        question="How hot should the water be?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=ollama_settings,
        client=client,
    )
    assert result["mode"] == "llm"
    stamps = [citation["seconds"] for citation in result["citations"]]
    assert 41 in stamps
    assert 48 in stamps
    # the moments sent to the model carry timestamps too
    assert "[0:" in client.calls[0]["user"] or "[1:" in client.calls[0]["user"]


def test_model_failure_falls_back_to_retrieval(segments, ollama_settings, fake_client):
    client = fake_client(fail=True)
    result = answer(
        question="How hot should the water be?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=ollama_settings,
        client=client,
    )
    assert result["mode"] == "retrieval"
    assert result["note"]


def test_answer_without_citations_falls_back_to_the_moments(segments, ollama_settings, fake_client):
    client = fake_client(["Brew it however you like."])
    result = answer(
        question="How hot should the water be?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=ollama_settings,
        client=client,
    )
    assert result["citations"], "an answer without timestamps still shows where it came from"


def test_history_is_included_in_the_prompt(segments, ollama_settings, fake_client):
    client = fake_client(["As I said [0:41]."])
    answer(
        question="And the temperature?",
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=ollama_settings,
        client=client,
        history=[
            {"role": "user", "content": "What about the grind?"},
            {"role": "assistant", "content": "Coarse for a press [0:13]."},
        ],
    )
    assert "Earlier in this conversation" in client.calls[0]["user"]
    assert "Coarse for a press" in client.calls[0]["user"]


def test_citations_are_clamped_to_real_segments(segments):
    citations = build_citations("see [9:59] and [0:41]", [], segments)
    seconds = [citation["seconds"] for citation in citations]
    assert 41 in seconds
    assert all(0 <= value <= segments[-1]["end"] for value in seconds)


def test_question_is_trimmed_to_a_sane_length(segments, settings):
    result = answer(
        question="grind " * 800,
        segments=segments,
        title="Coffee",
        duration_seconds=184,
        settings=settings,
    )
    assert result["answer"]
