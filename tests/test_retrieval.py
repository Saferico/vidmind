"""Tests for retrieval: sentence timing, search, ranking."""

from __future__ import annotations

from app.retrieval import TranscriptIndex, format_moments, sentences_with_times, tokenize


def test_tokenize_drops_stopwords():
    tokens = tokenize("The coffee is in the water")
    assert "coffee" in tokens
    assert "water" in tokens
    assert "the" not in tokens


def test_sentences_get_the_time_they_start(segments):
    sentences = sentences_with_times(segments)
    assert sentences
    assert all("start" in sentence and "text" in sentence for sentence in sentences)
    # sentences must be in time order and inside the video
    starts = [sentence["start"] for sentence in sentences]
    assert starts == sorted(starts)
    assert starts[-1] <= segments[-1]["end"]


def test_word_timestamps_give_precise_sentence_starts():
    segment = {
        "start": 0.0,
        "end": 10.0,
        "text": "One two. Three four.",
        "words": [
            {"start": 0.0, "end": 1.0, "word": "One"},
            {"start": 1.0, "end": 2.0, "word": " two."},
            {"start": 6.0, "end": 7.0, "word": " Three"},
            {"start": 7.0, "end": 8.0, "word": " four."},
        ],
    }
    sentences = sentences_with_times([segment])
    assert [round(sentence["start"]) for sentence in sentences] == [0, 6]


def test_search_finds_the_right_moment(segments):
    index = TranscriptIndex(segments)
    moments = index.search("what temperature should the water be", k=3)
    assert moments
    joined = " ".join(moment["text"] for moment in moments).lower()
    assert "temperature" in joined or "degrees" in joined
    # the best match should be near the water-temperature segment
    assert any(34 <= moment["start"] <= 56 for moment in moments)


def test_search_returns_nothing_for_unrelated_words(segments):
    index = TranscriptIndex(segments)
    assert index.search("quantum chromodynamics lattice", k=3) == []


def test_search_merges_neighbours(segments):
    index = TranscriptIndex(segments)
    moments = index.search("grind", k=6)
    starts = [moment["start"] for moment in moments]
    assert len(starts) == len(set(starts))
    for left, right in zip(starts, starts[1:]):
        assert right - left >= 1  # neighbours collapsed, no duplicate windows


def test_top_sentences_prefers_informative_lines(segments):
    index = TranscriptIndex(segments)
    picked = index.top_sentences(limit=6)
    assert 0 < len(picked) <= 6
    starts = [item["start"] for item in picked]
    assert starts == sorted(starts)


def test_format_moments():
    text = format_moments([{"start": 65, "text": "hello"}])
    assert text == "[1:05] hello"
