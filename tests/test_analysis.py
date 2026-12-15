"""Tests for the summary and mind map: offline path, model path, fallbacks."""

from __future__ import annotations

import json

import pytest

from app.analysis import analyze, mindmap as mindmap_module
from app.analysis.extractive import extractive_mindmap, extractive_summary, keyword_list
from app.llm import LLMError, parse_json_block


# --------------------------------------------------------------------------
# offline (no model at all)
# --------------------------------------------------------------------------
def test_extractive_summary_has_headings_and_timestamps(segments):
    summary = extractive_summary(segments, "Coffee")
    assert summary.startswith("**In short.**")
    assert "##" in summary
    assert "- [" in summary
    # every bullet carries a timestamp
    for line in summary.splitlines():
        if line.startswith("- "):
            assert line.startswith("- [")
            assert "]" in line


def test_extractive_mindmap_is_a_tree_with_timestamps(segments):
    map_data = extractive_mindmap(segments, "Coffee")
    assert map_data["title"] == "Coffee"
    assert len(map_data["children"]) >= 3
    for node in map_data["children"]:
        assert node["title"]
        assert 0 <= node["timestamp"] <= segments[-1]["end"]
        assert node["children"], "every theme should have at least one point"


def test_extractive_map_nodes_are_in_time_order(segments):
    map_data = extractive_mindmap(segments, "Coffee")
    stamps = [node["timestamp"] for node in map_data["children"]]
    assert stamps == sorted(stamps)


def test_keyword_list(segments):
    words = keyword_list(segments, limit=5)
    assert len(words) == 5
    assert any(word in {"coffee", "water", "grind", "minutes"} for word in words)


def test_analyze_without_a_model_uses_the_extract(segments, settings):
    result = analyze(
        segments,
        title="Coffee",
        channel="Test",
        duration_seconds=segments[-1]["end"],
        settings=settings,
    )
    assert result.mode == "extractive"
    assert result.summary_markdown
    assert result.mindmap["children"]
    assert "no language model" in result.note.lower() or "disabled" in result.note.lower()


# --------------------------------------------------------------------------
# mind map normalisation
# --------------------------------------------------------------------------
def test_normalize_accepts_loose_model_output():
    raw = {
        "mindmap": {
            "title": "A talk",
            "nodes": [
                {"label": "Start", "time": "0:30", "subpoints": [{"text": "a point", "at": 45}]},
                {"name": "Middle", "timestamp": 120},
                {"title": "End", "timestamp": "3:00"},
            ],
        }
    }
    result = mindmap_module.normalize(raw, duration_seconds=200, max_children=5)
    assert result["title"] == "A talk"
    assert [node["title"] for node in result["children"]] == ["Start", "Middle", "End"]
    assert result["children"][0]["timestamp"] == 30
    assert result["children"][0]["children"][0]["timestamp"] == 45


def test_normalize_clamps_timestamps_and_sorts():
    raw = {
        "children": [
            {"title": "late", "timestamp": "99:00"},
            {"title": "early", "timestamp": "0:10"},
        ]
    }
    result = mindmap_module.normalize(raw, duration_seconds=100, fallback_title="T")
    assert [node["timestamp"] for node in result["children"]] == [10, 100]


def test_normalize_drops_empty_and_duplicate_nodes():
    raw = {
        "children": [
            {"title": "Same", "timestamp": 1},
            {"title": "Same", "timestamp": 2},
            {"timestamp": 5},
            {"title": ""},
        ]
    }
    result = mindmap_module.normalize(raw, duration_seconds=10, fallback_title="T")
    assert len(result["children"]) == 1


def test_normalize_respects_depth_and_width_limits():
    child = {"title": "leaf", "timestamp": 1}
    for _ in range(5):
        child = {"title": "node", "timestamp": 1, "children": [child]}
    raw = {"children": [child] * 20}
    result = mindmap_module.normalize(raw, duration_seconds=10, max_depth=2, max_children=3)
    assert len(result["children"]) <= 3
    depth = mindmap_module.flatten(result["children"])
    assert max(node["depth"] for node in depth) <= 2


def test_normalize_survives_junk():
    for junk in (None, [], "text", 42, {"children": "no"}, {"children": [None, 3, ""]}):
        result = mindmap_module.normalize(junk, fallback_title="Fallback")
        assert result["title"]
        assert isinstance(result["children"], list)


def test_is_usable_rejects_a_flat_chain_without_times():
    bad = {"title": "x", "children": [{"title": "a", "timestamp": 0, "children": [
        {"title": "b", "timestamp": 0, "children": [{"title": "c", "timestamp": 0, "children": []}]}]}]}
    assert mindmap_module.is_usable(bad, 100) is False


def test_is_usable_accepts_a_real_map(segments):
    good = extractive_mindmap(segments, "Coffee")
    assert mindmap_module.is_usable(good, segments[-1]["end"]) is True


def test_to_markdown(segments):
    text = mindmap_module.to_markdown(extractive_mindmap(segments, "Coffee"))
    assert text.startswith("# Coffee")
    assert text.count("[") >= 4


# --------------------------------------------------------------------------
# with a (fake) model
# --------------------------------------------------------------------------
GOOD_MAP = {
    "title": "Coffee, properly",
    "children": [
        {"title": "Grind and brewer", "timestamp": "0:06",
         "children": [{"title": "Coarse for press", "timestamp": "0:13"}]},
        {"title": "Ratio", "timestamp": "0:20",
         "children": [{"title": "Sixty grams per litre", "timestamp": "0:24"}]},
        {"title": "Water temperature", "timestamp": "0:34",
         "children": [{"title": "Ninety three degrees", "timestamp": "0:41"}]},
        {"title": "The pour", "timestamp": "0:48",
         "children": [{"title": "Bloom first", "timestamp": "1:03"}]},
        {"title": "Freshness", "timestamp": "1:40",
         "children": [{"title": "Grind before brewing", "timestamp": "1:54"}]},
        {"title": "Cleaning", "timestamp": "2:02",
         "children": [{"title": "Rinse the filter", "timestamp": "2:09"}]},
    ],
}


def test_analyze_with_a_model_uses_both_calls(segments, ollama_settings, fake_client):
    summary = "**In short.** A recipe for coffee.\n\n## Grind\n- [0:06] match the grind to the brewer."
    client = fake_client([summary, json.dumps(GOOD_MAP)])
    result = analyze(
        segments,
        title="Coffee",
        channel="Test",
        duration_seconds=segments[-1]["end"],
        settings=ollama_settings,
        client=client,
    )
    assert result.mode == "llm"
    assert result.model == "fake:test"
    assert result.summary_markdown.startswith("**In short.**")
    assert len(result.mindmap["children"]) == 6
    assert result.mindmap["children"][0]["timestamp"] == 6
    assert len(client.calls) == 2
    assert "[0:00]" in client.calls[0]["user"]  # transcript timestamps reached the prompt


def test_analyze_falls_back_when_the_model_fails(segments, ollama_settings, fake_client):
    client = fake_client(fail=True)
    result = analyze(
        segments,
        title="Coffee",
        channel="Test",
        duration_seconds=segments[-1]["end"],
        settings=ollama_settings,
        client=client,
    )
    assert result.mode == "extractive"
    assert "could not be used" in result.note.lower()
    assert result.summary_markdown


def test_analyze_replaces_a_broken_map_with_the_extract(segments, ollama_settings, fake_client):
    bad_map = {"title": "x", "children": [{"title": "one", "children": [{"title": "two"}]}]}
    client = fake_client(["**In short.** fine.", json.dumps(bad_map)])
    result = analyze(
        segments,
        title="Coffee",
        channel="Test",
        duration_seconds=segments[-1]["end"],
        settings=ollama_settings,
        client=client,
    )
    assert result.mode == "llm"
    assert len(result.mindmap["children"]) >= 3
    assert any(node["timestamp"] > 0 for node in result.mindmap["children"])


def test_summary_is_trimmed_to_the_word_budget(segments, ollama_settings, fake_client):
    long_summary = "\n\n".join(["word " * 200 for _ in range(12)])
    client = fake_client([long_summary, json.dumps(GOOD_MAP)])
    result = analyze(
        segments,
        title="Coffee",
        channel="Test",
        duration_seconds=segments[-1]["end"],
        settings=ollama_settings,
        client=client,
    )
    assert len(result.summary_markdown.split()) < 200 * 12


# --------------------------------------------------------------------------
# JSON parsing from real model output
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw",
    [
        '{"title": "t", "children": []}',
        '```json\n{"title": "t", "children": []}\n```',
        'Sure! Here is the map:\n{"title": "t", "children": []}\nHope it helps.',
        '```\n{"title": "t", "children": []}\n```',
    ],
)
def test_parse_json_block_survives_model_noise(raw):
    assert parse_json_block(raw) == {"title": "t", "children": []}


def test_parse_json_block_raises_on_garbage():
    with pytest.raises(LLMError):
        parse_json_block("I cannot help with that.")
