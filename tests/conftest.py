"""Shared fixtures. Nothing here touches the network."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def sample_transcript() -> dict[str, Any]:
    return json.loads((FIXTURES / "sample_transcript.json").read_text())


@pytest.fixture()
def segments(sample_transcript) -> list[dict[str, Any]]:
    return sample_transcript["segments"]


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Settings pointed at a throwaway data directory, no model configured."""
    monkeypatch.setenv("VIDMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    from app.config import get_settings

    get_settings(refresh=True)
    yield get_settings(refresh=True)
    get_settings(refresh=True)


@pytest.fixture()
def ollama_settings(tmp_path, monkeypatch):
    """Settings that think a local model is available (no request is made)."""
    monkeypatch.setenv("VIDMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    from app.config import get_settings

    get_settings(refresh=True)
    yield get_settings(refresh=True)
    get_settings(refresh=True)


class FakeClient:
    """Stands in for LLMClient in tests: canned text, records the prompts."""

    def __init__(self, replies: list[str] | None = None, fail: bool = False):
        self.replies = list(replies or [])
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    @property
    def configured(self) -> bool:
        return True

    @property
    def label(self) -> str:
        return "fake:test"

    def complete(self, system: str, user: str, **kwargs: Any) -> str:
        self.calls.append({"system": system, "user": user, **kwargs})
        if self.fail:
            from app.llm import LLMError

            raise LLMError("model is down")
        return self.replies.pop(0) if self.replies else "ok"

    def complete_json(self, system: str, user: str, **kwargs: Any) -> Any:
        from app.llm import parse_json_block

        return parse_json_block(self.complete(system, user, **kwargs))


@pytest.fixture()
def fake_client():
    return FakeClient
