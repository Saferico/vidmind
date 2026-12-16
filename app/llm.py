"""The language-model client.

Two shapes are supported:

* ``openai``  - any OpenAI-compatible ``/chat/completions`` endpoint.  This covers
  Ollama (the default, fully local), OpenAI, OpenRouter, Groq, vLLM, LM Studio,
  llama.cpp's server and most other self-hostable stacks.
* ``anthropic`` - Anthropic's native ``/v1/messages`` API.

Only ``httpx`` is used, so there is no vendor SDK to keep in sync.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings


class LLMError(RuntimeError):
    """Raised when the model cannot be reached or returns something unusable."""


@dataclass
class ChatMessage:
    role: str
    content: str


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    # -- public API ---------------------------------------------------------
    @property
    def configured(self) -> bool:
        return bool(self.settings.llm_configured)

    @property
    def label(self) -> str:
        return f"{self.settings.llm_provider}:{self.settings.llm_model}"

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        if not self.configured:
            raise LLMError("No language model is configured.")
        if self.settings.llm_provider == "anthropic":
            return self._anthropic(system, user, max_tokens, temperature)
        return self._openai(system, user, max_tokens, temperature, json_mode)

    def complete_json(self, system: str, user: str, *, max_tokens: int | None = None) -> Any:
        """Ask for JSON and parse it, tolerating code fences and stray prose."""
        raw = self.complete(
            system,
            user,
            max_tokens=max_tokens,
            temperature=0.0,
            json_mode=True,
        )
        return parse_json_block(raw)

    def health(self) -> tuple[bool, str]:
        """Cheap reachability probe used by /api/health."""
        if not self.configured:
            return False, "not configured"
        try:
            text = self.complete(
                "You are a health check.",
                "Reply with the single word: ok",
                max_tokens=8,
                temperature=0.0,
            )
            return True, (text or "").strip()[:80]
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller as text
            return False, str(exc)[:300]

    # -- transports ---------------------------------------------------------
    def _openai(
        self,
        system: str,
        user: str,
        max_tokens: int | None,
        temperature: float | None,
        json_mode: bool,
    ) -> str:
        url = f"{self.settings.llm_base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.settings.llm_max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        try:
            response = httpx.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.settings.llm_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Could not reach the model at {url}: {exc}. "
                "If you are running Ollama, check that it is up and the model is pulled."
            ) from exc
        if response.status_code >= 400:
            detail = response.text[:500]
            # Some OpenAI-compatible servers reject response_format; retry without it.
            if json_mode and "response_format" in detail:
                payload.pop("response_format", None)
                try:
                    response = httpx.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=self.settings.llm_timeout_seconds,
                    )
                except httpx.HTTPError as exc:
                    raise LLMError(f"Could not reach the model at {url}: {exc}.") from exc
                if response.status_code < 400:
                    return self._openai_text(response)
                detail = response.text[:500]
            raise LLMError(f"Model request failed ({response.status_code}): {detail}")
        return self._openai_text(response)

    @staticmethod
    def _openai_text(response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"Model returned non-JSON: {response.text[:300]}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected model response: {str(data)[:300]}") from exc
        if isinstance(content, list):  # some providers return content parts
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return (content or "").strip()

    def _anthropic(
        self,
        system: str,
        user: str,
        max_tokens: int | None,
        temperature: float | None,
    ) -> str:
        url = f"{self.settings.llm_base_url}/v1/messages"
        payload = {
            "model": self.settings.llm_model,
            "system": system,
            "max_tokens": max_tokens or self.settings.llm_max_tokens,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.settings.llm_api_key,
            "anthropic-version": "2023-06-01",
        }
        try:
            response = httpx.post(
                url, json=payload, headers=headers, timeout=self.settings.llm_timeout_seconds
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach Anthropic: {exc}") from exc
        if response.status_code >= 400:
            raise LLMError(f"Anthropic request failed ({response.status_code}): {response.text[:400]}")
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"Anthropic returned non-JSON: {response.text[:300]}") from exc
        if not isinstance(data, dict):
            raise LLMError(f"Unexpected Anthropic response: {str(data)[:300]}")
        parts = [block.get("text", "") for block in data.get("content", []) if isinstance(block, dict)]
        return "".join(parts).strip()


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_block(raw: str) -> Any:
    """Pull the first JSON object/array out of a model response."""
    text = (raw or "").strip()
    if not text:
        raise LLMError("Model returned an empty response.")
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fall back to scanning for a balanced object or array.  Try whichever
    # opener comes first, so "[{...}, {...}]" returns the list and not just its
    # first object.
    candidates = [(text.find(o), o, c) for o, c in (("{", "}"), ("[", "]"))]
    for start, opener, closer in sorted(candidates):
        if start == -1:
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise LLMError(f"Could not parse JSON from model response: {raw[:300]}")


def build_client(settings: Settings) -> LLMClient:
    return LLMClient(settings)
