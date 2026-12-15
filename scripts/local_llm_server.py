"""Serve a local GGUF model through the OpenAI-compatible API.

Use this when you cannot run Ollama (for example inside a small container) but
still want a fully local model behind VidMind:

    pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
    python scripts/local_llm_server.py --model /models/qwen2.5-3b-instruct-q4_k_m.gguf --port 11434

Then start VidMind with the defaults (LLM_PROVIDER=ollama,
LLM_BASE_URL=http://localhost:11434/v1) and it will talk to this instead.

It implements only what VidMind needs: /v1/models and /v1/chat/completions.
"""

from __future__ import annotations

import argparse
import threading
import time
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="local gguf server")
_lock = threading.Lock()
_llm: Any = None
_model_name = "local-gguf"


class ChatRequest(BaseModel):
    model: str = ""
    messages: list[dict[str, str]]
    temperature: float = 0.2
    max_tokens: int | None = None
    response_format: dict[str, Any] | None = None
    stream: bool = False


@app.get("/v1/models")
def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": _model_name, "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def chat_completions(body: ChatRequest) -> dict[str, Any]:
    if _llm is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    messages = [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in body.messages]
    json_mode = bool(body.response_format and body.response_format.get("type") == "json_object")
    kwargs: dict[str, Any] = {
        "messages": messages,
        "temperature": max(0.0, min(1.5, body.temperature)),
        "max_tokens": body.max_tokens or 1024,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    with _lock:
        result = _llm.create_chat_completion(**kwargs)
    content = result["choices"][0]["message"]["content"] or ""
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": _model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": result.get("usage", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a GGUF file over the OpenAI API")
    parser.add_argument("--model", required=True, help="path to a .gguf file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--context", type=int, default=8192, help="context window in tokens")
    parser.add_argument("--threads", type=int, default=0, help="0 = let llama.cpp decide")
    args = parser.parse_args()

    global _llm, _model_name
    from llama_cpp import Llama  # imported here so --help works without the dependency

    print(f"loading {args.model} ...", flush=True)
    started = time.time()
    _llm = Llama(
        model_path=args.model,
        n_ctx=args.context,
        n_threads=args.threads or None,
        verbose=False,
    )
    _model_name = args.model.rsplit("/", 1)[-1]
    print(f"loaded in {time.time() - started:.1f}s, listening on {args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
