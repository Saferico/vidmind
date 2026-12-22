"""Runtime configuration.

Everything is read from environment variables so the same image runs locally,
in Docker, or on a server.  See .env.example for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(float(raw.strip()))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Presets for the optional hosted providers.  A preset only fills in defaults;
# any of LLM_BASE_URL / LLM_MODEL / LLM_API_KEY can still override them.
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:3b-instruct",
        "api_key": "ollama",  # Ollama ignores the value but OpenAI clients require one
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key": "",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "api_key": "",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "api_key": "",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "model": "",
        "api_key": "",
    },
    "custom": {
        "base_url": "",
        "model": "",
        "api_key": "",
    },
    "none": {
        "base_url": "",
        "model": "",
        "api_key": "",
    },
}


@dataclass
class Settings:
    # --- storage -----------------------------------------------------------
    data_dir: Path = Path("data")
    database_url: str = ""

    # --- server ------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # --- ingestion ---------------------------------------------------------
    max_video_minutes: int = 240
    allow_any_url: bool = False
    store_video: bool = False
    yt_dlp_format: str = "bestaudio/best"
    yt_dlp_cookies_file: str = ""
    yt_dlp_proxy: str = ""
    download_timeout_seconds: int = 900

    # --- transcription -----------------------------------------------------
    transcriber: str = "local"  # local | api
    use_platform_captions: bool = True
    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"
    whisper_language: str = ""  # empty = auto detect
    whisper_beam_size: int = 5
    whisper_download_root: str = ""
    asr_base_url: str = "https://api.openai.com/v1"
    asr_api_key: str = ""
    asr_model: str = "whisper-1"
    asr_chunk_seconds: int = 600

    # --- language model ----------------------------------------------------
    llm_provider: str = "ollama"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048
    llm_timeout_seconds: int = 600
    llm_context_chars: int = 24000

    # --- analysis ----------------------------------------------------------
    summary_max_words: int = 700
    mindmap_max_depth: int = 3
    mindmap_max_children: int = 7
    chat_top_k: int = 8
    chat_history_messages: int = 8

    # --- background work ---------------------------------------------------
    worker_threads: int = 2
    retry_failed_on_startup: bool = False

    # --- derived (filled by load_settings) ---------------------------------
    llm_configured: bool = False
    transcriber_configured: bool = False
    provider_note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vidmind.db"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"


def load_settings() -> Settings:
    data_dir = Path(_str("VIDMIND_DATA_DIR", "data")).expanduser().resolve()
    settings = Settings(
        data_dir=data_dir,
        host=_str("VIDMIND_HOST", "0.0.0.0"),
        port=_int("VIDMIND_PORT", 8000),
        log_level=_str("VIDMIND_LOG_LEVEL", "info"),
        max_video_minutes=_int("MAX_VIDEO_MINUTES", 240),
        allow_any_url=_bool("ALLOW_ANY_URL", False),
        store_video=_bool("STORE_VIDEO", False),
        yt_dlp_format=_str("YT_DLP_FORMAT", "bestaudio/best"),
        yt_dlp_cookies_file=_str("YT_DLP_COOKIES_FILE", ""),
        yt_dlp_proxy=_str("YT_DLP_PROXY", ""),
        download_timeout_seconds=_int("DOWNLOAD_TIMEOUT_SECONDS", 900),
        transcriber=_str("TRANSCRIBER", "local").lower(),
        use_platform_captions=_bool("USE_PLATFORM_CAPTIONS", True),
        whisper_model=_str("WHISPER_MODEL", "small"),
        whisper_device=_str("WHISPER_DEVICE", "auto"),
        whisper_compute_type=_str("WHISPER_COMPUTE_TYPE", "int8"),
        whisper_language=_str("WHISPER_LANGUAGE", ""),
        whisper_beam_size=_int("WHISPER_BEAM_SIZE", 5),
        whisper_download_root=_str("WHISPER_DOWNLOAD_ROOT", ""),
        asr_base_url=_str("ASR_BASE_URL", "https://api.openai.com/v1"),
        asr_api_key=_str("ASR_API_KEY", ""),
        asr_model=_str("ASR_MODEL", "whisper-1"),
        asr_chunk_seconds=_int("ASR_CHUNK_SECONDS", 600),
        llm_provider=_str("LLM_PROVIDER", "ollama").lower() or "ollama",
        llm_temperature=_float("LLM_TEMPERATURE", 0.2),
        llm_max_tokens=_int("LLM_MAX_TOKENS", 2048),
        llm_timeout_seconds=_int("LLM_TIMEOUT_SECONDS", 600),
        llm_context_chars=_int("LLM_CONTEXT_CHARS", 24000),
        summary_max_words=_int("SUMMARY_MAX_WORDS", 700),
        mindmap_max_depth=_int("MINDMAP_MAX_DEPTH", 3),
        mindmap_max_children=_int("MINDMAP_MAX_CHILDREN", 7),
        chat_top_k=_int("CHAT_TOP_K", 8),
        chat_history_messages=_int("CHAT_HISTORY_MESSAGES", 8),
        worker_threads=_int("WORKER_THREADS", 2),
        retry_failed_on_startup=_bool("RETRY_FAILED_ON_STARTUP", False),
    )

    preset = PROVIDER_PRESETS.get(settings.llm_provider, PROVIDER_PRESETS["custom"])
    settings.llm_base_url = _str("LLM_BASE_URL", preset["base_url"]).rstrip("/")
    settings.llm_model = _str("LLM_MODEL", preset["model"])
    settings.llm_api_key = _str("LLM_API_KEY", preset["api_key"])

    if settings.llm_provider == "none":
        settings.llm_configured = False
        settings.provider_note = "LLM disabled (LLM_PROVIDER=none); summaries use the offline extractive fallback."
    elif settings.llm_provider == "ollama":
        settings.llm_configured = bool(settings.llm_base_url and settings.llm_model)
        settings.provider_note = (
            f"Local model {settings.llm_model} via Ollama at {settings.llm_base_url}"
        )
    elif not settings.llm_base_url or not settings.llm_model:
        settings.llm_configured = False
        settings.provider_note = "LLM provider misconfigured (missing base URL or model)."
    elif not settings.llm_api_key and settings.llm_provider != "custom":
        settings.llm_configured = False
        settings.provider_note = f"LLM_PROVIDER={settings.llm_provider} needs LLM_API_KEY."
    else:
        settings.llm_configured = True
        settings.provider_note = f"Hosted model {settings.llm_model} via {settings.llm_provider}"

    if settings.transcriber == "api":
        settings.transcriber_configured = bool(settings.asr_api_key)
    else:
        settings.transcriber_configured = True  # local models are downloaded on demand

    return settings


_settings: Settings | None = None


def get_settings(refresh: bool = False) -> Settings:
    global _settings
    if _settings is None or refresh:
        _settings = load_settings()
        _settings.data_dir.mkdir(parents=True, exist_ok=True)
        _settings.media_dir.mkdir(parents=True, exist_ok=True)
    return _settings
