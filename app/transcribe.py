"""Turning a video into a transcript.

Two backends:

``local`` (default)
    faster-whisper running on the machine.  No key, no network after the first
    model download.  Produces segment-level timestamps and, optionally, words.

``api``
    Any OpenAI-compatible ``/audio/transcriptions`` endpoint (OpenAI, Groq,
    a self-hosted whisper.cpp server, ...).  Audio is cut into chunks with
    ffmpeg first so long videos stay under the provider's upload limit.

Both return ``{"segments": [...], "language": "en", "text": "...", "backend": "..."}``.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import Settings
from .utils import normalize_segments, segments_to_text

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, str], None]

_model_cache: dict[tuple[str, str, str], Any] = {}


class TranscriptionError(RuntimeError):
    pass


def transcribe(
    audio_path: Path,
    settings: Settings,
    progress: ProgressFn | None = None,
    duration_seconds: float | None = None,
) -> dict[str, Any]:
    if settings.transcriber == "api":
        result = _transcribe_api(audio_path, settings, progress)
    else:
        result = _transcribe_local(audio_path, settings, progress, duration_seconds)
    segments = normalize_segments(result.get("segments", []))
    if not segments:
        raise TranscriptionError(
            "No speech was found in this video. If it is music or silence only there is "
            "nothing to transcribe."
        )
    result["segments"] = segments
    result["text"] = segments_to_text(segments, with_timestamps=False)
    result["duration_seconds"] = segments[-1]["end"]
    return result


# --------------------------------------------------------------------------
# local backend
# --------------------------------------------------------------------------
def _load_whisper_model(settings: Settings):
    try:
        from faster_whisper import WhisperModel  # imported lazily: it is heavy
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TranscriptionError(
            "faster-whisper is not installed. Run `pip install faster-whisper` or set "
            "TRANSCRIBER=api to use a hosted transcription API."
        ) from exc

    key = (settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)
    if key in _model_cache:
        return _model_cache[key]

    device = settings.whisper_device
    compute_type = settings.whisper_compute_type
    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception:  # noqa: BLE001 - cuda detection is best effort
            device = "cpu"
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
    if settings.whisper_download_root:
        kwargs["download_root"] = settings.whisper_download_root
    logger.info("loading whisper model %s (%s/%s)", settings.whisper_model, device, compute_type)
    model = WhisperModel(settings.whisper_model, **kwargs)
    _model_cache[key] = model
    return model


def _transcribe_local(
    audio_path: Path,
    settings: Settings,
    progress: ProgressFn | None,
    duration_seconds: float | None,
) -> dict[str, Any]:
    model = _load_whisper_model(settings)
    if progress:
        progress(5, "Transcribing audio on this machine")

    language = settings.whisper_language or None
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=settings.whisper_beam_size,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
        condition_on_previous_text=False,
    )

    total = float(duration_seconds or getattr(info, "duration", 0) or 0)
    segments: list[dict[str, Any]] = []
    for segment in segments_iter:
        words = []
        for word in getattr(segment, "words", None) or []:
            words.append(
                {
                    "start": round(float(word.start), 2),
                    "end": round(float(word.end), 2),
                    "word": word.word,
                }
            )
        segments.append(
            {
                "start": round(float(segment.start), 2),
                "end": round(float(segment.end), 2),
                "text": (segment.text or "").strip(),
                "words": words,
            }
        )
        if progress and total > 0 and len(segments) % 10 == 0:
            percent = min(95, 5 + int(90 * float(segment.end) / total))
            progress(percent, "Transcribing audio on this machine")

    return {
        "segments": segments,
        "language": getattr(info, "language", "") or "",
        "language_probability": getattr(info, "language_probability", None),
        "backend": f"faster-whisper:{settings.whisper_model}",
    }


# --------------------------------------------------------------------------
# hosted backend
# --------------------------------------------------------------------------
def _audio_duration(path: Path) -> float:
    if not shutil.which("ffprobe"):
        return 0.0
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return float((out.stdout or "0").strip() or 0)
    except (ValueError, subprocess.SubprocessError):
        return 0.0


def _split_audio(
    path: Path, chunk_seconds: int, workdir: Path
) -> list[tuple[Path, float, float]]:
    """Cut audio into chunks, returning (file, offset_seconds, length_seconds) triples."""
    chunk_seconds = max(30, int(chunk_seconds or 600))
    duration = _audio_duration(path)
    if duration <= chunk_seconds:
        return [(path, 0.0, duration)]
    if not shutil.which("ffmpeg"):
        raise TranscriptionError("ffmpeg is needed to split long audio for the hosted API.")
    chunks: list[tuple[Path, float, float]] = []
    count = math.ceil(duration / chunk_seconds)
    for index in range(count):
        offset = index * chunk_seconds
        target = workdir / f"chunk-{index:03d}.mp3"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", str(offset), "-t", str(chunk_seconds), "-i", str(path),
            "-ac", "1", "-ar", "16000", "-b:a", "48k", str(target),
        ]
        try:
            subprocess.run(command, check=True, timeout=600, capture_output=True)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode("utf-8", "replace").strip()[:300]
            raise TranscriptionError(f"ffmpeg could not cut the audio: {detail}") from exc
        except subprocess.TimeoutExpired as exc:
            raise TranscriptionError("ffmpeg took too long to cut the audio.") from exc
        chunks.append((target, float(offset), float(min(chunk_seconds, duration - offset))))
    return chunks


def _transcribe_api(
    audio_path: Path,
    settings: Settings,
    progress: ProgressFn | None,
) -> dict[str, Any]:
    if not settings.asr_api_key:
        raise TranscriptionError("TRANSCRIBER=api requires ASR_API_KEY.")
    url = f"{settings.asr_base_url.rstrip('/')}/audio/transcriptions"
    segments: list[dict[str, Any]] = []
    language = ""
    with tempfile.TemporaryDirectory() as tmp:
        chunks = _split_audio(audio_path, settings.asr_chunk_seconds, Path(tmp))
        for index, (chunk, offset, length) in enumerate(chunks):
            if progress:
                progress(
                    min(95, 5 + int(90 * index / max(1, len(chunks)))),
                    f"Transcribing with the hosted API ({index + 1}/{len(chunks)})",
                )
            try:
                with chunk.open("rb") as handle:
                    response = httpx.post(
                        url,
                        headers={"Authorization": f"Bearer {settings.asr_api_key}"},
                        files={"file": (chunk.name, handle, "audio/mpeg")},
                        data={
                            "model": settings.asr_model,
                            "response_format": "verbose_json",
                            "timestamp_granularities[]": "segment",
                        },
                        timeout=settings.llm_timeout_seconds,
                    )
            except httpx.HTTPError as exc:
                raise TranscriptionError(f"Could not reach the transcription API at {url}: {exc}") from exc
            if response.status_code >= 400:
                raise TranscriptionError(
                    f"Transcription API failed ({response.status_code}): {response.text[:300]}"
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise TranscriptionError(
                    f"Transcription API returned non-JSON: {response.text[:300]}"
                ) from exc
            language = data.get("language", language)
            for segment in data.get("segments", []) or []:
                segments.append(
                    {
                        "start": float(segment.get("start", 0)) + offset,
                        "end": float(segment.get("end", 0)) + offset,
                        "text": (segment.get("text") or "").strip(),
                    }
                )
            if not data.get("segments") and data.get("text"):
                end = offset + (length or float(data.get("duration") or 0) or settings.asr_chunk_seconds)
                segments.append({"start": offset, "end": end, "text": data["text"]})
    return {"segments": segments, "language": language, "backend": f"api:{settings.asr_model}"}
