"""Transcripción automática de muestras de voz con Whisper (CPU).

Propósito: rellenar el Paso 3 del Clonador de Voz (transcripción exacta que
Fish S2-Pro exige y Qwen3-TTS recomienda) sin escribirla a mano.

Modelo: openai/whisper-small (multilingüe, ~480 MB). Se ejecuta siempre en CPU
para no competir por VRAM con los motores de vídeo y de voz residentes.
"""
from __future__ import annotations

import subprocess
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from studio.config import TEMP_DIR
from studio.engines.ffmpeg_utils import get_ffmpeg_bin, probe_media_info
from studio.engines.voice_clone_reference import MAX_REFERENCE_BYTES, MAX_REFERENCE_TEXT_CHARS
from studio.memory_manager import memory_manager  # noqa: F401  (usa serialized_gpu_operation)

WHISPER_MODEL_ID = "openai/whisper-small"
WHISPER_MODEL_NAME = "Whisper small (multilingüe) · transcripción local"
MIN_SAMPLE_SECONDS = 1.0
MAX_SAMPLE_SECONDS = 60.0


def _prepare_audio_16k_mono(source: Path, job: Any) -> Path:
    """Convierte la muestra a WAV PCM mono 16 kHz para el extractor de Whisper."""
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError("Selecciona primero una muestra de voz válida.")
    if source.stat().st_size > MAX_REFERENCE_BYTES:
        raise ValueError("La muestra supera el límite de 50 MiB.")
    info = probe_media_info(source)
    if not info.get("has_audio") or info.get("has_video"):
        raise ValueError("La muestra debe ser audio sin pista de vídeo.")
    duration = float(info.get("duration_seconds") or 0)
    if not MIN_SAMPLE_SECONDS <= duration <= MAX_SAMPLE_SECONDS:
        raise ValueError(f"La muestra debe durar entre {MIN_SAMPLE_SECONDS:.0f} y {MAX_SAMPLE_SECONDS:.0f} segundos.")
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    target = TEMP_DIR / f"asr_{uuid.uuid4().hex[:10]}.wav"
    result = subprocess.run(
        [get_ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error",
         "-i", str(source), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-y", str(target)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    if result.returncode != 0 or not target.is_file() or target.stat().st_size <= 44:
        target.unlink(missing_ok=True)
        raise ValueError("No se pudo decodificar la muestra como audio PCM para transcribir.")
    return target


def _run_whisper(audio_16k: Path, job: Any, language: str) -> str:
    from studio.memory_manager import checkpoint_current_operation, memory_manager

    memory_manager.ensure_capacity(ram_gb=2.5, vram_gb=0.5, stage="Whisper: margen antes de cargar el modelo", job=job)
    job.log(f"Cargando {WHISPER_MODEL_ID} en CPU (la primera vez descarga ~480 MB)...",
            step="Cargando Whisper small")
    try:
        from transformers import pipeline  # type: ignore

        from studio.memory_safety_hooks import guarded_model_load

        asr = guarded_model_load(
            pipeline, "automatic-speech-recognition", model=WHISPER_MODEL_ID, device="cpu",
        )
        checkpoint_current_operation(job=job, force=True)
        generate_kwargs: dict[str, Any] = {"task": "transcribe"}
        if language == "es":
            generate_kwargs["language"] = "spanish"
        job.log("Transcribiendo la muestra en CPU (puede tardar ~1 minuto)...",
                step="Transcribiendo muestra")
        output = asr(str(audio_16k), generate_kwargs=generate_kwargs, return_timestamps=False)
        text = str((output or {}).get("text") or "").strip()
    except MemoryPressureError:
        raise
    except Exception as exc:  # incluido ImportError de torch/transformers ausentes
        raise RuntimeError(f"WHISPER_ASR_FAILED: no se pudo transcribir ({type(exc).__name__}): {exc}") from exc
    if not text:
        raise RuntimeError("WHISPER_ASR_EMPTY: no se detectó voz transcribible en la muestra.")
    return text[:MAX_REFERENCE_TEXT_CHARS]


def transcribe_sample(*, audio_path: Path, job: Any, language: str = "es") -> dict:
    """Transcribe una muestra de voz localmente y devuelve el texto exacto."""
    from studio.memory_manager import serialized_gpu_operation

    @serialized_gpu_operation(slots=("tts",), managed=True)
    def _run() -> dict:
        started = time.monotonic()
        if language not in ("es", "auto"):
            raise ValueError("Idioma de transcripción no soportado (usa «es» o «auto»).")
        audio_16k = _prepare_audio_16k_mono(audio_path, job)
        try:
            text = _run_whisper(audio_16k, job, language)
        finally:
            audio_16k.unlink(missing_ok=True)
        meta = {
            "transcript": text,
            "chars": len(text),
            "language_mode": language,
            "type": "transcript",
            "model_id": "whisper-small-asr",
            "model_name": WHISPER_MODEL_NAME,
            "source": audio_path.name,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        job.log(f"Transcripción lista ({len(text)} caracteres). Revísala y corrige lo que haga falta antes de clonar.",
                level="success", step="Transcripción lista")
        return meta

    return _run()
