"""Experimental F5-TTS voice cloning (base 342M, cabe en T4/FP16); no model data in metadata."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from studio.config import AUDIO_OUT_DIR, DATA_ROOT
from studio.engines import ltx_gguf_backend as common
from studio.engines.ffmpeg_utils import probe_media_info
from studio.engines.voice_clone_reference import prepared_reference_audio, validate_clone_request
from studio.hardware import query_gpu_info
from studio.memory_manager import memory_manager, serialized_gpu_operation

ENGINE = 'f5-tts-base-experimental'
ROOT = DATA_ROOT / 'runtimes' / 'f5-tts-clone'
WEIGHTS = DATA_ROOT / 'models' / 'f5-tts-base'


def prepare(job: Any) -> Path:
    """Venv aislado + pesos verificados en disco; no devuelve el modelo cargado."""
    env = common._setup_env()
    py = common._prepare_venv(job, ROOT)
    marker = ROOT / 'runtime-v1.json'
    if not marker.is_file():
        common._command([str(py), '-m', 'pip', 'install', '--disable-pip-version-check', 'f5-tts', 'soundfile'],
                        job, stage='Instalando F5-TTS y dependencias aisladas', timeout=2400, env=env)
        common._command([str(py), '-c', 'import torch; from f5_tts.api import F5TTS; assert torch.cuda.is_available()'],
                        job, stage='Comprobando F5-TTS y CUDA', timeout=240, env=env)
        marker.write_text(json.dumps({'package': 'f5-tts'}), encoding='utf8')

    def fingerprint() -> tuple | None:
        paths = (WEIGHTS / 'model.safetensors', WEIGHTS / 'vocab.txt',
                 WEIGHTS / 'vocos' / 'config.yaml', WEIGHTS / 'vocos' / 'pytorch_model.bin')
        try:
            return tuple(p.stat().st_size for p in paths)
        except OSError:
            return None

    if fingerprint() is None:
        missing = (WEIGHTS / 'model.safetensors').exists() is False
        free_needed = 2.5 * 1024**3 if missing else 1 * 1024**3
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(WEIGHTS).free < free_needed:
            raise RuntimeError('F5_DISK_LOW: falta espacio para los pesos de F5-TTS y margen.')
        repo = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = repo
        common._command([sys.executable, '-m', 'studio.engines.f5_tts_download', str(WEIGHTS)], job,
                        env=env, cwd=repo, stage='Descargando F5-TTS Base + vocoder Vocos', timeout=7200)
    if not (WEIGHTS / 'manifest.json').is_file():
        raise RuntimeError('F5_WEIGHTS_MISSING: faltan pesos o manifest')
    return py


@serialized_gpu_operation(slots=('tts',), managed=True)
def synthesize(*, text: str, reference_path: Path | None, reference_text: str | None, job: Any) -> dict:
    start = time.monotonic()
    transcript = (reference_text or '').strip()
    if not text or len(text) > 500: raise ValueError('F5_TEXT_INVALID: escribe hasta 500 caracteres.')
    if len(transcript) > 2000: raise ValueError('F5_TRANSCRIPT_INVALID: transcripción demasiado larga.')
    if not reference_path: raise ValueError('F5_REFERENCE_REQUIRED: F5-TTS necesita la muestra de voz a clonar.')
    if not transcript: raise ValueError('F5_TRANSCRIPT_REQUIRED: F5-TTS necesita la transcripción exacta de la muestra (usa 🪄 Transcribir automáticamente).')
    validate_clone_request(ENGINE, text, transcript)
    from studio.engines.clone_precision import pick_precision, precision_warning
    precision = pick_precision(query_gpu_info())
    if precision is None:
        raise RuntimeError('F5_GPU_UNSUPPORTED: se necesita GPU CUDA (la T4 vale en FP16).')
    warning = precision_warning('F5-TTS', precision)
    if warning: job.log(warning, level='warning', step='Precisión FP16')
    slot = memory_manager.get_slot('tts')
    if slot: memory_manager.unload_slot('tts')
    memory_manager.ensure_capacity(ram_gb=6, vram_gb=4.5, stage='F5-TTS: presupuesto preventivo no medido', job=job)
    with prepared_reference_audio(reference_path) if reference_path else nullcontext(None) as reference:
        py = prepare(job)
        memory_manager.ensure_capacity(ram_gb=6, vram_gb=4.5, stage='F5-TTS: carga de inferencia', job=job)
        TEMP = DATA_ROOT / 'temp'
        TEMP.mkdir(parents=True, exist_ok=True); AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='f5-tts-', dir=TEMP) as tmp:
            work = Path(tmp); result = work / 'audio.wav'; request = work / 'request.json'
            request.write_text(json.dumps({'text': text, 'transcript': transcript,
                                           'reference': str(reference) if reference else None,
                                           'output': str(result)}, ensure_ascii=False), encoding='utf8')
            request.chmod(0o600)
            env = common._runtime_env(); env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
            common._command([str(py), str(Path(__file__).with_name('f5_tts_worker.py')), str(WEIGHTS), str(request)],
                            job, stage='Generando voz F5-TTS', timeout=3600, env=env, guard_label='F5-TTS')
            info = probe_media_info(result)
            if not info.get('has_audio') or info.get('has_video') or not (info.get('duration_seconds') or 0) > 0:
                raise RuntimeError('F5_OUTPUT_INVALID: audio no verificable.')
            job.check_cancelled()
            name = f'voz_f5_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.urandom(4).hex()}.wav'
            output = AUDIO_OUT_DIR / name
            if output.exists(): raise RuntimeError('F5_OUTPUT_COLLISION')
            shutil.copyfile(result, output)
    meta = {'id': output.stem, 'filename': name, 'rel_path': f'outputs/audio/{name}',
            'media_url': f'/media/outputs/audio/{name}', 'type': 'audio', 'model_id': ENGINE,
            'model_name': 'F5-TTS Base · experimental', 'duration_seconds': info['duration_seconds'],
            'elapsed_seconds': round(time.monotonic() - start, 2), 'created_at': datetime.now().isoformat(timespec='seconds')}
    (AUDIO_OUT_DIR / (output.stem + '.json')).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf8')
    return meta
