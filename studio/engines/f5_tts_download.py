"""Descarga y prepara los pesos de F5-TTS Base (checkpoint + vocabulario + vocoder).

Los nombres de archivo dentro de SWivid/F5-TTS cambiaron entre releases
(F5TTS_v1_Base y F5TTS_Base); este módulo prueba los candidatos conocidos en
orden y registra en el manifest cuál se descargó, en lugar de fijar tamaños
exactos no verificables. Ejecutar con el Python principal (necesita
huggingface_hub): ``python -m studio.engines.f5_tts_download <WEIGHTS_DIR>``.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ID = "SWivid/F5-TTS"
CHECKPOINT_CANDIDATES = [
    ("F5TTS_v1_Base/model_1250000.safetensors", "F5TTS_v1_Base"),
    ("F5TTS_Base/model_86000.safetensors", "F5TTS_Base"),
]
VOCAB_CANDIDATES = ["F5TTS_v1_Base/vocab.txt", "F5TTS_Base/vocab.txt"]
VOCODER_REPO_ID = "charactr/vocos-mel-24k"
VOCODER_FILES = ["config.yaml", "pytorch_model.bin"]
MIN_CHECKPOINT_BYTES = 500 * 1024 * 1024  # ~1,3 GB esperado; umbral de sanidad


def _hf_download(repo_id: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def main(dest: str) -> None:
    target = Path(dest)
    target.mkdir(parents=True, exist_ok=True)

    chosen_ckpt, ckpt_local = None, None
    for candidate, model_type in CHECKPOINT_CANDIDATES:
        try:
            ckpt_local = _hf_download(REPO_ID, candidate)
            chosen_ckpt, model_type = candidate, model_type
            break
        except Exception:
            continue
    if ckpt_local is None:
        raise RuntimeError("F5_CHECKPOINT_MISSING: no se encontró ningún checkpoint conocido en SWivid/F5-TTS")
    if ckpt_local.stat().st_size < MIN_CHECKPOINT_BYTES:
        raise RuntimeError("F5_CHECKPOINT_TOO_SMALL: el checkpoint descargado no tiene el tamaño esperado")

    vocab_local = None
    for candidate in VOCAB_CANDIDATES:
        try:
            vocab_local = _hf_download(REPO_ID, candidate)
            break
        except Exception:
            continue
    if vocab_local is None:
        raise RuntimeError("F5_VOCAB_MISSING: no se encontró el vocabulario en SWivid/F5-TTS")

    vocoder_dir = target / "vocos"
    vocoder_dir.mkdir(parents=True, exist_ok=True)
    for name in VOCODER_FILES:
        local = _hf_download(VOCODER_REPO_ID, name)
        shutil.copyfile(local, vocoder_dir / name)
    if not (vocoder_dir / "config.yaml").is_file() or (vocoder_dir / "pytorch_model.bin").stat().st_size < 1024 * 1024:
        raise RuntimeError("F5_VOCODER_INVALID: el vocoder Vocos no se preparó correctamente")

    shutil.copyfile(ckpt_local, target / "model.safetensors")
    shutil.copyfile(vocab_local, target / "vocab.txt")
    (target / "manifest.json").write_text(json.dumps({
        "repo": REPO_ID,
        "model_type": model_type,
        "source_ckpt": chosen_ckpt,
        "ckpt": "model.safetensors",
        "vocab": "vocab.txt",
        "vocoder_dir": "vocos",
        "license_note": "Pesos F5-TTS Base: CC-BY-NC-4.0 (uso no comercial); código MIT.",
    }, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"ok": True, "model_type": model_type, "source_ckpt": chosen_ckpt}))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "weights")
