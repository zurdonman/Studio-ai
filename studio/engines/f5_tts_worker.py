"""Inferencia F5-TTS de un solo uso usando solo los pesos locales preparados."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main() -> None:
    weights, request_file = map(Path, sys.argv[1:3])
    request = json.loads(request_file.read_text(encoding="utf8"))
    manifest = json.loads((weights / "manifest.json").read_text(encoding="utf8"))
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("F5_CUDA_REQUIRED: se necesita GPU CUDA (la T4 vale en FP16)")
    from f5_tts.api import F5TTS

    tts = F5TTS(
        model_type=manifest["model_type"],
        ckpt_file=str(weights / manifest["ckpt"]),
        vocab_file=str(weights / manifest["vocab"]),
        vocoder_local_path=str(weights / manifest["vocoder_dir"]),
        device="cuda",
    )
    wav, sr = tts.infer(
        ref_file=request["reference"],
        ref_text=request.get("transcript") or "",
        gen_text=request["text"],
        file_wave=request["output"],
        show_info=lambda *args, **kwargs: None,
        speed=float(request.get("speed") or 1.0),
    )
    if wav is None or len(wav) == 0:
        raise RuntimeError("F5_EMPTY_AUDIO: el modelo no devolvió audio")


if __name__ == "__main__":
    # Upstream puede registrar el texto del usuario en su salida. Nunca se
    # expone ese contenido por el monitor de tareas, incluso si falla.
    saved_err = os.dup(2)
    with tempfile.TemporaryFile() as private_log:
        os.dup2(private_log.fileno(), 1)
        os.dup2(private_log.fileno(), 2)
        try:
            main()
        except Exception as exc:
            os.write(saved_err, f"F5_INFERENCE_FAILED: {type(exc).__name__}; ejecución local fallida.\n".encode())
            sys.exit(1)
