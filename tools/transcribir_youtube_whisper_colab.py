#!/usr/bin/env python3
"""Transcribe un vídeo de YouTube (o un archivo local) con Whisper.

Pensado para ejecutarse DENTRO de Google Colab, donde sí hay salida a
YouTube. En el sandbox de desarrollo no se puede descargar el audio, por
eso este script no se ejecuta allí: se entrega para que lo lances en tu
instancia de Colab y obtengas la transcripción del audio ORIGINAL en
español (no del doblaje automático en inglés de YouTube).

Uso en Colab (una celda):

    !pip install -q faster-whisper yt-dlp
    !python tools/transcribir_youtube_whisper_colab.py "https://youtu.be/Enm2EuysX8U" --model large-v3

Uso con un archivo local (sin YouTube):

    python tools/transcribir_youtube_whisper_colab.py ./mi_video.mp4 --model medium

Salidas (en --out, por defecto ./transcripcion/<video_id>/):
    transcript.txt   Texto plano completo
    transcript.srt   Subtítulos con tiempos
    transcript.json  Segmentos {start, end, text} + metadatos
    meta.json        URL, título, modelo, idioma, duración

Requisitos: `yt-dlp` (solo para URLs) y `faster-whisper` (recomendado,
rápido en GPU) o `openai-whisper` como respaldo. `ffmpeg` debe estar en
el PATH (Colab lo trae; si no: `!apt-get install -y ffmpeg`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

VIDEO_ID_FALLBACK = "local"


def _video_id_from_url(url: str) -> str:
    # https://youtu.be/Enm2EuysX8U  /  watch?v=Enm2EuysX8U
    for marker in ("youtu.be/", "watch?v=", "v="):
        if marker in url:
            tail = url.split(marker, 1)[1]
            vid = tail.split("&")[0].split("?")[0].split("/")[0].strip()
            if vid:
                return vid
    return VIDEO_ID_FALLBACK


def download_audio(url: str, workdir: Path, cookies: str | None) -> tuple[Path, str]:
    """Descarga el audio del vídeo a WAV 16 kHz mono con yt-dlp."""
    if not shutil.which("yt-dlp"):
        raise SystemExit(
            "No se encontró `yt-dlp`. Instálalo con:  pip install -q yt-dlp\n"
            "En Colab:  !pip install -q faster-whisper yt-dlp"
        )
    workdir.mkdir(parents=True, exist_ok=True)
    out_template = str(workdir / "audio.%(ext)s")
    cmd = [
        "yt-dlp", "-x", "--audio-format", "wav", "--audio-quality", "0",
        "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000",
        "-o", out_template, "--no-playlist",
    ]
    if cookies:
        cmd += ["--cookies", cookies]
    cmd.append(url)
    print("⬇️  Descargando audio con yt-dlp ...", flush=True)
    subprocess.run(cmd, check=True)
    wav = workdir / "audio.wav"
    if not wav.is_file():
        # yt-dlp puede dejar otro nombre si falla el postproceso; busca el wav.
        candidates = sorted(workdir.glob("*.wav"))
        if not candidates:
            raise SystemExit(f"No se generó audio en {workdir}. Revisa la salida de yt-dlp.")
        wav = candidates[0]
    # Título (best-effort, sin fallar si no se puede)
    title = ""
    try:
        probe = subprocess.run(
            ["yt-dlp", "--skip-download", "--print", "%(title)s", url],
            capture_output=True, text=True, timeout=60, check=False,
        )
        title = (probe.stdout or "").strip().splitlines()[0] if probe.stdout else ""
    except Exception:
        title = ""
    return wav, title


def transcribe_faster_whisper(audio: Path, model_name: str, language: str,
                              device: str, compute_type: str) -> tuple[list[dict], str, float]:
    from faster_whisper import WhisperModel  # type: ignore

    if device == "auto":
        try:
            import torch  # type: ignore
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if device == "cpu" and compute_type in ("float16", "float32"):
        compute_type = "int8"
    print(f"🎙️  faster-whisper: modelo={model_name} device={device} compute={compute_type} idioma={language}", flush=True)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        str(audio), language=language, beam_size=5, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    segments: list[dict] = []
    for seg in segments_iter:
        segments.append({"start": round(float(seg.start), 2),
                         "end": round(float(seg.end), 2),
                         "text": seg.text.strip()})
        print(f"[{seg.start:7.2f} -> {seg.end:7.2f}] {seg.text.strip()}", flush=True)
    detected = getattr(info, "language", language) or language
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    return segments, detected, duration


def transcribe_openai_whisper(audio: Path, model_name: str, language: str,
                              device: str) -> tuple[list[dict], str, float]:
    import whisper  # type: ignore

    if device == "auto":
        try:
            import torch  # type: ignore
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    print(f"🎙️  openai-whisper: modelo={model_name} device={device} idioma={language}", flush=True)
    model = whisper.load_model(model_name, device=device)
    result = model.transcribe(str(audio), language=language, verbose=False)
    segments = [{"start": round(float(s["start"]), 2),
                 "end": round(float(s["end"]), 2),
                 "text": str(s["text"]).strip()}
                for s in result.get("segments", [])]
    return segments, str(result.get("language", language)), float(result.get("duration", 0.0) or 0.0)


def srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_outputs(segments: list[dict], outdir: Path, meta: dict) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    full_text = "\n".join(s["text"] for s in segments if s["text"]).strip() + "\n"
    (outdir / "transcript.txt").write_text(full_text, encoding="utf-8")
    srt_lines: list[str] = []
    for i, s in enumerate(segments, 1):
        srt_lines += [str(i), f"{srt_time(s['start'])} --> {srt_time(s['end'])}",
                      s["text"], ""]
    (outdir / "transcript.srt").write_text("\n".join(srt_lines), encoding="utf-8")
    (outdir / "transcript.json").write_text(
        json.dumps({"meta": meta, "segments": segments}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (outdir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Transcripción guardada en {outdir} "
          f"({len(segments)} segmentos, {len(full_text)} caracteres)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe un YouTube (o archivo local) con Whisper. "
                    "Pensado para Google Colab.")
    parser.add_argument("source", help="URL de YouTube o ruta a un archivo de audio/vídeo local")
    parser.add_argument("--model", default="large-v3",
                        help="Modelo Whisper: tiny|base|small|medium|large-v3 (defecto: large-v3)")
    parser.add_argument("--language", default="es",
                        help="Idioma: es|en|auto (defecto: es)")
    parser.add_argument("--out", default="./transcripcion",
                        help="Carpeta base de salida (defecto: ./transcripcion)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", default="float16",
                        help="compute_type para faster-whisper (defecto: float16; en CPU se usa int8)")
    parser.add_argument("--backend", default="auto", choices=["auto", "faster-whisper", "openai-whisper"])
    parser.add_argument("--cookies", default=None,
                        help="Ruta a cookies.txt de YouTube si yt-dlp es bloqueado (opcional)")
    parser.add_argument("--keep-audio", action="store_true",
                        help="Conservar el WAV descargado junto a la transcripción")
    args = parser.parse_args(argv)

    source = Path(args.source)
    is_url = args.source.startswith(("http://", "https://"))
    started = time.monotonic()

    if is_url:
        video_id = _video_id_from_url(args.source)
        workdir = Path(args.out) / video_id
        audio, title = download_audio(args.source, workdir, args.cookies)
        source_label = args.source
    elif source.is_file():
        video_id = source.stem or VIDEO_ID_FALLBACK
        workdir = Path(args.out) / video_id
        audio, title = source, source.name
        source_label = str(source)
    else:
        parser.error(f"No es una URL válida ni un archivo existente: {args.source}")

    language = None if args.language == "auto" else args.language
    segments: list[dict] = []
    detected = args.language
    duration = 0.0
    backend_used = ""
    errors: list[str] = []

    backends = [args.backend] if args.backend != "auto" else ["faster-whisper", "openai-whisper"]
    for backend in backends:
        try:
            if backend == "faster-whisper":
                segments, detected, duration = transcribe_faster_whisper(
                    audio, args.model, language or "es", args.device, args.compute_type)
            else:
                segments, detected, duration = transcribe_openai_whisper(
                    audio, args.model, language or "es", args.device)
            backend_used = backend
            break
        except ImportError as exc:
            errors.append(f"{backend}: falta dependencia ({exc})")
            continue
        except Exception as exc:  # OOM en GPU, etc.: se prueba el siguiente backend / CPU
            errors.append(f"{backend}: {type(exc).__name__}: {exc}")
            continue

    if not segments:
        for err in errors:
            print(f"⚠️  {err}", file=sys.stderr)
        raise SystemExit(
            "No se pudo transcribir. Instala dependencias con:\n"
            "  pip install -q faster-whisper yt-dlp\n"
            "y vuelve a intentarlo. Si falló por memoria en GPU, usa --device cpu.")

    meta = {
        "source": source_label,
        "video_id": video_id,
        "title": title,
        "model": args.model,
        "backend": backend_used,
        "language_requested": args.language,
        "language_detected": detected,
        "duration_seconds": round(duration, 2),
        "segments": len(segments),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_outputs(segments, workdir, meta)

    if is_url and not args.keep_audio:
        try:
            audio.unlink(missing_ok=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
