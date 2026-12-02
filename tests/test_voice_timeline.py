"""Timeline de voces multi-personaje para LTX (mezcla FFmpeg + esquema API).

Convención: consume `temp_studio_env` (conftest) y no importa módulos de Studio
a nivel de colección, para no congelar DATA_ROOT antes de tiempo.
"""
import subprocess


def _sine_wav(path, seconds: float) -> None:
    from studio.engines.ffmpeg_utils import get_ffmpeg_bin

    cmd = [
        get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-t", f"{seconds:.2f}", "-i", "sine=frequency=440:sample_rate=44100",
        "-ac", "1", "-c:a", "pcm_s16le", "-y", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr


def test_mix_places_clips_at_offsets(temp_studio_env, tmp_path):
    from studio.engines.ffmpeg_utils import mix_voice_segments_to_wav

    a = tmp_path / "a.wav"; _sine_wav(a, 1.0)
    b = tmp_path / "b.wav"; _sine_wav(b, 1.0)
    out = tmp_path / "timeline.wav"
    info = mix_voice_segments_to_wav(
        [{"path": a, "start_sec": 0.0, "volume": 1.0},
         {"path": b, "start_sec": 2.0, "volume": 0.9}],
        out,
    )
    assert info["has_audio"] and not info["has_video"]
    # El último clip empieza en 2.0 s y dura 1.0 s → timeline ~3 s (margen de redondeo).
    assert abs(info["duration_seconds"] - 3.0) < 0.3
    assert out.exists() and out.stat().st_size > 44


def test_mix_rejects_total_over_20s(temp_studio_env, tmp_path):
    from studio.engines.ffmpeg_utils import mix_voice_segments_to_wav

    a = tmp_path / "a.wav"; _sine_wav(a, 2.0)
    try:
        mix_voice_segments_to_wav([{"path": a, "start_sec": 19.5, "volume": 1.0}], tmp_path / "x.wav")
    except ValueError as exc:
        assert "20 s" in str(exc)
    else:
        raise AssertionError("Debía rechazar un timeline mayor de 20 s")


def test_mix_rejects_missing_file(temp_studio_env, tmp_path):
    from studio.engines.ffmpeg_utils import mix_voice_segments_to_wav

    try:
        mix_voice_segments_to_wav([{"path": tmp_path / "nah.wav", "start_sec": 0.0}], tmp_path / "x.wav")
    except ValueError as exc:
        assert "no existe" in str(exc)
    else:
        raise AssertionError("Debía rechazar un archivo inexistente")


def test_mix_rejects_video_file(temp_studio_env, tmp_path):
    from studio.engines.ffmpeg_utils import mix_voice_segments_to_wav

    # Un MP4 (imagen estática) debe rechazarse como clip de voz.
    img = tmp_path / "i.png"
    subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-t", "1", "-i", "color=c=red:s=64x64",
                    "-frames:v", "1", "-y", str(img)], capture_output=True, timeout=30)
    mp4 = tmp_path / "v.mp4"
    subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error",
                    "-loop", "1", "-t", "1", "-i", str(img), "-c:v", "libx264", "-y", str(mp4)],
                   capture_output=True, timeout=60)
    try:
        mix_voice_segments_to_wav([{"path": mp4, "start_sec": 0.0}], tmp_path / "x.wav")
    except ValueError as exc:
        assert "sin pista de vídeo" in str(exc)
    else:
        raise AssertionError("Debía rechazar un archivo con pista de vídeo")


def _ffmpeg():
    from studio.engines.ffmpeg_utils import get_ffmpeg_bin

    return get_ffmpeg_bin()


def test_ltxgguf_schema_accepts_dialogue_segments(temp_studio_env):
    from app import LTXGGUFReq

    req = LTXGGUFReq(
        prompt="El hombre de la izquierda dice: «Buenas tardes» y ella responde: «Vamos a la playa».",
        voice_mode="audio",
        dialogue_segments=[
            {"audio_rel": "outputs/audio/a.wav", "start_sec": 0.0, "volume": 1.0},
            {"audio_rel": "outputs/audio/b.wav", "start_sec": 2.5, "volume": 0.9},
        ],
    )
    assert len(req.dialogue_segments) == 2
    assert req.dialogue_segments[1].start_sec == 2.5


def test_generate_gguf_signature_accepts_voice_segments(temp_studio_env):
    import inspect

    from studio.engines.ltx_gguf_backend import generate_gguf
    from studio.engines.ltx25_gguf import generate as generate25

    assert "voice_segments" in inspect.signature(generate_gguf).parameters
    assert "voice_segments" in inspect.signature(generate25).parameters


def test_api_rejects_segments_with_voice_mode_none(temp_studio_env):
    client, _root = temp_studio_env
    res = client.post("/api/video/ltx-gguf", json={
        "prompt": "prueba", "voice_mode": "none",
        "dialogue_segments": [{"audio_rel": "outputs/audio/a.wav"}],
    })
    assert res.status_code == 400
    assert "modo de voz" in res.json()["detail"]


def test_api_accepts_segments_with_voice_mode_audio(temp_studio_env):
    client, _root = temp_studio_env
    res = client.post("/api/video/ltx-gguf", json={
        "prompt": "prueba", "voice_mode": "audio",
        "dialogue_segments": [{"audio_rel": "outputs/audio/a.wav"}],
    })
    # Debe pasar la validación de voz (fallará más adelante por el audio inexistente
    # o por recursos, pero nunca con el mensaje de conflicto de modo de voz).
    if res.status_code == 400:
        assert "modo de voz" not in res.json()["detail"]


def test_transcribe_endpoint_rejects_missing_audio(temp_studio_env):
    client, _root = temp_studio_env
    res = client.post("/api/tts/transcribe", json={"audio_rel": "uploads/no_existe.wav"})
    assert res.status_code in (400, 404)


def test_transcribe_endpoint_schema_defaults(temp_studio_env):
    from app import TranscribeReq

    req = TranscribeReq(audio_rel="uploads/muestra.wav")
    assert req.language == "es"
    req2 = TranscribeReq(audio_rel="uploads/muestra.wav", language="auto")
    assert req2.language == "auto"
