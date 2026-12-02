"""Precisión FP16/BF16 para motores de clonación y reglas del nuevo motor F5-TTS.

Convención: los imports de módulos de Studio van DENTRO de cada prueba; a nivel
de colección congelarían DATA_ROOT y romperían el resto de la sesión de tests.
"""


def test_pick_precision_bf16_gpu():
    from studio.engines.clone_precision import pick_precision

    assert pick_precision({"has_gpu": True, "bf16_supported": True}) == "bfloat16"


def test_pick_precision_t4_turing_falls_back_to_fp16():
    from studio.engines.clone_precision import pick_precision

    # T4 de Colab: Turing SM 7.5, 14,5 GiB, SIN BF16
    assert pick_precision({"has_gpu": True, "bf16_supported": False, "vram_total_gb": 14.56}) == "float16"


def test_pick_precision_no_gpu_returns_none():
    from studio.engines.clone_precision import pick_precision

    assert pick_precision({"has_gpu": False}) is None
    assert pick_precision(None) is None
    assert pick_precision({}) is None


def test_precision_warning_only_for_fp16():
    from studio.engines.clone_precision import precision_warning

    assert precision_warning("Qwen3-TTS", "float16") is not None
    assert "FP16" in precision_warning("Qwen3-TTS", "float16")
    assert precision_warning("Qwen3-TTS", "bfloat16") is None


def test_f5_requires_transcript():
    from studio.engines.voice_clone_reference import validate_clone_request

    try:
        validate_clone_request("f5-tts-base-experimental", "Hola", "  ")
    except ValueError as exc:
        assert "F5-TTS" in str(exc)
    else:
        raise AssertionError("F5 exige transcripción")


def test_f5_accepts_complete_request():
    from studio.engines.voice_clone_reference import validate_clone_request

    transcript = validate_clone_request("f5-tts-base-experimental", "Hola", "Buenas tardes")
    assert transcript == "Buenas tardes"


def test_f5_rejects_unknown_engine():
    from studio.engines.voice_clone_reference import validate_clone_request

    try:
        validate_clone_request("motor-inventado", "Hola", "transcripción")
    except ValueError as exc:
        assert "desconocido" in str(exc)
    else:
        raise AssertionError("Motor desconocido debe rechazarse")


def test_clone_api_routes_by_engine(temp_studio_env):
    client, _root = temp_studio_env
    res = client.post("/api/tts/clone", json={
        "text": "Hola", "reference_rel": "uploads/muestra.wav", "authorized": True,
        "engine_id": "f5-tts-base-experimental",
    })
    # El audio no existe en la sesión de test → 400/404 de validación, pero NUNCA
    # un error de motor desconocido ni 500.
    assert res.status_code in (400, 404)
