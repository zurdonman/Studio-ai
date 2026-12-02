"""Ajuste de resolución al encuadre de la imagen fuente (evita caras recortadas)."""
import pytest

from studio.engines.ltx_gguf_workflow import fit_resolution_to_source


def _valid(size):
    w, h = size
    assert w % 32 == 0 and h % 32 == 0
    assert w >= 256 and h >= 256
    assert w * h <= 768 * 512
    return size


def test_vertical_photo_keeps_portrait_aspect():
    # Foto vertical de móvil: el vídeo debe seguir vertical, nunca 512×320.
    w, h = fit_resolution_to_source(3024, 4032)
    _valid((w, h))
    assert h > w
    assert abs((w / h) - (3024 / 4032)) < 0.1


def test_landscape_photo_keeps_landscape_aspect():
    w, h = fit_resolution_to_source(1920, 1080)
    _valid((w, h))
    assert w > h
    assert abs((w / h) - (1920 / 1080)) < 0.1


def test_square_photo_stays_square():
    w, h = fit_resolution_to_source(1024, 1024)
    _valid((w, h))
    assert w == h


def test_result_area_never_exceeds_budget():
    for src in [(800, 600), (4000, 3000), (720, 1280), (1080, 1920), (640, 640), (50, 5000)]:
        _valid(fit_resolution_to_source(*src))


def test_aspect_error_is_small_for_common_cases():
    for src in [(3024, 4032), (1920, 1080), (828, 1792), (1170, 2532)]:
        w, h = fit_resolution_to_source(*src)
        assert abs((w / h) - (src[0] / src[1])) < 0.12


def test_invalid_source_raises():
    with pytest.raises(ValueError):
        fit_resolution_to_source(0, 100)
    with pytest.raises(ValueError):
        fit_resolution_to_source(-5, 300)
