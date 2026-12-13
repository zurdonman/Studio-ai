"""
skin.py — pintar la cara EN LA TEXTURA en vez de modelarla en 3D.

Por que: el escaneo (LeePerrySmith) tiene los ojos cerrados y una boca neutra.
Modelar ojos encima es caro y sale mal. Pintarlos en las UV, en cambio, es
exacto: se busca la UV de cada vertice, se pinta un parpado con ojo abierto,
cejas, labios, y se muestrea la textura POR PIXEL (no por vertice), asi que la
resolucion la manda la textura (1024) y no la malla.

Se generan varias expresiones: neutra, hablando, sorpresa, triste.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import glb

SIZE = 1024
MODEL = "models/LeePerrySmith.glb"
BASE = "models/Map-COL.jpg"


def _uvs():
    """Devuelve (V normalizado, UV) con el mismo escalado que usan las personas."""
    m = glb.load(MODEL)[0]
    return m["V"].astype(np.float32) / 34.0, m["UV"].astype(np.float32)


def _uv_of(V, UV, p, k=6):
    d = np.linalg.norm(V - np.array(p, np.float32)[None, :], axis=1)
    idx = np.argsort(d)[:k]
    return UV[idx].mean(0)


def _eyes_uv():
    """UV de las cuencas (puntos localizados en el escaneo)."""
    V, UV = _uvs()
    return {sx: _uv_of(V, UV, (sx * 0.0275, 0.0250, 0.0405)) for sx in (-1, 1)}


def _mouth_uv():
    V, UV = _uvs()
    return _uv_of(V, UV, (0.0, -0.070, 0.032), k=10)


def _brow_uv():
    V, UV = _uvs()
    return {sx: _uv_of(V, UV, (sx * 0.030, 0.052, 0.062)) for sx in (-1, 1)}


def _px(uv):
    return (float(uv[0]) * SIZE, (1.0 - float(uv[1])) * SIZE)


def build(skin_tint=(1.0, 0.96, 0.93), iris=(0.24, 0.15, 0.09),
          lips=(1.22, 0.70, 0.66), brow=(0.10, 0.07, 0.05),
          beard=0.0, uvs_eyes=None, W_=SIZE):
    """Devuelve una textura RGB (H,W,3) float32 con la cara repintada."""
    im = Image.open(BASE).convert("RGB").resize((W_, W_), Image.LANCZOS)
    arr = np.asarray(im, np.float32) / 255.0
    tint = np.array(skin_tint, np.float32)
    arr = np.clip(arr * tint[None, None, :], 0, 1)

    # ---- cuencas: se oscurece un poco la zona y se pinta el ojo
    eyes = _eyes_uv() if uvs_eyes is None else uvs_eyes
    # escala: la textura ocupa toda la cara; el ojo mide ~0.030 de ancho en UV
    for sx, uv in eyes.items():
        cx, cy = _px(uv)
        cx += sx * 1.5
        rw, rh = 26, 13
        yy, xx = np.mgrid[0:W_, 0:W_]
        dx = (xx - cx) / rw
        dy = (yy - cy) / rh
        d = np.sqrt(dx * dx + dy * dy)
        # sombra de la cuenca
        arr *= (1.0 - 0.28 * np.exp(-(d ** 2) * 1.6))[..., None]
        # esclerotica (almendra)
        inside = d < 1.0
        arr[inside] = arr[inside] * 0.55 + np.array([0.80, 0.78, 0.74], np.float32) * 0.45
        # iris
        di = np.sqrt(((xx - cx) / (rw * 0.40)) ** 2 + ((yy - cy) / (rh * 0.92)) ** 2)
        ring = di < 1.0
        arr[ring] = np.array(iris, np.float32)
        pup = di < 0.42
        arr[pup] = np.array([0.02, 0.018, 0.018], np.float32)
        # brillo especular
        gl = np.sqrt(((xx - (cx - rw * 0.16)) / (rw * 0.14)) ** 2
                     + ((yy - (cy - rh * 0.26)) / (rh * 0.26)) ** 2) < 1.0
        arr[gl] = np.clip(arr[gl] + 0.85, 0, 1)
        # parpado superior: linea oscura
        lid = (np.abs(dy + 0.80) < 0.16) & (np.abs(dx) < 1.05)
        arr[lid] *= 0.45
        # parpado inferior mas suave
        lid2 = (np.abs(dy - 0.95) < 0.10) & (np.abs(dx) < 1.0)
        arr[lid2] *= 0.72

    # ---- cejas
    for sx, uv in _brow_uv().items():
        cx, cy = _px(uv)
        for i in range(26):
            t = i / 25.0
            bx = cx + sx * (-20 + 60 * t)
            by = cy + 6 - 16 * t + 6 * t * t
            w = 9 * (1.0 - 0.55 * t)
            yy, xx = np.mgrid[0:W_, 0:W_]
            m = ((np.abs(xx - bx) < w) & (np.abs(yy - by) < 5.5))
            arr[m] = arr[m] * 0.25 + np.array(brow, np.float32) * 0.75

    # ---- labios
    cx, cy = _px(_mouth_uv())
    yy, xx = np.mgrid[0:W_, 0:W_]
    dx = (xx - cx) / 78.0
    dy = (yy - cy) / 30.0
    lab = (np.abs(dx) + np.abs(dy) * 1.25) < 0.86
    arr[lab] = arr[lab] * 0.25 + np.array(lips, np.float32) * 0.55 * 0.25 + np.array([0.34, 0.15, 0.14], np.float32) * 0.5
    openm = (np.abs(dx) < 0.62) & (np.abs(dy) < 0.16)
    arr[openm] = np.array([0.07, 0.02, 0.02], np.float32)
    # linea de union
    line = (np.abs(dy) < 0.065) & (np.abs(dx) < 0.84)
    arr[line] *= 0.55

    # ---- barba de 3 dias
    if beard > 0:
        ny0 = int(cy - 30)
        region = np.zeros((W_, W_), bool)
        region[ny0:ny0 + 190, int(cx - 210):int(cx + 210)] = True
        yy2, xx2 = np.mgrid[0:W_, 0:W_]
        fall = np.clip((yy2 - ny0) / 150.0, 0, 1)
        arr = arr * (1.0 - 0.30 * beard * fall * region)[..., None]

    return np.clip(arr, 0, 1).astype(np.float32)
