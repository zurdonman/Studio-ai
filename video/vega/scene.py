"""
scene.py — LOS VEGA · ep.1 «La cena de los martes». 180 s, 51 planos, 6 personajes.

Gramatica visual: SITCOM.
  · camara fija a la altura de los ojos, encuadre medio, cortes limpios
  · plano general de tres paredes (el "set") y contraplanos
  · la camara NO se mueve entre corte y corte: eso es lo que lo hace parecer TV
Y al final, el plano que rompe el genero: el sotano.

Todo es funcion pura de t (determinista).
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import engine as E
import render_pro as RP
import people as PP
import house as HS

W, H = 800, 450          # 16:9 exacto; libx264 exige alto par
FPS = 20
DUR = 180.0
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ------------------------------------------------------------------ elenco
# (skin, hair, hair_col, shirt, trousers, beard)
CAST = {
    "marta": dict(skin="clara", hair="bob", hair_col=(0.30, 0.14, 0.07),
                  shirt=(0.42, 0.16, 0.18), trousers=(0.14, 0.15, 0.20)),
    "ivan":  dict(skin="media", hair="crop", hair_col=(0.06, 0.045, 0.035),
                  beard=0.35, shirt=(0.20, 0.26, 0.38), trousers=(0.16, 0.15, 0.14)),
    "lucia": dict(skin="clara", hair="bob", hair_col=(0.10, 0.06, 0.04),
                  shirt=(0.16, 0.18, 0.20), trousers=(0.10, 0.11, 0.14)),
    "nico":  dict(skin="media", hair="crop", hair_col=(0.14, 0.09, 0.05),
                  shirt=(0.52, 0.46, 0.20), trousers=(0.14, 0.16, 0.24)),
}

SALA_LIGHT = E.normalize(np.array([0.35, 0.72, 0.42], np.float32))
COC_LIGHT = E.normalize(np.array([0.10, 0.80, 0.30], np.float32))
PAS_LIGHT = E.normalize(np.array([0.15, 0.70, 0.60], np.float32))
SOT_LIGHT = E.normalize(np.array([0.05, 0.85, 0.25], np.float32))


# ------------------------------------------------------------------ piezas
def cast_person(who, x, y, z, yaw=0.0, seated=True, s=1.0, arms=(0.0, 0.0)):
    c = CAST[who]
    return PP.person(x, y, z, yaw=yaw, s=s, seated=seated, arms=arms, **c)


def sala_cast(marta=(-0.78, 0.0, 1.62, 3.20), ivan=(-0.24, 0.0, 1.64, 3.10),
              lucia=(0.32, 0.0, 1.64, 3.19), nico=(0.84, 0.0, 1.66, 3.08),
              seated=True):
    P = []
    for who, p in (("marta", marta), ("ivan", ivan), ("lucia", lucia), ("nico", nico)):
        P += cast_person(who, p[0], p[1], p[2], yaw=p[3], seated=seated)
    return P


def render_room(parts, campos, target, fov, light, amb=0.42, fill=0.30,
                rim=0.10, spec=0.05, kpower=0.70, kc=(1.0, 0.96, 0.90)):
    V, F, C = PP.flatten(parts)
    cam = E.Camera(np.array(campos, np.float32), np.array(target, np.float32),
                   fov=fov, W=W, H=H)
    buf, zb = RP.raster_shaded(V, F, C, cam, key=light, kc=kc, amb=amb,
                               fill=fill, rim=rim, spec=spec, shin=26.0,
                               kpower=kpower)
    return buf, cam, zb


# ------------------------------------------------------------------ atmosfera
def warm_fill(buf, t):
    """Luz calida de casa + leve parpadeo de la TV."""
    flick = 0.94 + 0.06 * np.sin(t * 13.0) * np.sin(t * 2.1)
    h, w = buf.shape[:2]
    lamp = np.exp(-(((np.arange(w)[None, :] - w * 0.42) / (w * 0.55)) ** 2
                    + ((np.arange(h)[:, None] - h * 0.30) / (h * 0.60)) ** 2))
    buf = buf * (0.92 + 0.16 * lamp[..., None] * flick)
    tint = np.array([1.06, 1.00, 0.92], np.float32)
    return buf * tint[None, None, :]


def tv_glow(buf, t, cx=0.5, power=0.30):
    """Halo azul de la television sobre el salon."""
    h, w = buf.shape[:2]
    xx = np.arange(w)[None, :] / w
    yy = np.arange(h)[:, None] / h
    d2 = ((xx - cx) / 0.55) ** 2 + ((yy - 0.35) / 0.75) ** 2
    g = np.exp(-d2 * 1.6) * (0.7 + 0.3 * np.sin(t * 7.3))
    return buf + g[..., None] * np.array([0.10, 0.16, 0.26], np.float32) * power


def bulb_light(buf, t, cx=0.5, cy=0.30, power=1.0):
    h, w = buf.shape[:2]
    xx = np.arange(w)[None, :] / w
    yy = np.arange(h)[:, None] / h
    d2 = ((xx - cx) / 0.30) ** 2 + ((yy - cy) / 0.35) ** 2
    g = np.exp(-d2 * 2.2)
    return buf + g[..., None] * np.array([1.0, 0.78, 0.45], np.float32) * 0.55 * power


def film_finish(buf, t, grain=0.012, tv_look=True, exposure=1.0):
    """Acabado de emision: contraste, bloom suave, viñeta y grano."""
    b = np.clip(buf * exposure, 0, None)
    b = RP.bloom(b, 0.80, 0.28, 3)
    b = E.vignette(b, 0.34)
    b = E.grade(b, contrast=1.06, sat=1.02, lift=(0.010, 0.010, 0.014),
                gain=(1.02, 1.00, 0.97))
    if tv_look:
        b = RP.lens(b, 0.28)          # la optica de TV nunca es nitida del todo
    b = E.grain(b, seed=int(t * FPS) + 11, amount=grain)
    return E.srgb(np.clip(b, 0, 1))


# ------------------------------------------------------------------ planos
# (t0, t1, tipo, params)
SHOTS = [
    # ---- LORE 0-30
    (0.0, 2.6, "ext", dict()),
    (2.6, 5.2, "lore_sala", dict(cam=(-2.9, 1.60, 3.1), tgt=(0.4, 1.0, -1.8), fov=52)),
    (5.2, 8.0, "lore_retrato", dict(who="marta")),
    (8.0, 10.6, "lore_cocina", dict(cam=(6.5, 1.60, 0.8), tgt=(4.4, 1.0, -2.6), fov=55)),
    (10.6, 13.0, "lore_retrato", dict(who="ivan")),
    (13.0, 15.6, "lore_pasillo", dict(cam=(0.0, 1.60, 4.0), tgt=(0.0, 1.2, 7.4), fov=55)),
    (15.6, 18.2, "lore_retrato", dict(who="lucia")),
    (18.2, 20.6, "lore_retrato", dict(who="nico")),
    (20.6, 23.4, "lore_mesa", dict(cam=(0.2, 1.72, 2.6), tgt=(1.9, 0.95, -1.2), fov=48)),
    (23.4, 26.0, "lore_puerta", dict()),
    (26.0, 28.4, "lore_sala", dict(cam=(2.9, 1.62, 3.0), tgt=(-0.6, 1.1, -2.2), fov=52)),
    (28.4, 30.6, "lore_ventana", dict()),

    # ---- ACTO 1: la cena (30-70)
    (30.6, 33.0, "set_wide", dict()),
    (33.0, 35.6, "ivan_med", dict()),
    (35.6, 38.0, "marta_med", dict()),
    (38.0, 40.4, "nino_nico", dict()),
    (40.4, 43.2, "marta_med", dict()),
    (43.2, 45.6, "ivan_manos", dict()),
    (45.6, 48.0, "dos_tiro", dict()),
    (48.0, 50.6, "lucia_med", dict()),
    (50.6, 53.2, "marta_med", dict()),
    (53.2, 55.6, "set_wide", dict()),
    (55.6, 58.0, "pizza_close", dict()),
    (58.0, 60.4, "nico_med", dict()),
    (60.4, 63.0, "dos_tiro", dict()),
    (63.0, 65.6, "ivan_med", dict()),
    (65.6, 68.0, "marta_med", dict()),
    (68.0, 70.5, "set_wide", dict()),

    # ---- ACTO 2: el hombre del jardin (70-95)
    (70.5, 73.0, "lucia_ventana", dict()),
    (73.0, 75.6, "ventana_pov", dict()),
    (75.6, 78.2, "lucia_med", dict()),
    (78.2, 80.6, "marta_med", dict()),
    (80.6, 83.2, "dos_tiro", dict()),
    (83.2, 86.0, "ventana_pov", dict()),
    (86.0, 88.4, "nico_med", dict()),
    (88.4, 91.0, "set_wide", dict()),
    (91.0, 93.4, "lucia_med", dict()),
    (93.4, 95.5, "ventana_pov", dict()),

    # ---- ACTO 3: el telediario (95-125)
    (95.5, 98.0, "tv_shot", dict()),
    (98.0, 100.6, "set_wide", dict()),
    (100.6, 103.2, "familia_tv", dict()),
    (103.2, 105.6, "nico_med", dict()),
    (105.6, 108.2, "marta_med", dict()),
    (108.2, 111.0, "tv_shot", dict()),
    (111.0, 113.6, "sala_lenta", dict()),
    (113.6, 116.2, "ivan_med", dict()),
    (116.2, 119.0, "familia_tv", dict()),
    (119.0, 121.6, "nico_med", dict()),
    (121.6, 124.4, "sala_lenta", dict()),

    # ---- ACTO 4: el sotano (125-168)
    (124.4, 127.4, "pasadizo", dict()),
    (127.4, 130.4, "escalera", dict()),
    (130.4, 133.4, "sot_wide", dict()),
    (133.4, 136.4, "sot_mesa", dict()),
    (136.4, 139.4, "sot_marta", dict()),
    (139.4, 142.4, "sot_silla", dict()),
    (142.4, 145.4, "sot_wide", dict()),
    (145.4, 148.4, "sot_nico", dict()),
    (148.4, 151.4, "sot_mesa", dict()),
    (151.4, 154.4, "sot_silla", dict()),
    (154.4, 157.4, "sot_wide", dict()),
    (157.4, 160.4, "sot_marta", dict()),
    (160.4, 163.4, "sot_nico", dict()),
    (163.4, 168.0, "sot_final", dict()),

    # ---- CIERRE A/B
    (168.0, 180.0, "card", dict()),
]


def shot_at(t):
    for i, (a, b, kind, p) in enumerate(SHOTS):
        if a <= t < b:
            return i, a, b, kind, p
    return len(SHOTS) - 1, SHOTS[-1][0], SHOTS[-1][1], SHOTS[-1][2], SHOTS[-1][3]



# posiciones de la familia en el sofa (x, z). Yaw pi = miran a camara.
POS = {"marta": (-0.78, 1.62), "ivan": (-0.24, 1.64),
       "lucia": (0.32, 1.64), "nico": (0.84, 1.66)}


def med(who, side=0.30, back=2.05, h=1.30, tgt_h=1.19, fov=27):
    """Plano medio correcto: a 2 m, a la altura de los ojos, mirando a la CARA."""
    cx, cz = POS[who]
    return (cx + side, h, cz - back), (cx, tgt_h, cz), fov


def two_shot(back=2.5, fov=34):
    return (0.05, 1.32, 1.63 - back), (0.05, 1.15, 1.63), fov


def wide(back=3.6, fov=46):
    return (0.05, 1.36, 1.63 - back), (0.05, 1.10, 1.63), fov


# ------------------------------------------------------------------ camaras
CASA = {}
_BG = {}


def build_cache():
    if CASA:
        return
    CASA["salon"] = dict(parts=HS.salon(), light=SALA_LIGHT)
    CASA["cocina"] = dict(parts=HS.cocina(), light=COC_LIGHT)
    CASA["pasillo"] = dict(parts=HS.pasillo(), light=PAS_LIGHT)
    CASA["sotano"] = dict(parts=HS.sotano(), light=SOT_LIGHT)
    CASA["cast_sala"] = sala_cast()
    CASA["cast_pasillo"] = (cast_person("marta", 0.0, 0.0, 5.2, yaw=3.14, seated=False)
                            + cast_person("nico", 0.45, 0.0, 6.4, yaw=3.14, seated=False))
    CASA["cast_escalera"] = (cast_person("marta", 0.0, 0.0, 6.2, yaw=3.14, seated=False)
                             + cast_person("nico", 0.5, 0.0, 6.6, yaw=3.14, seated=False))
    CASA["cast_sot"] = sala_cast(
        marta=(-0.35, -2.55, 5.55, 0.15), ivan=(0.95, -2.55, 5.35, -2.2),
        lucia=(-0.25, -2.55, 7.05, 3.05), nico=(0.85, -2.55, 7.05, -3.0))


def render_shot(kind, p, t, idx):
    build_cache()
    if kind == "ext":
        return shot_ext(t)
    if kind == "card":
        return shot_card(t)

    if kind.startswith("lore") or kind.startswith("set") or kind in (
            "ivan_med", "marta_med", "lucia_med", "nico_med", "dos_tiro",
            "pizza_close", "ivan_manos", "familia_tv", "sala_lenta", "tv_shot",
            "nino_nico", "lucia_ventana"):
        b, cam, _ = render_sala(kind, p, t, idx)
        return finish(b, t, kind)

    if kind in ("lore_cocina",):
        b, _, _ = render_room_cached("cocina", CASA["cocina"]["parts"],
                                     p["cam"], p["tgt"], p["fov"], COC_LIGHT, t, idx,
                                     amb=0.46)
        b = warm_fill(b, t) * 0.96
        return finish(b, t, kind)

    if kind in ("lore_pasillo", "pasadizo"):
        parts = CASA["pasillo"]["parts"]
        if kind == "pasadizo":
            parts = parts + CASA["cast_pasillo"]
        b, _, _ = render_room_cached(kind, parts, p.get("cam", (0.0, 1.58, 4.05)),
                                     p.get("tgt", (0.0, 1.25, 7.5)), p.get("fov", 56),
                                     PAS_LIGHT, t, idx, amb=0.40)
        b = bulb_light(b * 0.94, t, cx=0.5, cy=0.35, power=0.55)
        return finish(b, t, kind)

    if kind == "escalera":
        parts = CASA["pasillo"]["parts"] + CASA["cast_escalera"]
        b, _, _ = render_room_cached("escalera", parts, (0.0, 1.55, 5.0), (0.0, 1.1, 7.5),
                                     52, PAS_LIGHT, t, idx, amb=0.34)
        return finish(b, t, kind)

    # ---- SOTANO
    if kind in ("sot_wide", "sot_mesa", "sot_marta", "sot_silla", "sot_nico", "sot_final"):
        key = ("sot", kind, idx)
        if key not in _FULL:
            _FULL[key] = render_sotano(kind, t)[0]
        return finish(hand_held(_FULL[key], t, 0.8), t, kind, exposure=0.92)

    # fallback
    b, _, _ = render_sala("set_wide", {}, t, idx)
    return finish(b, t, "set_wide")


def hand_held(buf, t, amount=1.0):
    """Micro-movimiento de camara: 1 px de deriva. Lo unico que se mueve en un plano fijo."""
    dx = int(round(0.9 * amount * np.sin(t * 0.7 + 0.3)))
    dy = int(round(0.7 * amount * np.sin(t * 0.53 + 1.1)))
    if dx == 0 and dy == 0:
        return buf
    return np.roll(np.roll(buf, dy, 0), dx, 1)


_FULL = {}


def render_room_cached(kind, parts, cam_p, tgt, fov, light, t, idx, **kw):
    """Cachea el render completo del plano (estatico) y devuelve una copia."""
    key = (kind, idx, tuple(cam_p), tuple(tgt), fov)
    if key not in _FULL:
        V, F, C = PP.flatten(parts)
        cam = E.Camera(np.array(cam_p, np.float32), np.array(tgt, np.float32),
                       fov=fov, W=W, H=H)
        buf, zb = RP.raster_shaded(V, F, C, cam, key=light, **kw)
        _FULL[key] = (buf, cam, zb)
    buf, cam, zb = _FULL[key]
    return hand_held(buf, t), cam, zb


def render_sala(kind, p, t, idx):
    cast = CASA["cast_sala"]
    rooms = CASA["salon"]["parts"]
    light = SALA_LIGHT
    if kind == "set_wide":
        cam_p, tgt, fov = wide(3.9, 44)
    elif kind == "lore_sala":
        cam_p, tgt, fov = p["cam"], p["tgt"], p["fov"]
    elif kind == "marta_med":
        cam_p, tgt, fov = wide(3.1, 38); cam_p = (-0.55, 1.34, cam_p[2])
    elif kind == "ivan_med":
        cam_p, tgt, fov = wide(3.1, 38); cam_p = (-0.02, 1.34, cam_p[2])
    elif kind == "lucia_med":
        cam_p, tgt, fov = wide(3.1, 38); cam_p = (0.55, 1.34, cam_p[2])
    elif kind == "nico_med":
        cam_p, tgt, fov = wide(2.9, 38); cam_p = (1.05, 1.26, cam_p[2])
    elif kind == "nino_nico":
        cam_p, tgt, fov = wide(2.7, 36); cam_p = (1.45, 1.24, cam_p[2])
    elif kind == "dos_tiro":
        cam_p, tgt, fov = two_shot(2.3, 33)
    elif kind == "ivan_manos":
        cam_p, tgt, fov = (-0.10, 1.30, -0.85), (-0.10, 1.02, 1.60), 40
    elif kind == "pizza_close":
        cam_p, tgt, fov = (0.10, 1.06, 0.95), (0.10, 0.84, 0.34), 32
    elif kind == "lore_retrato":
        who = p["who"]
        cx = {"marta": -0.78, "ivan": -0.24, "lucia": 0.32, "nico": 0.84}[who]
        cy = {"marta": 1.20, "ivan": 1.18, "lucia": 1.12, "nico": 1.00}[who]
        cam_p, tgt, fov = wide(2.8, 36)
        cam_p = (cx * 1.35, 1.28 if who != "nico" else 1.22, cam_p[2])
    elif kind == "lore_mesa":
        cam_p, tgt, fov = p["cam"], p["tgt"], p["fov"]
    elif kind == "familia_tv":
        cam_p, tgt, fov = wide(4.4, 40)
    elif kind == "tv_shot":
        cam_p, tgt, fov = (0.10, 1.30, 1.55), (0.0, 1.05, -3.20), 34
    elif kind == "sala_lenta":
        cam_p, tgt, fov = (2.10, 1.42, -1.30), (-0.30, 1.05, 1.60), 46
    elif kind == "lucia_ventana":
        cam_p, tgt, fov = wide(3.0, 38); cam_p = (0.75, 1.34, cam_p[2])
    elif kind == "ventana_pov":
        cam_p, tgt, fov = (0.28, 1.32, 0.75), (-2.05, 1.15, -3.48), 40
    else:
        cam_p, tgt, fov = wide()

    # --- plano completo cacheado (estatico): se reutiliza y se le da pulso al final
    fkey = ("sala", kind, idx, tuple(cam_p), tuple(tgt), fov)
    if fkey in _FULL:
        b, cam, zb = _FULL[fkey]
        return hand_held(b, t), cam, zb
    # --- FONDO cacheado: la casa es estatica y la camara del plano tambien
    key = (kind, idx, tuple(cam_p), tuple(tgt), fov)
    if key not in _BG:
        b, cam, zb0 = render_room(rooms, cam_p, tgt, fov, light, amb=0.44, fill=0.28,
                                  rim=0.10, spec=0.05)
        _BG[key] = (b, cam, zb0)
    buf, cam, zb = _BG[key]
    buf = buf.copy()
    # --- personajes encima, con el z-buffer del fondo como punto de partida
    Vc, Fc, Cc = PP.flatten(cast)
    b2, z2 = RP.raster_shaded(Vc, Fc, Cc, cam, key=light, amb=0.44, fill=0.28,
                              rim=0.10, spec=0.05, kpower=0.70)
    m = (z2 < zb) & np.isfinite(z2)
    buf[m] = b2[m]
    zb = np.where(m, z2, zb)
    buf = warm_fill(buf, t)
    buf = tv_glow(buf, t, cx=0.42 if kind not in ("tv_shot",) else 0.5, power=0.55)
    if kind in ("marta_med", "ivan_med", "dos_tiro", "familia_tv", "nino_nico"):
        buf = tv_glow(buf, t, cx=0.5, power=0.35)
    # ventana: solo en el POV, y con la noche pintada dentro del hueco
    if kind == "ventana_pov":
        buf = night_window(buf, cam, t)
    _FULL[fkey] = (buf.copy(), cam, zb)
    return buf, cam, zb


def night_window(buf, cam, t):
    """La ventana del fondo del salon: noche azul y algo quieto fuera."""
    h, w = buf.shape[:2]
    pts = np.array([[-2.75, 0.85, -3.46], [-1.35, 0.85, -3.46],
                    [-1.35, 2.10, -3.46], [-2.75, 2.10, -3.46]], np.float32)
    sx, sy, z = cam.project(pts)
    if (z <= 0.1).any():
        return buf
    x0, x1 = int(sx.min()), int(sx.max())
    y0, y1 = int(sy.min()), int(sy.max())
    x0, x1 = max(0, x0), min(w - 1, x1)
    y0, y1 = max(0, y0), min(h - 1, y1)
    if x1 <= x0 or y1 <= y0:
        return buf
    yy = np.linspace(0, 1, y1 - y0)[:, None]
    xx = np.linspace(0, 1, x1 - x0)[None, :]
    sky = np.array([0.030, 0.050, 0.085], np.float32)[None, None, :] * (0.7 + 0.5 * (1 - yy))[..., None]
    buf[y0:y1, x0:x1] = sky * np.ones((1, x1 - x0, 1), np.float32)
    # la silueta quieta detras del arbol
    cx = int(x0 + (x1 - x0) * 0.62)
    cw = max(3, (x1 - x0) // 22)
    for i, dy in enumerate(range(y0, y1)):
        ww = int(cw * (0.6 + 0.5 * np.sin(i * 0.3)))
        buf[y0 + i, cx - ww:cx + ww] = np.array([0.012, 0.014, 0.016], np.float32)
    return buf


def render_sotano(kind, t):
    parts = CASA["sotano"]["parts"] + CASA["cast_sot"]
    L = SOT_LIGHT
    if kind == "sot_wide":
        cam_p, tgt, fov = (0.0, -1.02, 3.75), (0.0, -1.85, 6.6), 56
    elif kind == "sot_mesa":
        cam_p, tgt, fov = (0.0, -1.24, 4.20), (0.0, -1.78, 6.35), 46
    elif kind == "sot_marta":
        cam_p, tgt, fov = (-0.40, -1.05, 3.80), (-0.30, -1.60, 5.90), 50
    elif kind == "sot_silla":
        cam_p, tgt, fov = (-0.10, -1.20, 4.10), (0.30, -1.72, 6.10), 46
    elif kind == "sot_nico":
        cam_p, tgt, fov = (1.20, -1.12, 8.30), (0.80, -1.60, 7.05), 48
    else:  # sot_final: la silla de la cabecera
        cam_p, tgt, fov = (0.0, -1.06, 4.30), (0.20, -1.70, 6.90), 48
    buf, cam, zb = render_room(parts, cam_p, tgt, fov, L, amb=0.10, fill=0.10,
                               rim=0.30, spec=0.02, kpower=0.95,
                               kc=(0.95, 0.92, 0.86))
    buf = bulb_light(buf, t, cx=0.5, cy=0.18, power=0.42)
    # foco duro desde la bombilla + sombras falsas: donde no da la luz, negro
    h, w = buf.shape[:2]
    xx = np.arange(w)[None, :] / w
    yy = np.arange(h)[:, None] / h
    d2 = ((xx - 0.5) / 0.52) ** 2 + ((yy - 0.30) / 0.62) ** 2
    buf = buf * np.clip(1.25 - 0.85 * d2, 0.05, 1.2)[..., None]
    return buf, cam, zb


def shot_ext(t):
    """Fachada de la casa al atardecer (lore inicial)."""
    parts = []
    W2 = HS.WALL2
    # suelo de jardin
    HS.segmented_floor(parts, -8, 8, -6, 4, 0.0, np.array([0.16, 0.22, 0.12], np.float32),
                       step=2.0, jitter=0.06)
    # casa: caja grande con ventanas
    HS._box(parts, 0.0, 3.0, -3.0, 11.0, 6.0, 7.0, W2 * 1.02)
    HS._box(parts, 0.0, 6.4, -3.0, 11.8, 0.8, 7.6, np.array([0.30, 0.18, 0.12], np.float32))
    for i in range(3):
        x = -3.2 + i * 3.2
        HS._box(parts, x, 2.0, 0.55, 1.8, 1.3, 0.12, np.array([1.0, 0.82, 0.45], np.float32))
        HS._box(parts, x, 4.6, 0.55, 1.6, 1.2, 0.12, np.array([1.0, 0.88, 0.55], np.float32) * 0.50)
    HS._box(parts, 0.0, 1.1, 0.60, 1.0, 2.2, 0.14, HS.DOOR)
    # arbol
    HS._cyl(parts, 4.6, 0.0, -0.6, 0.20, 2.6, np.array([0.20, 0.14, 0.09], np.float32))
    for i in range(5):
        a = i * 1.3
        HS._box(parts, 4.6 + 0.9 * np.cos(a), 2.8 + 0.4 * np.sin(a * 2), -0.6 + 0.9 * np.sin(a),
                1.5, 1.2, 1.5, np.array([0.10, 0.16, 0.09], np.float32),
                rot=E.rot_y(a))
    light = E.normalize(np.array([-0.55, 0.35, 0.75], np.float32))
    V, F, C = PP.flatten(parts)
    cam = E.Camera(np.array([0.0, 1.7, 11.5], np.float32),
                   np.array([0.0, 3.2, -2.0], np.float32), fov=46, W=W, H=H)
    buf, _ = RP.raster_shaded(V, F, C, cam, key=light, kc=(1.0, 0.86, 0.72),
                              amb=0.30, fill=0.35, rim=0.12, spec=0.03)
    # cielo de atardecer
    h, w = buf.shape[:2]
    yy = np.linspace(0, 1, h)[:, None, None]
    sky = (np.array([0.10, 0.11, 0.20], np.float32) * (1 - yy)
           + np.array([0.55, 0.28, 0.14], np.float32) * (yy * 0.9 + 0.1))
    m = (buf.sum(2) < 1e-4)[..., None]
    buf = np.where(m, sky * np.ones((1, w, 1), np.float32), buf)
    return film_finish(np.clip(buf, 0, 1), t, grain=0.014, tv_look=False)


def finish(buf, t, kind, exposure=1.0):
    return film_finish(buf, t, grain=0.011, tv_look=True, exposure=exposure)


# ------------------------------------------------------------------ tarjeta A/B
def shot_card(t):
    """Congelado del sotano + pregunta A/B. La imagen de fondo sigue viva (tiembla)."""
    buf, _, _ = render_sotano("sot_final", t)
    img = film_finish(np.clip(buf, 0, 1) * 0.55, t, grain=0.016, tv_look=True)
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    fb = ImageFont.truetype(FONT_B, 44)
    fr = ImageFont.truetype(FONT_R, 22)
    fs = ImageFont.truetype(FONT_B, 30)
    d.rectangle([0, 0, W, H], fill=(4, 5, 7, 130))
    d.text((W // 2, 62), "¿QUÉ HACES?", font=fb, fill=(246, 240, 232), anchor="mm")
    d.text((W // 2, 104), "la silla de la cabecera está ocupada", font=fr,
           fill=(210, 120, 100), anchor="mm")
    # opciones
    for i, (letra, txt, col) in enumerate([
            ("A", "ENCIENDES LA LUZ", (196, 60, 52)),
            ("B", "CIERRAS LA PUERTA", (46, 132, 158))]):
        y = 176 + i * 74
        d.rounded_rectangle([86, y, W - 86, y + 60], radius=10,
                            fill=col + (235,))
        d.ellipse([104, y + 12, 140, y + 48], fill=(240, 236, 230, 255))
        d.text((122, y + 29), letra, font=fs, fill=col, anchor="mm")
        d.text((160, y + 29), txt, font=fs, fill=(248, 244, 238), anchor="lm")
    d.text((W // 2, 350), "COMENTA A o B", font=fs, fill=(246, 240, 232), anchor="mm")
    d.text((W // 2, 384), "el episodio 2 lo escribe el voto", font=fr,
           fill=(198, 192, 184), anchor="mm")
    d.text((W // 2, H - 30), "LOS VEGA  ·  ep.1  ·  «la cena de los martes»",
           font=fr, fill=(150, 146, 140), anchor="mm")
    return np.asarray(im)


# ------------------------------------------------------------------ subtitulos
LINEAS = []   # se rellena desde audio.py (subs.json)
try:
    import json as _json
    LINEAS = [tuple(x) for x in _json.load(open("subs.json"))]
except Exception:
    LINEAS = []


def wrap(txt, n=30):
    out, cur = [], ""
    for w in txt.split():
        c = (cur + " " + w).strip()
        if len(c) <= n or not cur:
            cur = c
        else:
            out.append(cur); cur = w
    if cur:
        out.append(cur)
    return out


_fc = {}


def font(sz, bold=True):
    k = (sz, bold)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONT_B if bold else FONT_R, sz)
    return _fc[k]


WHO_COL = {
    "marta": (240, 186, 176), "ivan": (176, 200, 236), "lucia": (216, 196, 236),
    "nico": (236, 222, 168), "narrador": (232, 226, 214), "tv": (170, 210, 220),
}
WHO_NAME = {"marta": "MARTA", "ivan": "IVÁN", "lucia": "LUCÍA", "nico": "NICO",
            "narrador": "NARRADOR", "tv": "TELEDIARIO"}


def hud(img8, t):
    im = Image.fromarray(img8).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    # rotulo de la serie en el lore
    if t < 6.0:
        a = float(np.clip(min(t / 0.8, (6.0 - t) / 0.8), 0, 1))
        f = font(64)
        d.text((W // 2, 96), "LOS VEGA", font=f,
               fill=(248, 244, 236, int(235 * a)), anchor="mm")
        d.text((W // 2, 146), "episodio 1  ·  la cena de los martes",
               font=font(22, False), fill=(250, 200, 120, int(220 * a)), anchor="mm")

    # subtitulos: SOLO uno a la vez (el que empezo mas tarde)
    activos = [L for L in LINEAS if L[0] <= t < L[0] + L[1]]
    if activos:
        t0, dur, txt, who = max(activos, key=lambda L: L[0])
        if True:
            lines = wrap(txt)
            f = font(30)
            lh = 38
            total = len(lines) * lh
            y = H - 46 - total
            col = WHO_COL.get(who, (238, 236, 232))
            if who in WHO_NAME:
                nm = WHO_NAME[who]
                fw = d.textlength(nm, font=font(17))
                d.rounded_rectangle([W // 2 - fw / 2 - 9, y - 26, W // 2 + fw / 2 + 9, y - 4],
                                    radius=6, fill=(10, 10, 12, 150))
                d.text((W // 2, y - 15), nm, font=font(17), fill=col, anchor="mm")
            for i, ln in enumerate(lines):
                yy = y + i * lh + lh / 2
                tw = d.textlength(ln, font=f)
                d.rounded_rectangle([W / 2 - tw / 2 - 8, yy - lh / 2 + 2,
                                     W / 2 + tw / 2 + 8, yy + lh / 2 - 2],
                                    radius=6, fill=(6, 6, 8, 130))
                d.text((W // 2 + 1, yy + 2), ln, font=f, fill=(0, 0, 0, 170), anchor="mm")
                d.text((W // 2, yy), ln, font=f, fill=col + (255,), anchor="mm")

    # cartel de "risas" en el sotano, como guino
    if 130.0 < t < 134.0:
        a = float(np.clip(min((t - 130.0) / 0.6, (134.0 - t) / 0.6), 0, 1))
        d.text((W - 30, 30), "· sin risas ·", font=font(19, False),
               fill=(190, 90, 80, int(200 * a)), anchor="rm")
    return np.asarray(im)


def render_frame(t):
    idx, a, b, kind, p = shot_at(t)
    img = render_shot(kind, p, t, idx)
    return hud(img, t)
