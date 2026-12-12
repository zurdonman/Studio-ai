"""
NIVEL -2 — terror/suspense de 180 s. Parking subterráneo.

Reglas que se aplican (no son opinión, están en Code to vídeo/):
  · corte cada 2-4 s (GUIA-CREACION-EPISODIOS.md) — 60+ planos en 180 s
  · NUNCA un silencio sin motivo: si no hay voz, hay sonido (motor, zumbido, pasos)
  · subtitulos <= 21 caracteres por linea, karaoke palabra a palabra
  · modelado con sculta-3d (parking.obj) + motor propio numpy
  · tarjeta A/B validada al final

Personajes (5 voces):
  NURIA  (voice-01) narradora / operadora de la central
  LUCÍA  (voice-03) protagonista
  EL GPS (voice-02) voz sintética del navegador
  VIGILANTE (voice-04) por radio
  VÍCTOR (voice-05) el que lleva 3 años abajo
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import engine as E
from obj import load_obj

W, H = 720, 404            # 16:9 y altura PAR (libx264 exige par)
FPS = 20
DUR = 180.0
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ------------------------------------------------------------------ paleta
BLACK = np.array([0.003, 0.003, 0.005], np.float32)
CONC = np.array([0.088, 0.086, 0.082], np.float32)      # hormigon
CONC_D = np.array([0.040, 0.039, 0.038], np.float32)
LINE = np.array([0.62, 0.58, 0.28], np.float32)         # linea amarilla del suelo
METAL = np.array([0.085, 0.090, 0.098], np.float32)
GLASS = np.array([0.045, 0.060, 0.075], np.float32)
TYRE = np.array([0.020, 0.020, 0.022], np.float32)
SODIUM = np.array([1.00, 0.58, 0.20], np.float32)       # luz de sodio
LED = np.array([0.72, 0.94, 0.86], np.float32)          # fluorescente frio
RED = np.array([1.00, 0.10, 0.07], np.float32)
SKIN = np.array([0.150, 0.120, 0.108], np.float32)
SKIN_D = np.array([0.052, 0.042, 0.038], np.float32)
HAIR = np.array([0.022, 0.020, 0.024], np.float32)
CLOTH = np.array([0.030, 0.032, 0.038], np.float32)

_RIM = None


def rim_parts():
    """Volante + salpicadero (sculta). POV del conductor."""
    global _RIM
    if _RIM is None:
        V, F, gidx, g = load_obj("rim.obj")
        C = np.zeros((len(F), 3), np.float32)
        mat = {"volante": np.array([0.030, 0.030, 0.034], np.float32),
               "salpic": np.array([0.040, 0.041, 0.046], np.float32),
               "salpic2": np.array([0.028, 0.029, 0.033], np.float32),
               "columna": np.array([0.026, 0.026, 0.030], np.float32)}
        for i, nm in enumerate(gidx):
            if i < len(C):
                C[i] = mat.get(nm, np.array([0.03, 0.03, 0.03], np.float32))
        _RIM = (V, F, C)
    return _RIM


_PARK = None


def parking_parts():
    global _PARK
    if _PARK is None:
        V, F, gidx, g = load_obj("parking.obj")
        C = np.zeros((len(F), 3), np.float32)
        mat = {
            "pilar1": CONC * 1.05, "pilar2": CONC * 1.05, "pilar3": CONC, "pilar4": CONC,
            "pilar5": CONC * 0.9, "columna": CONC * 1.1,
            "carro": np.array([0.105, 0.110, 0.125], np.float32),
            "cabina": GLASS,
            "rueda1": TYRE, "rueda2": TYRE, "rueda3": TYRE, "rueda4": TYRE,
            "faro1": np.array([0.60, 0.56, 0.34], np.float32),
            "faro2": np.array([0.60, 0.56, 0.34], np.float32),
            "fila1": np.array([0.075, 0.070, 0.070], np.float32),
            "fila2": np.array([0.080, 0.072, 0.062], np.float32),
            "fila3": np.array([0.070, 0.074, 0.060], np.float32),
            "fila4": np.array([0.078, 0.068, 0.074], np.float32),
            "techo1": GLASS * 0.8, "techo2": GLASS * 0.8, "techo3": GLASS, "techo4": GLASS,
        }
        for i, nm in enumerate(gidx):
            if i < len(C):
                C[i] = mat.get(nm, CONC)
        _PARK = (V, F, C)
    return _PARK


def faces_of(name):
    """Rango de caras de un objeto del .obj (para ocultar cosas por escena)."""
    _, _, groups = load_obj("parking.obj")
    a, b = groups[name]
    # las caras estan en el mismo orden que los objetos
    start = 0
    for k, (v0, v1) in groups.items():
        if k == name:
            return start, start + (v1 - v0) * 3 // 2
        start += (v1 - v0) * 3 // 2
    return 0, 0


# ------------------------------------------------------------------ geometria extra
def room_parts(z0, z1, w=9.0, h=2.7):
    """Parking SEGMENTADO cada 3 m.

    Leccion cara: una sola caja de 17 m da 2 triangulos gigantes por cara; el
    rasterizador por software solo rellena los que estan enteros delante de la
    camara, asi que el suelo y las paredes desaparecen. Trocear = rellenar bien.
    """
    p = []
    seg = 3.0
    zs = np.arange(min(z0, z1), max(z0, z1) + 1e-6, seg)
    for z in zs:
        p.append((E.box(0, -0.06, z + seg / 2, w, 0.12, seg), CONC_D * 1.15))
        p.append((E.box(0, h, z + seg / 2, w, 0.12, seg), CONC_D * 0.85))
        p.append((E.box(-w / 2, h / 2, z + seg / 2, 0.12, h, seg), CONC * 1.25))
        p.append((E.box(w / 2, h / 2, z + seg / 2, 0.12, h, seg), CONC * 1.25))
        p.append((E.box(0, h - 0.14, z + seg / 2, w - 0.5, 0.26, 0.26), CONC * 0.80))
    for lx in (-2.2, 2.2):
        for z in zs:
            p.append((E.box(lx, 0.008, z + seg / 2, 0.10, 0.006, seg * 0.98), LINE * 0.8))
    # paredes del fondo y del principio (cierran el pasillo)
    p.append((E.box(0, h / 2, min(z0, z1) - 0.06, w, h, 0.12), CONC * 1.1))
    p.append((E.box(0, h / 2, max(z0, z1) + 0.06, w, h, 0.12), CONC * 0.9))
    return p


def girl_parts(cx, cz, s=1.0, y=0.0, crouch=0.0, arms_up=False):
    """Lucía: figura reconocible (chaqueta, pelo recogido) a escala 1.68 m."""
    p = []
    body = CLOTH
    # piernas
    for dx in (-0.10, 0.10):
        p.append((E.box(cx + dx * s, y + 0.42 * s, cz, 0.14 * s, 0.84 * s, 0.16 * s), body * 0.85))
    # torso
    p.append((E.lathe([(0.20 * s, 0.80 * s + y), (0.185 * s, 1.14 * s + y),
                       (0.170 * s, 1.36 * s + y), (0.120 * s, 1.44 * s + y)], seg=12),
              body))
    # brazos
    ay = 1.30 * s + y + (0.18 * s if arms_up else 0)
    for dx in (-0.21, 0.21):
        p.append((E.box(cx + dx * s, ay, cz, 0.085 * s, 0.52 * s, 0.095 * s), body * 1.1))
    # cuello + cabeza con relieve
    p += head_parts(cx, 1.58 * s + y - crouch, cz, 1.0, skin=SKIN, hair=HAIR)
    V, F, C = assemble(p)
    return V, F, C


def head_parts(cx, cy, cz, s=1.0, skin=SKIN, hair=HAIR):
    """Cara con relieve desplazado (funcionó en EL ECO): cuencas, nariz, boca, mentón."""
    V, F = E.sphere(0.0, 0.0, 0.0, 1.0, seg=64, rings=48, sy=1.26, sz=1.00)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    front = np.clip(z, 0, 1) ** 1.5

    def g(dx, dy, sx, sy):
        return np.exp(-((dx / sx) ** 2 + (dy / sy) ** 2))

    d = np.zeros(len(V), np.float32)
    for sx in (-1, 1):
        d -= 0.25 * g(x - sx * 0.34, y - 0.12, 0.18, 0.14) * front     # cuencas
        d += 0.028 * g(x - sx * 0.36, y - 0.31, 0.22, 0.05) * front    # cejas
        d += 0.024 * g(x - sx * 0.52, y + 0.08, 0.20, 0.20) * front    # pómulos
    d += 0.145 * g(x, y + 0.05, 0.080, 0.30) * np.clip(z, 0, 1) ** 2    # nariz
    d -= 0.052 * g(x, y + 0.42, 0.26, 0.040) * front                    # boca
    d += 0.030 * g(x, y + 0.74, 0.22, 0.14) * front                     # mentón
    n = V / np.linalg.norm(V, axis=1, keepdims=True)
    Vd = (V + n * d[:, None]) * (0.098 * s) + np.array([cx, cy, cz], np.float32)
    p = [((Vd, F), skin)]
    # pelo recogido: casquete + moño
    prof = [(0.000, 0.196), (0.050, 0.188), (0.080, 0.166), (0.096, 0.120),
            (0.100, 0.052), (0.098, -0.020), (0.092, -0.075)]
    Vh, Fh = E.lathe([(r * s, yy * s) for r, yy in prof], seg=16)
    p.append(((Vh + np.array([cx, cy, cz - 0.042 * s], np.float32), Fh), hair))
    Vm, Fm = E.sphere(cx, cy + 0.055 * s, cz - 0.115 * s, 0.052 * s, seg=12, rings=10, sy=0.85, sz=1.15)
    p.append(((Vm, Fm), hair))
    # cuello
    p.append((E.sphere(cx, cy - 0.150 * s, cz - 0.015 * s, 0.040 * s, seg=10, rings=8, sy=1.5), skin * 0.65))
    return p


def entity_parts(cx, cz, s=1.0, y=0.0, lean=0.0):
    """Víctor: alto, encorvado, ojos emisivos."""
    p = []
    body = np.array([0.028, 0.028, 0.032], np.float32)
    for dx in (-0.11, 0.11):
        p.append((E.box(cx + dx * s, y + 0.44 * s, cz, 0.15 * s, 0.88 * s, 0.17 * s), body * 0.8))
    # torso inclinado hacia delante
    Vt, Ft = E.lathe([(0.215 * s, 0.85 * s + y), (0.200 * s, 1.20 * s + y),
                      (0.165 * s, 1.48 * s + y), (0.115 * s, 1.56 * s + y)], seg=14)
    Vt = Vt @ E.rot_x(np.radians(14 + lean)).T
    p.append(((Vt, Ft), body))
    for dx in (-0.24, 0.24):
        p.append((E.box(cx + dx * s, y + 1.14 * s, cz + 0.10 * s, 0.075 * s, 0.72 * s, 0.085 * s), body * 0.9))
    p += head_parts(cx, 1.72 * s + y, cz + 0.06 * s, 1.02, skin=SKIN_D, hair=np.array([0.012, 0.012, 0.014], np.float32))
    V, F, C = assemble(p)
    return V, F, C


def assemble(parts):
    Vs, Fs, Cs, off = [], [], [], 0
    for (V, F), c in parts:
        c = np.asarray(c, np.float32)
        if c.ndim == 1:
            c = np.tile(c, (len(F), 1))
        assert len(c) == len(F), f"color {c.shape} vs {len(F)} caras"
        Vs.append(V); Fs.append(F + off); Cs.append(c)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


# ------------------------------------------------------------------ luz ambiente
def lamp_glow(img, cam, pos, color, power, size=13.0):
    sx, sy, z = cam.project(np.array([pos], np.float32))
    if z[0] <= 0.05:
        return img
    return halo(img, float(sx[0]), float(sy[0]), size, color, power)


def halo(img, cx, cy, r, color, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return img + np.exp(-d2 / (2 * r * r))[..., None] * color * power


def pool(img, cx, cy, rx, ry, color, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return img + (np.clip(1.0 - d, 0, 1) ** 2.0)[..., None] * color * power


def falloff(img, cx, cy, rx, ry, floor=0.13):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return img * (floor + (1.0 - floor) * np.exp(-(d ** 2) * 1.4))[..., None]


def grime(img, t, seed=3, n=14, amount=0.55):
    rng = np.random.default_rng(seed)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    for _ in range(n):
        cx = rng.integers(-40, W + 40); cy = rng.integers(-40, H + 40)
        rx = rng.integers(35, 150); ry = rng.integers(45, 190)
        v = rng.uniform(0.10, 0.42) * amount
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        img *= (1.0 - v * np.clip(1.0 - d, 0, 1) ** 2.2)[..., None]
    return img


def motes(img, t, n=34, seed=9):
    rng = np.random.default_rng(seed)
    b = rng.random((n, 4)).astype(np.float32)
    for i in range(n):
        px = int((b[i, 0] * W + t * (6 + 14 * b[i, 1])) % W)
        py = int((b[i, 1] * H - t * (3 + 7 * b[i, 2])) % H)
        if 0 <= px < W and 0 <= py < H:
            img[py, px] += np.array([0.075, 0.078, 0.085], np.float32) * (0.3 + 0.6 * b[i, 3])
    return img


def flicker(t, seed=0.0, lo=0.45):
    a = np.sin(t * 13.7 + seed) * np.sin(t * 3.9 + seed * 2.1)
    b = np.sin(t * 37.3 + seed * 0.7)
    return float(np.clip(0.86 + 0.08 * a + 0.06 * b, lo, 1.0))


LIGHT = E.normalize(np.array([0.15, 0.75, 0.64], np.float32))
RIM = E.normalize(np.array([0.35, 0.30, -0.88], np.float32))

# ------------------------------------------------------------------ PLANOS
# (inicio, fin, tipo)  tipos: wide, ramp, station, corridor, interior, closeup,
#                             rampdown, n2wide, n2confront, cctv, cinema, card
SHOTS = [
    (0.0, 3.6, "cockpit"), (3.6, 6.8, "corridor_l"), (6.8, 10.2, "cockpit"),
    (10.2, 14.0, "parking_wide"), (14.0, 17.8, "entity_appears"),
    (17.8, 21.4, "cockpit"), (21.4, 25.0, "cctv"), (25.0, 28.2, "parking_low"),
    (28.2, 31.8, "gin_tick"), (31.8, 35.4, "corridor_l"), (35.4, 39.0, "cockpit"),
    (39.0, 42.6, "lamp_break"), (42.6, 46.2, "parking_wide"), (46.2, 49.8, "entity_close"),
    (49.8, 53.4, "cctv"), (53.4, 57.0, "ramp_down"), (57.0, 60.6, "corridor_l"),
    (60.6, 64.2, "cockpit"), (64.2, 67.8, "parking_low"), (67.8, 71.4, "faceless"),
    (71.4, 75.0, "n2_wide"), (75.0, 78.6, "n2_cars"), (78.6, 82.2, "corridor_l"),
    (82.2, 85.8, "cctv"), (85.8, 89.4, "entity_close"), (89.4, 93.0, "cockpit"),
    (93.0, 96.6, "n2_wide"), (96.6, 100.2, "lift"), (100.2, 103.8, "corridor_l"),
    (103.8, 107.4, "parking_wide"), (107.4, 111.0, "gin_tick"), (111.0, 114.6, "cctv"),
    (114.6, 118.2, "entity_close"), (118.2, 121.8, "cockpit"), (121.8, 125.4, "n2_cars"),
    (125.4, 129.0, "lamp_break"), (129.0, 132.6, "corridor_l"), (132.6, 136.2, "cinema"),
    (136.2, 139.8, "cockpit"), (139.8, 143.4, "parking_low"), (143.4, 147.0, "entity_appears"),
    (147.0, 150.6, "n2_wide"), (150.6, 154.2, "cctv"), (154.2, 157.8, "cinema"),
    (157.8, 161.4, "corridor_l"), (161.4, 165.0, "cockpit"), (165.0, 168.6, "entity_close"),
    (168.6, 172.2, "n2_cars"), (172.2, 174.6, "cinema"), (174.6, 180.0, "card"),
]


def shot_at(t):
    for i, (a, b, kind) in enumerate(SHOTS):
        if a <= t < b:
            return i, a, b, kind
    return len(SHOTS) - 1, SHOTS[-1][0], SHOTS[-1][1], SHOTS[-1][2]


def cam_for(kind, k, t, idx):
    """k: 0..1 dentro del plano. Devuelve (camara, extras)."""
    wob = 0.012 * np.sin(t * 1.7 + idx)
    if kind == "cockpit":
        # dentro del coche, salpicadero: mirando al morro / al espejo
        c = E.Camera(np.array([0.34 + 0.04 * np.sin(t * 0.8), 1.34, 1.05 + 0.08 * k], np.float32),
                     np.array([0.16, 1.16, -3.2], np.float32), fov=54, W=W, H=H)
    elif kind == "corridor_l":
        # pasillo de pilares, cámara que avanza
        c = E.Camera(np.array([-0.35 + 0.10 * k, 1.55, 3.2 - 3.6 * k], np.float32),
                     np.array([0.05, 1.30, -9.0], np.float32), fov=48, W=W, H=H)
    elif kind == "parking_wide":
        c = E.Camera(np.array([1.6 - 1.1 * k, 1.90, -4.0 - 2.2 * k], np.float32),
                     np.array([-0.4, 1.15, -13.0], np.float32), fov=46, W=W, H=H)
    elif kind == "parking_low":
        c = E.Camera(np.array([0.9, 0.42, -6.5 - 1.4 * k], np.float32),
                     np.array([-0.2, 1.05, -16.0], np.float32), fov=50, W=W, H=H)
    elif kind == "entity_appears":
        c = E.Camera(np.array([0.35, 1.58, -8.0 - 1.1 * k], np.float32),
                     np.array([-0.10, 1.42, -15.5], np.float32), fov=40, W=W, H=H)
    elif kind == "entity_close":
        c = E.Camera(np.array([0.10 + 0.03 * k, 1.66, -13.4 - 0.5 * k], np.float32),
                     np.array([-0.05, 1.60, -16.0], np.float32), fov=30, W=W, H=H)
    elif kind == "cctv":
        # cámara de seguridad fija, gran angular, esquina alta
        c = E.Camera(np.array([4.05, 2.55, -4.5], np.float32),
                     np.array([-0.6, 0.9, -12.0], np.float32), fov=62, W=W, H=H)
    elif kind == "ramp_down":
        c = E.Camera(np.array([0.0, 1.42 - 0.30 * k, -2.0 - 7.0 * k], np.float32),
                     np.array([0.0, 0.60 - 0.25 * k, -14.0], np.float32), fov=54, W=W, H=H)
    elif kind == "gin_tick":
        c = E.Camera(np.array([0.30, 1.05, 1.4], np.float32),
                     np.array([0.05, 0.98, -2.2], np.float32), fov=44, W=W, H=H)
    elif kind == "lamp_break":
        c = E.Camera(np.array([-1.2 + 0.4 * k, 2.10, -7.0 - 1.0 * k], np.float32),
                     np.array([0.4, 1.30, -14.0], np.float32), fov=52, W=W, H=H)
    elif kind == "faceless":
        c = E.Camera(np.array([0.25, 1.50, -10.0 - 1.2 * k], np.float32),
                     np.array([-0.05, 1.34, -15.0], np.float32), fov=36, W=W, H=H)
    elif kind == "n2_wide":
        c = E.Camera(np.array([2.2 - 1.6 * k, 1.88, -15.5 - 4.0 * k], np.float32),
                     np.array([-0.3, 1.10, -24.0], np.float32), fov=48, W=W, H=H)
    elif kind == "n2_cars":
        c = E.Camera(np.array([0.55 - 0.25 * k, 1.38, -16.5 - 2.6 * k], np.float32),
                     np.array([-1.10, 1.10, -25.0], np.float32), fov=52, W=W, H=H)
    elif kind == "lift":
        c = E.Camera(np.array([0.0, 1.45, -4.6], np.float32),
                     np.array([0.0, 1.45, -6.4], np.float32), fov=54, W=W, H=H)
    elif kind == "cinema":
        # sala de cine abandonada, pantalla encendida
        c = E.Camera(np.array([-2.4 + 1.4 * k, 1.30, -20.0 - 1.6 * k], np.float32),
                     np.array([0.4, 1.30, -30.0], np.float32), fov=50, W=W, H=H)
    else:  # card
        c = E.Camera(np.array([0.0, 1.35, -20.0], np.float32),
                     np.array([0.0, 1.30, -30.0], np.float32), fov=44, W=W, H=H)
    return c


def room_of(kind):
    """Zona del parking que se modela segun el plano."""
    if kind in ("n2_wide", "n2_cars", "cinema", "card", "lift"):
        return (-13.0, -30.0)
    return (-1.0, -16.0)


# ------------------------------------------------------------------ render de plano
def render_shot(kind, k, t, idx):
    cam = cam_for(kind, k, t, idx)
    z0, z1 = room_of(kind)
    img = np.zeros((H, W, 3), np.float32) + BLACK
    V, F, C = parking_parts()

    def paint(V, F, C, light=None, amb=0.22, rim=False):
        nonlocal img
        if light is None:
            b, _ = E.raster(V, F, C, cam, LIGHT, amb=amb)
        else:
            b, _ = E.raster(V, F, C, cam, light, amb=amb, light2=RIM if rim else None,
                            col2=None if not rim else np.zeros(3, np.float32),
                            rim=0.006)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        return b

    # --- sala
    Vs, Fs, Cs = assemble(room_parts(z0, z1))
    paint(Vs, Fs, Cs, amb=0.62 if kind in ('n2_wide','n2_cars','cinema','card','lift') else 0.34)

    # --- objetos de sculta segun el plano
    grp = load_obj("parking.obj")[3]
    gidx_all = load_obj("parking.obj")[2]
    ranges = {}
    for i, nm in enumerate(gidx_all):
        a, b = ranges.get(nm, (i, i))
        ranges[nm] = (min(a, i), max(b, i) + 1)

    def sub(names):
        '''Submalla por nombre de objeto, con vertices reindexados (0..n-1).'''
        idxs = []
        for nm in names:
            a, b = ranges[nm]
            idxs.append(np.arange(a, b))
        ii = np.concatenate(idxs)
        Fs_ = F[ii]
        used = np.unique(Fs_)
        remap = -np.ones(len(V), np.int32)
        remap[used] = np.arange(len(used))
        return V[used], remap[Fs_], C[ii]

    if kind in ("cockpit", "gin_tick"):
        # capo: una cuna plana delante, no la caja del coche (la camara estaria dentro)
        capo = [((E.box(0.0, 0.72, -1.55, 1.72, 0.14, 2.60), np.array([0.095, 0.098, 0.110], np.float32)))]
        Vc, Fc, Cc = assemble(capo)
        paint(Vc, Fc, Cc, amb=0.30)
        Vr, Fr, Cr = rim_parts()
        paint(Vr, Fr, Cr, amb=0.34)
        img = lamp_glow(img, cam, (-0.55, 0.84, -3.05), np.array([0.60, 0.62, 0.48], np.float32), 0.18, 26)
        img = lamp_glow(img, cam, (0.55, 0.84, -3.05), np.array([0.60, 0.62, 0.48], np.float32), 0.18, 26)
    if kind in ("corridor_l", "parking_wide", "parking_low", "ramp_down", "entity_appears",
                "entity_close", "lamp_break", "faceless", "cctv"):
        Vc, Fc, Cc = sub(["pilar1", "pilar2", "pilar3", "pilar4"])
        paint(Vc, Fc, Cc, amb=0.26)
    if kind in ("n2_wide", "n2_cars", "cinema", "card"):
        Vc, Fc, Cc = sub(["fila1", "fila2", "fila3", "fila4", "techo1", "techo2",
                          "techo3", "techo4", "pilar5"])
        paint(Vc, Fc, Cc, amb=0.30)

    # --- lamparas reales: plafon + cable. Sin objeto la luz flota y canta.
    parts = []
    for z in np.arange(z0 + 2.0, z1 - 1.0, -6.0):
        parts.append((E.box(0.0, 2.62, z, 0.34, 0.06, 1.10), np.array([0.30, 0.27, 0.20], np.float32)))
        parts.append((E.box(0.0, 2.68, z, 0.04, 0.12, 0.04), METAL))
    if parts:
        Vl, Fl, Cl = assemble(parts)
        paint(Vl, Fl, Cl, amb=0.40)

    # --- luces de sodio (una cada 6 m) y su charco en el suelo
    for z in np.arange(z0 + 2.0, z1 - 1.0, -6.0):
        fl = flicker(t, z, 0.55)
        img = lamp_glow(img, cam, (0.0, 2.56, z), SODIUM, 1.15 * fl, 15)
        sx, sy, zz = cam.project(np.array([[0.0, 0.0, z]], np.float32))
        if zz[0] > 0.05:
            img = pool(img, float(sx[0]), float(sy[0]), 260, 120, SODIUM, 0.16 * fl)

    # --- personajes
    if kind in ("corridor_l", "parking_wide", "parking_low", "ramp_down", "n2_wide", "n2_cars", "cinema"):
        # Lucía a media distancia
        vv, ff, cc = girl_parts(-0.55, z0 + (z1 - z0) * 0.45, 1.0)
        paint(vv, ff, cc, amb=0.26)
    if kind in ("entity_appears", "entity_close", "faceless", "lamp_break"):
        rise = 0.0
        if kind == "entity_appears":
            rise = 0.34 * (1.0 - k)
        vv, ff, cc = entity_parts(0.0, z0 + (z1 - z0) * 0.72, 1.06, y=-rise)
        paint(vv, ff, cc, amb=0.05, rim=True)
        on = 1.0 if kind != "entity_appears" else min(1.0, k * 1.6)
        for dx in (-0.033, 0.033):
            ex, ey, ez = cam.project(np.array([[dx, 1.66 - rise, z0 + (z1 - z0) * 0.72 - 0.06]], np.float32))
            if ez[0] > 0.05:
                img = halo(img, float(ex[0]), float(ey[0]), 3.4, np.array([0.95, 0.98, 1.0], np.float32), 0.9 * on)
                img = halo(img, float(ex[0]), float(ey[0]), 1.4, np.array([1.0, 1.0, 1.0], np.float32), 1.3 * on)

    # --- pantalla de cine / cartel LED
    if kind in ("cinema", "card"):
        img = cinema_screen(img, cam, t, z1 + 6.0)

    return img, cam


def cinema_screen(img, cam, t, z):
    """Pantalla encendida al fondo: la unica fuente de luz de la sala."""
    c = np.array([[0.0, 1.35, z]], np.float32)
    sx, sy, zz = cam.project(c)
    if zz[0] <= 0.05:
        return img
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    # rectangulo de pantalla
    f = 0.5 * H / np.tan(np.radians(50) / 2)
    hw = f * 3.2 / zz[0]
    hh = f * 1.8 / zz[0]
    m = ((np.abs(xx - sx[0]) < hw) & (np.abs(yy - sy[0]) < hh)).astype(np.float32)
    glow = np.exp(-(((xx - sx[0]) / (hw * 2.2)) ** 2 + ((yy - sy[0]) / (hh * 2.4)) ** 2))
    flick = flicker(t, 4.2, 0.70)
    tint = np.array([0.42, 0.52, 0.62], np.float32)
    img = img + (m * 0.20 * flick)[..., None] * tint
    img = img + (glow * 0.075 * flick)[..., None] * tint
    return img


def render_frame_base(t):
    idx, a, b, kind = shot_at(t)
    k = (t - a) / max(b - a, 1e-6)
    img, cam = render_shot(kind, k, t, idx)
    img = grime(img, t, seed=idx + 1, amount=0.5 if kind != "cinema" else 0.7)
    img = motes(img, t, 30, idx + 3)
    if kind == "cctv":
        img *= 0.82
        img[..., 1] *= 0.92           # CCTV ligeramente verdoso
        img = falloff(img, W * 0.5, H * 0.5, W * 0.75, H * 0.95, 0.28)
    else:
        img = falloff(img, W * 0.5, H * 0.46, W * 0.80, H * 1.05, 0.16)
    img = E.grade(img, contrast=1.10, sat=0.86, lift=(0.004, 0.004, 0.007), gain=(1.02, 1.00, 0.98))
    img = E.vignette(img, 0.40)
    img = E.grain(img, seed=int(t * FPS) + 77, amount=0.010)
    return E.srgb(img)


# ------------------------------------------------------------------ guion en pantalla
# (t, dur, texto, quien)  quien: lucia / gps / radio / nuria / victor
LINEAS = [
    (1.2, 3.19, "Solo he bajado cinco minutos.", "lucia"),
    (5.0, 1.88, "Ha llegado a su destino.", "gps"),
    (9.4, 6.60, "El registro dice que su coche está en la planta menos dos.", "radio"),
    (16.6, 6.39, "Mi coche no está. Ese nivel se cerró tras el incendio.", "lucia"),
    (24.2, 6.88, "En los planos no existe ninguna planta menos dos.", "radio"),
    (31.0, 3.28, "¿Lucía? ¿Lucía, me oyes?", "nuria"),
    (37.4, 3.19, "Nuria. Tú desapareciste hace cuatro años.", "lucia"),
    (41.4, 3.76, "Estoy abajo. Siempre he estado abajo.", "nuria"),
    (47.2, 4.24, "¿Con quién habla, señora? No mire atrás.", "radio"),
    (54.0, 3.51, "Ya he girado. Tres veces. La misma columna.", "lucia"),
    (62.0, 1.88, "Ha llegado a su destino.", "gps"),
    (69.0, 3.19, "Solo he bajado cinco minutos.", "lucia"),
    (78.0, 3.19, "Nuria, ¿dónde estás?", "lucia"),
    (112.0, 3.76, "Siempre he estado abajo.", "nuria"),
    (150.0, 4.24, "No mire atrás.", "radio"),
]
COL = {
    "lucia": (238, 236, 232),
    "gps": (150, 214, 224),
    "radio": (226, 198, 132),
    "nuria": (206, 176, 226),
    "victor": (232, 128, 112),
}
ETIQ = {"gps": "GPS", "radio": "RADIO", "nuria": "NURIA", "victor": "VÍCTOR"}

_cf = {}


def font(sz, bold=True):
    k = (sz, bold)
    if k not in _cf:
        _cf[k] = ImageFont.truetype(FONT_B if bold else FONT_R, sz)
    return _cf[k]


def wrap21(txt):
    """Lineas de <= 21 caracteres (regla de formulas/)."""
    out, cur = [], ""
    for w in txt.split():
        cand = (cur + " " + w).strip()
        if len(cand) <= 21 or not cur:
            cur = cand
        else:
            out.append(cur); cur = w
    if cur:
        out.append(cur)
    return out


def paginas(txt):
    """Trocea en paginas de 2 lineas. Antes truncaba y se perdia texto."""
    ls = wrap21(txt)
    return [ls[i:i + 2] for i in range(0, len(ls), 2)]


def hud(img8, t):
    im = Image.fromarray(img8).convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")

    # titulo
    if t < 5.2:
        a = int(255 * float(E.ease(1, 0, np.clip((t - 3.4) / 1.8, 0, 1))))
        d.text((W // 2, int(H * 0.30)), "NIVEL -2", font=font(52), fill=(236, 234, 230, a),
               anchor="mm", stroke_width=5, stroke_fill=(0, 0, 0, int(0.9 * a)))
        d.text((W // 2, int(H * 0.30) + 42), "parking subterráneo · 03:00", font=font(16, False),
               fill=(196, 74, 66, a), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(0.8 * a)))

    # subtitulo (karaoke simple: aparece y se va, sin silencios vacios)
    for (t0, dur, txt, who) in LINEAS:
        if t0 <= t < t0 + dur:
            a = min(1.0, (t - t0) / 0.12) * min(1.0, (t0 + dur - t) / 0.18)
            pags = paginas(txt)
            npag = len(pags)
            pi = min(npag - 1, int((t - t0) / dur * npag))
            lines = pags[pi]
            f = font(26)
            base = H - 46
            if len(lines) > 1:
                base = H - 70
            if who in ETIQ:
                d.text((W // 2, base - 34), ETIQ[who], font=font(13), fill=COL[who] + (int(200 * a),),
                       anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, int(170 * a)))
            for i, ln in enumerate(lines):
                d.text((W // 2, base + i * 30), ln, font=f, fill=COL[who] + (int(248 * a),),
                       anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0, int(235 * a)))
            break

    # rotulo de "CÁM 04" en los planos de CCTV
    idx, a0, b0, kind = shot_at(t)
    if kind == "cctv":
        blink = int(200 + 55 * np.sin(t * 4))
        d.text((22, 20), "CÁM 04", font=font(18), fill=(232, 230, 224, blink),
               stroke_width=3, stroke_fill=(0, 0, 0, 210))
        d.text((22, 42), "NIVEL -2", font=font(13, False), fill=(200, 198, 190, 190),
               stroke_width=2, stroke_fill=(0, 0, 0, 180))
        if (t * 1.2) % 1.0 < 0.55:
            d.ellipse([W - 62, 22, W - 46, 38], fill=(220, 48, 40, 220))

    # ---- tarjeta A/B
    if t >= 174.6:
        a = float(np.clip((t - 174.6) / 1.0, 0, 1))
        im2 = Image.new("RGBA", (W, H), (0, 0, 0, int(212 * a)))
        im = Image.alpha_composite(im, im2)
        d = ImageDraw.Draw(im, "RGBA")
        al = int(255 * a)
        d.text((W // 2, 58), "¿QUÉ HACES?", font=font(40), fill=(240, 238, 234, al),
               anchor="mm", stroke_width=5, stroke_fill=(0, 0, 0, int(210 * a)))
        d.text((W // 2, 92), "el motor está detrás de ti", font=font(16, False),
               fill=(198, 74, 66, al), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(170 * a)))
        opts = (("A", "SUBES POR LA RAMPA", (206, 62, 54), (12, 3, 3), True),
                ("B", "MIRAS EL COCHE", (46, 132, 152), (4, 10, 12), False))
        pulse = 0.5 + 0.5 * np.sin(t * 3.0)
        for i, (lab, txt, col, txtc, hi) in enumerate(opts):
            cy = 150 + i * 54
            x0, x1 = 84, W - 84
            fa = int((86 + 56 * (pulse if hi else 0.16)) * a)
            d.rounded_rectangle([x0, cy - 21, x1, cy + 21], radius=9,
                                fill=col + (fa,), outline=col + (int(240 * a),), width=2)
            d.text((x0 + 16, cy), lab, font=font(24), fill=txtc + (al,), anchor="lm")
            d.text((x0 + 50, cy), txt, font=font(20), fill=(248, 248, 244, al), anchor="lm",
                   stroke_width=2, stroke_fill=(0, 0, 0, int(160 * a)))
        d.text((W // 2, 286), "COMENTA A o B", font=font(26), fill=(240, 238, 234, al),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0, int(210 * a)))
        d.text((W // 2, 316), "el capítulo 2 lo escribe el voto", font=font(15, False),
               fill=(178, 182, 190, int(al * 0.95)), anchor="mm", stroke_width=2,
               stroke_fill=(0, 0, 0, int(150 * a)))
        d.text((W // 2, 352), "3.º nivel -2 · nuncia la rampa si oyes el motor", font=font(12, False),
               fill=(120, 124, 132, int(al * 0.8)), anchor="mm")
    return np.array(im.convert("RGB"))


def render_frame(t):
    return hud(render_frame_base(t), t)
