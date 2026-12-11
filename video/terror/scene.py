"""
"LA PUERTA DEL FONDO" — terror/suspense, 60 s.
Motor: video/engine.py (rasterizador propio, determinista).

Composicion: pasillo en perspectiva de UN punto con teleobjetivo (fov vertical 26).
Con camara en z=2.5 y muro del fondo en z=-9, el pasillo llena el encuadre exacto:
  mitad-alto visible = 11.5*tan(13) = 2.65  (pared 2.75) -> correcto
  mitad-ancho visible = 2.65*480/854 = 1.49 (pasillo 1.60) -> correcto

Reglas aplicadas (Code to video/formulas/README.md):
 determinismo · ritmo (cortes 3-4 s) · SFX tras su imagen · HUD 2 lineas <=21 chars
 tarjeta A/B: pregunta <=4 palabras, opciones <=5 y contrastadas
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import engine as E

W, H = 480, 854
FPS = 24
DUR = 60.0
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# geometria del pasillo
HW = 1.75      # mitad de ancho
CH = 2.55      # alto del techo
Z_END = -9.0   # muro del fondo
Z_FRONT = 4.5  # muro de atras (a espaldas)
DOOR_W = 1.15
DOOR_H = 2.15

BLACK = np.array([0.004, 0.004, 0.006], np.float32)
WALL = np.array([0.082, 0.075, 0.066], np.float32)
WALL_S = np.array([0.052, 0.048, 0.043], np.float32)   # paredes laterales (mas en sombra)
CEIL = np.array([0.030, 0.029, 0.028], np.float32)
FLOOR = np.array([0.055, 0.046, 0.036], np.float32)
WOOD = np.array([0.098, 0.068, 0.042], np.float32)
WOOD_D = np.array([0.050, 0.034, 0.020], np.float32)
BRASS = np.array([0.40, 0.33, 0.16], np.float32)
COLD = np.array([0.55, 0.72, 0.82], np.float32)
WARM = np.array([1.00, 0.62, 0.24], np.float32)
EYE = np.array([0.88, 0.94, 1.00], np.float32)


def assemble(parts):
    Vs, Fs, Cs, off = [], [], [], 0
    for (V, F), c in parts:
        Vs.append(V); Fs.append(F + off)
        Cs.append(np.tile(np.asarray(c, np.float32), (len(F), 1)))
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


# ------------------------------------------------------------------ pasillo
def corridor_parts(door_open=0.0, with_figure=False):
    """Pasillo completo. door_open 0..1 gira la hoja sobre el quicio izquierdo."""
    p = []
    # suelo y techo
    p.append((E.box(0, -0.06, (Z_END + Z_FRONT) / 2, HW * 2, 0.12,
                    Z_FRONT - Z_END), FLOOR))
    p.append((E.box(0, CH + 0.06, (Z_END + Z_FRONT) / 2, HW * 2, 0.12,
                    Z_FRONT - Z_END), CEIL))
    # paredes laterales
    p.append((E.box(-HW - 0.06, CH / 2, (Z_END + Z_FRONT) / 2, 0.12, CH,
                    Z_FRONT - Z_END), WALL_S))
    p.append((E.box(HW + 0.06, CH / 2, (Z_END + Z_FRONT) / 2, 0.12, CH,
                    Z_FRONT - Z_END), WALL_S))
    # muro del fondo, en tres piezas para dejar el hueco de la puerta
    side = (HW - DOOR_W / 2) / 2
    p.append((E.box(-(DOOR_W / 2 + side), CH / 2, Z_END, side * 2, CH, 0.14), WALL))
    p.append((E.box(DOOR_W / 2 + side, CH / 2, Z_END, side * 2, CH, 0.14), WALL))
    p.append((E.box(0, DOOR_H + (CH - DOOR_H) / 2, Z_END, DOOR_W, CH - DOOR_H, 0.14), WALL))
    # marco
    for sx in (-1, 1):
        p.append((E.box(sx * (DOOR_W / 2 + 0.045), DOOR_H / 2, Z_END + 0.09,
                        0.09, DOOR_H + 0.10, 0.10), WOOD_D))
    p.append((E.box(0, DOOR_H + 0.05, Z_END + 0.09, DOOR_W + 0.18, 0.10, 0.10), WOOD_D))
    # muro de atras (para que no se vea negro si la camara retrocede)
    p.append((E.box(0, CH / 2, Z_FRONT, HW * 2, CH, 0.14), WALL_S * 0.6))
    # puertas cerradas de los lados, dan profundidad
    for z in (-2.6, -5.9):
        for sx in (-1, 1):
            p.append((E.box(sx * (HW - 0.02), 1.05, z, 0.06, 2.10, 0.82), WOOD_D * 0.8))

    # hoja de la puerta
    ang = door_open * 1.32                      # 0 cerrada, ~76 grados abierta
    hx = -DOOR_W / 2
    V, F = E.box(0, 0, 0, DOOR_W, DOOR_H - 0.06, 0.07)
    V = V + np.array([DOOR_W / 2, 0.0, 0.0])
    V = V @ E.rot_y(ang).T
    V = V + np.array([hx, (DOOR_H - 0.06) / 2 + 0.02, Z_END + 0.10], np.float32)
    p.append(((V, F), WOOD * 0.62))
    # paneles
    for py, ph in ((0.50, 0.62), (1.42, 0.62)):
        Vp, Fp = E.box(0, 0, 0.05, DOOR_W * 0.66, ph, 0.02)
        Vp = Vp + np.array([DOOR_W / 2, py, 0.0])
        Vp = Vp @ E.rot_y(ang).T
        Vp = Vp + np.array([hx, 0.02, Z_END + 0.10], np.float32)
        p.append(((Vp, Fp), WOOD_D * 0.95))
    # pomo
    Vk, Fk = E.sphere(0, 0, 0, 0.045, seg=10, rings=8)
    Vk = Vk + np.array([DOOR_W * 0.86, 1.02, 0.075], np.float32)
    Vk = Vk @ E.rot_y(ang).T + np.array([hx, 0.0, Z_END + 0.10], np.float32)
    p.append(((Vk, Fk), BRASS))
    return assemble(p)


def figure_parts(t, z=Z_END - 0.35, visible=1.0):
    if visible <= 0.02:
        return None
    c = np.array([0.004, 0.004, 0.006], np.float32) * visible
    p = []
    p.append((E.lathe([(0.30, 0.0), (0.28, 0.70), (0.23, 1.36), (0.19, 1.66),
                       (0.15, 1.80)], seg=14), c))
    p.append((E.sphere(0, 1.845, 0, 0.175, seg=14, rings=10, sy=1.12, sz=1.06), c * 1.15))
    for sx in (-0.245, 0.245):
        p.append((E.box(sx, 1.00, 0.02, 0.105, 0.80, 0.12), c * 0.9))
    V, F, C = assemble(p)
    V = V @ E.rot_y(0.035 * np.sin(t * 0.85)).T + np.array([0.0, 0.0, z], np.float32)
    return V, F, C


def lock_parts():
    """Placa de cerradura + bocallave, para el plano del pestillo."""
    p = []
    p.append((E.box(0, 0, 0, 0.105, 0.175, 0.014), BRASS * 0.16))
    p.append((E.box(0, -0.030, 0.010, 0.011, 0.048, 0.010), np.array([0.006, 0.006, 0.008], np.float32)))
    p.append((E.sphere(0, -0.030, 0.010, 0.013, seg=8, rings=6), np.array([0.006, 0.006, 0.008], np.float32)))
    p.append((E.sphere(0, 0.056, 0.011, 0.011, seg=8, rings=6), np.array([0.006, 0.006, 0.008], np.float32)))
    V, F, C = assemble(p)
    return V @ E.rot_y(0.0).T + np.array([DOOR_W * 0.30, 1.02, Z_END + 0.155], np.float32), F, C


def key_parts(rot=0.0):
    """Llave girando en la cerradura."""
    hx, hy, hz = DOOR_W * 0.30, 0.99, Z_END + 0.168
    p = []
    p.append((E.box(0, 0, 0, 0.009, 0.009, 0.040), np.array([0.10, 0.085, 0.045], np.float32)))
    p.append((E.sphere(0, 0, 0.050, 0.016, seg=10, rings=8), np.array([0.10, 0.085, 0.045], np.float32)))
    p.append((E.box(0.007, -0.013, 0.026, 0.008, 0.020, 0.008), BRASS * 0.70))
    p.append((E.box(-0.007, -0.013, 0.034, 0.008, 0.013, 0.008), BRASS * 0.70))
    V, F, C = assemble(p)
    V = V @ E.rot_z(rot).T if hasattr(E, "rot_z") else V
    V = V + np.array([hx, hy, hz], np.float32)
    return V, F, C


# ------------------------------------------------------------------ camara
def cam_at(t):
    # 1) presentacion: pasillo entero, push muy lento
    if t < 12.0:
        k = E.ease(0.0, 1.0, t / 12.0)
        return E.Camera(np.array([0.10, 1.38, 3.30 - 0.55 * k], np.float32),
                        np.array([-0.10, 1.30, Z_END], np.float32), fov=26, W=W, H=H)
    # 2) la rendija de luz bajo la puerta, casi a ras de suelo
    if t < 19.0:
        k = E.ease(0.0, 1.0, (t - 12.0) / 7.0)
        return E.Camera(np.array([0.06, 0.30 - 0.06 * k, Z_END + 2.9 - 0.7 * k], np.float32),
                        np.array([0.0, 0.09, Z_END + 0.1], np.float32), fov=30, W=W, H=H)
    # 3) contrapicado desde el suelo: la puerta se hace enorme
    if t < 30.5:
        k = E.ease(0.0, 1.0, (t - 19.0) / 11.5)
        return E.Camera(np.array([0.0, 0.28, 0.9 + 1.5 * k], np.float32),
                        np.array([0.0, 1.55, Z_END], np.float32), fov=40, W=W, H=H)
    # 4) el pestillo y la llave, primerisimo plano
    if t < 38.5:
        k = E.ease(0.0, 1.0, (t - 30.5) / 8.0)
        return E.Camera(np.array([0.48, 1.08, Z_END + 1.05 - 0.12 * k], np.float32),
                        np.array([DOOR_W * 0.30, 0.99, Z_END + 0.17], np.float32), fov=30, W=W, H=H)
    # 5) la puerta empieza a abrirse, plano medio
    if t < 46.5:
        k = E.ease(0.0, 1.0, (t - 38.5) / 8.0)
        return E.Camera(np.array([0.04, 1.34, Z_END + 3.5 - 1.35 * k], np.float32),
                        np.array([0.0, 1.36, Z_END], np.float32), fov=31, W=W, H=H)
    # 6) dentro: la silueta
    k = E.ease(0.0, 1.0, (t - 46.5) / 13.5)
    return E.Camera(np.array([0.08 * (1 - k), 1.30, Z_END + 4.0 - 1.0 * k], np.float32),
                    np.array([0.0, 1.36, Z_END - 0.4], np.float32), fov=21, W=W, H=H)


def shot_of(t):
    for i, lim in enumerate((12.0, 19.0, 30.5, 38.5, 46.5), start=1):
        if t < lim:
            return i
    return 6


LIGHT = E.normalize(np.array([0.18, 0.66, 0.73], np.float32))
# luz de contorno (rim) de la rendija: da volumen SIN aclarar el material
RIM = (E.normalize(np.array([0.0, 0.25, 1.0], np.float32)),
       np.array([0.055, 0.075, 0.090], np.float32))


# ------------------------------------------------------------------ luz / atmosfera
def flicker(t, seed=0.0):
    a = np.sin(t * 11.7 + seed) * np.sin(t * 4.3 + seed * 2.1)
    b = np.sin(t * 29.3 + seed * 0.7)
    return float(np.clip(0.84 + 0.09 * a + 0.07 * b, 0.58, 1.0))


def falloff(img, cx, cy, rx, ry, color, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    m = np.clip(1.0 - d, 0, 1) ** 2.2
    return img + m[..., None] * color * power


def halo(img, cx, cy, r, color, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return img + np.exp(-d2 / (2 * r * r))[..., None] * color * power


def bleed(img, cx, cy, power):
    """Haz de luz que entra por el hueco de la puerta, hacia el suelo."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    down = np.clip(dy / r, 0, 1) ** 1.6
    fall = np.exp(-r / 170.0) * (1.0 - np.clip(r / 320.0, 0, 1))
    return img + (down * fall * power)[..., None] * COLD * 0.30


def motes(img, t, n=34, seed=5):
    """Polvo en suspension: apenas visible, determinista por frame."""
    rng = np.random.default_rng(seed)
    b = rng.random((n, 4)).astype(np.float32)
    for i in range(n):
        px = int((b[i, 0] * W + t * (5 + 11 * b[i, 1])) % W)
        py = int((b[i, 1] * H - t * (3 + 7 * b[i, 2])) % H)
        v = (0.25 + 0.5 * b[i, 3])
        if 0 <= px < W and 0 <= py < H:
            img[py, px] += np.array([0.10, 0.12, 0.13], np.float32) * v
    return img


def grime(img, t):
    """Manchas de humedad y desconchones: da 'casa vieja' y rompe el plano liso."""
    rng = np.random.default_rng(9)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    for i in range(14):
        cx = rng.integers(-40, W + 40); cy = rng.integers(-40, H + 40)
        rx = rng.integers(20, 85); ry = rng.integers(28, 110)
        v = rng.uniform(0.18, 0.55)
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        img *= (1.0 - v * np.clip(1.0 - d, 0, 1) ** 2.4)[..., None]
    return img


# ------------------------------------------------------------------ render
def render_scene(t):
    shot = shot_of(t)
    cam = cam_at(t)
    img = np.zeros((H, W, 3), np.float32) + BLACK

    if shot == 1:
        V, F, C = corridor_parts(0.0)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((buf.sum(2) > 0.001)[..., None], buf, img)
        # rendija de luz bajo la puerta (la fuente de todo)
        sx, sy, z = cam.project(np.array([[0.0, 0.05, Z_END + 0.16]], np.float32))
        if z[0] > 0:
            img = bleed(img, float(sx[0]), float(sy[0]), 1.0)
            img = halo(img, float(sx[0]), float(sy[0]), 42.0, COLD, 0.22)
        img = grime(img, t); img = motes(img, t, 30, 5)
        img *= 0.95

    elif shot == 2:
        V, F, C = corridor_parts(0.0)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((buf.sum(2) > 0.001)[..., None], buf, img)
        # banda de luz frio en el suelo, muy cerca
        yy = np.arange(H, dtype=np.float32)[:, None]
        band = np.exp(-((yy - H * 0.66) / (H * 0.028)) ** 2)
        drift = 0.85 + 0.15 * np.sin(np.arange(W, dtype=np.float32)[None, :] / 90.0 + t * 0.6)
        img = img + (band * drift)[..., None] * COLD * 0.85
        img = grime(img, t)
        img *= 0.85

    elif shot == 3:
        V, F, C = corridor_parts(0.0)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((buf.sum(2) > 0.001)[..., None], buf, img)
        # unica fuente: la rendija de la puerta, con parpadeo organico
        bl = flicker(t, 2.3)
        sx2, sy2, z2 = cam.project(np.array([[0.0, 0.05, Z_END + 0.16]], np.float32))
        if z2[0] > 0:
            img = bleed(img, float(sx2[0]), float(sy2[0]), 1.15 * bl)
            img = halo(img, float(sx2[0]), float(sy2[0]), 40.0, COLD, 0.26 * bl)
        # reflejo debil del pasillo en el suelo
        yy = np.arange(H, dtype=np.float32)[:, None]
        refl = np.exp(-((yy - H * 0.70) / (H * 0.12)) ** 2)
        img = img + refl[..., None] * np.array([0.030, 0.042, 0.050], np.float32)
                # caida de luz: el primer plano se apaga, el fondo tiene la unica fuente
        yy = np.arange(H, dtype=np.float32)[:, None]
        fade = np.clip((yy - H * 0.35) / (H * 0.65), 0, 1) ** 1.2
        img *= (1.0 - 0.45 * fade)[..., None]
        img = grime(img, t); img = motes(img, t, 40, 7)
        img *= 0.92

    elif shot == 4:
        V, F, C = corridor_parts(0.0)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((buf.sum(2) > 0.001)[..., None], buf, img)
        Vl, Fl, Cl = lock_parts()
        bl_, _ = E.raster(Vl, Fl, Cl, cam, LIGHT)
        img = np.where((bl_.sum(2) > 0.001)[..., None], bl_, img)
        # la llave gira a partir de 34.2 s
        rot = float(E.ease(0.0, 1.05, np.clip((t - 34.2) / 2.2, 0, 1)))
        Vk, Fk, Ck = key_parts(rot)
        bk, _ = E.raster(Vk, Fk, Ck, cam, LIGHT)
        img = np.where((bk.sum(2) > 0.001)[..., None], bk, img)
        sx, sy, z = cam.project(np.array([[DOOR_W * 0.30, 1.02, Z_END + 0.19]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 120.0, COLD, 0.10)
        img = grime(img, t)
        img *= 0.55

    elif shot == 5:
        op = float(E.ease(0.0, 0.55, np.clip((t - 41.0) / 4.5, 0, 1)))
        V, F, C = corridor_parts(op)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((buf.sum(2) > 0.001)[..., None], buf, img)
        # la luz del hueco crece con la apertura
        sx, sy, z = cam.project(np.array([[0.0, 0.55, Z_END + 0.16]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 90.0 + 150 * op, COLD, 0.16 + 0.55 * op)
        img = grime(img, t); img = motes(img, t, 30, 13)
        img *= 0.92

    else:
        V, F, C = corridor_parts(0.98)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((buf.sum(2) > 0.001)[..., None], buf, img)
        # la silueta aparece despacio desde 51.5 s
        vis = float(E.ease(0.0, 1.0, np.clip((t - 51.5) / 5.0, 0, 1)))
        fg = figure_parts(t, visible=max(vis, 0.05))
        if fg is not None:
            fb, _ = E.raster(*fg, cam, LIGHT, light2=RIM[0], col2=RIM[1] * max(vis, 0.05))
            img = np.where((fb.sum(2) > 0.001)[..., None], fb, img)
        # luz fria del hueco por detras de la silueta
        sx, sy, z = cam.project(np.array([[0.0, 1.45, Z_END - 0.25]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 120.0, COLD, 0.14)
        # OJOS: solo los ultimos 3 s
        if t > 57.0 and shot == 6:
            v = float(E.ease(0.0, 1.0, np.clip((t - 57.0) / 0.8, 0, 1)))
            for off in (-0.058, 0.058):
                ex, ey, ez = cam.project(np.array([[off, 1.875, Z_END - 0.35]], np.float32))
                if ez[0] > 0:
                    img = halo(img, float(ex[0]), float(ey[0]), 11.0, EYE, 0.85 * v)
                    img = halo(img, float(ex[0]), float(ey[0]), 3.4, EYE, 1.5 * v)
        img = grime(img, t)
        img *= 0.88
    return img


# ------------------------------------------------------------------ HUD
_cache = {}
def font(size, bold=True):
    k = (size, bold)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _cache[k]


NARR = [
    (1.10, 10.74, "A las tres y treinta y tres de la madrugada, la casa hace siempre el mismo ruido. Tú lo llamas la madera. Llevas dos años llamándolo así."),
    (12.40, 16.36, "Pero esta noche, el ruido no viene del suelo."),
    (19.40, 27.40, "Viene del pasillo. Y el pasillo lleva a la puerta del fondo, la que tú cerraste con llave hace dos años."),
    (31.00, 38.32, "La llave está en tu mesilla. Y ahora mismo, alguien acaba de girarla desde el otro lado."),
]


def cells(t):
    for (a, b, text) in NARR:
        if a <= t < b:
            words = text.split()
            total = sum(len(w) + 1 for w in words)
            out, acc = [], a
            for w in words:
                dur = (b - a) * (len(w) + 1) / total
                out.append((w, acc, acc + dur))
                acc += dur
            return out
    return []


def hud(img8, t):
    im = Image.fromarray(img8).convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")

    if t < 5.6:
        a = int(255 * float(E.ease(1.0, 0.0, np.clip((t - 4.0) / 1.6, 0, 1))))
        d.text((W // 2, int(H * 0.40)), "LA PUERTA", font=font(44), fill=(236, 234, 230, a),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0, int(a * 0.85)))
        d.text((W // 2, int(H * 0.40) + 46), "DEL FONDO", font=font(44), fill=(186, 58, 52, a),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0, int(a * 0.85)))
        d.text((W // 2, int(H * 0.40) + 96), "3:33 AM", font=font(19, False), fill=(206, 208, 212, a),
               anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(a * 0.7)))

    ws = cells(t)
    if ws:
        cur = [(w, a) for (w, a, b) in ws if t >= a][-8:]
        f_sub = font(26)
        line1, line2 = [], []
        for (w, a) in cur:
            if len(" ".join([x[0] for x in line1] + [w])) > 19 and not line2:
                line2.append((w, a))
            elif line2:
                line2.append((w, a))
            else:
                line1.append((w, a))

        def put(items, cy):
            txt = [x[0] for x in items]
            sp = d.textlength(" ", font=f_sub)
            total = sum(d.textlength(s, font=f_sub) for s in txt) + sp * (len(txt) - 1)
            x = W / 2 - total / 2
            for (s, (w, a)) in zip(txt, items):
                age = t - a
                al = int(242 * min(1.0, age / 0.06))
                col = (238, 234, 228, al) if age > 0.42 else (232, 86, 76, al)
                d.text((x, cy), s, font=f_sub, fill=col, anchor="lm",
                       stroke_width=4, stroke_fill=(0, 0, 0, int(al * 0.95)))
                x += d.textlength(s, font=f_sub) + sp

        base = H - int(H * 0.155)
        if line2:
            put(line1, base - 32); put(line2, base)
        else:
            put(line1, base)

    if t >= 54.6:
        a = float(np.clip((t - 54.6) / 1.0, 0, 1))
        im = Image.alpha_composite(im, Image.new("RGBA", (W, H), (0, 0, 0, int(190 * a))))
        d = ImageDraw.Draw(im, "RGBA")
        al = int(255 * a)
        y = int(H * 0.28)
        d.text((W // 2, y), "¿QUÉ HACES?", font=font(36), fill=(236, 234, 230, al), anchor="mm",
               stroke_width=4, stroke_fill=(0, 0, 0, int(200 * a)))
        d.text((W // 2, y + 36), "hay alguien al otro lado", font=font(17, False), fill=(186, 58, 52, al),
               anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(180 * a)))

        opts = (("A", "ABRES LA PUERTA", (210, 66, 58), (14, 4, 4), True),
                ("B", "TE QUEDAS QUIETO", (104, 186, 202), (6, 14, 16), False))
        pulse = 0.5 + 0.5 * np.sin(t * 3.2)
        for i, (lab, txt, col, txtc, hi) in enumerate(opts):
            cy = int(H * 0.44) + i * int(H * 0.072)
            x0, x1 = 30, W - 30
            fa = int((72 + 58 * (pulse if hi else 0.18)) * a)
            d.rounded_rectangle([x0, cy - 25, x1, cy + 25], radius=11,
                                fill=(col[0], col[1], col[2], fa),
                                outline=(col[0], col[1], col[2], int(238 * a)), width=2)
            d.text((x0 + 18, cy), lab, font=font(29), fill=txtc + (al,), anchor="lm")
            d.text((x0 + 54, cy), txt, font=font(18), fill=(246, 246, 242, al), anchor="lm",
                   stroke_width=2, stroke_fill=(0, 0, 0, int(170 * a)))

        d.text((W // 2, int(H * 0.715)), "COMENTA A o B", font=font(25), fill=(236, 234, 230, al),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0, int(200 * a)))
        d.text((W // 2, int(H * 0.715) + 32), "el capítulo 2 lo escribe el voto", font=font(15, False),
               fill=(172, 176, 184, int(al * 0.95)), anchor="mm", stroke_width=2,
               stroke_fill=(0, 0, 0, int(150 * a)))
    return np.array(im.convert("RGB"))


def render_frame(t):
    img = render_scene(t)
    img = E.grade(img, contrast=1.14, sat=0.86, lift=(0.003, 0.004, 0.008), gain=(1.03, 1.00, 0.96))
    img = E.vignette(img, 0.40)
    img = E.grain(img, seed=int(t * FPS) + 101, amount=0.010)
    return hud(E.srgb(img), t)


if __name__ == "__main__":
    import sys, os, time
    os.makedirs("stills", exist_ok=True)
    ts = sys.argv[1:] or ["3.0", "9.0", "15.0", "24.0", "34.0", "43.0", "50.0", "58.5"]
    for s in ts:
        f = float(s); a = time.time()
        Image.fromarray(render_frame(f)).save(f"stills/t_{f:05.2f}.png")
        print(f"ok {f}  {1000*(time.time()-a):.0f} ms")
