"""
"El último faro" — Capítulo 1
Escena dirigida por código. Cada función recibe t y devuelve la imagen.
Determinista: mismo t -> mismo pixel.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import engine as E

W, H = 720, 1280
FPS = 24
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ------------------------------------------------------------------ paleta
AMBER = np.array([1.00, 0.62, 0.22], np.float32)
DEEP = np.array([0.020, 0.035, 0.060], np.float32)
TEAL = np.array([0.05, 0.13, 0.20], np.float32)
STONE = np.array([0.22, 0.24, 0.27], np.float32)
WHITE = np.array([0.86, 0.87, 0.84], np.float32)
RED = np.array([0.55, 0.13, 0.11], np.float32)
GLASS = np.array([1.00, 0.86, 0.52], np.float32)

# ------------------------------------------------------------------ geometria
def assemble(parts):
    Vs, Fs, Cs, off = [], [], [], 0
    for (V, F), c in parts:
        Vs.append(V); Fs.append(F + off)
        Cs.append(np.tile(np.asarray(c, np.float32), (len(F), 1)))
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)

def cone(r0, r1, y0, y1, seg=24, center=(0, 0, 0)):
    return E.lathe([(r0, y0), (r1, y1)], seg=seg, center=center)

def rock_part(seed=5):
    """Roca chunk: anillos con radio irregular por angulo."""
    hg = [-7.5, -5.4, -3.4, -1.9, -0.9, 0.0, 0.30]
    rd = [1.2, 4.0, 5.6, 5.4, 4.7, 4.2, 3.1]
    seg = 13
    rng = np.random.default_rng(seed)
    jit = rng.uniform(0.72, 1.30, (len(hg), seg)).astype(np.float32)
    ang = np.linspace(0, 2*np.pi, seg, endpoint=False, dtype=np.float32)
    V = np.zeros((len(hg)*seg, 3), np.float32)
    for i, (h, r) in enumerate(zip(hg, rd)):
        rr = (r * jit[i]).astype(np.float32)
        V[i*seg:(i+1)*seg] = np.stack([rr*np.cos(ang), np.full(seg, h, np.float32), rr*np.sin(ang)], 1)
    F = []
    for i in range(len(hg)-1):
        for j in range(seg):
            a = i*seg+j; b = i*seg+(j+1) % seg
            F.append([a, b, b+seg]); F.append([a, b+seg, a+seg])
    return V, np.array(F, np.int32)

def foam_ring(y=0.05, r=5.0, seg=44):
    V, F = E.lathe([(r*0.86, y), (r, y), (r*1.22, y-0.12)], seg=seg)
    return V, F

def lighthouse_parts(t):
    parts = []
    # roca base irregular + espuma en la linea de agua
    parts.append((rock_part(5), STONE * 0.34))
    # torre: con bandas
    bands = [(3.00, 0.0), (2.86, 2.4), (2.62, 4.8), (2.38, 7.2), (2.15, 9.6),
             (1.96, 11.4), (1.88, 13.0), (1.84, 14.2)]
    for i in range(len(bands) - 1):
        c = WHITE * (0.92 if (i % 3) == 1 else 1.0)
        if (i % 3) == 1:
            c = RED
        parts.append((cone(bands[i][0], bands[i+1][0], bands[i][1], bands[i+1][1], seg=22), c))
    # galeria
    parts.append((E.lathe([(1.78, 19.0), (2.35, 19.2), (2.35, 19.7), (1.70, 19.8)], seg=22), STONE * 0.9))
    # linterna (vidrio emisivo)
    parts.append((E.lathe([(1.62, 19.8), (1.58, 21.9)], seg=18), GLASS))
    # cúpula
    parts.append((E.lathe([(1.72, 21.9), (1.55, 22.6), (1.05, 23.4), (0.30, 23.9), (0.0, 24.05)], seg=18), RED * 0.8))
    return assemble(parts)

LAMP_POS = np.array([0.0, 15.95, 0.0], np.float32)
LAMP_RY = 0.0

def boat_parts(t, pos, ry):
    """Barco low-poly: casco, palo, vela, luz."""
    parts = []
    V, F = E.box(0, 0.55, 0, 5.0, 0.75, 1.5)
    # afinar proa: mover vertice 1 y 5
    V[1] = [2.9, 0.30, 0.0]; V[5] = [2.9, 0.30, 0.0]
    parts.append(((V, F), np.array([0.10, 0.11, 0.13], np.float32)))
    parts.append((E.box(-1.6, 1.30, 0, 1.6, 0.62, 1.2), np.array([0.08, 0.09, 0.11], np.float32)))
    parts.append((E.box(0.2, 3.30, 0, 0.13, 4.60, 0.13), np.array([0.12, 0.12, 0.14], np.float32)))
    # vela triangular
    Vs = np.array([[0.26, 5.40, 0.0], [0.26, 1.60, 0.0], [2.05, 1.70, 0.0]], np.float32)
    Fs = np.array([[0, 1, 2]], np.int32)
    parts.append(((Vs, Fs), np.array([0.30, 0.31, 0.33], np.float32)))
    # luz de cubierta
    parts.append((E.sphere(0.2, 1.62, 0.0, 0.10, seg=8, rings=6), AMBER * 1.6))
    M = E.rot_y(ry)
    out = []
    for (V, F), c in parts:
        out.append(((V @ M.T + np.asarray(pos, np.float32), F), c))
    return assemble(out)

def keeper_parts(t, tremble=1.0):
    """El farero. Cajas + esferas. El brazo tiembla."""
    parts = []
    # piernas
    parts.append((E.box(-0.17, 0.42, 0, 0.20, 0.86, 0.22), np.array([0.07, 0.08, 0.10], np.float32)))
    parts.append((E.box(0.17, 0.42, 0, 0.20, 0.86, 0.22), np.array([0.07, 0.08, 0.10], np.float32)))
    # gabardina
    parts.append((E.lathe([(0.36, 0.80), (0.44, 1.28), (0.42, 1.60), (0.31, 1.76)], seg=16), np.array([0.15, 0.19, 0.21], np.float32)))
    # cuello + cabeza
    parts.append((E.box(0, 1.74, 0, 0.15, 0.12, 0.15), np.array([0.26, 0.22, 0.19], np.float32)))
    parts.append((E.sphere(0, 1.90, 0, 0.165, seg=16, rings=12, sy=1.10, sz=0.95), np.array([0.36, 0.30, 0.25], np.float32)))
    # ojos (mirando al mar = +Z)
    for sx_ in (-0.062, 0.062):
        parts.append((E.sphere(sx_, 1.925, 0.145, 0.030, seg=8, rings=6), np.array([0.045, 0.040, 0.038], np.float32)))
    # mostacho
    parts.append((E.box(0, 1.845, 0.150, 0.115, 0.032, 0.045), np.array([0.42, 0.40, 0.38], np.float32)))
    # gorro de marino
    parts.append((E.lathe([(0.170, 2.075), (0.176, 2.115), (0.105, 2.165), (0.0, 2.195)], seg=14), np.array([0.070, 0.080, 0.095], np.float32)))
    parts.append((E.box(0, 2.055, 0.030, 0.285, 0.024, 0.245), np.array([0.050, 0.060, 0.075], np.float32)))
    # brazo que tiembla (hacia la lanterna)
    shake = 0.045 * tremble * np.sin(t * 34.0) + 0.02 * tremble * np.sin(t * 61.0)
    ang = -0.85 + shake * 3.0
    V, F = E.box(0, 0, 0, 0.46, 0.13, 0.13)
    V = V + np.array([0.23, 0.0, 0.0], np.float32)
    R = E.rot_y(0.0)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]], np.float32)
    V = V @ (Rz @ R).T + np.array([0.24, 1.50, 0.06], np.float32)
    parts.append(((V, F), np.array([0.15, 0.19, 0.21], np.float32)))
    # LANTERNA
    lx = 0.24 + 0.50 * np.cos(ang) + shake
    ly = 1.50 + 0.50 * np.sin(ang) + shake * 0.5
    parts.append((E.sphere(lx, ly, 0.06, 0.095, seg=12, rings=8), AMBER * 2.1))
    parts.append((E.box(lx, ly - 0.15, 0.06, 0.16, 0.06, 0.16), np.array([0.18, 0.16, 0.13], np.float32)))
    return assemble(parts)

# ------------------------------------------------------------------ cielo / mar
def sky_sea(cam, t, moon_x=0.34):
    """Devuelve (img float32, horizon_y, moon_px)."""
    img = np.zeros((H, W, 3), np.float32)

    # horizonte real: proyectar un punto lejano a la altura de la camara
    fwd = cam.R[2]
    far = cam.pos + fwd * 9000.0
    far[1] = cam.pos[1]
    sx, sy, z = cam.project(far[None, :])
    hy = float(np.clip(sy[0], -200, H + 200)) if z[0] > 0 else H // 2

    # ---- cielo
    top = np.array([0.012, 0.020, 0.045], np.float32)
    mid = np.array([0.055, 0.085, 0.140], np.float32)
    near = np.array([0.130, 0.170, 0.215], np.float32)
    ys = np.arange(H, dtype=np.float32)[:, None]
    k = np.clip(ys / max(hy, 1.0), 0, 1)
    sky = np.where(k < 0.62,
                   top[None, :] + (mid - top)[None, :] * (k / 0.62),
                   mid[None, :] + (near - mid)[None, :] * ((k - 0.62) / 0.38))
    img[:] = sky[:, None, :]

    # estrellas
    rng = np.random.default_rng(7)
    n = 130
    sxr = rng.integers(0, W, n); syr = (rng.random(n) ** 1.7 * max(hy, 10)).astype(int)
    br = (0.25 + 0.75 * rng.random(n)).astype(np.float32)
    tw = 0.72 + 0.28 * np.sin(t * 2.1 + rng.random(n) * 30)
    for i in range(n):
        v = br[i] * tw[i]
        img[min(syr[i], H-1), sxr[i]] += np.array([0.85, 0.90, 1.0], np.float32) * v * 0.9

    # luna
    mx = int(W * moon_x); my = int(max(hy * 0.30, 60))
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    img += np.exp(-(d / 130.0) ** 2)[..., None] * np.array([0.16, 0.19, 0.26], np.float32)
    disc = E.smoothstep(30.0, 26.0, d)
    img += disc[..., None] * np.array([0.92, 0.94, 0.88], np.float32) * 0.85

    # ---- mar
    if hy < H:
        y0 = int(max(hy, 0))
        k2 = np.clip((np.arange(y0, H, dtype=np.float32)[:, None] - hy) / max(H - hy, 1), 0, 1)
        horizonte = np.array([0.135, 0.175, 0.210], np.float32)
        fondo = np.array([0.012, 0.024, 0.040], np.float32)
        sea = horizonte * (1 - k2 ** 0.55) + fondo * (k2 ** 0.55)
        img[y0:] = sea[:, None, :] if sea.ndim == 2 else sea
        img[y0:] = (horizonte[None, None, :] * (1 - k2[..., None] ** 0.55)
                    + fondo[None, None, :] * (k2[..., None] ** 0.55))

        # olas: lineas horizontales con modulacion + reflejo de luna
        rows = np.arange(y0, H, dtype=np.float32)
        depth = (rows - hy) / max(H - hy, 1)
        for i, r in enumerate(range(y0, H, 3)):
            dpt = depth[i * 1] if i * 1 < len(depth) else 0.5
            amp = 0.35 + 2.4 * dpt
            phase = t * (0.55 + 1.7 * dpt)
            xs = np.arange(W, dtype=np.float32)
            wave = np.sin(xs / max(amp, 0.6) * 0.55 + phase) * np.cos(xs / max(amp, 0.6) * 0.21 - phase * 0.6)
            inst = E.smoothstep(0.55, 0.98, wave)
            glit = np.exp(-((xs - mx) / (34 + 120 * dpt)) ** 2)
            inten = (0.030 + 0.075 * dpt) * (0.35 + 0.9 * glit)
            img[r] += inst[:, None] * inten[:, None] * np.array([0.42, 0.52, 0.62], np.float32)[None, :]

        # linea de agua brillante
        for off, v in ((0, 0.20), (1, 0.10), (2, 0.05)):
            rr = int(hy) + off
            if 0 <= rr < H:
                img[rr] += np.array([0.10, 0.14, 0.17], np.float32) * v * 3.0
    return img, hy, (mx, my)

def draw_beam(img, cam, t, strength=1.0):
    """Haz del faro, aditivo en pantalla. Barrido lento."""
    sx, sy, z = cam.project(LAMP_POS[None, :])
    if z[0] <= 0:
        return img
    px, py = float(sx[0]), float(sy[0])
    if not (-600 < px < W + 600 and -600 < py < H + 600):
        return img
    ang = 0.16 + 0.42 * np.sin(t * 0.32)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    dx, dy = xx - px, yy - py
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    a = np.arctan2(dy, dx)
    def adist(target):
        df = np.mod(a - target, 2 * np.pi)
        return np.minimum(df, 2 * np.pi - df)
    ad = np.minimum(adist(ang), adist(-ang))       # haz + reflejo
    width = 0.055 + 0.120 * np.clip(r / 760.0, 0, 1)
    cone = E.smoothstep(width, 0.0, ad) ** 1.4
    fall = (0.35 + 0.65 * np.exp(-(r / 780.0) ** 2.0)) * E.smoothstep(10.0, 55.0, r)
    refl = np.where(dy > 0, 0.55, 1.0)             # el reflejo, mas tenue
    return img + (cone * fall * refl * strength)[..., None] * AMBER * 0.62

# ------------------------------------------------------------------ escenas
def cam_at(shot, t):
    if shot == 1:   # establecimiento: plano general del faro
        p = E.ease(0.0, 1.0, (t - 0.0) / 8.8)
        pos = np.array([22.0 - 4.2 * p, 3.2 + 0.9 * p, 44.0 - 6.0 * p], np.float32)
        tgt = np.array([-0.6, 10.6 + 0.7 * p, 0.0], np.float32)
        return E.Camera(pos, tgt, fov=48, W=W, H=H)
    if shot == 2:   # el barco
        p = E.ease(0.0, 1.0, (t - 8.8) / 5.6)
        pos = np.array([13.0 + 1.2 * p, 3.1, 20.0 - 1.0 * p], np.float32)
        tgt = np.array([8.0 - 1.4 * p, 2.6, 2.0], np.float32)
        return E.Camera(pos, tgt, fov=44, W=W, H=H)
    if shot == 3:   # el farero
        p = E.ease(0.0, 1.0, (t - 14.4) / 5.6)
        pos = np.array([2.55 - 0.55 * p, 1.92, 3.55 - 0.35 * p], np.float32)
        tgt = np.array([0.08, 1.62, 0.0], np.float32)
        return E.Camera(pos, tgt, fov=35, W=W, H=H)
    if shot == 4:   # bajo el agua
        p = E.ease(0.0, 1.0, (t - 20.0) / 7.0)
        pos = np.array([2.4 - 0.8 * p, 1.1, 7.5 - 1.6 * p], np.float32)
        tgt = np.array([0.0, 0.9, 0.0], np.float32)
        return E.Camera(pos, tgt, fov=40, W=W, H=H)
    # card final: congelado con leve deriva
    p = E.ease(0.0, 1.0, (t - 27.0) / 3.5)
    pos = np.array([2.55 - 0.30 * p, 1.92, 3.55 - 0.20 * p], np.float32)
    tgt = np.array([0.08, 1.62, 0.0], np.float32)
    return E.Camera(pos, tgt, fov=35, W=W, H=H)

def shot_of(t):
    if t < 8.8: return 1
    if t < 14.4: return 2
    if t < 20.0: return 3
    if t < 27.0: return 4
    return 5

LIGHT = E.normalize(np.array([-0.42, 0.62, 0.66], np.float32))

def render_scene(t):
    shot = shot_of(t)
    cam = cam_at(shot, t)
    img, hy, moon = sky_sea(cam, t)

    if shot in (1, 2):
        # 1) haz detras del faro (la luz sale hacia el mar)
        img = draw_beam(img, cam, t, 1.0 if shot == 1 else 0.8)
        # 2) faro por encima
        V, F, C = lighthouse_parts(t)
        buf, _ = E.raster(V, F, C, cam, LIGHT)
        mask = (buf.sum(2) > 0.001)[..., None]
        img = np.where(mask, buf, img)
        # barco
        if shot == 2:
            p = E.ease(0, 1, (t - 8.8) / 5.6)
            by = np.sin(t * 0.9) * 0.055
            Vb, Fb, Cb = boat_parts(t, (8.2 - 1.6 * p, 0.42 + by, 1.6), -0.55 + 0.10 * np.sin(t * 0.6))
            bb, _ = E.raster(Vb, Fb, Cb, cam, LIGHT)
            bm = (bb.sum(2) > 0.001)[..., None]
            img = np.where(bm, bb, img)
            # destello de la luz del barco
            sx, sy, z = cam.project(np.array([[8.2 - 1.6 * p + 0.2, 1.62 + by, 1.6]], np.float32))
            if z[0] > 0:
                img = glow(img, float(sx[0]), float(sy[0]), 26.0, AMBER * 1.9)
        # la linterna del faro: nucleo caliente + halo contenido
        sx, sy, z = cam.project(LAMP_POS[None, :])
        if z[0] > 0:
            gx, gy = float(sx[0]), float(sy[0])
            img = glow(img, gx, gy, 58.0, GLASS * 0.55)
            img = glow(img, gx, gy, 21.0, GLASS * 0.95)
            img = glow(img, gx, gy, 7.0, np.array([1.0, 0.98, 0.90], np.float32) * 1.5)
        # inmersion: lo que queda bajo la linea de agua se tiñe y oscurece
        # espuma suave alrededor de la base del faro
        sx0, sy0, z0 = cam.project(np.array([[0.0, 0.2, 0.0]], np.float32))
        if z0[0] > 0:
            img = ellipse_foam(img, float(sx0[0]), float(sy0[0]), 150.0, 26.0, t)
        img = submerge(img, hy, t)
        # niebla baja
        img = fog(img, hy, t)

    elif shot in (3, 5):
        trem = 1.0 if shot == 3 else 0.35
        V, F, C = keeper_parts(t, tremble=trem)
        V = V + np.array([0.0, 0.0, 0.0], np.float32)
        # suelo / muelle
        gV, gF = E.disc(0.0, 0.0, 0.0, 2.4, seg=34)
        gc = np.tile(np.array([0.17, 0.18, 0.20], np.float32), (len(gF), 1))
        allV = np.vstack([V, gV]); allF = np.vstack([F, gF + len(V)]); allC = np.vstack([C, gc])
        LW = E.normalize(np.array([0.75, 0.30, 0.45], np.float32))   # luz calida de la lanterna
        buf, _ = E.raster(allV, allF, allC, cam, LIGHT, light2=LW,
                          col2=np.array([0.42, 0.26, 0.12], np.float32))
        mask = (buf.sum(2) > 0.001)[..., None]
        img = np.where(mask, buf, img)
        # faro desenfocado al fondo
        Vl, Fl, Cl = lighthouse_parts(t)
        Vb = (Vl @ E.rot_y(0.75).T + np.array([-13.0, -2.0, -46.0], np.float32))
        bl, _ = E.raster(Vb, Fl, Cl, cam, LIGHT)
        blm = (bl.sum(2) > 0.001)[..., None]
        bg = np.array(img)
        bg = np.where(blm, bl * 0.72, bg * 0.72 + np.array([0.004, 0.008, 0.014], np.float32))
        img = bg
        sx, sy, z = cam.project(LAMP_POS[None, :] + np.array([-13.0, -2.0, -46.0], np.float32))
        if z[0] > 0:
            img = glow(img, float(sx[0]), float(sy[0]), 34.0, GLASS * 0.95)
        # la lanterna del farero (luz principal del plano)
        lx = 0.24 + 0.50 * np.cos(-0.85) + 0.045 * trem * np.sin(t * 34.0)
        ly = 1.50 + 0.50 * np.sin(-0.85)
        sx2, sy2, z2 = cam.project(np.array([[lx, ly, 0.06]], np.float32))
        if z2[0] > 0:
            img = glow(img, float(sx2[0]), float(sy2[0]), 32.0, AMBER * 0.85)
            img += warm_falloff(img, float(sx2[0]), float(sy2[0]), 330.0) * 0.75

    else:  # bajo el agua
        img = water(img, t)
        # silueta de algo enorme que sube
        rise = float(E.ease(-2.6, -0.15, np.clip((t - 20.4) / 6.2, 0, 1)))
        Vm, Fm, Cm = creature_parts(t, rise)
        mb, _ = E.raster(Vm, Fm, Cm, cam, LIGHT)
        mm = (mb.sum(2) > 0.001)[..., None]
        img = np.where(mm, mb, img)
        # ojos: rendijas que se abren
        open_ = float(E.ease(0.0, 1.0, np.clip((t - 22.6) / 1.6, 0, 1)))
        blink = 1.0 - 0.85 * float(np.exp(-((t - 25.9) / 0.28) ** 2))
        vis = max(open_ * blink, 0.0)
        if vis > 0.02:
            for off in (-0.40, 0.40):
                p = np.array([off, 0.92 + rise * 0.55, -0.15], np.float32)
                sx, sy, z = cam.project(p[None, :])
                if z[0] > 0:
                    gx, gy = float(sx[0]), float(sy[0])
                    img = glow(img, gx, gy, 30.0, np.array([0.28, 0.62, 0.52], np.float32) * (0.55 * vis))
                    img = glow(img, gx, gy, 9.0, np.array([0.70, 1.00, 0.86], np.float32) * (1.15 * vis))
                    img = slit(img, gx, gy, 26.0, 3.2 * max(vis, 0.25),
                               np.array([0.85, 1.00, 0.90], np.float32) * (1.35 * vis))
    return img

def creature_parts(t, rise):
    """Masa irregular y oscura: apenas se distingue del agua."""
    parts = []
    parts.append((E.sphere(0.0, rise - 0.15, -2.2, 1.85, seg=20, rings=14, sy=0.62, sz=0.95),
                  np.array([0.006, 0.014, 0.017], np.float32)))
    for (dx, dy, dz, r, sy_) in ((-2.25, -1.05, -2.6, 1.35, 0.55),
                                 (2.25, -1.05, -2.6, 1.35, 0.55),
                                 (-0.9, 0.55, -2.9, 1.05, 0.48),
                                 (1.0, 0.62, -2.9, 1.15, 0.50),
                                 (0.0, -2.1, -2.4, 2.2, 0.42)):
        parts.append((E.sphere(dx, rise + dy, dz, r, seg=16, rings=11, sy=sy_),
                      np.array([0.005, 0.011, 0.014], np.float32)))
    return assemble(parts)

# ------------------------------------------------------------------ efectos
def glow(img, cx, cy, sigma, color):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return img + np.exp(-d2 / (2 * sigma * sigma))[..., None] * color

def warm_falloff(img, cx, cy, radius):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    return (np.clip(1.0 - d, 0, 1) ** 2)[..., None] * AMBER * 0.30

def slit(img, cx, cy, half_w, half_h, color):
    """Rendija horizontal (pupila de algo que no es humano)."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = ((xx - cx) / half_w) ** 2 + ((yy - cy) / max(half_h, 0.8)) ** 2
    m = np.clip(1.4 - d, 0, 1) ** 1.6
    return img + m[..., None] * color

def ellipse_foam(img, cx, cy, rx, ry, t):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    ring = np.exp(-((d - 1.0) / 0.16) ** 2) * (0.7 + 0.3 * np.sin(xx / 26.0 + t * 2.2))
    return img + (ring * 0.16)[..., None] * np.array([0.55, 0.66, 0.72], np.float32)

def submerge(img, hy, t):
    """Lo dibujado por debajo del horizonte pasa a estar bajo el agua."""
    y0 = int(max(hy, 0))
    if y0 >= H:
        return img
    rows = np.arange(y0, H, dtype=np.float32)[:, None]
    k = np.clip((rows - hy) / max(H - hy, 1.0), 0, 1) ** 0.55
    water = np.array([0.012, 0.030, 0.048], np.float32)[None, None, :]
    dim = (1.0 - 0.55 * k)[..., None]
    out = img.copy()
    out[y0:] = (img[y0:] * dim + water * (0.55 * k)[..., None])
    return out

def fog(img, hy, t):
    m = np.zeros((H, W), np.float32)
    yy = np.arange(H, dtype=np.float32)[:, None]
    band = np.exp(-((yy - hy) / (H * 0.055)) ** 2)
    drift = 0.75 + 0.25 * np.sin(np.arange(W, dtype=np.float32)[None, :] / 160.0 + t * 0.5)
    return img + (band * drift)[..., None] * np.array([0.075, 0.090, 0.105], np.float32)

def water(img, t):
    """Bajo el agua: gradiente + causticas + particulas. Nada del cielo."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    k = np.clip(yy / H, 0, 1)
    top = np.array([0.016, 0.062, 0.078], np.float32)
    bot = np.array([0.002, 0.010, 0.018], np.float32)
    img = top[None, None, :] * (1 - k[..., None] ** 1.3) + bot[None, None, :] * (k[..., None] ** 1.3)
    rays = (np.sin(xx / 96.0 + t * 0.7) * np.cos(yy / 260.0 - t * 0.4))
    shaft = np.clip(rays, 0, 1) ** 5 * np.exp(-k * 1.6)
    img = img + shaft[..., None] * np.array([0.05, 0.13, 0.13], np.float32)
    rng = np.random.default_rng(3)
    for i in range(60):
        px = int(rng.integers(0, W)); py = int(rng.integers(0, H))
        rad = int(rng.integers(1, 3))
        drift = int(6 * np.sin(t * 0.6 + i))
        img[max(0, py-rad):py+rad, max(0, (px+drift) % W-rad):(px+drift) % W+rad] += (
            np.array([0.07, 0.15, 0.16], np.float32) * 0.45)
    return img

# ------------------------------------------------------------------ HUD
_cache = {}
def font(size, bold=True):
    k = (size, bold)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _cache[k]

NARR = [
    (0.6, 8.8, "Nadie en el pueblo ha vuelto a encender el faro. Dicen que la última vez, la luz llamó a algo que sigue ahí abajo."),
    (9.6, 13.68, "Pero esta noche hay un barco, y viene directo hacia las rocas."),
    (14.4, 19.16, "El viejo farero tiene la llave. Y la mano le tiembla."),
    (20.0, 27.04, "Enciende la luz, y que venga lo que tenga que venir. O deja que el barco se estrelle, y vive con eso."),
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

def draw_text_center(d, xy, s, f, fill, stroke=4, anchor="mm"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0, 235))

def hud(img, t, shot):
    """img uint8 (H,W,3) -> img con subtitulos y tarjetas."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")

    # ---- barra de progreso de serie (marca de identidad)
    ybar = H - int(H * 0.028)
    d.rectangle([0, ybar, W, ybar + 5], fill=(255, 255, 255, 26))
    p = np.clip(t / 30.5, 0, 1)
    d.rectangle([0, ybar, int(W * p), ybar + 5], fill=(255, 170, 60, 210))

    # ---- tags arriba
    f_small = font(21)
    d.text((28, 34), "PARTE 1", font=f_small, fill=(255, 190, 90, 240), stroke_width=3, stroke_fill=(0, 0, 0, 200))
    d.text((W - 28, 34), "EL ÚLTIMO FARO", font=font(22), fill=(210, 220, 235, 175), anchor="ra",
           stroke_width=3, stroke_fill=(0, 0, 0, 180))

    # ---- titulo de apertura
    if t < 3.6:
        a = E.ease(1.0, 0.0, np.clip((t - 2.4) / 1.2, 0, 1))
        al = int(255 * a)
        f1 = font(76)
        d.text((W // 2, H // 2 - 40), "EL ÚLTIMO", font=f1, fill=(255, 255, 255, al), anchor="mm",
               stroke_width=5, stroke_fill=(0, 0, 0, int(al * 0.75)))
        d.text((W // 2, H // 2 + 40), "FARO", font=f1, fill=(255, 178, 70, al), anchor="mm",
               stroke_width=5, stroke_fill=(0, 0, 0, int(al * 0.75)))
        d.text((W // 2, H // 2 + 118), "una historia en la que tú decides", font=font(26, False),
               fill=(235, 240, 245, int(al * 0.85)), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(al * 0.6)))

    # ---- subtitulos palabra a palabra
    ws = cells(t)
    if ws:
        cur = [(w, a) for (w, a, b) in ws if t >= a]
        cur = cur[-9:]
        f_sub = font(42)
        # construccion de lineas de max ~ 2 lineas
        line1, line2 = [], []
        for (w, a) in cur:
            if len(" ".join([x[0] for x in line1] + [w])) > 21 and len(line2) == 0:
                line2.append((w, a))
            elif len(line2):
                line2.append((w, a))
            else:
                line1.append((w, a))
        def put_line(items, cy):
            txt = [x[0] for x in items]
            widths = [d.textlength(s, font=f_sub) for s in txt]
            sp = d.textlength(" ", font=f_sub)
            total = sum(widths) + sp * (len(txt) - 1)
            x = W / 2 - total / 2
            for (s, (w, a)) in zip(txt, items):
                age = t - a
                pop = 1.0 if age > 0.10 else 0.72 + 0.28 * (age / 0.10)
                alpha = int(255 * min(1.0, age / 0.07))
                fill = (255, 214, 130, alpha) if age < 0.42 else (255, 255, 255, alpha)
                fsz = font(int(42 * pop))
                d.text((x, cy), s, font=fsz, fill=fill, anchor="lm",
                       stroke_width=6, stroke_fill=(0, 0, 0, int(alpha * 0.9)))
                x += d.textlength(s, font=f_sub) + sp
        base_y = H - int(H * 0.135)
        if line2:
            put_line(line1, base_y - 52)
            put_line(line2, base_y)
        else:
            put_line(line1, base_y)

    # ---- tarjeta A / B
    if t >= 26.6:
        a = np.clip((t - 26.6) / 0.9, 0, 1)
        # oscurecer
        ov = Image.new("RGBA", (W, H), (4, 6, 10, int(196 * a)))
        im.alpha_composite(ov) if im.mode == "RGBA" else im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))
        im = im.convert("RGBA") if im.mode != "RGBA" else im
        d = ImageDraw.Draw(im, "RGBA")
        al = int(255 * a)
        cy = int(H * 0.30)
        draw_text_center(d, (W // 2, cy), "¿QUÉ HACE?", font(64), (255, 255, 255, al))
        draw_text_center(d, (W // 2, cy + 62), "la mano le tiembla", font(30, False), (255, 190, 100, al), stroke=3)

        opt_a = "A · ENCIENDE LA LUZ"
        opt_b = "B · DEJA QUE SE ESTRELLE"
        yA, yB = int(H * 0.46), int(H * 0.60)
        # resaltar A con un pulso sutil
        pulse = 0.5 + 0.5 * np.sin(t * 3.0)
        box_h = 96
        for (lab, sub, y, colr, hi) in (
            ("A", "enciende la luz", yA, (255, 176, 64), True),
            ("B", "deja que se estrelle", yB, (150, 190, 220), False),
        ):
            x0, x1 = 62, W - 62
            alpha_box = int((60 + 55 * (pulse if hi else 0.25)) * a)
            d.rounded_rectangle([x0, y - box_h // 2, x1, y + box_h // 2], radius=20,
                                fill=(colr[0], colr[1], colr[2], alpha_box),
                                outline=(colr[0], colr[1], colr[2], int(230 * a)), width=3)
            d.text((x0 + 34, y), lab, font=font(54), fill=(18, 14, 10, al) if hi else (12, 16, 22, al),
                   anchor="lm", stroke_width=0 if hi else 3, stroke_fill=(240, 248, 255, al))
            d.text((x0 + 112, y), sub.upper(), font=font(30), fill=(255, 255, 255, al), anchor="lm",
                   stroke_width=3, stroke_fill=(0, 0, 0, int(160 * a)))

        # CTA
        yy = int(H * 0.72)
        d.text((W // 2, yy), "COMENTA  A  o  B", font=font(40), fill=(255, 255, 255, al), anchor="mm",
               stroke_width=5, stroke_fill=(0, 0, 0, int(180 * a)))
        d.text((W // 2, yy + 56), "el capítulo 2 lo escribe el comentario más votado", font=font(23, False),
               fill=(200, 210, 225, int(al * 0.9)), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(150 * a)))

    return np.array(im.convert("RGB"))

# ------------------------------------------------------------------ frame
def render_frame(t):
    shot = shot_of(t)
    img = render_scene(t)
    img = E.grade(img, contrast=1.12, sat=1.05)
    img = E.vignette(img, 0.40)
    img = E.grain(img, seed=int(t * FPS) + 11, amount=0.013)
    out = E.srgb(img)
    out = hud(out, t, shot)
    return out

if __name__ == "__main__":
    import sys, os
    os.makedirs("stills", exist_ok=True)
    for ts in sys.argv[1:] or ["1.5", "5.0", "10.5", "13.0", "16.5", "19.0", "23.5", "25.5", "29.0"]:
        t = float(ts)
        f = render_frame(t)
        Image.fromarray(f).save(f"stills/f_{t:05.2f}.png")
        print("ok", ts)
