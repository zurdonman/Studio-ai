"""
"EL ECO" — suspense/terror, 120 s, 9 escenas, dialogos en espanol.
Motor: video/engine.py (rasterizador propio determinista).

Reglas de Code to video/formulas/README.md aplicadas:
  determinismo (f(t) puro) · cortes cada 3-8 s · SFX tras su imagen
  HUD <=2 lineas <=21 chars · audio -14 LUFS · tarjeta A/B validada
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import engine as E
from obj import load_obj

W, H = 640, 360
FPS = 20
DUR = 120.0
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ------------------------------------------------------------------ paleta
BLACK = np.array([0.004, 0.004, 0.007], np.float32)
CONC = np.array([0.055, 0.054, 0.053], np.float32)     # hormigon
CONC_D = np.array([0.055, 0.052, 0.050], np.float32)
RUST = np.array([0.115, 0.058, 0.032], np.float32)
WOOD = np.array([0.088, 0.062, 0.040], np.float32)
WOOD_D = np.array([0.055, 0.037, 0.021], np.float32)
METAL = np.array([0.130, 0.135, 0.145], np.float32)
AMBER_L = np.array([1.00, 0.62, 0.26], np.float32)
COLD = np.array([0.55, 0.68, 0.80], np.float32)
SKIN = np.array([0.30, 0.235, 0.200], np.float32)
CLOTH = np.array([0.085, 0.090, 0.105], np.float32)
EYE = np.array([0.90, 0.95, 1.00], np.float32)


def assemble(parts):
    Vs, Fs, Cs, off = [], [], [], 0
    for (V, F), c in parts:
        Vs.append(V); Fs.append(F + off)
        Cs.append(np.tile(np.asarray(c, np.float32), (len(F), 1)))
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


# ------------------------------------------------------------------ geometria
def bulb_parts(x, y, z):
    """Bombilla visible: cable + casquillo + globo. Sin objeto no hay fuente de luz."""
    p = []
    p.append((E.box(x, y + 0.24, z, 0.016, 0.48, 0.016), np.array([0.03, 0.03, 0.03], np.float32)))
    p.append((E.lathe([(0.030, 0.0), (0.030, 0.05)], seg=8), METAL * 0.6))
    V, F = E.sphere(x, 0, z, 0.030, seg=12, rings=10, sy=1.25)
    V = V + np.array([0.0, y + 0.02, 0.0], np.float32)
    p.append(((V, F), AMBER_L * 0.85))
    return assemble(p)


def basement_room(door_open=0.0, brick=1):
    """Sotano: suelo, paredes de bloques, techo bajo, puerta al fondo."""
    p = []
    p.append((E.box(0, -0.06, -0.6, 7.0, 0.12, 10.2), CONC_D * 1.05))
    p.append((E.box(0, 2.35, -0.6, 7.0, 0.12, 10.2), CONC_D * 2.6))
    p.append((E.box(-3.5, 1.15, -0.6, 0.12, 2.4, 10.2), CONC * 1.45))
    p.append((E.box(3.5, 1.15, -0.6, 0.12, 2.4, 10.2), CONC * 1.45))
    p.append((E.box(0, 1.15, -4.4, 7.4, 2.5, 0.14), CONC))
    # bloques de hormigon en la pared del fondo (relieve)
    for i in range(-2, 3):
        for j in range(3):
            p.append((E.box(i * 1.30, 0.35 + j * 0.72, -4.30, 1.22, 0.66, 0.06),
                      CONC * (0.92 if (i + j) % 2 == 0 else 1.02)))
    # tubos en el techo
    for sx in (-2.85, -2.15):
        V, F = E.lathe([(0.055, -4.5), (0.055, 4.5)], seg=10)
        V = V + np.array([sx, 2.20, 0.0], np.float32)
        p.append(((V, F), RUST))
    # jambas + dintel (tres piezas: nunca una placa que tape el vano)
    for jx in (-0.665, 0.665):
        p.append((E.box(jx, 1.05, -4.34, 0.10, 2.14, 0.12), WOOD_D * 0.9))
    p.append((E.box(0, 2.055, -4.34, 1.42, 0.10, 0.12), WOOD_D * 0.9))
    # ---- hoja con bisagra en la jamba IZQUIERDA (x=-0.64); abre hacia la camara
    ang = door_open * 1.15
    lv, lf, lc = [], [], []

    def add_local(V, F, col):
        lv.append(V); lf.append(F); lc.append(np.tile(col, (len(F), 1)))

    V0, F0 = E.box(0, 0, 0, 1.34, 2.06, 0.07)
    add_local(V0 + np.array([0.67, 1.02, 0.0], np.float32), F0, WOOD * 0.60)
    for py, ph in ((1.56, 0.62), (0.62, 0.78)):
        Vp, Fp = E.box(0.67, py, 0.042, 1.02, ph, 0.020)
        add_local(Vp, Fp, WOOD * 0.38)
        Vr, Fr = E.box(0.67, py + ph / 2 + 0.03, 0.040, 1.10, 0.05, 0.026)
        add_local(Vr, Fr, WOOD * 0.85)
        Vr, Fr = E.box(0.67, py - ph / 2 - 0.03, 0.040, 1.10, 0.05, 0.026)
        add_local(Vr, Fr, WOOD * 0.85)
        Vr, Fr = E.box(0.67 - 0.56, py, 0.040, 0.05, ph + 0.10, 0.026)
        add_local(Vr, Fr, WOOD * 0.85)
        Vr, Fr = E.box(0.67 + 0.56, py, 0.040, 0.05, ph + 0.10, 0.026)
        add_local(Vr, Fr, WOOD * 0.85)
    Vk, Fk = E.sphere(0, 0, 0, 0.030, seg=14, rings=10, sz=0.85)
    add_local(Vk + np.array([1.16, 1.00, 0.080], np.float32), Fk, METAL * 0.75)
    Vp, Fp = E.box(1.16, 1.00, 0.044, 0.085, 0.15, 0.014)
    add_local(Vp, Fp, METAL * 0.45)
    for py in (0.34, 1.70):
        Vh, Fh = E.box(0.035, py, 0.048, 0.06, 0.12, 0.03)
        add_local(Vh, Fh, METAL * 1.2)

    Vh_ = np.vstack(lv)
    Fh_ = np.vstack([f + o for f, o in zip(lf, np.cumsum([0] + [len(v) for v in lv[:-1]]))])
    Ch_ = np.vstack(lc)
    Vh_ = Vh_ @ E.rot_y(ang).T + np.array([-0.64, 0.0, -4.26], np.float32)
    p.append(((Vh_, Fh_), Ch_))
    # bombilla colgante: si no hay objeto, la luz no tiene fuente visible
    Vbul, Fbul, Cbul = bulb_parts(1.30, 1.98, -2.05)
    p.append(((Vbul, Fbul), Cbul))
    return assemble(p)


def vestibule_parts():
    """Hueco real detras de la puerta: pasillo estrecho y frio que da profundidad."""
    p = []
    p.append((E.box(0.0, -0.05, -6.20, 2.00, 0.10, 3.60), CONC_D * 0.55))
    p.append((E.box(0.0, 2.20, -6.20, 2.00, 0.10, 3.60), CONC_D * 0.32))
    p.append((E.box(-1.00, 1.05, -6.20, 0.10, 2.30, 3.60), CONC_D * 0.70))
    p.append((E.box(1.00, 1.05, -6.20, 0.10, 2.30, 3.60), CONC_D * 0.70))
    p.append((E.box(0.0, 1.05, -8.00, 2.00, 2.30, 0.10), CONC_D * 0.45))
    return assemble(p)


def stairs_parts(steps=10):
    """Escalera que baja hacia el fondo (-Z) desde delante (+Z). Escalon 0 = arriba."""
    p = []
    for i in range(steps):
        y = -i * 0.24                 # cada escalon baja
        z = -0.55 - i * 0.55          # y se aleja
        p.append((E.box(0, y - 0.10, z, 2.30, 0.20, 0.55), CONC * (0.82 + 0.12 * (i % 3))))
    # zanquin / paredes
    p.append((E.box(-1.32, 0.55, -3.2, 0.14, 4.2, 6.8), CONC * 0.52))
    p.append((E.box(1.32, 0.55, -3.2, 0.14, 4.2, 6.8), CONC * 0.52))
    p.append((E.box(0, 2.42, -3.2, 2.9, 0.12, 6.8), CONC_D * 0.5))
    # pasamanos
    for sx in (-1.16, 1.16):
        V, F = E.lathe([(0.042, 0.0), (0.042, 6.4)], seg=8)
        V = V @ E.rot_x(np.radians(-70.0)).T
        V = V + np.array([sx, 0.10, 0.30], np.float32)
        p.append(((V, F), METAL * 1.2))
    return assemble(p)


def gauss(dx, dy, sx, sy):
    return np.exp(-((dx / sx) ** 2 + (dy / sy) ** 2))


def face_parts(cx, cy, cz, scale=1.0, entity=False, t=0.0):
    """Cabeza de superficie UNICA con relieve desplazado (cuencas, nariz, boca, barbilla).

    Leccion: apilar esferas para hacer una cara da munecos de plastico. Una sola
    malla con el relieve aplicado al vertice da sombreado continuo y se lee.
    """
    s = scale
    skin = np.array([0.058, 0.048, 0.043], np.float32) if entity else SKIN
    hair = np.array([0.020, 0.020, 0.026], np.float32)

    V, F = E.sphere(0.0, 0.0, 0.0, 1.0, seg=88, rings=68, sy=1.28, sz=1.02)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    front = np.clip(z, 0.0, 1.0) ** 1.5          # solo actua en la cara frontal
    d = np.zeros(len(V), np.float32)
    # cuencas oculares
    for sx in (-1, 1):
        d -= 0.26 * gauss(x - sx * 0.34, y - 0.12, 0.18, 0.14) * front
    # cejas (cresta sobre las cuencas)
    for sx in (-1, 1):
        d += 0.030 * gauss(x - sx * 0.36, y - 0.30, 0.22, 0.05) * front
    # dorso de la nariz
    d += 0.150 * gauss(x, y - (-0.05), 0.080, 0.30) * np.clip(z, 0, 1) ** 2.0
    # punta y aletas
    d += 0.050 * gauss(x, y - (-0.20), 0.115, 0.09) * front
    # surco de la boca
    d -= 0.055 * gauss(x, y - (-0.42), 0.26, 0.040) * front
    # labio inferior
    d += 0.016 * gauss(x, y - (-0.50), 0.22, 0.05) * front
    # pomulos
    for sx in (-1, 1):
        d += 0.026 * gauss(x - sx * 0.52, y - (-0.08), 0.20, 0.20) * front
    # menton
    d += 0.030 * gauss(x, y - (-0.74), 0.22, 0.14) * front
    # sienes hundidas
    for sx in (-1, 1):
        d -= 0.020 * gauss(x - sx * 0.80, y - 0.22, 0.16, 0.28) * front

    n = V / np.linalg.norm(V, axis=1, keepdims=True)
    Vd = V + n * d[:, None]
    Vd = Vd * (0.098 * s) + np.array([cx, cy, cz], np.float32)
    p = [((Vd, F), skin)]

    # cuello
    Vn, Fn = E.sphere(cx, cy - 0.150 * s, cz - 0.020 * s, 0.042 * s, seg=12, rings=10, sy=1.5, sz=1.0)
    p.append(((Vn, Fn), skin * 0.62))

    # pelo: cascara detras + dos mechones que enmarcan
    prof = [(0.000, 0.200), (0.050, 0.192), (0.080, 0.170), (0.097, 0.124),
            (0.104, 0.056), (0.105, -0.030), (0.098, -0.105)]
    Vh, Fh = E.lathe([(r * s, yy * s) for r, yy in prof], seg=20)
    Vh = Vh + np.array([cx, cy, cz - 0.048 * s], np.float32)
    p.append(((Vh, Fh), hair))
    for sx in (-1, 1):
        Vm, Fm = E.sphere(cx + sx * 0.082 * s, cy - 0.030 * s, cz + 0.012 * s, 0.030 * s,
                          seg=12, rings=10, sy=2.6, sz=0.85)
        p.append(((Vm,Fm), hair))
    return p


def figure_entity(t, cz=-4.55, rise=0.0):
    """La entidad: cuerpo alto y delgado + la cara de ella. TODO a la misma z."""
    p = []
    body = np.array([0.020, 0.022, 0.028], np.float32)
    Vb, Fb = E.lathe([(0.205, 0.05 + rise), (0.190, 0.82 + rise), (0.160, 1.36 + rise),
                      (0.135, 1.58 + rise)], seg=18)
    Vb = Vb + np.array([0.0, 0.0, cz], np.float32)
    p.append(((Vb, Fb), body * 0.55))
    # hombros
    Vs, Fs = E.sphere(0.0, 0.0, 0.0, 0.168, seg=18, rings=12, sy=0.30, sz=0.52)
    Vs = Vs + np.array([0.0, 1.56 + rise, cz - 0.01], np.float32)
    p.append(((Vs, Fs), body * 1.15))
    # cabeza
    p += face_parts(0.0, 1.82 + rise, cz - 0.02, 1.10, entity=True)
    V, F, C = assemble(p)
    return V, F, C


# ------------------------------------------------------------------ camaras
def cam_at(t):
    # 1 · 0-14  presentacion: el sotano desde lo alto de la escalera
    if t < 14.0:
        k = E.ease(0, 1, t / 14.0)
        return E.Camera(np.array([0.42, 1.52 + 0.06 * k, 1.35 - 0.35 * k], np.float32),
                        np.array([0.10, 1.02, -4.30], np.float32), fov=40, W=W, H=H)
    # 2 · 14-28  POV bajando la escalera
    if t < 28.0:
        k = E.ease(0, 1, (t - 14.0) / 14.0)
        return E.Camera(np.array([-0.75 + 0.45 * k, 1.70 - 0.80 * k, 1.55 - 2.10 * k], np.float32),
                        np.array([0.0, 1.10 - 0.22 * k, -4.25], np.float32), fov=44, W=W, H=H)
    # 3 · 28-45  la puerta cerrada, plano medio
    if t < 45.0:
        k = E.ease(0, 1, (t - 28.0) / 17.0)
        return E.Camera(np.array([-1.45 + 0.40 * k, 1.52, 0.10 - 0.35 * k], np.float32),
                        np.array([0.05, 0.92, -4.25], np.float32), fov=40, W=W, H=H)
    # 4 · 45-58  el pomo / la rendija, muy cerca
    if t < 58.0:
        k = E.ease(0, 1, (t - 45.0) / 13.0)
        # primerisimo plano del pomo: un objeto metalico en pantalla sostiene el plano
        # rasante: se mira la puerta de canto, casi pegada a la pared (la rendija brilla)
        return E.Camera(np.array([-1.65 + 0.20 * k, 0.96, -3.45 - 0.10 * k], np.float32),
                        np.array([0.55, 0.92, -4.20], np.float32), fov=40, W=W, H=H)
    # 5 · 58-70  el pasillo/sotano entero con la bombilla
    if t < 70.0:
        k = E.ease(0, 1, (t - 58.0) / 12.0)
        return E.Camera(np.array([1.30 - 0.55 * k, 1.55, 1.30 - 0.60 * k], np.float32),
                        np.array([-0.30, 0.95, -4.20], np.float32), fov=46, W=W, H=H)
    # 6 · 70-82  contrapicado de la puerta, alguien habla detras
    if t < 82.0:
        k = E.ease(0, 1, (t - 70.0) / 12.0)
        return E.Camera(np.array([0.30 - 0.08 * k, 1.06 + 0.05 * k, -1.15 - 0.45 * k], np.float32),
                        np.array([-0.02, 1.14, -4.25], np.float32), fov=42, W=W, H=H)
    # 7 · 82-96  la puerta se abre
    if t < 96.0:
        k = E.ease(0, 1, (t - 82.0) / 14.0)
        return E.Camera(np.array([-0.26 + 0.06 * k, 1.05 - 0.06 * k, -0.95 - 0.55 * k], np.float32),
                        np.array([0.02, 0.92, -4.26], np.float32), fov=40, W=W, H=H)
    # 8 · 96-109  la entidad y su cara (reveal)
    if t < 109.0:
        k = E.ease(0, 1, (t - 96.0) / 13.0)
        return E.Camera(np.array([0.08 - 0.06 * k, 1.60 + 0.23 * k, -2.80 - 0.75 * k], np.float32),
                        np.array([0.0, 1.60 + 0.23 * k, -4.55], np.float32),
                        fov=46 - 17 * k, W=W, H=H)
    # 9 · 109-120  plano fijo para la tarjeta
    k = E.ease(0, 1, (t - 109.0) / 11.0)
    return E.Camera(np.array([0.06, 1.72, -3.40 - 0.08 * k], np.float32),
                    np.array([0.0, 1.72, -4.55], np.float32), fov=39, W=W, H=H)


def shot_of(t):
    for i, lim in enumerate((14.0, 28.0, 45.0, 58.0, 70.0, 82.0, 96.0, 109.0), start=1):
        if t < lim:
            return i
    return 9


LIGHT = E.normalize(np.array([0.25, 0.70, 0.67], np.float32))
RIMV = E.normalize(np.array([-0.92, 0.18, 0.35], np.float32))


# ------------------------------------------------------------------ luz
def flick(t, seed=0.0):
    a = np.sin(t * 12.1 + seed) * np.sin(t * 4.1 + seed * 2.0)
    b = np.sin(t * 31.7 + seed * 0.9)
    return float(np.clip(0.84 + 0.09 * a + 0.07 * b, 0.52, 1.0))


def quad_mask(cam, corners):
    """Mascara booleana del quad proyectado (se recorta a pantalla)."""
    sx, sy, z = cam.project(np.asarray(corners, np.float32))
    if (z <= 0.05).any():
        return np.zeros((H, W), bool)
    P = np.stack([sx, sy], 1)
    yy = np.arange(H, dtype=np.float32)[:, None] + 0.5
    xx = np.arange(W, dtype=np.float32)[None, :] + 0.5
    m = np.zeros((H, W), bool)
    for tri in ((0, 1, 2), (0, 2, 3)):
        a, b, c = P[tri[0]], P[tri[1]], P[tri[2]]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / d
        w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / d
        w2 = 1.0 - w0 - w1
        m |= (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
    return m


def void_glow(img, cam, zbuf, power, tint=COLD, open_h=1.0, seed=0.0):
    """Rellena el vano de la puerta con un resplandor frio alli donde no hay geometria."""
    hw, top = 0.70 * open_h, 2.10
    corners = [(-hw, 0.02, -4.27), (hw, 0.02, -4.27), (hw, top, -4.27), (-hw, top, -4.27)]
    m = quad_mask(cam, corners) & (zbuf > 1e8)
    if not m.any():
        return img
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    sx, sy, _ = cam.project(np.array([[-hw, 0.02, -4.27], [hw, top, -4.27]], np.float32))
    cx, cy = float((sx[0] + sx[1]) / 2), float((sy[0] + sy[1]) / 2)
    rx, ry = float(abs(sx[1] - sx[0]) / 2) + 1e-3, float(abs(sy[1] - sy[0]) / 2) + 1e-3
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    g = np.clip(1.0 - 0.55 * d, 0, 1) ** 1.5
    img = np.where(m[..., None], img + g[..., None] * tint * power, img)
    return img


def falloff(img, cx, cy, rx, ry, floor=0.10):
    """Luz que cae con la distancia: da volumen a las caras planas del rasterizador."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    m = floor + (1.0 - floor) * np.exp(-(d ** 2) * 1.45)
    return img * m[..., None]


def line_glow(img, p0, p1, rad, color, power):
    """Linea luminosa en pantalla (rendijas): evita el efecto 'bolas de adorno'."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    ax, ay = float(p0[0]), float(p0[1])
    bx, by = float(p1[0]), float(p1[1])
    vx, vy = bx - ax, by - ay
    L2 = max(vx * vx + vy * vy, 1e-6)
    tt = np.clip(((xx - ax) * vx + (yy - ay) * vy) / L2, 0.0, 1.0)
    dx = xx - (ax + tt * vx)
    dy = yy - (ay + tt * vy)
    d = np.sqrt(dx * dx + dy * dy)
    g = np.exp(-(d ** 2) / (2.0 * rad * rad)) + 0.55 * np.exp(-d / (rad * 2.4))
    return img + (g * power)[..., None] * color


def pool(img, cx, cy, rx, ry, color, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return img + (np.clip(1.0 - d, 0, 1) ** 2.2)[..., None] * color * power


def halo(img, cx, cy, r, color, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return img + np.exp(-d2 / (2 * r * r))[..., None] * color * power


def beam_down(img, cx, cy, power):
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    down = np.clip(dy / r, 0, 1) ** 1.4
    fall = np.exp(-r / 200.0) * (1.0 - np.clip(r / 360.0, 0, 1))
    return img + (down * fall * power)[..., None] * AMBER_L * 0.30


def grime(img, t):
    rng = np.random.default_rng(31)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    for i in range(12):
        cx = rng.integers(-30, W + 30); cy = rng.integers(-30, H + 30)
        rx = rng.integers(22, 90); ry = rng.integers(30, 120)
        v = rng.uniform(0.16, 0.50)
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        img *= (1.0 - v * np.clip(1.0 - d, 0, 1) ** 2.4)[..., None]
    return img


def motes(img, t, n=28, seed=7):
    rng = np.random.default_rng(seed)
    b = rng.random((n, 4)).astype(np.float32)
    for i in range(n):
        px = int((b[i, 0] * W + t * (4 + 9 * b[i, 1])) % W)
        py = int((b[i, 1] * H - t * (3 + 6 * b[i, 2])) % H)
        if 0 <= px < W and 0 <= py < H:
            img[py, px] += np.array([0.09, 0.10, 0.11], np.float32) * (0.3 + 0.5 * b[i, 3])
    return img


# ------------------------------------------------------------------ render
def render_scene(t):
    shot = shot_of(t)
    cam = cam_at(t)
    img = np.zeros((H, W, 3), np.float32) + BLACK
    if shot in (1, 2, 3, 5, 6, 7):
        Vp, Fp, Cp = props_parts()
        bp, _ = E.raster(Vp, Fp, Cp, cam, LIGHT, amb=0.26)
        img = np.where((bp.sum(2) > 0.001)[..., None], bp, img)

    if shot == 1:
        V, F, C = basement_room(0.0)
        b, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        # bombilla
        fl = flick(t, 1.3)
        sx, sy, z = cam.project(np.array([[0.0, 2.12, -1.9]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 16.0, AMBER_L, 1.5 * fl)
            img = pool(img, float(sx[0]), float(sy[0]), 330.0, 400.0, AMBER_L, 0.26 * fl)
            img = beam_down(img, float(sx[0]), float(sy[0]), 0.9 * fl)
        img = grime(img, t); img = motes(img, t, 30, 5)
        img *= 0.95

    elif shot == 2:
        V, F, C = basement_room(0.0)
        b, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        fl = flick(t, 2.7)
        sx, sy, z = cam.project(np.array([[0.0, 2.05, -1.9]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 13.0, AMBER_L, 1.3 * fl)
            img = pool(img, float(sx[0]), float(sy[0]), 280.0, 340.0, AMBER_L, 0.22 * fl)
        img = grime(img, t)
        # desenfoque de movimiento al bajar: sube con la velocidad
        img *= 0.88

    elif shot == 3:
        V, F, C = basement_room(0.0)
        b, zb = E.raster(V, F, C, cam, LIGHT)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        img = void_glow(img, cam, zb, 0.10, open_h=1.0)
        # rendija de luz bajo la puerta: alguien ha encendido algo detras
        sy0 = 0.06
        sx, sy, z = cam.project(np.array([[0.0, sy0, -4.16]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 16.0, COLD, 0.22)
            img = pool(img, float(sx[0]), float(sy[0]), 130.0, 34.0, COLD, 0.14)
        fl = flick(t, 3.9)
        sx2, sy2, z2 = cam.project(np.array([[-1.30, 2.14, -2.4]], np.float32))
        if z2[0] > 0:
            img = halo(img, float(sx2[0]), float(sy2[0]), 14.0, AMBER_L, 1.2 * fl)
            img = pool(img, float(sx2[0]), float(sy2[0]), 300.0, 360.0, AMBER_L, 0.30 * fl)
            img = pool(img, float(sx2[0]), float(sy2[0]), 130.0, 150.0, AMBER_L, 0.26 * fl)
        img = grime(img, t); img = motes(img, t, 24, 9)
        img *= 0.86

    elif shot == 4:
        V, F, C = basement_room(0.0)
        b, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        # la rendija cobra protagonismo: luz fria fuerte
        img += 0.012
        # rendija horizontal bajo la hoja y vertical en el canto: LINEAS, no puntos
        p0 = np.array([[-0.62, 0.012, -4.19]], np.float32); p1 = np.array([[0.60, 0.012, -4.19]], np.float32)
        ex, ey, ez = cam.project(np.vstack([p0, p1]))
        if (ez > 0).all():
            img = line_glow(img, (ex[0], ey[0]), (ex[1], ey[1]), 2.6, COLD, 0.75)
            img = pool(img, float(ex.mean()), float(ey.mean()), 150.0, 40.0, COLD, 0.16)
        p0 = np.array([[0.664, 0.03, -4.30]], np.float32); p1 = np.array([[0.664, 2.02, -4.30]], np.float32)
        ex, ey, ez = cam.project(np.vstack([p0, p1]))
        if (ez > 0).all():
            img = line_glow(img, (ex[0], ey[0]), (ex[1], ey[1]), 2.0, COLD, 0.40)
        # bombilla ambar detras de camara: contraluz suave
        img = pool(img, W * 0.18, H * 0.10, 420.0, 520.0, AMBER_L, 0.18)
        img = motes(img, t, 40, 17)
        img = grime(img, t)
        img *= 0.58

    elif shot == 5:
        V, F, C = basement_room(0.0)
        b, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        fl = flick(t, 5.1)
        sx, sy, z = cam.project(np.array([[0.35, 2.10, -2.3]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 14.0, AMBER_L, 1.4 * fl)
            img = pool(img, float(sx[0]), float(sy[0]), 300.0, 380.0, AMBER_L, 0.22 * fl)
        # sombra alargada en la pared (ella)
        img = grime(img, t); img = motes(img, t, 34, 11)
        img *= 0.90

    elif shot == 6:
        V, F, C = basement_room(0.0)
        b, _ = E.raster(V, F, C, cam, LIGHT)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        sx, sy, z = cam.project(np.array([[0.0, 0.05, -4.16]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 26.0, COLD, 0.30)
        # parpadeo del tubo fluorescente
        fl = flick(t, 7.3)
        img *= (0.70 + 0.30 * fl)
        img = grime(img, t)

    elif shot == 7:
        # la puerta cerrada, la camara se acerca y la luz de la rendija SE APAGA
        # (algo se planta delante, al otro lado). No se abre: se queda sin luz.
        V, F, C = basement_room(0.0)
        b, _ = E.raster(V, F, C, cam, LIGHT, amb=0.26)
        img = np.where((b.sum(2) > 0.001)[..., None], b, img)
        kill = float(np.clip((t - 86.5) / 4.5, 0.0, 1.0))     # 1 = apagada
        glow = (1.0 - kill) ** 1.6
        p0, p1 = np.array([[-0.68, 0.035, -4.17]], np.float32), np.array([[0.68, 0.035, -4.17]], np.float32)
        sx, sy, z = cam.project(np.vstack([p0, p1]))
        if (z > 0).all():
            img = line_glow(img, (sx[0], sy[0]), (sx[1], sy[1]), 2.2 + 5.0 * kill, COLD, 0.62 * glow)
            img = pool(img, float(sx.mean()), float(sy.mean()), 165.0, 52.0, COLD, 0.17 * glow)
        # rendija vertical del canto de la hoja
        p0, p1 = np.array([[0.735, 0.06, -4.24]], np.float32), np.array([[0.735, 2.02, -4.24]], np.float32)
        sx, sy, z = cam.project(np.vstack([p0, p1]))
        if (z > 0).all():
            img = line_glow(img, (sx[0], sy[0]), (sx[1], sy[1]), 1.8 + 3.0 * kill, COLD, 0.34 * glow)
        # cuando muere la luz, la puerta se hunde en negro: queda el canto frio
        img = pool(img, W * 0.12, H * 0.06, 420.0, 500.0, AMBER_L, 0.10 + 0.06 * kill)
        img *= (1.0 - 0.55 * kill)
        img = grime(img, t); img = motes(img, t, 26, 13)
        img *= 0.74

    else:
        # reveal: SOLO la entidad, en un vacio negro. La bruma va DETRAS (antes de pintarla)
        yy = np.arange(H, dtype=np.float32)[:, None]
        xx = np.arange(W, dtype=np.float32)[None, :]
        img += (0.016 * np.exp(-((xx - W / 2) ** 2 + (yy - H * 0.40) ** 2) / (2 * 260.0 ** 2)))[..., None] * COLD
        vis = float(E.ease(0.0, 1.0, np.clip((t - 96.5) / 4.5, 0, 1)))
        rise = 0.10 * (1.0 - vis)
        Ve, Fe, Ce = figure_entity(t, rise=rise)
        eb, _ = E.raster(Ve, Fe, Ce, cam, LIGHT, light2=RIMV,
                         col2=np.array([0.055, 0.068, 0.082], np.float32))
        img = np.where((eb.sum(2) > 0.001)[..., None], eb, img)
        # ojos: dos puntos que se encienden al final
        on = float(E.ease(0.0, 1.0, np.clip((t - 104.5) / 2.0, 0, 1)))
        if on > 0.01:
            for dx in (-0.032, 0.032):
                p = np.array([[dx, 1.858, -4.42]], np.float32)
                ex, ey, ez = cam.project(p)
                if ez[0] > 0:
                    img = halo(img, float(ex[0]), float(ey[0]), 2.2, EYE, 0.55 * on)
                    img = halo(img, float(ex[0]), float(ey[0]), 1.1, EYE, 0.85 * on)
        # bruma fria DETRAS de la cabeza: separa la silueta del negro
        sx, sy, z = cam.project(np.array([[0.0, 1.35, -5.60]], np.float32))
        if z[0] > 0:
            img = halo(img, float(sx[0]), float(sy[0]), 150.0, COLD, 0.075)
        img = grime(img, t)
        img *= 0.90

    # profundidad: la luz cae desde la lampara, no ilumina la sala por igual
    PARAM = {
        1: (0.50, 0.20, 1.05, 0.95, 0.05),
        2: (0.46, 0.22, 1.00, 0.95, 0.05),
        3: (0.50, 0.26, 0.95, 0.85, 0.07),
        4: (0.28, 0.14, 0.85, 0.80, 0.06),
        5: (0.52, 0.12, 0.95, 0.85, 0.06),
        6: (0.40, 0.18, 0.90, 0.80, 0.07),
        7: (0.34, 0.16, 0.95, 0.85, 0.07),
        8: (0.50, 0.42, 1.30, 1.00, 0.42),
        9: (0.50, 0.42, 1.30, 1.00, 0.42),
    }[shot]
    img = falloff(img, W * PARAM[0], H * PARAM[1], W * PARAM[2], H * PARAM[3], PARAM[4])
    img *= {1: 1.10, 2: 1.00, 3: 1.55, 4: 1.45, 5: 1.15, 6: 1.60, 7: 1.35, 8: 1.00, 9: 1.00}[shot]
    return img


# ------------------------------------------------------------------ guion
# (inicio, fin, texto, hablante)  hablante: 'n' narrador, 'ella', 'el'
DIAG = [
    (2.00, 8.56, "Tres días. Tres días desde que Marcos bajó al sótano, y la puerta se cerró sola.", "n"),
    (30.00, 32.48, "¿Marcos? ¿Estás ahí?", "ella"),
    (34.20, 36.52, "Estoy aquí abajo. Baja.", "el"),
    (46.00, 50.08, "No. Tú no eres Marcos. Marcos no habla así.", "ella"),
    (52.00, 58.44, "Claro que lo soy. Llevo tres días esperándote, y no he subido porque tú no me has llamado.", "el"),
    (60.00, 66.88, "La puerta estaba cerrada. Y la voz venía de detrás. Y la voz tenía su cara.", "n"),
    (72.00, 76.60, "Abre. Solo un poco. Solo para que veas que soy yo.", "el"),
    (88.00, 91.44, "Marcos... ¿por qué tienes mi cara?", "ella"),
    (97.50, 102.70, "Ella abrió. Y lo que había detrás llevaba su misma cara.", "n"),
]

_PROPS = None


def props_parts():
    """Atrezo modelado con sculta-3d (.obj) e iluminado con nuestro motor.

    sculta aporta lo que a mano es inviable (tubos con curvas bezier, cubos con
    revolucion). Aqui solo se le asigna material y se deja que E.raster lo pinte.
    """
    global _PROPS
    if _PROPS is None:
        V, F, g = load_obj("sotano.obj")
        C = np.zeros((len(F), 3), np.float32)
        # OJO: si un grupo no esta aqui, se pinta con un gris claro y canta
        # como plastico blanco. Mantener el mapa completo al anadir props.
        mat = {
            "caja1": np.array([0.105, 0.068, 0.038], np.float32),
            "caja2": np.array([0.082, 0.053, 0.030], np.float32),
            "caja3": np.array([0.120, 0.078, 0.043], np.float32),
            "caja4": np.array([0.095, 0.061, 0.034], np.float32),
            "colchon": np.array([0.052, 0.055, 0.062], np.float32),
            "cubo": np.array([0.060, 0.062, 0.070], np.float32),
            "poste": np.array([0.070, 0.045, 0.028], np.float32),
            "tubo1": np.array([0.098, 0.052, 0.030], np.float32),
            "tubo2": np.array([0.085, 0.088, 0.095], np.float32),
        }
        # los triangulos llegan agrupados por objeto: asigno por rango de caras
        order = [k for k in g.keys()]
        counts = {}
        for k in order:
            counts[k] = 0
        # sculta exporta por objetos en orden: recorro caras asignando material al vuelo
        idxF = 0
        Vt, Ft, groups = load_obj("sotano.obj")
        # reparseo secuencial para saber a que objeto pertenece cada cara
        cur = None
        per_face = []
        with open("sotano.obj") as fh:
            for line in fh:
                if line.startswith("o "):
                    cur = line.split(None, 1)[1].strip()
                elif line.startswith("f "):
                    n = len(line.split()) - 1
                    per_face += [cur] * (n - 2)
        for i, name in enumerate(per_face):
            if i < len(C):
                C[i] = mat.get(name, np.array([0.12, 0.12, 0.12], np.float32))
        _PROPS = (V, F, C)
    return _PROPS


_cache = {}
def font(size, bold=True):
    k = (size, bold)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _cache[k]


def cells(t):
    for (a, b, text, who) in DIAG:
        if a <= t < b:
            words = text.split()
            total = sum(len(w) + 1 for w in words)
            out, acc = [], a
            for w in words:
                dur = (b - a) * (len(w) + 1) / total
                out.append((w, acc, acc + dur))
                acc += dur
            return out, who
    return [], None


WHO_COL = {"n": (232, 230, 226), "ella": (226, 210, 168), "el": (196, 220, 236)}


def hud(img8, t):
    im = Image.fromarray(img8).convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")

    # rotulo de apertura
    if t < 5.0:
        a = int(255 * float(E.ease(1.0, 0.0, np.clip((t - 3.4) / 1.6, 0, 1))))
        d.text((W // 2, int(H * 0.38)), "EL ECO", font=font(46), fill=(234, 232, 228, a), anchor="mm",
               stroke_width=5, stroke_fill=(0, 0, 0, int(a * 0.85)))
        d.text((W // 2, int(H * 0.38) + 40), "PARTE 1", font=font(19, False), fill=(188, 66, 58, a),
               anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(a * 0.8)))

    ws, who = cells(t)
    if ws:
        cur = [(w, a) for (w, a, b) in ws if t >= a][-8:]
        f_sub = font(23)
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
                base = WHO_COL.get(who, (235, 235, 232))
                col = base + (al,) if age > 0.40 else (226, 92, 80, al)
                d.text((x, cy), s, font=f_sub, fill=col, anchor="lm",
                       stroke_width=4, stroke_fill=(0, 0, 0, int(al * 0.95)))
                x += d.textlength(s, font=f_sub) + sp

        base_y = H - 44
        if line2:
            put(line1, base_y - 30); put(line2, base_y)
        else:
            put(line1, base_y)

    # nombre del que habla (solo en dialogos)
    if who in ("ella", "el") and ws:
        d.text((W // 2, base_y - 54), "ELLA" if who == "ella" else "ÉL",
               font=font(13), fill=(170, 170, 176, 200), anchor="mm", stroke_width=2,
               stroke_fill=(0, 0, 0, 170))

    # ---- tarjeta A/B (16:9: tres bloques, nada se solapa)
    if t >= 110.0:
        a = float(np.clip((t - 110.0) / 1.1, 0, 1))
        im = Image.alpha_composite(im, Image.new("RGBA", (W, H), (0, 0, 0, int(206 * a))))
        d = ImageDraw.Draw(im, "RGBA")
        al = int(255 * a)
        d.text((W // 2, 54), "¿QUÉ HACES?", font=font(34), fill=(238, 236, 232, al), anchor="mm",
               stroke_width=4, stroke_fill=(0, 0, 0, int(200 * a)))
        d.text((W // 2, 86), "tiene tu cara", font=font(16, False), fill=(196, 74, 66, al),
               anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, int(150 * a)))

        opts = (("A", "LE PREGUNTAS SU NOMBRE", (206, 62, 54), (12, 3, 3), True),
                ("B", "HUYES SIN MIRAR ATRÁS", (46, 132, 152), (4, 10, 12), False))
        pulse = 0.5 + 0.5 * np.sin(t * 3.0)
        for i, (lab, txt, col, txtc, hi) in enumerate(opts):
            cy = 138 + i * 52
            x0, x1 = 54, W - 54
            fa = int((86 + 56 * (pulse if hi else 0.16)) * a)
            d.rounded_rectangle([x0, cy - 20, x1, cy + 20], radius=9,
                                fill=(col[0], col[1], col[2], fa),
                                outline=(col[0], col[1], col[2], int(240 * a)), width=2)
            d.text((x0 + 14, cy), lab, font=font(24), fill=txtc + (al,), anchor="lm")
            d.text((x0 + 46, cy), txt, font=font(19), fill=(248, 248, 244, al), anchor="lm",
                   stroke_width=2, stroke_fill=(0, 0, 0, int(160 * a)))

        d.text((W // 2, 262), "COMENTA A o B", font=font(24), fill=(238, 236, 232, al),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0, int(200 * a)))
        d.text((W // 2, 290), "el capítulo 2 lo escribe el voto", font=font(14, False),
               fill=(176, 180, 188, int(al * 0.95)), anchor="mm", stroke_width=2,
               stroke_fill=(0, 0, 0, int(150 * a)))
    return np.array(im.convert("RGB"))


EXPOSURE = 2.6


def base_frame(t):
    """Imagen sin HUD (sirve para medir el contraste real del texto)."""
    img = render_scene(t)
    # el contraste de grade() pivota en 0.5: en una escena oscura se come los medios tonos.
    img = img * EXPOSURE
    img = E.grade(img, contrast=1.05, sat=0.90, lift=(0.010, 0.010, 0.014), gain=(1.04, 1.00, 0.96))
    img = E.vignette(img, 0.44)
    img = E.grain(img, seed=int(t * FPS) + 211, amount=0.011)
    return E.srgb(img)


def render_frame(t):
    return hud(base_frame(t), t)


if __name__ == "__main__":
    import sys, os, time
    os.makedirs("stills", exist_ok=True)
    ts = sys.argv[1:] or ["5.0", "20.0", "33.0", "48.0", "64.0", "74.0", "88.0", "101.0", "115.0"]
    for s in ts:
        f = float(s); a = time.time()
        Image.fromarray(render_frame(f)).save(f"stills/e_{f:06.2f}.png")
        print(f"ok {f}  {1000*(time.time()-a):.0f} ms")
