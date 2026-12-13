"""
PRUEBA DE HERRAMIENTA — ¿aguanta el motor un personaje humano con calidad realista?

Objetivo: medir honestamente dónde está el límite antes de diseñar la serie.
Se renderiza la misma figura en 3 distancias (plano general / medio / primer plano)
y con 3 calidades de sombreado.

Ejecutar:  python3 probe.py
Salida:    probe_A.png  probe_B.png  probe_C.png  (mosaico comparativo)
"""
import time
import numpy as np
import engine as E
import render_pro as RP

W, H = 960, 540

# ------------------------------------------------------------------ sombreado
def raster_pro(V, F, colors, cam, key, fill, key_c, amb=0.06, soft=0.55):
    """
    Raster con sombreado que se parece a la luz de verdad:
      · key   : luz principal direccional con lambert SUAVIZADO (media esfera)
      · fill  : rebote de relleno desde el lado contrario (mata el negro plano)
      · rim   : borde de contraluz automatico (separa la figura del fondo)
    Sigue siendo z-buffer por triangulo: sin GPU.
    """
    colors = np.asarray(colors, np.float32)
    buf = np.zeros((H, W, 3), np.float32)
    zbuf = np.full((H, W), np.inf, np.float32)
    sx, sy, z = cam.project(V)

    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    p0, p1, p2 = V[i0], V[i1], V[i2]
    n = E.normalize(np.cross(p1 - p0, p2 - p0))
    cen = (p0 + p1 + p2) / 3.0
    view = E.normalize(cam.pos - cen)
    facing = np.sum(n * view, axis=1)

    keep = (z[i0] > 0.05) & (z[i1] > 0.05) & (z[i2] > 0.05) & (facing > 0)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return buf, zbuf

    nn = n[idx]
    # lambert suavizado: (dot+1)/2 evita que la cara contraria caiga a negro
    lam = (np.sum(nn * key, axis=1) + 1.0) * 0.5
    lam = lam ** 1.25
    lam_f = np.clip(np.sum(nn * fill, axis=1), 0.0, 1.0) ** 1.4
    # rim: cuando la normal es casi perpendicular a la vista
    edge = np.clip(1.0 - np.abs(np.sum(nn * view[idx], axis=1)), 0.0, 1.0) ** 3.0

    base = colors[idx]
    col = base * (amb + soft * lam)[:, None] * key_c[None, :] \
        + base * (0.55 * lam_f)[:, None] * np.array([0.55, 0.66, 0.80], np.float32)[None, :] \
        + (edge * 0.16)[:, None] * np.array([1.0, 0.96, 0.90], np.float32)[None, :]

    a, b, c = i0[idx], i1[idx], i2[idx]
    X = np.stack([sx[a], sx[b], sx[c]], 1).astype(np.float32)
    Y = np.stack([sy[a], sy[b], sy[c]], 1).astype(np.float32)
    Z = np.stack([z[a], z[b], z[c]], 1).astype(np.float32)

    xmin = np.clip(np.floor(X.min(1)).astype(np.int32), 0, W - 1)
    xmax = np.clip(np.ceil(X.max(1)).astype(np.int32), 0, W - 1)
    ymin = np.clip(np.floor(Y.min(1)).astype(np.int32), 0, H - 1)
    ymax = np.clip(np.ceil(Y.max(1)).astype(np.int32), 0, H - 1)
    ok = (xmax > xmin) & (ymax > ymin)
    order = np.argsort(-Z.min(1))          # lejos primero: menos overdraw
    sel = order[ok[order]]
    X, Y, Z, col = X[sel], Y[sel], Z[sel], col[sel]
    xmin, xmax, ymin, ymax = xmin[sel], xmax[sel], ymin[sel], ymax[sel]

    for k in range(len(sel)):
        x0, x1, y0, y1 = xmin[k], xmax[k], ymin[k], ymax[k]
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        ax, ay = X[k, 0], Y[k, 0]
        bx, by = X[k, 1], Y[k, 1]
        cx, cy = X[k, 2], Y[k, 2]
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-9:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / d
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        iz = w0 / Z[k, 0] + w1 / Z[k, 1] + w2 / Z[k, 2]
        depth = 1.0 / np.maximum(iz, 1e-8)
        box = zbuf[y0:y1 + 1, x0:x1 + 1]
        take = inside & (depth < box)
        if not take.any():
            continue
        box[take] = depth[take]
        bb = buf[y0:y1 + 1, x0:x1 + 1]
        for ch in range(3):
            bb[..., ch][take] = col[k][ch]
    return buf, zbuf


# ------------------------------------------------------------------ la cabeza
def head(s=1.0):
    """Cabeza detallada: esfera de 128x96 con relieve desplazado."""
    V, F = E.sphere(0, 0, 0, 1.0, seg=112, rings=84, sy=1.30, sz=1.02)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    front = np.clip(z, 0, 1) ** 1.35

    def g(dx, dy, sx, sy):
        return np.exp(-((dx / sx) ** 2 + (dy / sy) ** 2))

    d = np.zeros(len(V), np.float32)
    d += 0.045 * g(x, y + 0.05, 0.34, 0.30) * front          # frente
    for sx in (-1, 1):
        d -= 0.115 * g(x - sx * 0.30, y - 0.14, 0.155, 0.115) * front   # cuenca
        d += 0.030 * g(x - sx * 0.30, y - 0.30, 0.19, 0.045) * front    # ceja
        d += 0.032 * g(x - sx * 0.44, y + 0.06, 0.17, 0.17) * front     # pomulo
        d -= 0.020 * g(x - sx * 0.30, y + 0.06, 0.10, 0.09) * front     # ojos hundidos
        d -= 0.018 * g(x - sx * 0.44, y + 0.40, 0.10, 0.12) * front     # mejilla hueca
    d += 0.105 * g(x, y + 0.07, 0.072, 0.26) * np.clip(z, 0, 1) ** 2    # dorso nasal
    d += 0.030 * g(x, y + 0.20, 0.050, 0.05) * front                    # punta
    d -= 0.026 * g(x, y + 0.235, 0.030, 0.030) * front                  # narinas
    d -= 0.030 * g(x, y + 0.45, 0.21, 0.032) * front                    # linea de boca
    d += 0.022 * g(x, y + 0.55, 0.14, 0.055) * front                    # labio inferior
    d += 0.026 * g(x, y + 0.72, 0.17, 0.11) * front                     # menton
    d -= 0.020 * g(x, y + 0.60, 0.30, 0.10) * front                     # surco
    n = V / np.linalg.norm(V, axis=1, keepdims=True)
    Vd = (V + n * d[:, None]) * (0.100 * s)
    return Vd, F


def scene_and_cam(shot):
    """Devuelve (V, F, C, cam, key, fill). El mismo personaje a 3 distancias."""
    import scene_bits as S      # se importa abajo, tras definirlo
    return S.build(shot)


# ------------------------------------------------------------------ paleta
SKIN = np.array([0.62, 0.44, 0.35], np.float32)
SHIRT = np.array([0.30, 0.36, 0.44], np.float32)
HAIR = np.array([0.13, 0.09, 0.07], np.float32)
WALL = np.array([0.52, 0.47, 0.41], np.float32)


def figure(px, pz, s=1.0):
    V, F = head(1.0)
    C = np.tile(SKIN, (len(F), 1))
    parts = [(V + np.array([0, 1.62 * s, pz * 0], np.float32), F, C)]

    # pelo: casquete de esfera desplazado hacia atras
    Vh, Fh = E.sphere(0, 1.655, -0.012, 0.104, seg=48, rings=36, sy=1.22, sz=1.05)
    Ch = np.tile(HAIR, (len(Fh), 1))
    # solo cara superior-trasera
    keep = (Vh[:, 1] > 1.655 + 0.005) | (Vh[:, 2] < -0.03)
    parts.append((Vh, Fh, Ch))

    # cuello
    Vn, Fn = E.box(0, 1.50, 0, 0.075, 0.12, 0.075)
    parts.append((Vn, Fn, np.tile(SKIN * 0.85, (len(Fn), 1))))
    # torso (camisa)
    Vt, Ft = E.lathe([(0.20, 0.94), (0.215, 1.14), (0.195, 1.36), (0.130, 1.44)], seg=28)
    parts.append((Vt, Ft, np.tile(SHIRT, (len(Ft), 1))))
    return parts


def compose(parts):
    Vs, Fs, Cs, off = [], [], [], 0
    for V, F, C in parts:
        Vs.append(V); Fs.append(F + off); Cs.append(C); off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


def wall(z, x0=-3, x1=3, y0=0, y1=2.6, rows=26, cols=26):
    """Pared troceada (obligatorio: >3 m en un solo cuad no se rasteriza)."""
    Vs, Fs, Cs = [], [], []
    for i in range(cols):
        for j in range(rows):
            xa = x0 + (x1 - x0) * i / cols
            xb = x0 + (x1 - x0) * (i + 1) / cols
            ya = y0 + (y1 - y0) * j / rows
            yb = y0 + (y1 - y0) * (j + 1) / rows
            V = np.array([[xa, ya, z], [xb, ya, z], [xb, yb, z], [xa, yb, z]], np.float32)
            off = sum(len(v) for v in Vs)
            F = np.array([[off, off + 1, off + 2], [off, off + 2, off + 3]], np.int32)
            Vs.append(V); Fs.append(F)
            shade = 0.85 + 0.15 * np.sin(i * 1.7 + j * 2.3)
            Cs.append(np.tile(WALL * shade, (2, 1)))
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


def shot(name, dist, fov, key, height=1.58):
    parts = figure(0, 0)
    Vp, Fp, Cp = compose(parts)
    Vw, Fw, Cw = wall(-0.9, -2.5, 2.5, 0, 2.4)
    V = np.vstack([Vp, Vw]); F = np.vstack([Fp, Fw + len(Vp)]); C = np.vstack([Cp, Cw])
    cam = E.Camera(np.array([0.0, height, dist], np.float32),
                   np.array([0.0, 1.56, 0.0], np.float32), fov=fov, W=W, H=H)
    t0 = time.time()
    t0 = time.time()
    buf, _ = RP.raster_shaded(V, F, C, cam, key=key, kc=(1.0, 0.94, 0.85),
                              amb=0.10, fill=0.34, rim=0.13, spec=0.10, shin=22.0)
    dt = (time.time() - t0) * 1000
    buf = E.vignette(buf, 0.30)
    buf = E.grade(buf, contrast=1.08, sat=1.02, lift=(0.006, 0.006, 0.010))
    img = E.srgb(buf)
    print(f"{name:14s} {dt:6.0f} ms  {len(F):5d} tris  -> probe_{name}.png")
    return img, dt


if __name__ == "__main__":
    from PIL import Image
    KEY = E.normalize(np.array([0.55, 0.62, 0.75], np.float32))
    shots = [("wide", 3.6, 46, KEY, 1.55),
             ("medium", 1.7, 42, KEY, 1.56),
             ("close", 0.62, 38, KEY, 1.60)]
    outs = []
    for nm, d, f, k, h in shots:
        img, _ = shot(nm, d, f, k, h)
        Image.fromarray(img).save(f"probe_{nm}.png")
        outs.append(img)

    sheet = np.concatenate(outs, axis=1)
    Image.fromarray(sheet).save("probe_A.png")
    print("mosaico ->", sheet.shape)
