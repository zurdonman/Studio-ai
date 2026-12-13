"""
Code-to-video 3D — motor propio.
Rasterizador de triángulos + iluminacion + niebla, en numpy puro. Sin GPU, sin three.js.
Todas las funciones de tiempo son PURAS: reciben `t` y devuelven estado.
Un mismo `t` produce siempre el mismo pixel -> render determinista.
"""
import numpy as np

# ---------------------------------------------------------------- utilidades
def srgb(c):
    """Color lineal 0..1 -> bytes sRGB."""
    c = np.clip(c, 0.0, 1.0)
    return (255.0 * np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1/2.4) - 0.055)).astype(np.uint8)

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def ease(a, b, x):
    return a + (b - a) * smoothstep(0.0, 1.0, x)

def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)

def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)

# ---------------------------------------------------------------- mallas
def disc(cx, cz, y, r, seg=28):
    """Disco horizontal: centro + anillo, con abanico de triangulos."""
    a = np.linspace(0, 2*np.pi, seg, endpoint=False, dtype=np.float32)
    ring = np.stack([cx + r*np.cos(a), np.full_like(a, y), cz + r*np.sin(a)], 1)
    V = np.vstack([np.array([[cx, y, cz]], dtype=np.float32), ring]).astype(np.float32)
    F = []
    for j in range(seg):
        F.append([0, 1 + j, 1 + (j + 1) % seg])
    return V, np.array(F, np.int32)

def box(cx, cy, cz, sx, sy, sz, ry=0.0):
    """Caja: 8 vertices, 12 triangulos."""
    x, y, z = sx/2, sy/2, sz/2
    V = np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],
                  [-x,-y, z],[x,-y, z],[x,y, z],[-x,y, z]], dtype=np.float32)
    V = V @ rot_y(ry).T + np.array([cx, cy, cz], dtype=np.float32)
    F = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
                  [3,2,6],[3,6,7],[0,3,7],[0,7,4],[1,5,6],[1,6,2]], dtype=np.int32)
    return V, F

def lathe(profile, seg=40, ry=0.0, center=(0,0,0)):
    """Revolucion de un perfil [(radio, altura), ...] alrededor del eje Y."""
    n = len(profile)
    ang = np.linspace(0, 2*np.pi, seg, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    V = np.zeros((n*seg, 3), dtype=np.float32)
    for i, (r, h) in enumerate(profile):
        V[i*seg:(i+1)*seg] = np.stack([r*ca, np.full(seg, h, np.float32), r*sa], 1)
    F = []
    for i in range(n-1):
        for j in range(seg):
            a = i*seg + j
            b = i*seg + (j+1) % seg
            F.append([a, b, b+seg]); F.append([a, b+seg, a+seg])
    F = np.array(F, dtype=np.int32)
    V = V @ rot_y(ry).T + np.array(center, dtype=np.float32)
    return V, F

def sphere(cx, cy, cz, r, seg=22, rings=14, sx=1.0, sy=1.0, sz=1.0):
    V, F = [], []
    for i in range(rings+1):
        v = np.pi * i / rings
        for j in range(seg):
            u = 2*np.pi * j / seg
            V.append([cx + r*sx*np.sin(v)*np.cos(u), cy + r*sy*np.cos(v), cz + r*sz*np.sin(v)*np.sin(u)])
    V = np.array(V, dtype=np.float32)
    for i in range(rings):
        for j in range(seg):
            a = i*seg + j; b = i*seg + (j+1) % seg
            F.append([a, b, b+seg]); F.append([a, b+seg, a+seg])
    return V, np.array(F, dtype=np.int32)

def merge(*parts):
    """Une mallas aplicando transformacion + color por pieza."""
    Vs, Fs = [], []
    off = 0
    for V, F in parts:
        Vs.append(V); Fs.append(F + off); off += len(V)
    return np.vstack(Vs), np.vstack(Fs)

def xform(mesh, M=None, T=(0,0,0)):
    V, F = mesh
    V = V.copy()
    if M is not None:
        V = V @ M.T
    V = V + np.array(T, dtype=np.float32)
    return V, F

# ---------------------------------------------------------------- camara
class Camera:
    def __init__(self, pos, target, fov=55.0, W=1080, H=1920):
        self.pos = np.array(pos, dtype=np.float32)
        self.W, self.H = W, H
        self.f = 0.5 * H / np.tan(np.radians(fov) / 2)
        self.set_target(target)

    def set_target(self, target):
        t = np.array(target, dtype=np.float32)
        f = normalize(t - self.pos)
        up = np.array([0.0, 1.0, 0.0], np.float32)
        if abs(float(np.dot(f, up))) > 0.999:
            up = np.array([0.0, 0.0, 1.0], np.float32)
        r = normalize(np.cross(f, up))
        u = np.cross(r, f)
        self.R = np.stack([r, u, f]).astype(np.float32)  # filas = ejes de camara

    def project(self, V):
        """Devuelve (sx, sy, z) en pixeles. z = profundidad de vista (frente > 0)."""
        p = V - self.pos
        c = p @ self.R.T          # (n,3) en espacio de camara
        z = c[:, 2]
        zz = np.where(z > 1e-4, z, 1e-4)
        sx = self.W * 0.5 + self.f * c[:, 0] / zz
        sy = self.H * 0.5 - self.f * c[:, 1] / zz
        return sx, sy, z

# ---------------------------------------------------------------- raster
def raster(V, F, colors, cam, light_dir, back=False, near=0.05, light2=None, col2=None, rim=0.10, amb=0.30):
    """
    Rasteriza los triangulos que miran a camara.
    back=True dibuja las caras traseras (para siluetas invertidas / halos).
    Devuelve (buf, zbuf) en color lineal float32.
    """
    W, H = cam.W, cam.H
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    colors = np.asarray(colors, np.float32)
    buf = np.zeros((H, W, 3), np.float32)
    zbuf = np.full((H, W), np.inf, np.float32)

    sx, sy, z = cam.project(V)

    # normales de cara en espacio de mundo + culling por direccion a camara
    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    p0, p1, p2 = V[i0], V[i1], V[i2]
    n = normalize(np.cross(p1 - p0, p2 - p0))
    cen = (p0 + p1 + p2) / 3.0
    view = normalize(cam.pos - cen)
    facing = np.sum(n * view, axis=1)

    keep = (z[i0] > near) & (z[i1] > near) & (z[i2] > near)
    keep &= (facing < 0) if back else (facing > 0)

    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return buf, zbuf

    # sombreado: lambert + ambiente + un poco de rim
    lam = np.clip(np.sum(n[idx] * light_dir, axis=1), 0.0, 1.0)
    shade = amb + 0.85 * lam
    col = colors[idx] * shade[:, None]
    if light2 is not None:
        lam2 = np.clip(np.sum(n[idx] * light2, axis=1), 0.0, 1.0) ** 1.5
        # col2=None: el contraluz tiñe con el PROPIO material (si no, aplana todo
        # a un color plano y la cara se convierte en una mancha blanca)
        tint = colors[idx] if col2 is None else col2[None, :] * colors[idx] * 6.0
        col = col + tint * (lam2[:, None] * 0.85)
    col += rim * np.clip(1.0 - np.abs(np.sum(n[idx] * view[idx], axis=1)), 0, 1)[:, None]

    # coordenadas por CARA (recogiendo los 3 vertices de cada triangulo)
    a, b, c = i0[idx], i1[idx], i2[idx]
    X = np.stack([sx[a], sx[b], sx[c]], axis=1)
    Y = np.stack([sy[a], sy[b], sy[c]], axis=1)
    Z = np.stack([z[a], z[b], z[c]], axis=1)

    xmin = np.clip(np.floor(X.min(1)).astype(np.int32), 0, W-1)
    xmax = np.clip(np.ceil(X.max(1)).astype(np.int32), 0, W-1)
    ymin = np.clip(np.floor(Y.min(1)).astype(np.int32), 0, H-1)
    ymax = np.clip(np.ceil(Y.max(1)).astype(np.int32), 0, H-1)
    ok = (xmax > xmin) & (ymax > ymin)
    if not ok.any():
        return buf, zbuf

    sub = np.nonzero(ok)[0]
    X, Y, Z, col, xmin, xmax, ymin, ymax = X[sub], Y[sub], Z[sub], col[sub], xmin[sub], xmax[sub], ymin[sub], ymax[sub]

    for k in range(len(sub)):
        x0, x1, y0, y1 = xmin[k], xmax[k], ymin[k], ymax[k]
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        ax, ay = X[k, 0], Y[k, 0]
        bx, by = X[k, 1], Y[k, 1]
        cx, cy = X[k, 2], Y[k, 2]
        d = (by - cy)*(ax - cx) + (cx - bx)*(ay - cy)
        if abs(d) < 1e-9:
            continue
        w0 = ((by - cy)*(xs - cx) + (cx - bx)*(ys - cy)) / d
        w1 = ((cy - ay)*(xs - cx) + (ax - cx)*(ys - cy)) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        # 1/z interpolado en pantalla = correcto en perspectiva
        iz = w0 / Z[k, 0] + w1 / Z[k, 1] + w2 / Z[k, 2]
        depth = 1.0 / np.maximum(iz, 1e-8)
        box_zb = zbuf[y0:y1+1, x0:x1+1]
        take = inside & (depth < box_zb)
        if not take.any():
            continue
        box_zb[take] = depth[take]
        c = col[k]
        bb = buf[y0:y1+1, x0:x1+1]
        for ch in range(3):
            bb[..., ch][take] = c[ch]
    return buf, zbuf

# ---------------------------------------------------------------- post
def vignette(buf, amount=0.42):
    H, W = buf.shape[:2]
    yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    r = np.sqrt(xx*xx + yy*yy) / 1.4142
    v = 1.0 - amount * (r ** 2.2)
    return buf * v[..., None]

def grade(buf, contrast=1.10, sat=1.06, lift=(0.012, 0.014, 0.030), gain=(1.02, 1.00, 0.98)):
    """Grado: un pelin teal/amber, contraste, ligero lift en sombras."""
    b = buf * np.array(gain, np.float32)
    b = (b - 0.5) * contrast + 0.5
    lum = b @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    b = lum[..., None] + sat * (b - lum[..., None])
    b = b + np.array(lift, np.float32)
    return np.clip(b, 0.0, 1.0)

def grain(buf, seed, amount=0.016):
    rng = np.random.default_rng(abs(int(seed)) % (2**32))
    n = rng.normal(0.0, amount, buf.shape[:2]).astype(np.float32)
    return buf + n[..., None]
