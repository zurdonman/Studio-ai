"""
people.py — personajes realistas: cabeza escaneada + ojos + pelo + cuerpo vestido.

La cabeza es un escaneo real (LeePerrySmith, CC-BY 3.0, triplegangers) con su
textura de piel muestreada por vertice. Encima se montan globos oculares, pelo y
barba. El cuerpo es geometria simple PERO VESTIDA: ropa esconde anatomia.

Todo se devuelve ya como (V, F, VC) con color POR VERTICE (regla de render_pro).
"""
import numpy as np
import engine as E
import glb
import render_pro as RP

SKIN_TINT = {
    "clara":  np.array([1.10, 1.00, 0.96], np.float32),
    "media":  np.array([1.02, 0.88, 0.79], np.float32),
    "oliva":  np.array([0.95, 0.82, 0.70], np.float32),
    "morena": np.array([0.80, 0.62, 0.49], np.float32),
    "negra":  np.array([0.56, 0.41, 0.33], np.float32),
}

_CACHE = {}


def _head_mesh(s=1.0):
    """Cabeza normalizada (alto ~0.25 m) con color por vertice."""
    if "head" not in _CACHE:
        m = glb.load("models/LeePerrySmith.glb")[0]
        V = m["V"].astype(np.float32) / 34.0
        F = m["F"].astype(np.int32)
        # el escaneo ocupa tambien los hombros: se corta a lo ancho del craneo
        hx = 0.074
        keepv = np.abs(V[:, 0]) < hx
        F = F[keepv[F].all(1)]
        used = np.unique(F)
        remap = -np.ones(len(V), np.int32); remap[used] = np.arange(len(used))
        V, F = V[used], remap[F]
        from PIL import Image
        tex = np.asarray(Image.open("models/Map-COL.jpg").convert("RGB"), np.float32) / 255.0
        VC = glb.sample_tex(tex, m["UV"][used]).astype(np.float32)
        V, F, VC = RP.weld(V, F, VC)
        _CACHE["head"] = (V, F, VC)
    return _CACHE["head"]


def _sphere(parts, cx, cy, cz, r, col, seg=20, rings=14, sx=1.0, sy=1.0, sz=1.0):
    V, F = E.sphere(cx, cy, cz, r, seg=seg, rings=rings, sx=sx, sy=sy, sz=sz)
    V, F, VC = RP.weld(V, F, np.tile(np.asarray(col, np.float32), (len(V), 1)))
    parts.append((V, F, VC))


EYE_C = {sx: (sx * 0.0272, 0.0250, 0.0405) for sx in (-1, 1)}


def paint_eyes(col, V, s, iris_col=(0.20, 0.12, 0.07), open_=0.75):
    """Ojo pintado sobre el parpado del escaneo: elipse local, no mancha."""
    for sx in (-1, 1):
        cx, cy, cz = (v * s for v in EYE_C[sx])
        dx = (V[:, 0] - cx) / (0.0135 * s)
        dy = (V[:, 1] - cy) / (0.0058 * s)
        dz = V[:, 2] - cz
        near = dz > -0.002 * s
        d = np.sqrt(dx * dx + dy * dy)
        m = near & (d < 1.0)
        # x3.5 de brillo: el parpado casi no recibe luz y hay que compensarlo
        col[m] = np.array([0.66, 0.64, 0.61], np.float32) * 1.35
        di = np.sqrt((dx / 0.40) ** 2 + (dy / 0.98) ** 2)
        m2 = near & (di < 1.0)
        col[m2] = np.array(iris_col, np.float32) * 1.5
        m3 = near & (di < 0.42)
        col[m3] = np.array([0.05, 0.045, 0.045], np.float32)
        g = np.sqrt(((dx + 0.13) / 0.17) ** 2 + ((dy + 0.34) / 0.34) ** 2) < 1.0
        col[near & g] = np.clip(col[near & g] + 0.35, 0, 1)
        lash = near & (np.abs(dy + 1.02) < 0.30) & (np.abs(dx) < 1.0)
        col[lash] *= 0.35
        low = near & (np.abs(dy - 1.05) < 0.18) & (np.abs(dx) < 0.9)
        col[low] *= 0.70
    return col


def _hair(parts, s, style, col):
    V, F, _ = _head_mesh()
    VN = RP.vertex_normals(V, F)
    x, y, z = V[:, 0] / s, V[:, 1] / s, V[:, 2] / s
    # linea del pelo: alta en el centro de la frente, baja en sienes y nuca
    # linea del pelo: 0.068 de alto en la frente, 0.070 en los laterales,
    # y por detras baja hasta la nuca para no dejar un casco cortado
    back = np.clip(-z / 0.075, 0, 1)
    line = 0.070 - 0.10 * back
    scalp = y > line
    thick = np.where(scalp, 0.013 if style != "crop" else 0.0075, 0.0)
    if style == "bob":
        fall = np.clip((0.045 - y) / 0.16, 0, 1) ** 1.1
        side = np.clip((np.abs(x) - 0.040) / 0.028, 0, 1)
        behind = np.clip((-z + 0.01) / 0.06, 0, 1)
        thick += 0.036 * fall * np.maximum(side, behind)
    rng = np.random.default_rng(3)
    rough = rng.normal(0, 0.0011, len(V)) * (thick > 0)
    Vh = V + VN * ((thick + rough) * s)[:, None]
    keep = thick > 0
    Fh = F[keep[F].all(1)]
    if len(Fh):
        Vw, Fw, Cw = RP.weld(Vh, Fh, np.tile(np.asarray(col, np.float32), (len(Vh), 1)))
        parts.append((Vw, Fw, Cw))


def _brows(parts, s, col):
    for sx in (-1, 1):
        for i in range(3):
            w = (0.0125 - i * 0.0022) * s
            Vb, Fb = E.box(sx * (0.019 + i * 0.0080) * s, (0.0375 - i * 0.0012) * s,
                           (0.0600 - i * 0.0030) * s, w, 0.0038 * s, 0.0040 * s)
            Vw, Fw, Cw = RP.weld(Vb, Fb, np.tile(np.asarray(col, np.float32), (len(Vb), 1)))
            parts.append((Vw, Fw, Cw))


def head(cx=0.0, cy=0.0, cz=0.0, s=1.0, yaw=0.0, skin="media", hair="crop",
         hair_col=None, beard=0.0, eyes=True):
    V, F, VC = _head_mesh()
    V = V * s
    tint = SKIN_TINT.get(skin, SKIN_TINT["media"])
    col = np.clip(VC * tint[None, :], 0, 1)
    if beard > 0:
        ny, nz = V[:, 1] / s, V[:, 2] / s
        mask = ((-0.062 < ny) & (ny < 0.020) & (nz > -0.025)).astype(np.float32) * beard
        col = col * (1.0 - 0.30 * mask[:, None])

    col = paint_eyes(col, V, s, open_=1.0)
    parts = [(V.copy(), F.copy(), col)]
    _ = eyes
    hc = np.array([0.048, 0.033, 0.026], np.float32) if hair_col is None else np.asarray(hair_col, np.float32)
    _hair(parts, s, hair, hc)
    _brows(parts, s, hc * 0.85)

    M = E.rot_y(yaw)
    return [((V_ @ M.T) + np.array([cx, cy, cz], np.float32), F_, C_) for V_, F_, C_ in parts]


def _tube(parts, prof, col, seg=16, sx=0.0, sy=0.0, sz=0.0, rot=None, scale=(1, 1, 1)):
    V, F = E.lathe(prof, seg=seg)
    V = V * np.array(scale, np.float32)
    if rot is not None:
        V = V @ rot.T
    V = V + np.array([sx, sy, sz], np.float32)
    Vw, Fw, Cw = RP.weld(V, F, np.tile(np.asarray(col, np.float32), (len(V), 1)))
    parts.append((Vw, Fw, Cw))


def _boxm(parts, cx, cy, cz, a, b, c, col, rot=None):
    V, F = E.box(cx, cy, cz, a, b, c)
    if rot is not None:
        V = (V - np.array([cx, cy, cz], np.float32)) @ rot.T + np.array([cx, cy, cz], np.float32)
    Vw, Fw, Cw = RP.weld(V, F, np.tile(np.asarray(col, np.float32), (len(V), 1)))
    parts.append((Vw, Fw, Cw))


def _loft(parts, rings, col, closed_top=True, seg=32, smooth=True):
    """Superficie de revolucion ELIPTICA: cada anillo es (y, rx, rz).
    Asi el torso tiene hombros anchos y planos (z pequeno) y cintura estrecha."""
    Vs = []
    for (y, rx, rz) in rings:
        a = np.linspace(0, 2 * np.pi, seg, endpoint=False, dtype=np.float32)
        Vs.append(np.stack([np.cos(a) * rx, np.full(seg, y), np.sin(a) * rz], 1))
    V = np.vstack(Vs)
    F = []
    for i in range(len(rings) - 1):
        for j in range(seg):
            j2 = (j + 1) % seg
            a0 = i * seg + j; b0 = i * seg + j2
            c0 = (i + 1) * seg + j2; d0 = (i + 1) * seg + j
            F.append([a0, b0, c0]); F.append([a0, c0, d0])
    F = np.array(F, np.int32)
    # tapas: sin ellas se ve el interior de la ropa (los "pinchos")
    ctop = len(V)
    V = np.vstack([V, np.array([[0, rings[0][0], 0]], np.float32)])
    Ft = []
    for j in range(seg):
        Ft.append([ctop, (j + 1) % seg, j])
    cbot = len(V)
    V = np.vstack([V, np.array([[0, rings[-1][0], 0]], np.float32)])
    base = (len(rings) - 1) * seg
    for j in range(seg):
        Ft.append([cbot, base + j, base + (j + 1) % seg])
    F = np.vstack([F, np.array(Ft, np.int32)])
    Vw, Fw, Cw = RP.weld(V, F, np.tile(np.asarray(col, np.float32), (len(V), 1)))
    parts.append((Vw, Fw, Cw))


def body(cx, cy_sh, cz, s=1.0, yaw=0.0, shirt=(0.30, 0.34, 0.42),
         trousers=(0.13, 0.14, 0.17), seated=True, arms=(0.0, 0.0), skin="media",
         shoe=(0.05, 0.05, 0.055)):
    """Torso vestido con hombros inclinados + brazos + piernas.
    cy_sh = altura de la articulacion del hombro. Proporcion de adulto:
    hombro 0.42, codo 0.27, cadera -0.42 respecto al hombro."""
    shirt = np.array(shirt, np.float32)
    trousers = np.array(trousers, np.float32)
    skin_c = np.array([0.62, 0.45, 0.36], np.float32) * SKIN_TINT.get(skin, SKIN_TINT["media"]) * 0.92
    P = []
    # ---- torso: anillos (y, rx, rz). Hombros anchos y PLANOS, cintura estrecha.
    rings = [(0.045, 0.105, 0.078), (0.000, 0.150, 0.098), (-0.055, 0.176, 0.108),
             (-0.130, 0.170, 0.108), (-0.210, 0.158, 0.104), (-0.290, 0.152, 0.100),
             (-0.360, 0.158, 0.104), (-0.420, 0.166, 0.108)]
    _loft(P, rings, shirt, seg=34)
    # ---- cuello (piel) que sale del escote
    _loft(P, [(0.030, 0.052, 0.050), (-0.010, 0.050, 0.048), (-0.050, 0.056, 0.054)],
          skin_c, seg=18)
    # ---- brazos: hombro -> codo -> muneca con estrechamiento
    for sx, sw in ((-1, arms[0]), (1, arms[1])):
        ang = np.radians(8 + sw * 26)
        R = E.rot_x(ang)
        ox, oy = sx * 0.150, 0.010
        segs = [(0.052, 0.050, 0.010), (0.046, 0.046, -0.09), (0.040, 0.042, -0.20),
                (0.036, 0.040, -0.265)]
        Vs = []
        for (rx, rz, y) in segs:
            a = np.linspace(0, 2 * np.pi, 14, endpoint=False, dtype=np.float32)
            Vs.append(np.stack([np.cos(a) * rx + 0, np.full(14, y), np.sin(a) * rz], 1))
        V = np.vstack(Vs)
        F = []
        for i in range(len(segs) - 1):
            for j in range(14):
                j2 = (j + 1) % 14
                a0 = i * 14 + j; b0 = i * 14 + j2
                c0 = (i + 1) * 14 + j2; d0 = (i + 1) * 14 + j
                F.append([a0, b0, c0]); F.append([a0, c0, d0])
        F = np.array(F, np.int32)
        V = V @ R.T + np.array([ox, oy, 0.0], np.float32)
        Vw, Fw, Cw = RP.weld(V, F, np.tile(shirt, (len(V), 1)))
        P.append((Vw, Fw, Cw))
        # antebrazo (manga corta -> piel) del codo a la muneca
        L = 0.245
        Vb, Fb = E.lathe([(0.038, 0.0), (0.034, -0.09), (0.029, -L)], seg=12)
        Vb = Vb @ R.T + np.array([ox + np.sin(ang) * 0.0, oy - 0.265 * np.cos(ang),
                                  -0.265 * np.sin(ang)], np.float32)
        Vw, Fw, Cw = RP.weld(Vb, Fb, np.tile(skin_c, (len(Vb), 1)))
        P.append((Vw, Fw, Cw))
        # mano
        hx = ox
        hy = oy - (0.265 + L) * np.cos(ang)
        hz = -(0.265 + L) * np.sin(ang)
        _sphere(P, hx, hy, hz, 1.0, skin_c, 12, 10, sx=0.026, sy=0.048, sz=0.020)
    # ---- piernas
    if seated:
        for sx in (-1, 1):
            _boxm(P, sx * 0.082 * s, -0.520 * s, 0.150 * s, 0.115 * s, 0.150 * s, 0.380 * s, trousers)
            _boxm(P, sx * 0.082 * s, -0.740 * s, 0.335 * s, 0.100 * s, 0.300 * s, 0.120 * s, trousers * 0.94)
            _boxm(P, sx * 0.082 * s, -0.888 * s, 0.395 * s, 0.094 * s, 0.070 * s, 0.200 * s, shoe)
    else:
        for sx in (-1, 1):
            _loft(P, [(-0.400, 0.088, 0.088), (-0.60, 0.076, 0.078),
                      (-0.78, 0.060, 0.062), (-0.855, 0.052, 0.054)],
                  trousers, seg=14)
            # desplazar la pierna a su lado
            V, F, C = P.pop()
            P.append((V + np.array([sx * 0.080, 0, 0], np.float32), F, C))
            _boxm(P, sx * 0.080 * s, -0.895 * s, 0.030 * s, 0.092 * s, 0.065 * s, 0.215 * s, shoe)
    M = E.rot_y(yaw)
    return [((V_ @ M.T) + np.array([cx, cy_sh, cz], np.float32), F_, C_) for V_, F_, C_ in P]


def person(cx, cy_feet, cz, yaw=0.0, s=1.0, seated=True, skin="media", hair="crop",
           hair_col=None, beard=0.0, shirt=(0.30, 0.34, 0.42), trousers=(0.13, 0.14, 0.17),
           arms=(0.0, 0.0), eyes=True):
    """Persona completa. cy_feet = suelo. Sentada: hombros a 0.62+0.40. De pie: 0.79+0.40."""
    sh = cy_feet + (1.02 if seated else 1.39)
    head_y = sh + 0.205
    out = body(cx, sh, cz, s=s, yaw=yaw, shirt=shirt, trousers=trousers,
               seated=seated, arms=arms, skin=skin)
    out += head(cx, head_y, cz, s=s, yaw=yaw, skin=skin, hair=hair,
                hair_col=hair_col, beard=beard, eyes=eyes)
    return out


def flatten(parts):
    """Une piezas ya coloreadas por vertice. No desuelda: cada pieza conserva su malla."""
    Vs, Fs, Cs, off = [], [], [], 0
    for V, F, C in parts:
        Vs.append(V); Fs.append(F + off); Cs.append(C); off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)
