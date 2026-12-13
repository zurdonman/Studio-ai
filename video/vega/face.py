"""
face.py — cabeza humana v2, construida con medidas reales.

Cambios frente a la v1 (que salia "muñeco"):
  · los ojos se colocan EN LA SUPERFICIE (se evalua la elipsoide desplazada), no a ojo
  · las cuencas se excavan de verdad y el globo ocular asoma entre parpados
  · la nariz es un loft (dorso + punta + alas), no una esfera pegada
  · los labios son dos bandas curvadas con filtro y comisuras, y linea oscura
  · el pelo tiene raya al lado, no es un casco
  · proporcion: ojos a media altura craneal, menton a 0.115 del centro

Medidas (adulto, metros): craneo 0.152 ancho x 0.196 alto x 0.200 fondo.
"""
import numpy as np
import engine as E

SKIN = np.array([0.60, 0.41, 0.325], np.float32)
SKIN_D = np.array([0.42, 0.25, 0.215], np.float32)
SCLERA = np.array([0.82, 0.80, 0.77], np.float32)
IRIS = np.array([0.20, 0.135, 0.085], np.float32)
PUPIL = np.array([0.015, 0.013, 0.012], np.float32)
HAIR = np.array([0.050, 0.034, 0.026], np.float32)
HAIR2 = np.array([0.085, 0.060, 0.042], np.float32)
BROW = np.array([0.062, 0.042, 0.032], np.float32)
LIP = np.array([0.46, 0.255, 0.235], np.float32)
TEETH = np.array([0.84, 0.81, 0.75], np.float32)

RX, RY, RZ = 0.0755, 0.0980, 0.0885      # semiejes del craneo


def _relief(x, y, z):
    """Desplazamiento radial (metros) del craneo en coordenadas normalizadas."""
    front = np.clip(z, 0, 1) ** 1.15
    back = np.clip(-z, 0, 1) ** 1.5

    def g(dx, dy, sx, sy):
        return np.exp(-((dx / sx) ** 2 + (dy / sy) ** 2))

    d = np.zeros(len(x), np.float32)
    d += 0.014 * g(x, y - 0.30, 0.50, 0.30) * front          # frente
    for s in (-1, 1):
        d -= 0.020 * g(x - s * 0.36, y - 0.06, 0.155, 0.115) * front  # cuenca
        d += 0.009 * g(x - s * 0.36, y - 0.235, 0.19, 0.055) * front  # arco superciliar
        d += 0.010 * g(x - s * 0.52, y + 0.02, 0.17, 0.14) * front    # pomulo
        d -= 0.012 * g(x - s * 0.42, y + 0.30, 0.16, 0.14) * front    # mejilla
        d -= 0.010 * g(x - s * 0.60, y + 0.10, 0.14, 0.20) * front    # sien
        d += 0.008 * g(x - s * 0.62, y + 0.36, 0.16, 0.16) * front    # mandibula
    d += 0.011 * g(x, y + 0.02, 0.06, 0.20) * np.clip(z, 0, 1) ** 2   # dorso nasal
    d -= 0.008 * g(x, y + 0.30, 0.13, 0.035) * front                  # surco nasolabial
    d += 0.013 * g(x, y + 0.62, 0.17, 0.11) * front                    # menton
    d -= 0.007 * g(x, y - 0.02, 1.6, 1.6) * back                       # nuca plana
    return d


def _skull(seg=56, rings=44):
    V, F = E.sphere(0, 0, 0, 1.0, seg=seg, rings=rings)
    n = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    d = _relief(n[:, 0], n[:, 1], n[:, 2])
    V = (V * np.array([RX, RY, RZ], np.float32)) + n * d[:, None]
    return V, F


def _surface(u, v, out=0.0):
    """Punto de la superficie desplazada en (u=lateral, v=vertical) normalizados.
    Devuelve (punto, normal aproximada)."""
    r = np.sqrt(max(0.0, 1.0 - u * u - v * v))
    n = np.array([u, v, r], np.float32)
    d = _relief(np.array([u]), np.array([v]), np.array([r]))
    p = n * np.array([RX, RY, RZ], np.float32) + n * float(d[0])
    return p + n * out


def head(cx=0.0, cy=1.60, cz=0.0, s=1.0, yaw=0.0, mouth=0.0, blink=0.0):
    """Cabeza completa. mouth 0..1 (hablando), blink 0..1 (cerrando parpados)."""
    P = []

    def add(V, F, c):
        c = np.asarray(c, np.float32)
        if c.ndim == 1:
            c = np.tile(c, (len(F), 1))
        if len(F):
            P.append((V, F, c))

    V, F = _skull()
    add(V, F, SKIN)

    EYE_U, EYE_V = 0.395, -0.045
    for sx in (-1, 1):
        pe = _surface(sx * EYE_U, EYE_V, -0.014)      # centro del globo, hundido 14 mm
        px, py, pz = pe
        r_eye = 0.0122
        Vs, Fs = E.sphere(px, py, pz, r_eye, seg=18, rings=14)
        add(Vs, Fs, SCLERA)
        # iris y pupila orientados hacia delante
        Vi, Fi = E.sphere(px, py, pz + r_eye * 0.62, r_eye * 0.46, seg=14, rings=12, sz=0.55)
        add(Vi, Fi, IRIS)
        Vp, Fp = E.sphere(px, py, pz + r_eye * 0.86, r_eye * 0.22, seg=10, rings=8, sz=0.5)
        add(Vp, Fp, PUPIL)
        # parpado superior: casquete de piel apoyado sobre el globo
        lid_y = py + r_eye * (1.02 - 0.62 * blink)
        Vl, Fl = E.sphere(px, lid_y - r_eye * 0.26, pz + r_eye * 0.10,
                          r_eye * 1.34, seg=20, rings=14, sy=0.62, sz=0.92)
        keep = Vl[:, 1] > lid_y - r_eye * 0.30
        add(Vl, Fl[keep[Fl].all(1)], SKIN * 0.94)
        # parpado inferior
        Vl2, Fl2 = E.sphere(px, py - r_eye * 0.86, pz + r_eye * 0.10,
                            r_eye * 1.30, seg=20, rings=14, sy=0.55, sz=0.92)
        keep2 = Vl2[:, 1] < py - r_eye * 0.62
        add(Vl2, Fl2[keep2[Fl2].all(1)], SKIN * 0.86)
        # ceja: tres segmentos siguiendo el arco superciliar
        for i, (du, h, ln, tilt) in enumerate([(-0.055, 0.0, 0.30, 0.30),
                                               (0.02, 0.012, 0.34, 0.10),
                                               (0.10, 0.004, 0.26, -0.25)]):
            u = EYE_U + du * 0.20
            pb = _surface(sx * u, EYE_V + 0.150, 0.004)
            Vs2, Fs2 = E.box(pb[0], pb[1] + h * 0.02, pb[2], ln * 0.055, 0.0042, 0.0075)
            R = E.rot_y(tilt * 0.5) @ E.rot_x(-tilt)
            Vs2 = (Vs2 - pb) @ R.T + pb
            add(Vs2, Fs2, BROW)
        # oreja: lamina con helice
        Ve, Fe = E.sphere(sx * 0.0755, -0.012, -0.008, 1.0, seg=16, rings=14,
                          sx=0.0055, sy=0.030, sz=0.019)
        add(Ve, Fe, SKIN * 0.97)

    # ---------------- nariz: loft de 4 secciones (dorso -> punta -> base)
    secs = [(0.0, 0.030, 0.0125, 0.006), (0.0, 0.012, 0.0165, 0.011),
            (-0.012, -0.008, 0.0200, 0.015), (-0.020, -0.026, 0.0215, 0.017)]
    rings = []
    base_z = 0.0790
    for (dy, dz, w, h) in secs:
        nn = 14
        a = np.linspace(0, np.pi, nn, dtype=np.float32)
        yy = np.cos(a) * h + dy
        zz = np.sin(a) * 0.011 + base_z + dz
        xx = np.cos(a) * 0 + np.linspace(-w, w, nn, dtype=np.float32)
        # seccion eliptica: x lateral, y vertical, z hacia fuera
        ang = np.linspace(-np.pi, np.pi, nn, endpoint=False, dtype=np.float32)
        xx = np.sin(ang) * w
        yy = np.cos(ang) * h + dy
        zz = np.full(nn, base_z + dz, np.float32)
        rings.append(np.stack([xx, yy, zz], 1))
    Vn = []; Fn = []
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        off = i * len(r0)
        for j in range(len(r0)):
            j2 = (j + 1) % len(r0)
            Fn.append([off + j, off + j2, off + len(r0) + j2])
            Fn.append([off + j, off + len(r0) + j2, off + len(r0) + j])
    Vn = np.vstack(rings)
    add(Vn, np.array(Fn, np.int32), SKIN * 1.02)
    # alas de la nariz
    for sx in (-1, 1):
        Va, Fa = E.sphere(sx * 0.0165, -0.0225, 0.0700, 1.0, seg=14, rings=12,
                          sx=0.0075, sy=0.0080, sz=0.0085)
        add(Va, Fa, SKIN * 0.98)

    # ---------------- labios: dos bandas + linea + dientes
    open_amt = 0.0016 + 0.011 * mouth
    for sgn, y0, hh, wide, col in [(1, -0.0455 - open_amt, 0.0062, 0.0250, LIP * 1.06),
                                   (-1, -0.0625 - open_amt * 1.5, 0.0074, 0.0232, LIP)]:
        ang = np.linspace(-1.0, 1.0, 13, dtype=np.float32)
        pts = []
        for a in ang:
            u = a * 0.44
            v = (y0 + 0.0042) / RY
            p = _surface(u, v, 0.0022)
            pts.append(p)
        pts = np.array(pts, np.float32)
        # banda: se extruye hacia fuera
        Vs = []
        for p in pts:
            for dz in (0.0, 0.0042):
                for dy in (-hh * 0.5, hh * 0.5):
                    Vs.append([p[0], p[1] + dy, p[2] + dz])
        Vs = np.array(Vs, np.float32)
        nb = len(pts)
        Fs = []
        for i in range(nb - 1):
            a0 = i * 4; a1 = (i + 1) * 4
            Fs += [[a0, a1, a1 + 2], [a0, a1 + 2, a0 + 2],      # cara frontal
                   [a0 + 2, a1 + 2, a1 + 3], [a0 + 2, a1 + 3, a0 + 3]]
        add(Vs, np.array(Fs, np.int32), col)
    if mouth > 0.05:
        Vz, Fz = E.box(0.0, -0.0555 - open_amt, 0.0745, 0.030, 0.008, 0.004)
        add(Vz, Fz, TEETH)

    # ---------------- pelo: calota con raya al lado
    seg, rows = 40, 22
    U = np.linspace(0, 2 * np.pi, seg, endpoint=False, dtype=np.float32)
    Vv = np.linspace(0.02, 1.0, rows, dtype=np.float32)
    Vs = []; Fs = []
    for i, v in enumerate(Vv):
        th = v * (np.pi * 0.56)
        for u in U:
            n = np.array([np.sin(th) * np.cos(u), np.cos(th), np.sin(th) * np.sin(u)], np.float32)
            d = _relief(np.array([n[0]]), np.array([n[1]]), np.array([n[2]]))
            p = n * np.array([RX, RY, RZ], np.float32) + n * (float(d[0]) + 0.006)
            # flequillo: se levanta un poco en la frente
            if p[2] > 0:
                p[1] += 0.004 * float(np.clip(1.0 - abs(p[2]) * 6, 0, 1))
            Vs.append(p)
    off = 0
    for i in range(rows - 1):
        for j in range(seg):
            j2 = (j + 1) % seg
            a = i * seg + j; b = i * seg + j2
            c = (i + 1) * seg + j2; d = (i + 1) * seg + j
            Fs.append([a, b, c]); Fs.append([a, c, d])
    Vs = np.array(Vs, np.float32); Fs = np.array(Fs, np.int32)
    # raya: se oscurece una franja lateral
    C = np.tile(HAIR, (len(Fs), 1))
    cen = Vs[Fs].mean(1)
    part = (np.abs(cen[:, 0] - 0.022) < 0.006) & (cen[:, 1] > 0.02)
    C[part] = SKIN * 0.55
    add(Vs, Fs, C)
    # nuca
    Vb, Fb = E.sphere(0, -0.012, -0.070, 1.0, seg=24, rings=18, sx=0.072, sy=0.072, sz=0.030)
    add(Vb, Fb, HAIR)

    # ---------------- cuello
    Vc, Fc = E.lathe([(0.039, -0.090), (0.040, -0.125), (0.047, -0.165),
                      (0.070, -0.195), (0.100, -0.215)], seg=22)
    add(Vc, Fc, SKIN * 0.84)

    M = E.rot_y(yaw)
    out = []
    for V_, F_, C_ in P:
        V_ = (V_ * s) @ M.T + np.array([cx, cy, cz], np.float32)
        out.append((V_, F_, C_))
    return out


def torso(cx, cy, cz, s=1.0, yaw=0.0, shirt=np.array([0.34, 0.40, 0.50], np.float32),
          seated=True, arm_l=0.0, arm_r=0.0):
    """Torso con hombros, brazos y (si seated) piernas dobladas."""
    P = []
    prof = [(0.075, 0.00), (0.115, 0.055), (0.155, 0.135), (0.170, 0.210),
            (0.172, 0.290), (0.160, 0.360), (0.128, 0.415), (0.085, 0.445)]
    Vt, Ft = E.lathe(prof, seg=26)
    P.append((Vt, Ft, np.tile(shirt, (len(Ft), 1))))
    for sx, extra in ((-1, arm_l), (1, arm_r)):
        # hombro + brazo + antebrazo
        Vs, Fs = E.sphere(sx * 0.170, 0.395, 0.0, 1.0, seg=16, rings=12,
                          sx=0.055, sy=0.055, sz=0.055)
        P.append((Vs, Fs, np.tile(shirt * 1.06, (len(Fs), 1))))
        ang = np.radians(12 + extra * 20)
        La = 0.290
        Vb, Fb = E.lathe([(0.048, 0.0), (0.044, -0.09), (0.038, -0.19), (0.036, -La)], seg=14)
        Vb[:, 0] += 0
        R = E.rot_x(ang)
        Vb = Vb @ R.T
        Vb = Vb + np.array([sx * 0.175, 0.395, 0.0], np.float32)
        P.append((Vb, Fb, np.tile(shirt, (len(Fb), 1))))
        # mano
        Vm, Fm = E.sphere(sx * 0.175, 0.395 - La * np.cos(ang), La * np.sin(ang) * 0.6,
                          1.0, seg=12, rings=10, sx=0.028, sy=0.045, sz=0.020)
        P.append((Vm, Fm, np.tile(SKIN * 0.95, (len(Fm), 1))))
    if seated:
        for sx in (-1, 1):
            # muslo horizontal + pantorrilla vertical
            Vth, Fth = E.box(sx * 0.085, -0.02, 0.135, 0.115, 0.145, 0.360)
            P.append((Vth, Fth, np.tile(shirt * 0.62, (len(Fth), 1))))
            Vsh, Fsh = E.box(sx * 0.085, -0.235, 0.315, 0.105, 0.290, 0.120)
            P.append((Vsh, Fsh, np.tile(shirt * 0.55, (len(Fsh), 1))))
    M = E.rot_y(yaw)
    out = []
    for V_, F_, C_ in P:
        V_ = (V_ * s) @ M.T + np.array([cx, cy, cz], np.float32)
        out.append((V_, F_, C_))
    return out
