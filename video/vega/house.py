"""
house.py — la casa de LOS VEGA. Todo troceado (el rasterizador no rellena caras
gigantes) y con color por vertice.

Habitaciones (metros, Y arriba):
  salon   : x -3.2..3.2, z -3.4..3.4, alto 2.70
  cocina  : x  3.4..7.0, z -3.4..1.0, alto 2.55, abre al salon por el pasaplatos
  pasillo : x -1.1..1.1, z  3.4..7.6, alto 2.60
  sotano  : debajo del pasillo (y -2.6..0), escalera en z 6.2..
"""
import numpy as np
import engine as E
import render_pro as RP

# ------------------------------------------------------------------ paleta
WALL = np.array([0.74, 0.70, 0.62], np.float32)
WALL2 = np.array([0.66, 0.63, 0.56], np.float32)
CEIL = np.array([0.80, 0.78, 0.73], np.float32)
FLOOR = np.array([0.30, 0.20, 0.13], np.float32)      # parquet
FLOOR2 = np.array([0.27, 0.18, 0.12], np.float32)
TILE = np.array([0.62, 0.62, 0.58], np.float32)        # cocina
WOOD = np.array([0.26, 0.16, 0.10], np.float32)
WOOD_D = np.array([0.15, 0.09, 0.06], np.float32)
SOFA = np.array([0.22, 0.26, 0.30], np.float32)
FABRIC = np.array([0.42, 0.36, 0.26], np.float32)
WHITE = np.array([0.84, 0.83, 0.80], np.float32)
STEEL = np.array([0.55, 0.56, 0.57], np.float32)
BLACK = np.array([0.04, 0.04, 0.045], np.float32)
DOOR = np.array([0.36, 0.24, 0.15], np.float32)
CONC = np.array([0.30, 0.29, 0.27], np.float32)

rng = np.random.default_rng(11)


def _quad(P, a, b, c, d, col, jitter=0.0):
    """Quad con color por vertice (y micro-variacion para que no sea plano)."""
    V = np.array([a, b, c, d], np.float32)
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    col = np.asarray(col, np.float32)
    if jitter:
        k = 1.0 + rng.normal(0, jitter, (4, 1))
        C = np.clip(col[None, :] * k, 0, 1)
    else:
        C = np.tile(col, (4, 1))
    P.append((V, F, C))


def _box(P, cx, cy, cz, sx, sy, sz, col, rot=None, jitter=0.03):
    V, F = E.box(cx, cy, cz, sx, sy, sz)
    if rot is not None:
        V = (V - np.array([cx, cy, cz], np.float32)) @ rot.T + np.array([cx, cy, cz], np.float32)
    k = 1.0 + rng.normal(0, jitter, (len(V), 1))
    C = np.clip(np.asarray(col, np.float32)[None, :] * k, 0, 1)
    P.append((V, F, C))


def _cyl(P, cx, cy, cz, r, h, col, seg=20, ry=0.0):
    V, F = E.lathe([(r, 0.0), (r, h)], seg=seg)
    if ry:
        V = V @ E.rot_y(ry).T
    V = V + np.array([cx, cy, cz], np.float32)
    C = np.tile(np.asarray(col, np.float32), (len(V), 1))
    P.append((V, F, C))


def segmented_wall(P, axis, fixed, a0, a1, y0, y1, col, step=1.6, thick=0.10, flip=False,
                  jitter=0.02, door=None):
    """Pared troceada en trozos <=1.6 m. axis 'x' (la pared corre en x) o 'z'."""
    n = max(1, int(np.ceil((a1 - a0) / step)))
    for i in range(n):
        s0 = a0 + (a1 - a0) * i / n
        s1 = a0 + (a1 - a0) * (i + 1) / n
        if door and door[0] < (s0 + s1) / 2 < door[1]:
            continue
        if axis == "x":
            a = (s0, y0, fixed); b = (s1, y0, fixed)
            c = (s1, y1, fixed); d = (s0, y1, fixed)
        else:
            a = (fixed, y0, s0); b = (fixed, y0, s1)
            c = (fixed, y1, s1); d = (fixed, y1, s0)
        k = 1.0 + rng.normal(0, jitter, (4, 1))
        colv = np.clip(np.asarray(col, np.float32)[None, :] * k, 0, 1)
        V = np.array([a, b, c, d], np.float32)
        F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        P.append((V, F, colv))
        if flip:              # doble cara: el otro lado de la pared
            F2 = np.array([[0, 2, 1], [0, 3, 2]], np.int32)
            P.append((V.copy(), F2, colv * 0.92))


def segmented_floor(P, x0, x1, z0, z1, y, col, step=1.6, tiley=False, jitter=0.03,
                    face="up"):
    nx = max(1, int(np.ceil((x1 - x0) / step)))
    nz = max(1, int(np.ceil((z1 - z0) / step)))
    for i in range(nx):
        for j in range(nz):
            a = (x0 + (x1 - x0) * i / nx, y, z0 + (z1 - z0) * j / nz)
            b = (x0 + (x1 - x0) * (i + 1) / nx, y, a[2])
            c = (b[0], y, z0 + (z1 - z0) * (j + 1) / nz)
            d = (a[0], y, c[2])
            cc = col if not tiley else (col if (i + j) % 2 == 0 else col * 0.94)
            k = 1.0 + rng.normal(0, jitter, (4, 1))
            colv = np.clip(np.asarray(cc, np.float32)[None, :] * k, 0, 1)
            # winding: normal hacia +y (suelo) o hacia -y (techo)
            V = np.array([d, c, b, a], np.float32) if face == "up" else np.array([a, b, c, d], np.float32)
            F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
            P.append((V, F, colv))


# ------------------------------------------------------------------ estancias
def salon():
    P = []
    # suelo y techo
    segmented_floor(P, -3.3, 3.3, -3.5, 3.5, 0.0, FLOOR)
    segmented_floor(P, -3.3, 3.3, -3.5, 3.5, 2.70, CEIL, jitter=0.01, face="down")
    # paredes (x = +-3.3, z = +-3.5), doble cara
    segmented_wall(P, "z", -3.3, -3.5, 3.5, 0.0, 2.70, WALL, flip=True)
    segmented_wall(P, "z", 3.3, -3.5, 3.5, 0.0, 2.70, WALL, flip=True)
    segmented_wall(P, "x", -3.5, -3.3, 3.3, 0.0, 2.70, WALL2, flip=True)
    # pared norte con hueco de pasillo (x -1.1..1.1)
    segmented_wall(P, "x", 3.5, -3.3, -1.1, 0.0, 2.70, WALL, flip=True)
    segmented_wall(P, "x", 3.5, 1.1, 3.3, 0.0, 2.70, WALL, flip=True)
    segmented_wall(P, "x", 3.5, -1.1, 1.1, 2.10, 2.70, WALL, flip=True)

    # zocalo
    _box(P, 0, 0.06, -3.44, 6.6, 0.12, 0.03, WOOD_D)

    # --- sofa grande de cara a la TV (z negativo)
    _box(P, 0.0, 0.28, 1.55, 2.10, 0.30, 0.85, SOFA)
    _box(P, 0.0, 0.42, 2.02, 2.10, 0.40, 0.18, SOFA)
    for sx in (-1, 1):
        _box(P, sx * 1.12, 0.36, 1.55, 0.18, 0.32, 0.85, SOFA * 1.05)
    for i in range(3):
        _box(P, -0.70 + i * 0.70, 0.46, 1.42, 0.62, 0.10, 0.62, FABRIC * (0.9 + 0.05 * i))

    # --- mesa de centro con mantel
    _box(P, 0.0, 0.36, 0.35, 1.20, 0.06, 0.62, WOOD)
    for sx in (-1, 1):
        for sz in (-1, 1):
            _box(P, sx * 0.52, 0.18, 0.35 + sz * 0.25, 0.06, 0.36, 0.06, WOOD_D)

    # --- mesa de comedor + sillas (centro-derecha)
    _box(P, 1.85, 0.74, -1.10, 1.55, 0.07, 0.95, WOOD)
    _box(P, 1.85, 0.70, -1.10, 1.20, 0.32, 0.60, FABRIC)      # mantel
    for sx in (-1, 1):
        for sz in (-1, 1):
            _box(P, 1.85 + sx * 0.66, 0.36, -1.10 + sz * 0.40, 0.07, 0.72, 0.07, WOOD_D)
    for i, (sx, sz) in enumerate([(-1.0, 0), (1.0, 0), (0, -1.0), (0, 1.0)]):
        cx = 1.85 + sx * 1.0
        cz = -1.10 + sz * 0.75
        if sx != 0:
            _box(P, cx, 0.44, cz, 0.46, 0.06, 0.46, WOOD)
            _box(P, cx, 0.70, cz + 0.21, 0.44, 0.50, 0.05, WOOD)
            for dx in (-0.18, 0.18):
                _box(P, cx + dx, 0.21, cz + 0.21, 0.05, 0.44, 0.05, WOOD_D)
                _box(P, cx + dx, 0.21, cz - 0.18, 0.05, 0.44, 0.05, WOOD_D)
        else:
            _box(P, cx, 0.44, cz, 0.46, 0.06, 0.46, WOOD)
            _box(P, cx + 0.21 * sz, 0.70, cz, 0.05, 0.50, 0.44, WOOD)
            for dz in (-0.18, 0.18):
                _box(P, cx + 0.21 * sz, 0.21, cz + dz, 0.05, 0.44, 0.05, WOOD_D)
                _box(P, cx - 0.18 * sz, 0.21, cz + dz, 0.05, 0.44, 0.05, WOOD_D)

    # --- TV sobre mueble bajo (z negativo, de cara al sofa)
    _box(P, 0.0, 0.25, -3.15, 1.70, 0.50, 0.42, WOOD_D)
    _box(P, 0.0, 0.90, -3.20, 1.30, 0.76, 0.06, BLACK)        # marco
    _box(P, 0.0, 0.90, -3.16, 1.24, 0.70, 0.02, np.array([0.10, 0.13, 0.16], np.float32))
    # alfombra
    segmented_floor(P, -1.1, 1.1, -0.2, 1.1, 0.012, FABRIC * 0.75, step=1.1, jitter=0.05)
    # estanteria
    _box(P, -2.95, 0.90, 1.20, 0.36, 1.80, 1.30, WOOD_D)
    for i in range(4):
        _box(P, -2.90, 0.30 + i * 0.45, 1.20, 0.28, 0.04, 1.24, WOOD)
        for j in range(5):
            _box(P, -2.88, 0.46 + i * 0.45, 0.70 + j * 0.22, 0.20, 0.24,
                 0.05, np.array([0.5, 0.2, 0.15], np.float32) * (0.6 + 0.15 * ((i + j) % 3)))
    # lámpara de pie
    _cyl(P, -2.4, 0.0, -2.4, 0.10, 0.02, WOOD_D)
    _cyl(P, -2.4, 0.02, -2.4, 0.018, 1.42, STEEL)
    _cyl(P, -2.4, 1.44, -2.4, 0.20, 0.24, WHITE)
    # planta
    _cyl(P, 2.75, 0.0, 2.60, 0.16, 0.34, np.array([0.35, 0.18, 0.12], np.float32))
    for i in range(7):
        a = i * 0.9
        _box(P, 2.75 + 0.22 * np.cos(a), 0.62 + 0.10 * np.sin(a * 2), 2.60 + 0.22 * np.sin(a),
             0.06, 0.55, 0.06, np.array([0.14, 0.28, 0.12], np.float32),
             rot=E.rot_x(0.5 * np.sin(a)) @ E.rot_y(a))
    # cuadros
    _box(P, -1.6, 1.72, -3.44, 0.72, 0.52, 0.03, np.array([0.5, 0.3, 0.2], np.float32))
    _box(P, 1.4, 1.66, -3.44, 0.90, 0.62, 0.03, np.array([0.2, 0.3, 0.42], np.float32))
    # puerta del pasillo (marco)
    _box(P, -0.62, 1.06, 3.52, 0.08, 2.12, 0.10, WHITE)
    _box(P, 0.62, 1.06, 3.52, 0.08, 2.12, 0.10, WHITE)
    _box(P, 0.0, 2.12, 3.52, 1.32, 0.08, 0.10, WHITE)
    return P


def cocina():
    P = []
    segmented_floor(P, 3.3, 7.0, -3.5, 1.2, 0.0, TILE, tiley=True, jitter=0.02)
    segmented_floor(P, 3.3, 7.0, -3.5, 1.2, 2.52, CEIL, jitter=0.01, face="down")
    segmented_wall(P, "z", 7.0, -3.5, 1.2, 0.0, 2.52, WALL2, flip=True)
    segmented_wall(P, "x", -3.5, 3.3, 7.0, 0.0, 2.52, WALL2, flip=True)
    segmented_wall(P, "x", 1.2, 3.3, 7.0, 0.0, 2.52, WALL, flip=True)
    segmented_wall(P, "z", 3.3, 1.2, 3.5, 0.0, 2.52, WALL, flip=True)
    # pared compartida con el salon: hueco del pasaplatos (y 1.0..1.5, z -1.6..-0.4)
    segmented_wall(P, "z", 3.3, -3.5, -1.6, 0.0, 2.52, WALL, flip=True)
    segmented_wall(P, "z", 3.3, -0.4, 1.2, 0.0, 2.52, WALL, flip=True)
    segmented_wall(P, "z", 3.3, -1.6, -0.4, 0.0, 1.00, WALL, flip=True)
    segmented_wall(P, "z", 3.3, -1.6, -0.4, 1.50, 2.52, WALL, flip=True)

    # --- encimera en L
    _box(P, 4.9, 0.44, -3.30, 3.4, 0.88, 0.60, WOOD)
    _box(P, 4.9, 0.905, -3.30, 3.46, 0.05, 0.66, WHITE)
    _box(P, 6.62, 0.44, -2.10, 0.60, 0.88, 2.4, WOOD)
    _box(P, 6.62, 0.905, -2.10, 0.66, 0.05, 2.46, WHITE)
    # armarios altos
    for i in range(4):
        _box(P, 3.6 + i * 0.86, 1.75, -3.42, 0.80, 0.66, 0.34, WOOD * 1.08)
    # nevera
    _box(P, 4.10, 0.90, -3.05, 0.72, 1.80, 0.62, STEEL)
    _box(P, 4.10, 1.20, -2.73, 0.68, 0.02, 0.02, BLACK)
    # fregadero + grifo
    _box(P, 5.2, 0.905, -3.30, 0.66, 0.02, 0.44, STEEL * 1.15)
    _cyl(P, 5.2, 0.90, -3.50, 0.020, 0.34, STEEL)
    # fogones
    for i in range(4):
        _cyl(P, 5.9 + (i % 2) * 0.30, 0.93, -3.36 + (i // 2) * 0.26, 0.10, 0.012, BLACK)
    # isla
    _box(P, 5.0, 0.43, -0.30, 1.25, 0.86, 0.62, WOOD * 0.95)
    _box(P, 5.0, 0.885, -0.30, 1.31, 0.05, 0.68, WHITE)
    # mesa redonda
    _cyl(P, 4.6, 0.0, 0.55, 0.26, 0.72, WOOD)
    _cyl(P, 4.6, 0.72, 0.55, 0.52, 0.04, WOOD * 1.1)
    for i in range(3):
        a = i * 2.09
        _box(P, 4.6 + 0.75 * np.cos(a), 0.44, 0.55 + 0.75 * np.sin(a), 0.42, 0.05, 0.42, WOOD,
             rot=E.rot_y(-a))
    # platos y pizza en la mesa
    _cyl(P, 4.55, 0.765, 0.55, 0.185, 0.015, WHITE)
    _cyl(P, 4.55, 0.782, 0.55, 0.150, 0.026, np.array([0.72, 0.42, 0.12], np.float32))
    return P


def pasillo():
    P = []
    segmented_floor(P, -1.1, 1.1, 3.5, 7.6, 0.0, FLOOR2)
    segmented_floor(P, -1.1, 1.1, 3.5, 7.6, 2.60, CEIL, jitter=0.01, face="down")
    segmented_wall(P, "z", -1.1, 3.5, 7.6, 0.0, 2.60, WALL, flip=True)
    segmented_wall(P, "z", 1.1, 3.5, 7.6, 0.0, 2.60, WALL, flip=True)
    segmented_wall(P, "x", 7.6, -1.1, 1.1, 0.0, 2.60, WALL2, flip=True)
    # la puerta del sotano: marco visible y hueco a la derecha del fondo
    _box(P, -1.10, 1.02, 7.30, 0.10, 2.04, 0.16, WHITE)
    _box(P, 0.30, 1.02, 7.30, 0.10, 2.04, 0.16, WHITE)
    _box(P, -0.40, 2.04, 7.30, 1.50, 0.10, 0.16, WHITE)
    # cuadros pequeños
    for i in range(3):
        _box(P, -1.06, 1.55, 4.4 + i * 1.2, 0.03, 0.34, 0.44, WOOD_D)
    return P


def sotano():
    """El sitio que no debería existir: bajo el pasillo."""
    P = []
    y = -2.55
    segmented_floor(P, -1.6, 1.6, 4.0, 8.4, y, CONC, step=1.2, jitter=0.04)
    segmented_floor(P, -1.6, 1.6, 4.0, 8.4, y + 2.45, CONC * 0.8, step=1.2, jitter=0.02, face="down")
    segmented_wall(P, "z", -1.6, 4.0, 8.4, y, y + 2.45, CONC * 1.1, flip=True, step=1.2)
    segmented_wall(P, "z", 1.6, 4.0, 8.4, y, y + 2.45, CONC * 1.1, flip=True, step=1.2)
    segmented_wall(P, "x", 8.4, -1.6, 1.6, y, y + 2.45, CONC, flip=True, step=1.2)
    segmented_wall(P, "x", 4.0, -1.6, 1.6, y, y + 2.45, CONC, flip=True, step=1.2)
    # mesa puesta para cuatro
    _box(P, 0.0, y + 0.72, 6.30, 1.30, 0.07, 0.90, WOOD_D)
    for sx in (-1, 1):
        for sz in (-1, 1):
            _box(P, sx * 0.55, y + 0.36, 6.30 + sz * 0.36, 0.07, 0.72, 0.07, WOOD_D)
    for i in range(4):
        cx = -0.5 + i * 0.33
        _cyl(P, cx, y + 0.757, 6.30, 0.10, 0.012, WHITE)
    for sx in (-1, 1):
        _box(P, sx * 1.30, y + 0.72, 6.30, 0.10, 0.86, 0.10, WOOD_D)   # respaldos
    # bombilla desnuda
    _cyl(P, 0.0, y + 2.45, 6.2, 0.012, -0.30, BLACK)
    # cajas
    for i in range(4):
        _box(P, -1.30 + 0.1 * i, y + 0.22, 4.4 + i * 0.5, 0.45, 0.44, 0.40, WOOD_D * 0.8)
    return P
