"""
render_pro.py — rasterizador con sombreado por pixel (normales interpoladas).

Regla unica para no volver a liarse: TODOS los vertices llevan su color.
Las mallas que "quieren" color por cara se "desueldan" antes con flat(), asi
que no hay dos modos de color y nunca se desalinean los arrays.

Coste medido: 600x640 con ~30k tris -> 0.6-1.2 s/frame.
"""
import numpy as np
import engine as E

LKEY = E.normalize(np.array([0.42, 0.62, 0.66], np.float32))
LFILL = E.normalize(np.array([-0.55, 0.30, 0.55], np.float32))
LRIM = E.normalize(np.array([-0.30, 0.55, -0.78], np.float32))


def flat(V, F, C):
    """Desuelda: cada cara con sus 3 vertices. C puede ser por cara o por vertice."""
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    C = np.asarray(C, np.float32)
    if C.ndim == 1:
        C = np.tile(C, (len(F), 1))
    if len(C) == len(V):                      # color por vertice
        C = C[F[:, 0]]
    V3 = V[F.reshape(-1)]
    F3 = np.arange(len(V3), dtype=np.int32).reshape(-1, 3)
    C3 = np.repeat(C, 3, axis=0)
    return V3, F3, C3


def weld(V, F, C, tol=1e-5):
    """Une vertices para que las normales interpoladas sean continuas (piel lisa)."""
    key = np.round(V / tol).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Vw = V[idx]
    Cw = np.zeros((len(Vw), 3), np.float32)
    cnt = np.zeros(len(Vw), np.float32)
    np.add.at(Cw, inv, C)
    np.add.at(cnt, inv, 1.0)
    Cw /= np.maximum(cnt, 1)[:, None]
    Fw = inv[F]
    return Vw, Fw, Cw


def vertex_normals(V, F):
    n = np.zeros_like(V)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def sample_tex(tex, uv):
    """Bilineal, uv (n,2) en 0..1."""
    h, w = tex.shape[:2]
    x = np.clip(uv[..., 0] % 1.0, 0, 0.9999) * (w - 1)
    y = np.clip(uv[..., 1] % 1.0, 0, 0.9999) * (h - 1)
    x0 = np.floor(x).astype(np.int32); y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
            + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)


def raster_shaded(V, F, VC, cam, key=LKEY, kc=(1.0, 0.95, 0.87), kpower=0.82,
                  amb=0.10, fill=0.34, rim=0.10, spec=0.12, shin=28.0,
                  back=False, near=0.03, ncache=None, zinit=None, UV=None, tex=None,
                  uvscale=(1.0, 1.0)):
    """Colorea por pixel: difusa + relleno + contraluz + especular."""
    W, H = cam.W, cam.H
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    VC = np.asarray(VC, np.float32)
    if VC.ndim == 1:
        VC = np.tile(VC, (len(V), 1))
    buf = np.zeros((H, W, 3), np.float32)
    zbuf = np.full((H, W), np.inf if zinit is None else zinit, np.float32)

    VN = vertex_normals(V, F) if ncache is None else ncache
    sx, sy, z = cam.project(V)

    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    keep = (z[i0] > near) & (z[i1] > near) & (z[i2] > near)
    if not back:
        p0, p1, p2 = V[i0], V[i1], V[i2]
        fn = np.cross(p1 - p0, p2 - p0)
        cen = (p0 + p1 + p2) / 3.0
        keep &= np.sum(fn * (cam.pos - cen), axis=1) > 0

    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return buf, zbuf

    a, b, c = i0[idx], i1[idx], i2[idx]
    X = np.stack([sx[a], sx[b], sx[c]], 1)
    Y = np.stack([sy[a], sy[b], sy[c]], 1)
    Z = np.stack([z[a], z[b], z[c]], 1)
    N = np.stack([VN[a], VN[b], VN[c]], 1)
    VV = np.stack([VC[a], VC[b], VC[c]], 1)
    UU = None
    if UV is not None and tex is not None:
        UV = np.asarray(UV, np.float32) * np.asarray(uvscale, np.float32)
        UU = np.stack([UV[a], UV[b], UV[c]], 1)

    xmin = np.clip(np.floor(X.min(1)).astype(np.int32), 0, W - 1)
    xmax = np.clip(np.ceil(X.max(1)).astype(np.int32), 0, W - 1)
    ymin = np.clip(np.floor(Y.min(1)).astype(np.int32), 0, H - 1)
    ymax = np.clip(np.ceil(Y.max(1)).astype(np.int32), 0, H - 1)
    ok = (xmax > xmin) & (ymax > ymin)
    sel = np.nonzero(ok)[0]
    if len(sel) == 0:
        return buf, zbuf
    sel = sel[np.argsort(-Z[sel].max(1))]

    kcol = np.array(kc, np.float32)
    fcol = np.array([0.52, 0.62, 0.78], np.float32)
    rcol = np.array([1.0, 0.94, 0.86], np.float32)
    cam_pos = cam.pos

    for k in sel:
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
        p0, p1, p2 = w0 / Z[k, 0], w1 / Z[k, 1], w2 / Z[k, 2]
        tot = np.maximum(p0 + p1 + p2, 1e-9)
        inv = 1.0 / tot
        b0, b1, b2 = p0 * inv, p1 * inv, p2 * inv
        depth = inv

        box = zbuf[y0:y1 + 1, x0:x1 + 1]
        take = inside & (depth < box)
        if not take.any():
            continue
        box[take] = depth[take]

        nrm = (N[k, 0][None, None, :] * b0[..., None]
               + N[k, 1][None, None, :] * b1[..., None]
               + N[k, 2][None, None, :] * b2[..., None])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-9)
        if UU is not None:
            uv = (UU[k, 0][None, None, :] * b0[..., None]
                  + UU[k, 1][None, None, :] * b1[..., None]
                  + UU[k, 2][None, None, :] * b2[..., None])
            base = sample_tex(tex, uv)
        else:
            base = (VV[k, 0][None, None, :] * b0[..., None]
                    + VV[k, 1][None, None, :] * b1[..., None]
                    + VV[k, 2][None, None, :] * b2[..., None])

        lam = np.clip(nrm @ key, 0, 1) ** 1.15
        lamf = np.clip(nrm @ LFILL, 0, 1) ** 1.3
        lamr = np.clip(nrm @ LRIM, 0, 1) ** 1.6
        out = (base * ((amb + kpower * lam)[..., None] * kcol[None, None, :]
                       + (fill * lamf)[..., None] * fcol[None, None, :])
               + (rim * lamr)[..., None] * rcol[None, None, :])
        if spec > 0:
            pv = (V[a[k]] * b0.mean() + V[b[k]] * b1.mean() + V[c[k]] * b2.mean())
            ray = E.normalize((pv - cam_pos)[None, :]).astype(np.float32)[0]
            hv = E.normalize(key + ray)
            sp = np.clip(nrm @ hv, 0, 1) ** shin
            out = out + (spec * sp)[..., None] * kcol[None, None, :]

        bb = buf[y0:y1 + 1, x0:x1 + 1]
        for ch in range(3):
            bb[..., ch][take] = out[..., ch][take]
    return buf, zbuf


def composite(dst, src, zbuf_src, zbuf_dst):
    m = (zbuf_src < zbuf_dst) & np.isfinite(zbuf_src)
    if m.any():
        dst[m] = src[m]
        zbuf_dst[m] = zbuf_src[m]
    return dst, zbuf_dst


# ------------------------------------------------------------------ lente / film
def bloom(buf, thresh=0.72, amount=0.35, rad=2):
    hi = np.clip(buf - thresh, 0, None)
    acc = np.zeros_like(hi)
    n = 0.0
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            w = 1.0 / (1.0 + dx * dx + dy * dy)
            acc += np.roll(np.roll(hi, dy, 0), dx, 1) * w
            n += w
    return buf + amount * (acc / n)


def lens(buf, amount=0.55):
    k = np.array([1, 4, 7, 4, 1], np.float32)
    k /= k.sum()
    out = buf * (1 - amount)
    tmp = np.zeros_like(buf)
    for i, w in enumerate(k):
        tmp += np.roll(buf, i - 2, 1) * w
    for i, w in enumerate(k):
        out += np.roll(tmp, i - 2, 0) * w * amount
    return out
