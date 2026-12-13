#!/usr/bin/env python3
"""
photo_to_glb.py — Generador 3D escultórico + textura UV alineada por TPS desde una foto.
Uso:
  python photo_to_glb.py <ruta_foto> <salida.glb> [--atlas-out atlas.png]
"""
import argparse
import io
import json
import math
import os
import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PHOTO_W, PHOTO_H = 2048, 1151

# Landmarks UV canónicos distribuidos según ángulos reales de una cabeza 3D:
# u = 0.5 + theta / (2*pi) -> theta=±38° ojos externos (u=0.394/0.606),
#                             theta=±58° mejillas/sienes (u=0.339/0.661),
#                             theta=+85° oreja derecha (u=0.736)
FACE_LANDMARKS = [
    # Coronilla y frente (con anclas laterales de pelo para evitar overshoot TPS)
    ((0.420, 0.170), (1125, 312)),
    ((0.500, 0.165), (1200, 298)),
    ((0.580, 0.170), (1315, 296)),
    ((0.500, 0.218), (1205, 326)),
    ((0.395, 0.242), (1122, 358)),
    ((0.605, 0.238), (1318, 330)),
    # Cejas
    ((0.388, 0.330), (1116, 434)),
    ((0.456, 0.320), (1162, 416)),
    ((0.500, 0.324), (1198, 412)),
    ((0.544, 0.320), (1245, 392)),
    ((0.612, 0.330), (1335, 390)),
    # Ojos
    ((0.396, 0.392), (1122, 488)),
    ((0.432, 0.377), (1150, 466)),
    ((0.432, 0.404), (1154, 494)),
    ((0.468, 0.392), (1182, 476)),
    ((0.532, 0.392), (1252, 456)),
    ((0.568, 0.377), (1285, 434)),
    ((0.568, 0.404), (1288, 460)),
    ((0.604, 0.392), (1324, 444)),
    # Nariz
    ((0.500, 0.402), (1205, 466)),
    ((0.500, 0.468), (1216, 514)),
    ((0.468, 0.476), (1182, 520)),
    ((0.532, 0.476), (1248, 516)),
    # Boca
    ((0.442, 0.556), (1172, 608)),
    ((0.500, 0.542), (1222, 578)),
    ((0.500, 0.570), (1228, 608)),
    ((0.558, 0.556), (1296, 582)),
    # Mentón, mandíbula y mejillas (sin pisar cuello de chaqueta)
    ((0.500, 0.672), (1235, 704)),
    ((0.372, 0.610), (1138, 644)),
    ((0.628, 0.610), (1376, 640)),
    ((0.350, 0.500), (1112, 560)),
    ((0.650, 0.500), (1372, 535)),
    ((0.348, 0.365), (1106, 425)),
    ((0.652, 0.365), (1380, 405)),
    # Oreja derecha en foto (theta ~ +85° => u ~ 0.736) y cuello limpio
    ((0.725, 0.415), (1440, 468)),
    ((0.738, 0.475), (1450, 520)),
    ((0.725, 0.532), (1446, 568)),
    ((0.460, 0.755), (1246, 742)),
    ((0.615, 0.725), (1388, 668)),
]


def fit_tps_2d(src_pts, dst_pts, reg=1e-3):
    n = len(src_pts)
    sx, sy = src_pts[:, 0], src_pts[:, 1]
    dx = sx[:, None] - sx[None, :]
    dy = sy[:, None] - sy[None, :]
    r2 = dx * dx + dy * dy
    K = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    K += np.eye(n) * reg
    P = np.column_stack([np.ones(n), sx, sy])
    L = np.zeros((n + 3, n + 3), dtype=np.float64)
    L[:n, :n] = K
    L[:n, n:] = P
    L[n:, :n] = P.T
    rhs = np.zeros((n + 3, 2), dtype=np.float64)
    rhs[:n] = dst_pts
    sol = np.linalg.solve(L, rhs)
    return sol[:n], sol[n:]


def eval_tps_2d(pts, src_pts, W, A):
    dx = pts[:, 0:1] - src_pts[:, 0][None, :]
    dy = pts[:, 1:2] - src_pts[:, 1][None, :]
    r2 = dx * dx + dy * dy
    K = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    P = np.column_stack([np.ones(len(pts)), pts[:, 0], pts[:, 1]])
    return K @ W + P @ A


def bilinear_sample(arr, xs, ys):
    h, w, _ = arr.shape
    xs = np.clip(xs, 0.0, w - 1.001)
    ys = np.clip(ys, 0.0, h - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = (xs - x0)[..., None]
    fy = (ys - y0)[..., None]
    return (
        arr[y0, x0] * (1 - fx) * (1 - fy) +
        arr[y0, x0 + 1] * fx * (1 - fy) +
        arr[y0 + 1, x0] * (1 - fx) * fy +
        arr[y0 + 1, x0 + 1] * fx * fy
    )


def gauss(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def build_head_texture(photo_arr, atlas_size=1024):
    ph, pw, _ = photo_arr.shape
    scale_x = pw / PHOTO_W
    scale_y = ph / PHOTO_H

    src = np.array([p[0] for p in FACE_LANDMARKS], dtype=np.float64)
    dst = np.array([(p[1][0] * scale_x, p[1][1] * scale_y) for p in FACE_LANDMARKS], dtype=np.float64)
    W, A = fit_tps_2d(src, dst, reg=2.5e-4)

    S = atlas_size
    u = np.linspace(0.0, 1.0, S, dtype=np.float64)
    v = np.linspace(0.0, 1.0, S, dtype=np.float64)
    ug, vg = np.meshgrid(u, v)

    pts = np.column_stack([ug.ravel(), vg.ravel()])
    mapped = eval_tps_2d(pts, src, W, A)
    mx = mapped[:, 0].reshape(S, S)
    my = mapped[:, 1].reshape(S, S)
    sampled = bilinear_sample(photo_arr, mx, my)

    # Limpiar el auricular blanco de la oreja derecha para reemplazarlo por malla 3D limpia
    ear_skin = np.array([154.0, 114.0, 96.0], dtype=np.float64)
    bud_mask = gauss(ug, vg, 0.738, 0.475, 0.018, 0.032)
    sampled = sampled * (1.0 - 0.88 * bud_mask[..., None]) + ear_skin * (0.88 * bud_mask[..., None])

    # Colores base para completar coronilla, nuca y transición suave
    hair_col = np.array([26.0, 24.0, 24.0], dtype=np.float64)
    skin_neck = np.array([150.0, 112.0, 93.0], dtype=np.float64)
    beard_col = np.array([46.0, 40.0, 37.0], dtype=np.float64)

    rng = np.random.default_rng(7)
    strand = np.repeat(rng.normal(0.0, 3.0, (1, S)), S, axis=0)
    hair_tex = np.clip(hair_col[None, None, :] + strand[..., None] + np.sin(vg * 32.0)[..., None] * 1.4, 14, 48)

    # Reflejar SOLO la oreja y patilla derecha (u in 0.65..0.76) hacia el lado oculto (u in 0.24..0.35)
    u_mirror = 1.0 - ug
    idx_u = np.clip((u_mirror * (S - 1)).astype(np.int32), 0, S - 1)
    idx_v = np.arange(S)[:, None]
    mirrored_side = sampled[idx_v, idx_u]

    front_dist = np.abs(ug - 0.50)
    hair_line_v = np.where(
        front_dist < 0.16,
        0.18 + 0.30 * (front_dist / 0.16) ** 2,
        0.48 + 0.20 * np.clip((front_dist - 0.16) / 0.34, 0.0, 1.0)
    )
    is_hair = np.clip((hair_line_v - vg) / 0.050 + 0.5, 0.0, 1.0)
    back_synth = hair_tex * is_hair[..., None] + skin_neck[None, None, :] * (1.0 - is_hair[..., None])

    # Transición suave en cuello bajo para que nuca/cuello no corten de golpe
    neck_grad = np.clip((vg - 0.72) / 0.14, 0.0, 1.0)
    jaw_beard = np.clip(gauss(ug, vg, 0.34, 0.62, 0.045, 0.045) + gauss(ug, vg, 0.66, 0.62, 0.045, 0.045), 0.0, 0.45)
    back_synth = back_synth * (1.0 - jaw_beard[..., None]) + beard_col * jaw_beard[..., None]
    back_synth = back_synth * (1.0 - 0.35 * neck_grad[..., None]) + skin_neck * (0.35 * neck_grad[..., None])

    # Zona visible limpia de la foto: u in [0.355 .. 0.750], v in [0.175 .. 0.715]
    # Evita capturar pared oscura sobre el pelo y cuello negro bajo la barbilla
    w_horiz = np.clip((0.758 - ug) / 0.032, 0.0, 1.0) * np.clip((ug - 0.352) / 0.035, 0.0, 1.0)
    w_vert = np.clip((vg - 0.188) / 0.042, 0.0, 1.0) * np.clip((0.728 - vg) / 0.055, 0.0, 1.0)
    w_photo = w_horiz * w_vert

    # Reflejo suave de oreja derecha hacia oreja izquierda (u in [0.245 .. 0.356])
    w_mir = np.clip((0.362 - ug) / 0.025, 0.0, 1.0) * np.clip((ug - 0.245) / 0.025, 0.0, 1.0) * w_vert
    atlas = back_synth.copy()
    atlas = atlas * (1.0 - w_mir[..., None]) + mirrored_side * w_mir[..., None]
    atlas = atlas * (1.0 - w_photo[..., None]) + sampled * w_photo[..., None]
    return np.clip(atlas, 0, 255).astype(np.uint8)


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def build_head_mesh(nu=96, nv=64):
    """Malla anatómica sin estrangulamiento en cuello/barbilla: perfil continuo coronilla->mentón->cuello."""
    verts = np.zeros((nv, nu + 1, 3), dtype=np.float32)
    uvs = np.zeros((nv, nu + 1, 2), dtype=np.float32)

    for j in range(nv):
        v = j / (nv - 1)  # 0 coronilla .. 1 base cuello
        for i in range(nu + 1):
            u = i / nu
            theta = (u - 0.5) * 2.0 * math.pi  # 0 frente (+Z)
            ct, st = math.cos(theta), math.sin(theta)
            abs_t = abs(theta)

            # Altura y y radios base suaves en función de v (proporción craneal natural, sin torre alta)
            if v <= 0.19:
                # Domo de coronilla natural (v=0..0.19): y +0.128 -> +0.078 (5 cm sobre línea de frente)
                ang = (v / 0.19) * (math.pi * 0.5)
                y = 0.078 + 0.050 * math.cos(ang)
                rx = 0.078 * math.sin(ang) ** 0.72
                rz = 0.097 * math.sin(ang) ** 0.74
                z_off = -0.008 * math.sin(ang)
            elif v <= 0.68:
                # Rostro y cráneo desde frente (v=0.19) hasta línea mentón/mandíbula (v=0.68)
                t = (v - 0.19) / 0.49
                y = 0.078 - 0.156 * t  # +0.078 -> -0.078 (altura cara 15.6 cm, cabeza total ~20.6 cm)
                rx = 0.078 + 0.004 * math.sin(t * math.pi) - 0.018 * (t ** 2.2)
                rz = 0.097 + 0.004 * math.sin(t * math.pi) - 0.014 * (t ** 2.6)
                z_off = -0.008 - 0.005 * t
                if ct < 0 and t > 0.70:
                    bt = (t - 0.70) / 0.30
                    rz -= 0.020 * (-ct) * bt
            else:
                # Papada suave + cuello cilíndrico continuo (v=0.68..1.0)
                t = (v - 0.68) / 0.32
                y = -0.078 - 0.095 * t
                rx = 0.060 - 0.004 * math.sin(t * math.pi * 0.5) + 0.010 * (t ** 1.5)
                rz_front = 0.083 * (1.0 - smoothstep(0.0, 0.35, t)) + 0.060 * smoothstep(0.0, 0.35, t)
                rz_back = 0.064 + 0.008 * t
                rz = rz_front if ct >= 0 else rz_back
                z_off = -0.013 - 0.008 * smoothstep(0.0, 0.4, t)

            # Relieve anatómico 3D (usando coords UV exactas de nuestros landmarks)
            disp = 0.0
            if 0.05 < v < 0.72:
                brow = math.exp(-0.5 * (((v - 0.328) / 0.025) ** 2 + ((u - 0.5) / 0.095) ** 2))
                disp += 0.0055 * brow

                for eu in (0.432, 0.568):
                    socket = math.exp(-0.5 * (((v - 0.395) / 0.032) ** 2 + ((u - eu) / 0.036) ** 2))
                    eyeball = math.exp(-0.5 * (((v - 0.395) / 0.016) ** 2 + ((u - eu) / 0.018) ** 2))
                    disp += (-0.0060 * socket + 0.0045 * eyeball)

                bridge = math.exp(-0.5 * (((v - 0.428) / 0.055) ** 2 + ((u - 0.5) / 0.020) ** 2))
                tip = math.exp(-0.5 * (((v - 0.472) / 0.024) ** 2 + ((u - 0.5) / 0.020) ** 2))
                ala_l = math.exp(-0.5 * (((v - 0.478) / 0.018) ** 2 + ((u - 0.468) / 0.014) ** 2))
                ala_r = math.exp(-0.5 * (((v - 0.478) / 0.018) ** 2 + ((u - 0.532) / 0.014) ** 2))
                disp += 0.013 * bridge + 0.022 * tip + 0.0065 * (ala_l + ala_r)

                for cu in (0.370, 0.630):
                    cheek = math.exp(-0.5 * (((v - 0.495) / 0.048) ** 2 + ((u - cu) / 0.048) ** 2))
                    disp += 0.006 * cheek

                lip_u = math.exp(-0.5 * (((v - 0.544) / 0.014) ** 2 + ((u - 0.5) / 0.042) ** 2))
                lip_l = math.exp(-0.5 * (((v - 0.570) / 0.014) ** 2 + ((u - 0.5) / 0.036) ** 2))
                lip_g = math.exp(-0.5 * (((v - 0.557) / 0.006) ** 2 + ((u - 0.5) / 0.044) ** 2))
                disp += 0.0075 * lip_u + 0.0065 * lip_l - 0.0025 * lip_g

                chin = math.exp(-0.5 * (((v - 0.655) / 0.034) ** 2 + ((u - 0.5) / 0.048) ** 2))
                disp += 0.010 * chin

                for eu in (0.262, 0.738):
                    ear = math.exp(-0.5 * (((v - 0.475) / 0.052) ** 2 + ((u - eu) / 0.024) ** 2))
                    canal = math.exp(-0.5 * (((v - 0.480) / 0.018) ** 2 + ((u - eu) / 0.010) ** 2))
                    disp += 0.016 * ear - 0.007 * canal

                hair_v_limit = 0.18 if abs_t < 1.0 else 0.50
                if v < hair_v_limit:
                    disp += 0.007 * smoothstep(hair_v_limit, max(0.02, hair_v_limit - 0.08), v)

            x = (rx + disp * 0.55) * st
            z = z_off + (rz + disp) * ct
            verts[j, i] = (x, y, z)
            uvs[j, i] = (u, v)

    verts_flat = verts.reshape(-1, 3)
    # Pose ligera natural igual a la foto
    rx_a, ry_a, rz_a = -0.10, -0.14, -0.10
    Rx = np.array([[1, 0, 0], [0, math.cos(rx_a), -math.sin(rx_a)], [0, math.sin(rx_a), math.cos(rx_a)]])
    Ry = np.array([[math.cos(ry_a), 0, math.sin(ry_a)], [0, 1, 0], [-math.sin(ry_a), 0, math.cos(ry_a)]])
    Rz = np.array([[math.cos(rz_a), -math.sin(rz_a), 0], [math.sin(rz_a), math.cos(rz_a), 0], [0, 0, 1]])
    R_head = Rz @ Ry @ Rx
    verts_flat = (verts_flat @ R_head.T).astype(np.float32)
    verts_flat[:, 1] += 0.153

    idx = []
    stride = nu + 1
    for j in range(nv - 1):
        for i in range(nu):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, c, b, b, c, d])
    center_bot = len(verts_flat)
    bot_pt = verts_flat[(nv - 1) * stride : nv * stride].mean(axis=0, keepdims=True)
    verts_flat = np.vstack([verts_flat, bot_pt])
    uvs_flat = np.vstack([uvs.reshape(-1, 2), np.array([[0.5, 0.99]], dtype=np.float32)])
    for i in range(nu):
        a = (nv - 1) * stride + i
        idx.extend([a, center_bot, a + 1])

    indices = np.array(idx, dtype=np.uint32)
    normals = compute_smooth_normals(verts_flat, indices)
    return verts_flat, normals, uvs_flat, indices, R_head


def compute_smooth_normals(verts, indices):
    normals = np.zeros_like(verts, dtype=np.float64)
    tris = indices.reshape(-1, 3)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lens, 1e-8)
    return normals.astype(np.float32)


def make_tube_mesh(pts, radii, segs=16, cap_ends=True):
    n = len(pts)
    pts = np.asarray(pts, dtype=np.float64)
    verts, uvs = [], []
    for k in range(n):
        tan = (pts[1] - pts[0]) if k == 0 else ((pts[-1] - pts[-2]) if k == n - 1 else (pts[k + 1] - pts[k - 1]))
        tan /= max(np.linalg.norm(tan), 1e-8)
        ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        binorm = np.cross(tan, ref)
        binorm /= max(np.linalg.norm(binorm), 1e-8)
        norm = np.cross(binorm, tan)
        rk = radii[k]
        rx_k, rz_k = (rk, rk) if np.ndim(rk) == 0 else rk
        v_coord = k / max(n - 1, 1)
        for s in range(segs + 1):
            ang = 2.0 * math.pi * s / segs
            p = pts[k] + (norm * math.cos(ang) * rx_k) + (binorm * math.sin(ang) * rz_k)
            verts.append(p)
            uvs.append((s / segs, v_coord))
    verts = np.array(verts, dtype=np.float32)
    uvs = np.array(uvs, dtype=np.float32)
    idx = []
    stride = segs + 1
    for k in range(n - 1):
        for s in range(segs):
            a = k * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, b, c, b, d, c])
    if cap_ends:
        c0 = len(verts)
        verts = np.vstack([verts, pts[0:1].astype(np.float32)])
        uvs = np.vstack([uvs, np.array([[0.5, 0.0]], dtype=np.float32)])
        for s in range(segs):
            idx.extend([c0, s + 1, s])
        c1 = len(verts)
        verts = np.vstack([verts, pts[-1:].astype(np.float32)])
        uvs = np.vstack([uvs, np.array([[0.5, 1.0]], dtype=np.float32)])
        base = (n - 1) * stride
        for s in range(segs):
            idx.extend([c1, base + s, base + s + 1])
    indices = np.array(idx, dtype=np.uint32)
    normals = compute_smooth_normals(verts, indices)
    return verts, normals, uvs, indices


def merge_meshes(mesh_list):
    all_v, all_n, all_uv, all_i = [], [], [], []
    offset = 0
    for v, n, uv, idx in mesh_list:
        all_v.append(v); all_n.append(n); all_uv.append(uv); all_i.append(idx + offset)
        offset += len(v)
    return (np.vstack(all_v), np.vstack(all_n), np.vstack(all_uv), np.concatenate(all_i))


def build_jacket_texture(photo_arr, size=1024):
    ph, pw, _ = photo_arr.shape
    sx, sy = pw / PHOTO_W, ph / PHOTO_H

    rng = np.random.default_rng(13)
    weave = rng.normal(0.0, 2.2, (size, size, 1))
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    diag = np.sin((xx + yy) * 0.85) * 1.3
    base = np.zeros((size, size, 3), dtype=np.float64)
    base[..., 0] = 33.0; base[..., 1] = 36.0; base[..., 2] = 40.0
    base += weave + diag[..., None]

    cx0, cy0 = int(1210 * sx), int(1020 * sy)
    cx1, cy1 = int(1390 * sx), int(1148 * sy)
    crop = photo_arr[cy0:cy1, cx0:cx1].copy()
    lum = crop.mean(axis=2)
    bg_lum = np.percentile(lum, 35)
    mask = np.clip((lum - (bg_lum + 22.0)) / 30.0, 0.0, 1.0)
    mask_im = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    logo_rgba = np.zeros((crop.shape[0], crop.shape[1], 4), dtype=np.uint8)
    logo_rgba[..., :3] = 235
    logo_rgba[..., 3] = np.array(mask_im)
    logo_pil = Image.fromarray(logo_rgba, mode="RGBA").resize((92, 84), Image.Resampling.LANCZOS).rotate(12, expand=True)

    tex_pil = Image.fromarray(np.clip(base, 10, 240).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(tex_pil)
    draw.rectangle([size // 2 - 4, int(size * 0.16), size // 2 + 4, size - 1], fill=(22, 24, 27))
    draw.line([(size // 2, int(size * 0.16)), (size // 2, size - 1)], fill=(54, 58, 64), width=2)
    tex_pil.paste(logo_pil, (int(size * 0.542), int(size * 0.610)), logo_pil)
    return np.array(tex_pil, dtype=np.uint8)


def build_jacket_mesh(nu=64, nv=36):
    """Torso deportivo + hombros redondeados + mangas integradas sin picos."""
    verts = np.zeros((nv, nu + 1, 3), dtype=np.float32)
    uvs = np.zeros((nv, nu + 1, 2), dtype=np.float32)

    for j in range(nv):
        v = j / (nv - 1)
        for i in range(nu + 1):
            u = i / nu
            theta = (u - 0.5) * 2.0 * math.pi
            ct, st = math.cos(theta), math.sin(theta)
            if v < 0.22:
                t = v / 0.22
                y = 0.058 - 0.058 * t
                rx = 0.072 + 0.026 * (t ** 1.2)
                rz = 0.076 + 0.024 * (t ** 1.2)
                if ct > 0.35:
                    y -= 0.024 * ((ct - 0.35) / 0.65) * (1 - 0.4 * t)
            elif v < 0.52:
                t = (v - 0.22) / 0.30
                s = math.sin(t * math.pi * 0.5)
                y = 0.000 - 0.130 * t
                rx = 0.098 + 0.128 * (s ** 0.85)
                rz = 0.100 + 0.032 * s
            else:
                t = (v - 0.52) / 0.48
                y = -0.130 - 0.215 * t
                rx = 0.226 - 0.028 * t
                rz = 0.132 - 0.012 * t

            if ct > 0.92 and v > 0.18:
                rz += 0.004 * ((ct - 0.92) / 0.08)

            x = rx * st
            z = rz * ct - 0.012
            if x > 0:
                y -= 0.022 * (x / 0.226)
            verts[j, i] = (x, y, z)
            uvs[j, i] = (u, v)

    verts_flat = verts.reshape(-1, 3)
    uvs_flat = uvs.reshape(-1, 2)
    idx = []
    stride = nu + 1
    for j in range(nv - 1):
        for i in range(nu):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, c, b, b, c, d])
    cbot = len(verts_flat)
    bot_pt = verts_flat[(nv - 1) * stride : nv * stride].mean(axis=0, keepdims=True)
    verts_flat = np.vstack([verts_flat, bot_pt])
    uvs_flat = np.vstack([uvs_flat, np.array([[0.5, 0.99]], dtype=np.float32)])
    for i in range(nu):
        a = (nv - 1) * stride + i
        idx.extend([a, cbot, a + 1])

    # Mangas integradas por dentro del deltoides (sin picos salientes)
    l_sleeve = make_tube_mesh(
        [[0.165, -0.135, 0.00], [0.225, -0.175, 0.015], [0.265, -0.255, 0.05], [0.295, -0.340, 0.09]],
        [0.064, 0.068, 0.064, 0.058], segs=22
    )
    r_sleeve = make_tube_mesh(
        [[-0.165, -0.115, 0.01], [-0.205, -0.190, 0.075], [-0.195, -0.240, 0.155], [-0.175, -0.195, 0.215]],
        [0.064, 0.066, 0.060, 0.052], segs=22
    )
    return merge_meshes([
        (verts_flat, compute_smooth_normals(verts_flat, np.array(idx, dtype=np.uint32)), uvs_flat, np.array(idx, dtype=np.uint32)),
        l_sleeve,
        r_sleeve,
    ])


def build_hand_and_watch_meshes():
    skin_rgb = np.array([182, 126, 108], dtype=np.uint8)
    nail_rgb = np.array([208, 166, 156], dtype=np.uint8)
    hand_tex = np.zeros((128, 128, 3), dtype=np.uint8)
    hand_tex[:, :] = skin_rgb
    hand_tex[100:, 38:90] = nail_rgb

    # Mano centrada en [-0.17, -0.13, +0.23] con proporciones humanas reales
    palm = make_tube_mesh(
        [[-0.175, -0.185, 0.218], [-0.170, -0.145, 0.228], [-0.166, -0.105, 0.226]],
        [(0.032, 0.026), (0.038, 0.029), (0.034, 0.025)], segs=18
    )
    fingers = []
    for fi, fy in enumerate([-0.102, -0.122, -0.142, -0.160]):
        r_f = 0.0110 - fi * 0.0006
        fingers.append(make_tube_mesh(
            [[-0.188, fy, 0.224], [-0.162, fy, 0.246], [-0.140, fy - 0.003, 0.232], [-0.148, fy - 0.004, 0.214]],
            [r_f, r_f * 1.05, r_f * 0.95, r_f * 0.85], segs=12
        ))
    # Pulgar proporcional (~6.8 cm desde base a punta)
    thumb = make_tube_mesh(
        [[-0.165, -0.102, 0.226], [-0.156, -0.070, 0.230], [-0.151, -0.044, 0.228], [-0.150, -0.022, 0.224]],
        [0.0145, 0.0130, 0.0120, 0.0095], segs=16
    )
    hand_mesh = merge_meshes([palm, thumb] + fingers)

    watch_band = make_tube_mesh(
        [[-0.178, -0.200, 0.205], [-0.174, -0.182, 0.218]],
        [0.040, 0.039], segs=20
    )
    watch_tex = np.full((32, 32, 3), [24, 26, 30], dtype=np.uint8)
    return hand_mesh, hand_tex, watch_band, watch_tex


def build_earbuds_mesh(R_head):
    def xform(pts):
        p = np.asarray(pts, dtype=np.float64) @ R_head.T
        p[:, 1] += 0.153
        return p

    bud_r = make_tube_mesh(xform([[0.072, 0.008, -0.006], [0.088, 0.004, -0.002], [0.090, -0.014, 0.002]]), [0.0065, 0.0085, 0.0042], segs=12)
    bud_l = make_tube_mesh(xform([[-0.072, 0.008, -0.006], [-0.088, 0.004, -0.002], [-0.090, -0.014, 0.002]]), [0.0065, 0.0085, 0.0042], segs=12)
    buds = merge_meshes([bud_r, bud_l])
    bud_tex = np.full((32, 32, 3), [236, 238, 240], dtype=np.uint8)

    wire_r = make_tube_mesh(
        np.vstack([xform([[0.088, -0.014, 0.002], [0.082, -0.062, 0.012]]), [[0.060, 0.042, 0.055], [0.024, -0.012, 0.085]]]),
        [0.0022, 0.0020, 0.0020, 0.0020], segs=8
    )
    wire_l = make_tube_mesh(
        np.vstack([xform([[-0.088, -0.014, 0.002], [-0.082, -0.062, 0.012]]), [[-0.064, 0.042, 0.055], [-0.028, -0.012, 0.085]]]),
        [0.0022, 0.0020, 0.0020, 0.0020], segs=8
    )
    wires = merge_meshes([wire_r, wire_l])
    wire_tex = np.full((32, 32, 3), [20, 22, 25], dtype=np.uint8)
    return buds, bud_tex, wires, wire_tex


def encode_png_bytes(rgb_arr):
    buf = io.BytesIO()
    Image.fromarray(rgb_arr, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def export_glb(primitives, out_path):
    bin_chunks = bytearray()
    buffer_views, accessors, images, textures, materials, meshes, nodes = [], [], [], [], [], [], []

    def append_bin(data_bytes, target=None):
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(data_bytes)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data_bytes)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    for p in primitives:
        v = np.ascontiguousarray(p["verts"], dtype=np.float32)
        n = np.ascontiguousarray(p["normals"], dtype=np.float32)
        uv = np.ascontiguousarray(p["uvs"], dtype=np.float32)
        idx = np.ascontiguousarray(p["indices"], dtype=np.uint32)

        bv_v = append_bin(v.tobytes(), 34962)
        bv_n = append_bin(n.tobytes(), 34962)
        bv_uv = append_bin(uv.tobytes(), 34962)
        bv_idx = append_bin(idx.tobytes(), 34963)

        acc_v = len(accessors)
        accessors.append({"bufferView": bv_v, "componentType": 5126, "count": len(v), "type": "VEC3", "min": v.min(axis=0).tolist(), "max": v.max(axis=0).tolist()})
        acc_n = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(n), "type": "VEC3"})
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        acc_idx = len(accessors)
        accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR", "min": [int(idx.min())], "max": [int(idx.max())]})

        bv_img = append_bin(encode_png_bytes(p["tex_rgb"]))
        img_idx = len(images)
        images.append({"bufferView": bv_img, "mimeType": "image/png", "name": f"{p['name']}_tex"})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        mat_idx = len(materials)
        materials.append({"name": p["name"], "pbrMetallicRoughness": {"baseColorTexture": {"index": tex_idx}, "metallicFactor": float(p.get("metallic", 0.0)), "roughnessFactor": float(p.get("roughness", 0.72))}})
        mesh_idx = len(meshes)
        meshes.append({"name": p["name"], "primitives": [{"attributes": {"POSITION": acc_v, "NORMAL": acc_n, "TEXCOORD_0": acc_uv}, "indices": acc_idx, "material": mat_idx}]})
        nodes.append({"name": p["name"], "mesh": mesh_idx})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "agente-cineasta photo_to_glb.py"},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "materials": materials, "textures": textures, "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors, "bufferViews": buffer_views, "buffers": [{"byteLength": len(bin_chunks)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)
    print(f"Exported GLB: {out_path} ({os.path.getsize(out_path):,} bytes, {len(primitives)} parts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("out_glb")
    ap.add_argument("--atlas-out", default=None)
    args = ap.parse_args()

    photo = Image.open(args.photo).convert("RGB")
    photo_arr = np.array(photo, dtype=np.float64)

    head_tex = build_head_texture(photo_arr, atlas_size=1024)
    if args.atlas_out:
        Image.fromarray(head_tex).save(args.atlas_out)
        print(f"Saved head UV atlas: {args.atlas_out}")

    hv, hn, huv, hi, R_head = build_head_mesh()
    jv, jn, juv, ji = build_jacket_mesh()
    jacket_tex = build_jacket_texture(photo_arr, size=1024)
    hand_mesh, hand_tex, watch_band, watch_tex = build_hand_and_watch_meshes()
    buds, bud_tex, wires, wire_tex = build_earbuds_mesh(R_head)

    primitives = [
        {"name": "head_and_neck", "verts": hv, "normals": hn, "uvs": huv, "indices": hi, "tex_rgb": head_tex, "roughness": 0.62},
        {"name": "track_jacket", "verts": jv, "normals": jn, "uvs": juv, "indices": ji, "tex_rgb": jacket_tex, "roughness": 0.85},
        {"name": "right_hand_thumbs_up", "verts": hand_mesh[0], "normals": hand_mesh[1], "uvs": hand_mesh[2], "indices": hand_mesh[3], "tex_rgb": hand_tex, "roughness": 0.58},
        {"name": "wristwatch", "verts": watch_band[0], "normals": watch_band[1], "uvs": watch_band[2], "indices": watch_band[3], "tex_rgb": watch_tex, "roughness": 0.35, "metallic": 0.25},
        {"name": "earbuds", "verts": buds[0], "normals": buds[1], "uvs": buds[2], "indices": buds[3], "tex_rgb": bud_tex, "roughness": 0.22},
        {"name": "earbud_wires", "verts": wires[0], "normals": wires[1], "uvs": wires[2], "indices": wires[3], "tex_rgb": wire_tex, "roughness": 0.55},
    ]
    export_glb(primitives, args.out_glb)


if __name__ == "__main__":
    main()
