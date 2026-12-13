#!/usr/bin/env python3
"""
render_glb_preview.py — Renderiza un .glb con texturas PNG incrustadas desde 4 ángulos.
Uso:
  python render_glb_preview.py <modelo.glb> <preview.png>
"""
import argparse
import io
import json
import math
import struct
import numpy as np
from PIL import Image, ImageDraw


def load_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2
    pos = 12
    jlen, jtype = struct.unpack_from("<II", data, pos)
    pos += 8
    gltf = json.loads(data[pos : pos + jlen].decode("utf-8"))
    pos += jlen
    blen, btype = struct.unpack_from("<II", data, pos)
    pos += 8
    bin_buf = data[pos : pos + blen]

    def read_acc(acc_i):
        acc = gltf["accessors"][acc_i]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ct = acc["componentType"]
        t = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[t]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[ct]
        arr = np.frombuffer(bin_buf, dtype=dt, count=acc["count"] * ncomp, offset=off)
        return arr.reshape(acc["count"], ncomp) if ncomp > 1 else arr.copy()

    parts = []
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos_arr = read_acc(attrs["POSITION"])
            nrm_arr = read_acc(attrs["NORMAL"])
            uv_arr = read_acc(attrs["TEXCOORD_0"])
            idx_arr = read_acc(prim["indices"]).reshape(-1, 3)
            mat = gltf["materials"][prim["material"]]
            pbr = mat["pbrMetallicRoughness"]
            tex_i = pbr["baseColorTexture"]["index"]
            img_i = gltf["textures"][tex_i]["source"]
            img_bv = gltf["bufferViews"][gltf["images"][img_i]["bufferView"]]
            ioff = img_bv.get("byteOffset", 0)
            ilen = img_bv["byteLength"]
            im = Image.open(io.BytesIO(bin_buf[ioff : ioff + ilen])).convert("RGB")
            tex_arr = np.asarray(im, dtype=np.float32) / 255.0
            parts.append({
                "name": node.get("name", "part"),
                "pos": pos_arr,
                "nrm": nrm_arr,
                "uv": uv_arr,
                "tris": idx_arr,
                "tex": tex_arr,
                "rough": float(pbr.get("roughnessFactor", 0.7)),
            })
    return parts


def render_view(parts, yaw_deg, pitch_deg=4.0, W=520, H=520, dist=0.92, target=(0.0, 0.0, 0.02)):
    # Fondo estudio degradado limpio
    yy = np.linspace(0, 1, H)[:, None]
    bg = np.zeros((H, W, 3), dtype=np.float32)
    bg[..., 0] = 0.14 - 0.05 * yy
    bg[..., 1] = 0.16 - 0.05 * yy
    bg[..., 2] = 0.21 - 0.06 * yy
    fb = bg.copy()
    zbuf = np.full((H, W), 1e9, dtype=np.float32)

    ry = math.radians(yaw_deg)
    rx = math.radians(pitch_deg)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    # Posición cámara en órbita alrededor de target
    eye = np.array([
        target[0] + dist * sy * cx,
        target[1] + dist * sx,
        target[2] + dist * cy * cx,
    ], dtype=np.float32)
    fwd = np.array(target, dtype=np.float32) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    f = 1.65 * H
    cx_p, cy_p = W * 0.5, H * 0.5
    light_dir = np.array([-0.42, 0.52, 0.74], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    rim_dir = np.array([0.65, 0.45, -0.60], dtype=np.float32)
    rim_dir /= np.linalg.norm(rim_dir)

    for part in parts:
        P = part["pos"]
        N = part["nrm"]
        UV = part["uv"]
        tris = part["tris"]
        tex = part["tex"]
        th, tw, _ = tex.shape

        # Transformar vértices a espacio cámara
        rel = P - eye[None, :]
        vx = rel @ right
        vy = rel @ up
        vz = rel @ fwd  # profundidad > 0

        sx_p = cx_p + (vx / np.maximum(vz, 0.05)) * f
        sy_p = cy_p - (vy / np.maximum(vz, 0.05)) * f

        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        z0, z1, z2 = vz[i0], vz[i1], vz[i2]
        x0, y0 = sx_p[i0], sy_p[i0]
        x1, y1 = sx_p[i1], sy_p[i1]
        x2, y2 = sx_p[i2], sy_p[i2]

        # Backface cull en pantalla (CCW: (x1-x0)*(y2-y0) - (y1-y0)*(x2-x0) < 0 por y abajo)
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        keep = (area < -1e-4) & (z0 > 0.08) & (z1 > 0.08) & (z2 > 0.08)
        idxs = np.nonzero(keep)[0]

        for ti in idxs:
            ax, ay, az = x0[ti], y0[ti], z0[ti]
            bx, by, bz = x1[ti], y1[ti], z1[ti]
            cxv, cyv, czv = x2[ti], y2[ti], z2[ti]
            minx = max(0, int(math.floor(min(ax, bx, cxv))))
            maxx = min(W - 1, int(math.ceil(max(ax, bx, cxv))))
            miny = max(0, int(math.floor(min(ay, by, cyv))))
            maxy = min(H - 1, int(math.ceil(max(ay, by, cyv))))
            if minx > maxx or miny > maxy:
                continue

            xs = np.arange(minx, maxx + 1, dtype=np.float32) + 0.5
            ys = np.arange(miny, maxy + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)

            inv_a = 1.0 / area[ti]
            w0 = ((bx - gx) * (cyv - gy) - (by - gy) * (cxv - gx)) * inv_a
            w1 = ((cxv - gx) * (ay - gy) - (cyv - gy) * (ax - gx)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            # Corrección perspectiva 1/z
            iz0, iz1, iz2 = 1.0 / az, 1.0 / bz, 1.0 / czv
            pw0 = w0[inside] * iz0
            pw1 = w1[inside] * iz1
            pw2 = w2[inside] * iz2
            inv_z = pw0 + pw1 + pw2
            pz = 1.0 / inv_z

            py_i, px_i = np.nonzero(inside)
            gy_i = miny + py_i
            gx_i = minx + px_i
            vis = pz < zbuf[gy_i, gx_i]
            if not np.any(vis):
                continue

            gy_v = gy_i[vis]
            gx_v = gx_i[vis]
            zbuf[gy_v, gx_v] = pz[vis]

            b0 = (pw0[vis] / inv_z[vis])
            b1 = (pw1[vis] / inv_z[vis])
            b2 = (pw2[vis] / inv_z[vis])

            # UV + textura bilineal
            uv0, uv1, uv2 = UV[i0[ti]], UV[i1[ti]], UV[i2[ti]]
            u = b0 * uv0[0] + b1 * uv1[0] + b2 * uv2[0]
            v = b0 * uv0[1] + b1 * uv1[1] + b2 * uv2[1]
            tx = np.clip(u * (tw - 1), 0.0, tw - 1.001)
            ty = np.clip(v * (th - 1), 0.0, th - 1.001)
            tx0 = tx.astype(np.int32)
            ty0 = ty.astype(np.int32)
            fx = (tx - tx0)[:, None]
            fy = (ty - ty0)[:, None]
            albedo = (
                tex[ty0, tx0] * (1 - fx) * (1 - fy) +
                tex[ty0, tx0 + 1] * fx * (1 - fy) +
                tex[ty0 + 1, tx0] * (1 - fx) * fy +
                tex[ty0 + 1, tx0 + 1] * fx * fy
            )

            # Normal suavizada + iluminación estudio suave (preservando contraste real de foto)
            n0, n1, n2 = N[i0[ti]], N[i1[ti]], N[i2[ti]]
            nx = b0 * n0[0] + b1 * n1[0] + b2 * n2[0]
            ny = b0 * n0[1] + b1 * n1[1] + b2 * n2[1]
            nz = b0 * n0[2] + b1 * n1[2] + b2 * n2[2]
            nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            nx /= nl; ny /= nl; nz /= nl

            ndotl = np.maximum(0.0, nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2])
            rim = np.maximum(0.0, nx * rim_dir[0] + ny * rim_dir[1] + nz * rim_dir[2])
            shade = 0.72 + 0.36 * ndotl + 0.14 * rim
            col = np.clip(albedo * shade[:, None], 0.0, 1.0)
            fb[gy_v, gx_v] = col

    return (np.clip(fb * 255.0, 0, 255)).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("out_png")
    args = ap.parse_args()

    parts = load_glb(args.glb)
    views = [
        ("FRENTE (0°)", 0.0, 3.0),
        ("3/4 IZQ (-38°)", -38.0, 4.0),
        ("3/4 DER (+42°)", 42.0, 4.0),
        ("PERFIL / ESPALDA (+138°)", 138.0, 6.0),
    ]
    W, H = 520, 520
    canvas = Image.new("RGB", (W * 2, H * 2))
    for k, (label, yaw, pitch) in enumerate(views):
        img = Image.fromarray(render_view(parts, yaw, pitch, W=W, H=H, dist=1.18, target=(0.0, 0.03, 0.04)))
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, 230, 36], fill=(15, 18, 24))
        draw.text((18, 17), label, fill=(245, 225, 145))
        x_off = (k % 2) * W
        y_off = (k // 2) * H
        canvas.paste(img, (x_off, y_off))
    canvas.save(args.out_png)
    print(f"Saved preview: {args.out_png}")


if __name__ == "__main__":
    main()
