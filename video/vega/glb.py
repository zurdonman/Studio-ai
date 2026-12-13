"""
glb.py — lector de glTF binario (.glb) sin dependencias, para numpy.

Devuelve por malla: vertices (n,3), normales (n,3), UV (n,2), triangulos (m,3),
textura difusa como array float32 (H,W,3) y su tamano.
Soporta: nodos con matriz/TRS, mallas con varios primitivos, indices de 16/32 bits,
bufferViews con byteStride, imagenes embebidas en el buffer o como URI data:.
"""
import json
import struct
import numpy as np

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
       5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, ver, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "no es GLB"
    off = 12
    js, bin_ = None, b""
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_ = chunk
        off += 8 + clen + ((4 - clen % 4) % 4 if clen % 4 else 0)
    return js, bin_


def _accessor(gl, bin_, idx):
    acc = gl["accessors"][idx]
    n = acc["count"]
    ncomp = _NC[acc["type"]]
    ctype = _CT[acc["componentType"]]
    if "bufferView" not in acc:
        return np.zeros((n, ncomp), ctype)
    bv = gl["bufferViews"][acc["bufferView"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or (ncomp * np.dtype(ctype).itemsize)
    itemsize = ncomp * np.dtype(ctype).itemsize
    if stride == itemsize:
        arr = np.frombuffer(bin_, dtype=ctype, count=n * ncomp, offset=start)
        arr = arr.reshape(n, ncomp)
    else:
        raw = np.frombuffer(bin_, dtype=np.uint8, count=stride * (n - 1) + itemsize, offset=start)
        rows = np.lib.stride_tricks.as_strided(
            raw, shape=(n, itemsize), strides=(stride, 1))
        arr = np.ascontiguousarray(rows).view(ctype).reshape(n, ncomp)
    return arr


def _image(gl, bin_, idx, base=""):
    img = gl["images"][idx]
    from PIL import Image
    import io
    if "bufferView" in img:
        bv = gl["bufferViews"][img["bufferView"]]
        start = bv.get("byteOffset", 0)
        raw = bin_[start: start + bv["byteLength"]]
    else:
        uri = img.get("uri", "")
        if not uri.startswith("data:"):
            return None
        import base64
        raw = base64.b64decode(uri.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    a = np.asarray(im, np.float32) / 255.0
    return a


def _mat(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float32).reshape(4, 4).T
    T = np.eye(4, dtype=np.float32)
    if "translation" in node:
        T[:3, 3] = node["translation"]
    R = np.eye(4, dtype=np.float32)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        R[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)
    S = np.diag([*(node.get("scale", [1, 1, 1])), 1.0]).astype(np.float32)
    return T @ R @ S


def load(path, with_texture=True):
    """Devuelve lista de dicts: name, V, N, UV, F, tex (o None), material."""
    gl, bin_ = _read_glb(path)
    nodes = gl.get("nodes", [])
    meshes = gl.get("meshes", [])
    mats = gl.get("materials", [])
    tex_cache = {}
    out = []

    def walk(ni, parent):
        node = nodes[ni]
        M = parent @ _mat(node)
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            for pi, prim in enumerate(mesh["primitives"]):
                attrs = prim["attributes"]
                V = _accessor(gl, bin_, attrs["POSITION"]).astype(np.float32)
                N = (_accessor(gl, bin_, attrs["NORMAL"]).astype(np.float32)
                     if "NORMAL" in attrs else None)
                UV = (_accessor(gl, bin_, attrs["TEXCOORD_0"]).astype(np.float32)
                      if "TEXCOORD_0" in attrs else None)
                if "indices" in prim:
                    I = _accessor(gl, bin_, prim["indices"]).reshape(-1).astype(np.int32)
                else:
                    I = np.arange(len(V), dtype=np.int32)
                F = I.reshape(-1, 3)
                Vh = np.hstack([V, np.ones((len(V), 1), np.float32)])
                Vw = (Vh @ M.T)[:, :3]
                if N is not None:
                    Nw = N @ np.linalg.inv(M[:3, :3]).T
                    Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-9)
                else:
                    Nw = None
                tex = None
                base = None
                if "material" in prim:
                    m = mats[prim["material"]]
                    pbr = m.get("pbrMetallicRoughness", {})
                    base = pbr.get("baseColorFactor")
                    ti = pbr.get("baseColorTexture", {}).get("index")
                    if ti is not None and with_texture:
                        si = gl["textures"][ti].get("source")
                        if si is not None:
                            if si not in tex_cache:
                                tex_cache[si] = _image(gl, bin_, si)
                            tex = tex_cache[si]
                out.append(dict(name=f"{node.get('name', 'node')}/{mesh.get('name', pi)}",
                                V=Vw, N=Nw, UV=UV, F=F, tex=tex,
                                material=base))
        for c in node.get("children", []):
            walk(c, M)

    scene = gl.get("scenes", [{}])[gl.get("scene", 0)]
    for ni in scene.get("nodes", []):
        walk(ni, np.eye(4, dtype=np.float32))
    return out


def sample_tex(tex, uv):
    """Muestreo bilineal de una textura (H,W,3) en coordenadas UV (n,2)."""
    if tex is None or uv is None:
        return None
    h, w = tex.shape[:2]
    x = np.clip(uv[:, 0] % 1.0, 0, 1) * (w - 1)
    y = np.clip(uv[:, 1] % 1.0, 0, 1) * (h - 1)
    x0 = np.floor(x).astype(np.int32); y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    c00 = tex[y0, x0]; c10 = tex[y0, x1]; c01 = tex[y1, x0]; c11 = tex[y1, x1]
    return (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy)
            + c01 * (1 - fx) * fy + c11 * fx * fy)
