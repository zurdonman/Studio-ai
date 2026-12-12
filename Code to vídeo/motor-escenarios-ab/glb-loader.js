'use strict';
// glb-loader.js — Cargador minimo de GLB 2.0 (sin dependencias) para lib.js / lib-clipping.js.
// Pensado para consumir mallas exportadas por sculta-3d (--out asset.glb --scene) ya en Y-up,
// trianguladas y con materiales PBR baseColorFactor / emissiveFactor.

const fs = require('fs');

const COMP_SIZE = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COUNT = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

function quatToMat3(q) {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  return [
    1 - (yy + zz), xy - wz, xz + wy,
    xy + wz, 1 - (xx + zz), yz - wx,
    xz - wy, yz + wx, 1 - (xx + yy),
  ];
}

function mulMat4(a, b) {
  const out = new Float64Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function nodeMatrix(node) {
  if (node.matrix && node.matrix.length === 16) return Float64Array.from(node.matrix);
  const t = node.translation || [0, 0, 0];
  const q = node.rotation || [0, 0, 0, 1];
  const s = node.scale || [1, 1, 1];
  const R = quatToMat3(q);
  // column-major 4x4
  return Float64Array.from([
    R[0] * s[0], R[3] * s[0], R[6] * s[0], 0,
    R[1] * s[1], R[4] * s[1], R[7] * s[1], 0,
    R[2] * s[2], R[5] * s[2], R[8] * s[2], 0,
    t[0], t[1], t[2], 1,
  ]);
}

function readAccessor(gltf, bin, accIdx) {
  const acc = gltf.accessors[accIdx];
  const bv = gltf.bufferViews[acc.bufferView];
  const baseOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const nComp = TYPE_COUNT[acc.type];
  const compSz = COMP_SIZE[acc.componentType];
  const stride = bv.byteStride || (nComp * compSz);
  const out = acc.componentType === 5126 ? new Float32Array(acc.count * nComp) : new Uint32Array(acc.count * nComp);
  for (let i = 0; i < acc.count; i++) {
    const o = baseOff + i * stride;
    for (let k = 0; k < nComp; k++) {
      const p = o + k * compSz;
      if (acc.componentType === 5126) out[i * nComp + k] = bin.readFloatLE(p);
      else if (acc.componentType === 5123) out[i * nComp + k] = bin.readUInt16LE(p);
      else if (acc.componentType === 5125) out[i * nComp + k] = bin.readUInt32LE(p);
      else if (acc.componentType === 5121) out[i * nComp + k] = bin.readUInt8(p);
    }
  }
  return out;
}

function loadGLB(filePath, opts = {}) {
  const buf = fs.readFileSync(filePath);
  const colorMap = opts.colorMap || {};
  const linearToSrgb = (c) => Math.round(Math.pow(Math.max(0, Math.min(1, c)), 1 / 2.2) * 255);
  if (buf.readUInt32LE(0) !== 0x46546C67) throw new Error('No es GLB valido: ' + filePath);
  let off = 12;
  let gltf = null;
  let bin = Buffer.alloc(0);
  while (off < buf.length) {
    const len = buf.readUInt32LE(off);
    const type = buf.readUInt32LE(off + 4);
    const data = buf.subarray(off + 8, off + 8 + len);
    if (type === 0x4E4F534A) gltf = JSON.parse(data.toString('utf8'));
    else if (type === 0x004E4942) bin = data;
    off += 8 + len;
  }
  if (!gltf) throw new Error('GLB sin chunk JSON: ' + filePath);

  const parts = {};
  const allChunks = [];

  const nodes = gltf.nodes || [];
  const sceneIdx = gltf.scene ?? 0;
  const roots = gltf.scenes && gltf.scenes[sceneIdx] ? (gltf.scenes[sceneIdx].nodes || []) : nodes.map((_, i) => i);
  const ident = Float64Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  function walk(nodeIdx, parentM) {
    const node = nodes[nodeIdx];
    const worldM = mulMat4(parentM, nodeMatrix(node));
    if (node.mesh !== undefined) {
      const mesh = gltf.meshes[node.mesh];
      const name = node.name || mesh.name || ('part_' + nodeIdx);
      const floats = [];
      let isEmissive = false;
      let minX = 1e9, minY = 1e9, minZ = 1e9, maxX = -1e9, maxY = -1e9, maxZ = -1e9;

      for (const prim of mesh.primitives) {
        if ((prim.mode ?? 4) !== 4) continue; // solo TRIANGLES
        const pos = readAccessor(gltf, bin, prim.attributes.POSITION);
        const idx = prim.indices !== undefined ? readAccessor(gltf, bin, prim.indices) : null;
        const mat = prim.material !== undefined && gltf.materials ? gltf.materials[prim.material] : null;
        const cf = mat?.pbrMetallicRoughness?.baseColorFactor || [0.72, 0.75, 0.80, 1];
        const ef = mat?.emissiveFactor || [0, 0, 0];
        if (ef[0] + ef[1] + ef[2] > 0.05) isEmissive = true;
        const mapped = mat?.name && colorMap[mat.name];
        const r = mapped ? mapped[0] : linearToSrgb(cf[0]);
        const g = mapped ? mapped[1] : linearToSrgb(cf[1]);
        const b = mapped ? mapped[2] : linearToSrgb(cf[2]);

        const nTris = idx ? Math.floor(idx.length / 3) : Math.floor(pos.length / 9);
        const xf = (vi, outArr, o) => {
          const px = pos[vi * 3], py = pos[vi * 3 + 1], pz = pos[vi * 3 + 2];
          const wx = worldM[0] * px + worldM[4] * py + worldM[8] * pz + worldM[12];
          const wy = worldM[1] * px + worldM[5] * py + worldM[9] * pz + worldM[13];
          const wz = worldM[2] * px + worldM[6] * py + worldM[10] * pz + worldM[14];
          outArr[o] = wx; outArr[o + 1] = wy; outArr[o + 2] = wz;
          if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
          if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
          if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
        };

        for (let t = 0; t < nTris; t++) {
          const i0 = idx ? idx[t * 3] : t * 3;
          const i1 = idx ? idx[t * 3 + 1] : t * 3 + 1;
          const i2 = idx ? idx[t * 3 + 2] : t * 3 + 2;
          const tri = new Array(12);
          xf(i0, tri, 0); xf(i1, tri, 3); xf(i2, tri, 6);
          tri[9] = r; tri[10] = g; tri[11] = b;
          for (let k = 0; k < 12; k++) floats.push(tri[k]);
        }
      }

      const arr = Float32Array.from(floats);
      if (!parts[name]) {
        parts[name] = { tris: arr, emissive: isEmissive, bbox: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] } };
      } else {
        const merged = new Float32Array(parts[name].tris.length + arr.length);
        merged.set(parts[name].tris, 0);
        merged.set(arr, parts[name].tris.length);
        parts[name].tris = merged;
      }
      allChunks.push(arr);
    }
    if (node.children) {
      for (const ch of node.children) walk(ch, worldM);
    }
  }

  for (const r of roots) walk(r, ident);
  const allTris = concatTris(...allChunks);
  return { parts, allTris };
}

function concatTris(...arrays) {
  let total = 0;
  for (const a of arrays) if (a) total += a.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const a of arrays) {
    if (!a || !a.length) continue;
    out.set(a, off);
    off += a.length;
  }
  return out;
}

// Transforma un mesh plano [ax,ay,az,bx,by,bz,cx,cy,cz,r,g,b,...] alrededor de un pivote (px,py,pz)
function transformTris(tris, opts = {}) {
  const tx = opts.tx || 0, ty = opts.ty || 0, tz = opts.tz || 0;
  const px = opts.px || 0, py = opts.py || 0, pz = opts.pz || 0;
  const sx = opts.sx ?? 1, sy = opts.sy ?? 1, sz = opts.sz ?? 1;
  const rx = opts.rx || 0, ry = opts.ry || 0, rz = opts.rz || 0;
  const tint = opts.tint || null;
  const addCol = opts.addCol || null;

  const cx = Math.cos(rx), sxr = Math.sin(rx);
  const cy = Math.cos(ry), syr = Math.sin(ry);
  const cz = Math.cos(rz), szr = Math.sin(rz);

  const out = new Float32Array(tris.length);
  for (let i = 0; i < tris.length; i += 12) {
    for (let v = 0; v < 3; v++) {
      let x = (tris[i + v * 3] - px) * sx;
      let y = (tris[i + v * 3 + 1] - py) * sy;
      let z = (tris[i + v * 3 + 2] - pz) * sz;
      if (rx) { const y1 = y * cx - z * sxr, z1 = y * sxr + z * cx; y = y1; z = z1; }
      if (ry) { const x1 = x * cy + z * syr, z1 = -x * syr + z * cy; x = x1; z = z1; }
      if (rz) { const x1 = x * cz - y * szr, y1 = x * szr + y * cz; x = x1; y = y1; }
      out[i + v * 3] = x + px + tx;
      out[i + v * 3 + 1] = y + py + ty;
      out[i + v * 3 + 2] = z + pz + tz;
    }
    let r = tris[i + 9], g = tris[i + 10], b = tris[i + 11];
    if (tint) { r *= tint[0]; g *= tint[1]; b *= tint[2]; }
    if (addCol) { r += addCol[0]; g += addCol[1]; b += addCol[2]; }
    out[i + 9] = r < 0 ? 0 : (r > 255 ? 255 : r);
    out[i + 10] = g < 0 ? 0 : (g > 255 ? 255 : g);
    out[i + 11] = b < 0 ? 0 : (b > 255 ? 255 : b);
  }
  return out;
}

module.exports = { loadGLB, concatTris, transformTris };
