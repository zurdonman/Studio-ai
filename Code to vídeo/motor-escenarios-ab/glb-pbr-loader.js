'use strict';
// glb-pbr-loader.js — Cargador glTF 2.0 (.glb) con normales de vértice, materiales PBR y texturas procedurales.
// Pensado para trabajar con sculta-3d (smooth() + subsurf()) y lib-realista.js.
const fs = require('fs');

function quatToMat4(q) {
  const [x, y, z, w] = q;
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  return [
    1 - (yy + zz), xy + wz, xz - wy, 0,
    xy - wz, 1 - (xx + zz), yz + wx, 0,
    xz + wy, yz - wx, 1 - (xx + yy), 0,
    0, 0, 0, 1,
  ];
}

function mulMat4(a, b) {
  const out = new Array(16).fill(0);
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

function trsToMat4(t, r, s) {
  const tx = t ? t[0] : 0, ty = t ? t[1] : 0, tz = t ? t[2] : 0;
  const sx = s ? s[0] : 1, sy = s ? s[1] : 1, sz = s ? s[2] : 1;
  const rm = r ? quatToMat4(r) : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  rm[0] *= sx; rm[1] *= sx; rm[2] *= sx;
  rm[4] *= sy; rm[5] *= sy; rm[6] *= sy;
  rm[8] *= sz; rm[9] *= sz; rm[10] *= sz;
  rm[12] = tx; rm[13] = ty; rm[14] = tz;
  return rm;
}

function applyMat4Pos(m, x, y, z) {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
}

function applyMat4Norm(m, x, y, z) {
  const nx = m[0] * x + m[4] * y + m[8] * z;
  const ny = m[1] * x + m[5] * y + m[9] * z;
  const nz = m[2] * x + m[6] * y + m[10] * z;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
}

const COMP_BYTES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COUNT = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

function readAccessor(json, bin, idx) {
  const acc = json.accessors[idx];
  const bv = json.bufferViews[acc.bufferView];
  const comp = acc.componentType;
  const numComps = TYPE_COUNT[acc.type];
  const compSize = COMP_BYTES[comp];
  const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || (numComps * compSize);
  const out = new Float32Array(acc.count * numComps);
  const view = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  for (let i = 0; i < acc.count; i++) {
    const base = byteOffset + i * stride;
    for (let k = 0; k < numComps; k++) {
      const p = base + k * compSize;
      if (comp === 5126) out[i * numComps + k] = view.getFloat32(p, true);
      else if (comp === 5125) out[i * numComps + k] = view.getUint32(p, true);
      else if (comp === 5123) out[i * numComps + k] = view.getUint16(p, true);
      else if (comp === 5121) out[i * numComps + k] = view.getUint8(p);
      else if (comp === 5122) out[i * numComps + k] = view.getInt16(p, true);
      else if (comp === 5120) out[i * numComps + k] = view.getInt8(p);
    }
  }
  return out;
}

const TEX_ID = {
  none: 0,
  parquet: 1,
  plaster: 2,
  rug: 3,
  fabric: 4,
  brick: 5,
  skin: 6,
  tv: 7,
  sky_window: 8,
  wainscot: 9,
  wood_dark: 10,
  hair: 11,
};

// Carga un .glb y devuelve:
//   materials: [{ name, col:[r,g,b] lineal, roughness, metallic, emissive:[r,g,b], texId, wrap }]
//   parts: { [partName]: { tris: Float32Array (stride 19), bbox } }
//   allTris: Float32Array
function loadGLBPBR(filePath, opts = {}) {
  const buf = fs.readFileSync(filePath);
  if (buf.readUInt32LE(0) !== 0x46546C67) throw new Error('No es GLB: ' + filePath);
  let off = 12;
  let json = null, bin = null;
  while (off < buf.length) {
    const chunkLen = buf.readUInt32LE(off);
    const chunkType = buf.readUInt32LE(off + 4);
    const chunkData = buf.subarray(off + 8, off + 8 + chunkLen);
    if (chunkType === 0x4E4F534A) json = JSON.parse(chunkData.toString('utf8'));
    else if (chunkType === 0x004E4942) bin = chunkData;
    off += 8 + chunkLen;
  }
  if (!json || !bin) throw new Error('GLB incompleto: ' + filePath);

  const matOverrides = opts.materialOverrides || {};
  const sharedMaterials = opts.materials || [];
  const matOffset = sharedMaterials.length;

  const glbMats = json.materials || [{ name: 'default', pbrMetallicRoughness: { baseColorFactor: [0.7, 0.7, 0.7, 1], roughnessFactor: 0.6, metallicFactor: 0 } }];
  for (let i = 0; i < glbMats.length; i++) {
    const m = glbMats[i];
    const pbr = m.pbrMetallicRoughness || {};
    const bf = pbr.baseColorFactor || [0.7, 0.7, 0.7, 1];
    const ef = m.emissiveFactor || [0, 0, 0];
    const ov = matOverrides[m.name] || {};
    const col = ov.col ? ov.col : [bf[0], bf[1], bf[2]];
    const em = ov.emissive ? ov.emissive : [ef[0], ef[1], ef[2]];
    const texName = ov.tex || 'none';
    sharedMaterials.push({
      name: m.name || ('mat_' + i),
      col,
      roughness: ov.roughness !== undefined ? ov.roughness : (pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.65),
      metallic: ov.metallic !== undefined ? ov.metallic : (pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.0),
      emissive: em,
      texId: TEX_ID[texName] || 0,
      wrap: ov.wrap !== undefined ? ov.wrap : (texName === 'skin' ? 0.36 : 0.08),
      unlit: !!ov.unlit,
      noShadow: !!ov.noShadow,
    });
  }

  const parts = {};
  const allChunks = [];
  const scene = (json.scenes && json.scenes[json.scene || 0]) || { nodes: [] };

  function visitNode(nodeIdx, parentM, inheritedName) {
    const node = json.nodes[nodeIdx];
    const localM = node.matrix ? node.matrix : trsToMat4(node.translation, node.rotation, node.scale);
    const worldM = mulMat4(parentM, localM);
    const label = node.name || inheritedName || ('node_' + nodeIdx);

    if (node.mesh !== undefined) {
      const mesh = json.meshes[node.mesh];
      const partName = (node.name && !node.name.startsWith('node_')) ? node.name : (mesh.name || label);
      const triChunks = [];
      for (const prim of mesh.primitives) {
        const pos = readAccessor(json, bin, prim.attributes.POSITION);
        const norm = prim.attributes.NORMAL !== undefined ? readAccessor(json, bin, prim.attributes.NORMAL) : null;
        const indices = prim.indices !== undefined ? readAccessor(json, bin, prim.indices) : null;
        const matIdx = matOffset + (prim.material !== undefined ? prim.material : 0);

        const vertCount = indices ? indices.length : (pos.length / 3);
        const triCount = Math.floor(vertCount / 3);
        const out = new Float32Array(triCount * 19);
        for (let t = 0; t < triCount; t++) {
          const i0 = indices ? indices[t * 3] : t * 3;
          const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
          const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;
          const p0 = applyMat4Pos(worldM, pos[i0 * 3], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
          const p1 = applyMat4Pos(worldM, pos[i1 * 3], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
          const p2 = applyMat4Pos(worldM, pos[i2 * 3], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);

          let n0, n1, n2;
          if (norm) {
            n0 = applyMat4Norm(worldM, norm[i0 * 3], norm[i0 * 3 + 1], norm[i0 * 3 + 2]);
            n1 = applyMat4Norm(worldM, norm[i1 * 3], norm[i1 * 3 + 1], norm[i1 * 3 + 2]);
            n2 = applyMat4Norm(worldM, norm[i2 * 3], norm[i2 * 3 + 1], norm[i2 * 3 + 2]);
          } else {
            const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
            const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
            let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            const nl = Math.hypot(nx, ny, nz) || 1;
            n0 = n1 = n2 = [nx / nl, ny / nl, nz / nl];
          }

          const o = t * 19;
          out[o] = p0[0]; out[o + 1] = p0[1]; out[o + 2] = p0[2];
          out[o + 3] = n0[0]; out[o + 4] = n0[1]; out[o + 5] = n0[2];
          out[o + 6] = p1[0]; out[o + 7] = p1[1]; out[o + 8] = p1[2];
          out[o + 9] = n1[0]; out[o + 10] = n1[1]; out[o + 11] = n1[2];
          out[o + 12] = p2[0]; out[o + 13] = p2[1]; out[o + 14] = p2[2];
          out[o + 15] = n2[0]; out[o + 16] = n2[1]; out[o + 17] = n2[2];
          out[o + 18] = matIdx;
        }
        triChunks.push(out);
        allChunks.push(out);
      }

      const merged = concatPBR(triChunks);
      if (parts[partName]) parts[partName].tris = concatPBR([parts[partName].tris, merged]);
      else parts[partName] = { tris: merged, bbox: computeBBoxPBR(merged) };
    }

    if (node.children) {
      for (const ch of node.children) visitNode(ch, worldM, label);
    }
  }

  const ID = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  for (const ni of (scene.nodes || [])) visitNode(ni, ID, null);

  return { parts, allTris: concatPBR(allChunks), materials: sharedMaterials };
}

function concatPBR(arrays) {
  let len = 0;
  for (const a of arrays) len += a.length;
  const out = new Float32Array(len);
  let off = 0;
  for (const a of arrays) { out.set(a, off); off += a.length; }
  return out;
}

function computeBBoxPBR(tris) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < tris.length; i += 19) {
    for (let k = 0; k < 3; k++) {
      const b = i + k * 6;
      const x = tris[b], y = tris[b + 1], z = tris[b + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

function transformTrisPBR(tris, opts = {}) {
  const px = opts.px || 0, py = opts.py || 0, pz = opts.pz || 0;
  const rx = opts.rx || 0, ry = opts.ry || 0, rz = opts.rz || 0;
  const sx = opts.sx !== undefined ? opts.sx : 1;
  const sy = opts.sy !== undefined ? opts.sy : 1;
  const sz = opts.sz !== undefined ? opts.sz : 1;
  const tx = opts.tx || 0, ty = opts.ty || 0, tz = opts.tz || 0;

  const cx = Math.cos(rx), sxr = Math.sin(rx);
  const cy = Math.cos(ry), syr = Math.sin(ry);
  const cz = Math.cos(rz), szr = Math.sin(rz);
  const invSx = sx ? 1 / sx : 1, invSy = sy ? 1 / sy : 1, invSz = sz ? 1 / sz : 1;

  const out = new Float32Array(tris.length);
  for (let i = 0; i < tris.length; i += 19) {
    for (let k = 0; k < 3; k++) {
      const b = i + k * 6;
      let x = (tris[b] - px) * sx, y = (tris[b + 1] - py) * sy, z = (tris[b + 2] - pz) * sz;
      if (rx) { const y1 = y * cx - z * sxr, z1 = y * sxr + z * cx; y = y1; z = z1; }
      if (ry) { const x1 = x * cy + z * syr, z1 = -x * syr + z * cy; x = x1; z = z1; }
      if (rz) { const x1 = x * cz - y * szr, y1 = x * szr + y * cz; x = x1; y = y1; }
      out[b] = x + px + tx;
      out[b + 1] = y + py + ty;
      out[b + 2] = z + pz + tz;

      let nx = tris[b + 3] * invSx, ny = tris[b + 4] * invSy, nz = tris[b + 5] * invSz;
      if (rx) { const y1 = ny * cx - nz * sxr, z1 = ny * sxr + nz * cx; ny = y1; nz = z1; }
      if (ry) { const x1 = nx * cy + nz * syr, z1 = -nx * syr + nz * cy; nx = x1; nz = z1; }
      if (rz) { const x1 = nx * cz - ny * szr, y1 = nx * szr + ny * cz; nx = x1; ny = y1; }
      const nl = Math.hypot(nx, ny, nz) || 1;
      out[b + 3] = nx / nl; out[b + 4] = ny / nl; out[b + 5] = nz / nl;
    }
    out[i + 18] = tris[i + 18];
  }
  return out;
}

module.exports = { loadGLBPBR, concatPBR, computeBBoxPBR, transformTrisPBR, TEX_ID };
