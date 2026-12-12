'use strict';
// glb2tris.js — cargador GLB mínimo (glTF 2.0) -> array plano de triángulos para
// Render.mesh() de lib-clipping.js: [ax,ay,az,bx,by,bz,cx,cy,cz,r,g,b, ...].
// glTF es Y-up y viene en metros: coincide con el mundo de lib-clipping (Y arriba).
function glb2tris(glbBuffer, opts = {}) {
  const buf = glbBuffer; // Buffer de Node
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (dv.getUint32(0, true) !== 0x46546C67) throw new Error('no es GLB');
  const jsonLen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(buf.subarray(20, 20 + jsonLen)));
  let binStart = 20 + jsonLen;
  let bin = null;
  while (binStart + 8 <= buf.length) {
    const len = dv.getUint32(binStart, true);
    const type = dv.getUint32(binStart + 4, true);
    if (type === 0x004E4942) { bin = buf.subarray(binStart + 8, binStart + 8 + len); break; }
    binStart += 8 + len;
  }
  if (!bin) throw new Error('GLB sin chunk BIN');

  const COMPONENT = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array, 5121: Uint8Array };
  function accessor(index) {
    const a = json.accessors[index];
    const bv = json.bufferViews[a.bufferView];
    const ctype = COMPONENT[a.componentType];
    const ncomp = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type];
    const off = (bv.byteOffset || 0) + (a.byteOffset || 0);
    const stride = bv.byteStride || ncomp * ctype.BYTES_PER_ELEMENT;
    const out = [];
    for (let i = 0; i < a.count; i++) {
      for (let c = 0; c < ncomp; c++) out.push(new ctype(bin.buffer, bin.byteOffset + off + i * stride + c * ctype.BYTES_PER_ELEMENT, 1)[0]);
    }
    return out;
  }

  // OJO (probado en sculta-3d@0.4.6): baseColorFactor SIEMPRE sale [1,1,1,1] — los RGB de
  // mat(color=...) NO llegan al GLB; llegan el nombre, metallicFactor y roughnessFactor.
  // Por eso el color se resuelve por NOMBRE con colorMap (paleta del episodio en JS),
  // y si no, por el factor (que seria blanco).
  const colorMap = opts.colorMap || {};
  const matColors = (json.materials || []).map((m) => {
    if (m.name && colorMap[m.name]) return colorMap[m.name];
    const c = (m.pbrMetallicRoughness && m.pbrMetallicRoughness.baseColorFactor) || [1, 1, 1, 1];
    return [Math.round(c[0] * 255), Math.round(c[1] * 255), Math.round(c[2] * 255)];
  });

  function nodeMatrix(node) {
    if (node.matrix) return node.matrix;
    const t = node.translation || [0, 0, 0];
    const q = node.rotation || [0, 0, 0, 1];
    const s = node.scale || [1, 1, 1];
    const [x, y, z, w] = q;
    const m = [
      1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
      2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
      2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
      0, 0, 0, 1,
    ];
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) m[c * 4 + r] *= s[c];
    m[12] = t[0]; m[13] = t[1]; m[14] = t[2];
    return m;
  }
  const apply = (m, p) => [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
  function mul(a, b) {
    const o = new Array(16).fill(0);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return o;
  }

  const tris = [];
  let partCount = 0;
  for (const nodeIdx of json.scenes[json.scene || 0].nodes) {
    const walk = (n, parentM) => {
      const m = parentM ? mul(parentM, nodeMatrix(n)) : nodeMatrix(n);
      if (n.mesh !== undefined) {
        const mesh = json.meshes[n.mesh];
        for (const prim of mesh.primitives) {
          const pos = accessor(prim.attributes.POSITION);
          const idx = accessor(prim.indices);
          const col = matColors[prim.material] || [200, 200, 200];
          for (let i = 0; i < idx.length; i += 3) {
            for (const k of [idx[i], idx[i + 1], idx[i + 2]]) {
              tris.push(...apply(m, [pos[k * 3], pos[k * 3 + 1], pos[k * 3 + 2]]));
            }
            tris.push(col[0], col[1], col[2]);
          }
          partCount++;
        }
      }
      for (const ch of n.children || []) walk(ch, m);
    };
    walk(json.nodes[nodeIdx], null);
  }
  return { tris, parts: partCount };
}
module.exports = { glb2tris };
