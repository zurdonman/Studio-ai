'use strict';
// lib-realista.js — Rasterizador 3D PBR-lite por software para calidad realista en sandbox CPU.
// Mejoras clave sobre lib-clipping.js:
//   1. Interpolación perspectiva de normales de vértice (Phong/Blinn-Phong suave sin facetas).
//   2. Iluminación en espacio lineal + tone mapping fílmico ACES + LUT gamma sRGB.
//   3. Hasta 3 luces puntuales (lámparas, TV, chispas) + luz direccional solar + hemisferio cielo/suelo.
//   4. Texturas procedurales 3D en espacio mundo (parqué, estuco, alfombra, tela, ladrillo, piel, nogal, TV).
//   5. Sombras suaves de contacto en suelo/alfombra + bloom fílmico + tipografía TrueType anti-aliased (DejaVuSans-Bold).

const zlib = require('zlib');
const fs = require('fs');
const path = require('path');

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (v, a, b) => v < a ? a : (v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
const easeInOut = t => { t = clamp(t, 0, 1); return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; };
const easeIn2 = t => { t = clamp(t, 0, 1); return t * t; };
const easeOutBack = t => { const c1 = 1.70158, c3 = c1 + 1; t = clamp(t, 0, 1); return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); };

// LUT de tone-mapping ACES + sRGB para rango lineal [0 .. 3.5] en 1024 pasos
const LUT_SIZE = 1024;
const LUT_MAX = 3.5;
const ACES_LUT = new Uint8Array(LUT_SIZE);
for (let i = 0; i < LUT_SIZE; i++) {
  const x = (i / (LUT_SIZE - 1)) * LUT_MAX;
  const aces = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  const c = clamp(aces, 0, 1);
  const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  ACES_LUT[i] = Math.round(clamp(s, 0, 1) * 255);
}
const LUT_SCALE = (LUT_SIZE - 1) / LUT_MAX;
function filmicByte(v) {
  if (v <= 0) return 0;
  const idx = (v * LUT_SCALE) | 0;
  return idx >= LUT_SIZE ? 255 : ACES_LUT[idx];
}

// Carga perezosa del atlas TrueType español (DejaVuSans-Bold)
let _atlas = null;
function getAtlas() {
  if (!_atlas) {
    const p = path.join(__dirname, 'font-atlas-dejavu.json');
    _atlas = JSON.parse(fs.readFileSync(p, 'utf8'));
  }
  return _atlas;
}
function textoRepresentableTT(str) {
  const g = getAtlas().glyphs;
  for (const ch of str) if (!g[ch]) return false;
  return true;
}
function measureTrueType(str, scale = 1) {
  const g = getAtlas().glyphs;
  let w = 0;
  for (const ch of str) {
    const gl = g[ch] || g['?'];
    w += gl.adv * scale;
  }
  return w;
}

class Canvas {
  constructor(W, H) {
    this.W = W; this.H = H;
    this.d = new Uint8ClampedArray(W * H * 4);
  }
  fillRect(x, y, w, h, r, g, b, a = 1) {
    const W = this.W, H = this.H, d = this.d;
    const x0 = Math.max(0, Math.round(x)), y0 = Math.max(0, Math.round(y));
    const x1 = Math.min(W, Math.round(x + w)), y1 = Math.min(H, Math.round(y + h));
    for (let py = y0; py < y1; py++) {
      let i = (py * W + x0) * 4;
      for (let px = x0; px < x1; px++, i += 4) {
        if (a >= 1) { d[i] = r; d[i + 1] = g; d[i + 2] = b; }
        else {
          d[i] += (r - d[i]) * a;
          d[i + 1] += (g - d[i + 1]) * a;
          d[i + 2] += (b - d[i + 2]) * a;
        }
        d[i + 3] = 255;
      }
    }
  }
  fillRoundRect(x, y, w, h, rad, r, g, b, a = 1) {
    const W = this.W, H = this.H, d = this.d;
    const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(W, Math.ceil(x + w)), y1 = Math.min(H, Math.ceil(y + h));
    const r2 = rad * rad;
    for (let py = y0; py < y1; py++) {
      const dyTop = y + rad - (py + 0.5);
      const dyBot = (py + 0.5) - (y + h - rad);
      const dy = dyTop > 0 ? dyTop : (dyBot > 0 ? dyBot : 0);
      for (let px = x0; px < x1; px++) {
        const dxL = x + rad - (px + 0.5);
        const dxR = (px + 0.5) - (x + w - rad);
        const dx = dxL > 0 ? dxL : (dxR > 0 ? dxR : 0);
        if (dx > 0 && dy > 0 && dx * dx + dy * dy > r2) continue;
        const i = (py * W + px) * 4;
        if (a >= 1) { d[i] = r; d[i + 1] = g; d[i + 2] = b; }
        else { d[i] += (r - d[i]) * a; d[i + 1] += (g - d[i + 1]) * a; d[i + 2] += (b - d[i + 2]) * a; }
        d[i + 3] = 255;
      }
    }
  }
  circle(cx, cy, rad, r, g, b, a = 1) {
    const r2 = rad * rad;
    for (let dy = -Math.ceil(rad); dy <= Math.ceil(rad); dy++) {
      const w = Math.sqrt(Math.max(0, r2 - dy * dy));
      if (w < 0.5) continue;
      this.fillRect(cx - w, cy + dy, 2 * w, 1, r, g, b, a);
    }
  }
  blitZoom(scale, cx, cy) {
    const W = this.W, H = this.H, d = this.d;
    const src = new Uint8ClampedArray(d);
    for (let y = 0; y < H; y++) {
      const sy = clamp(Math.round((y - cy) / scale + cy), 0, H - 1);
      let i = y * W * 4;
      const srow = sy * W * 4;
      for (let x = 0; x < W; x++, i += 4) {
        const sx = clamp(Math.round((x - cx) / scale + cx), 0, W - 1);
        const j = srow + sx * 4;
        d[i] = src[j]; d[i + 1] = src[j + 1]; d[i + 2] = src[j + 2];
      }
    }
  }
  applyBloom(thresh = 234, strength = 0.24) {
    // Bloom rápido en submuestreo 1/8 para lámparas, ventanas y reflejos cálidos
    const W = this.W, H = this.H, d = this.d;
    const bw = Math.floor(W / 8), bh = Math.floor(H / 8);
    const buf = new Float32Array(bw * bh * 3);
    for (let by = 0; by < bh; by++) {
      for (let bx = 0; bx < bw; bx++) {
        let r = 0, g = 0, b = 0;
        for (let sy = 0; sy < 8; sy += 2) {
          const row = (by * 8 + sy) * W;
          for (let sx = 0; sx < 8; sx += 2) {
            const idx = (row + bx * 8 + sx) * 4;
            const lum = d[idx] * 0.3 + d[idx + 1] * 0.59 + d[idx + 2] * 0.11;
            if (lum > thresh) {
              const k = (lum - thresh) / (255 - thresh);
              r += d[idx] * k; g += d[idx + 1] * k; b += d[idx + 2] * k;
            }
          }
        }
        const o = (by * bw + bx) * 3;
        buf[o] = r * 0.0625; buf[o + 1] = g * 0.0625; buf[o + 2] = b * 0.0625;
      }
    }
    const tmp = new Float32Array(buf.length);
    for (let by = 0; by < bh; by++) {
      for (let bx = 0; bx < bw; bx++) {
        let r = 0, g = 0, b = 0, cnt = 0;
        for (let k = -2; k <= 2; k++) {
          const x = clamp(bx + k, 0, bw - 1);
          const o = (by * bw + x) * 3;
          r += buf[o]; g += buf[o + 1]; b += buf[o + 2]; cnt++;
        }
        const o = (by * bw + bx) * 3;
        tmp[o] = r / cnt; tmp[o + 1] = g / cnt; tmp[o + 2] = b / cnt;
      }
    }
    for (let by = 0; by < bh; by++) {
      for (let bx = 0; bx < bw; bx++) {
        let r = 0, g = 0, b = 0, cnt = 0;
        for (let k = -2; k <= 2; k++) {
          const y = clamp(by + k, 0, bh - 1);
          const o = (y * bw + bx) * 3;
          r += tmp[o]; g += tmp[o + 1]; b += tmp[o + 2]; cnt++;
        }
        const o = (by * bw + bx) * 3;
        buf[o] = r / cnt; buf[o + 1] = g / cnt; buf[o + 2] = b / cnt;
      }
    }
    for (let y = 0; y < H; y++) {
      const fy = Math.min(bh - 1.001, y * 0.125);
      const y0 = fy | 0, y1 = Math.min(bh - 1, y0 + 1), ty = fy - y0;
      const oRow0 = y0 * bw, oRow1 = y1 * bw;
      for (let x = 0; x < W; x++) {
        const fx = Math.min(bw - 1.001, x * 0.125);
        const x0 = fx | 0, x1 = Math.min(bw - 1, x0 + 1), tx = fx - x0;
        const o00 = (oRow0 + x0) * 3, o10 = (oRow0 + x1) * 3;
        const o01 = (oRow1 + x0) * 3, o11 = (oRow1 + x1) * 3;
        const r = (buf[o00] + (buf[o10] - buf[o00]) * tx) + ((buf[o01] + (buf[o11] - buf[o01]) * tx) - (buf[o00] + (buf[o10] - buf[o00]) * tx)) * ty;
        const g = (buf[o00 + 1] + (buf[o10 + 1] - buf[o00 + 1]) * tx) + ((buf[o01 + 1] + (buf[o11 + 1] - buf[o01 + 1]) * tx) - (buf[o00 + 1] + (buf[o10 + 1] - buf[o00 + 1]) * tx)) * ty;
        const b = (buf[o00 + 2] + (buf[o10 + 2] - buf[o00 + 2]) * tx) + ((buf[o01 + 2] + (buf[o11 + 2] - buf[o01 + 2]) * tx) - (buf[o00 + 2] + (buf[o10 + 2] - buf[o00 + 2]) * tx)) * ty;
        const i = (y * W + x) * 4;
        d[i] = Math.min(255, d[i] + r * strength);
        d[i + 1] = Math.min(255, d[i + 1] + g * strength);
        d[i + 2] = Math.min(255, d[i + 2] + b * strength);
      }
    }
  }
  applyGrain(tables, phase) {
    const g = tables[phase % tables.length], d = this.d;
    for (let i = 0, n = this.W * this.H; i < n; i++) {
      const j = i * 4, v = g[i];
      d[j] += v; d[j + 1] += v; d[j + 2] += v;
    }
  }
  applyVignette(mask) {
    const d = this.d, n = this.W * this.H;
    for (let i = 0; i < n; i++) {
      const m = mask[i], j = i * 4;
      d[j] *= m; d[j + 1] *= m; d[j + 2] *= m;
    }
  }
  // Tipografía TrueType anti-aliased con borde limpio (escala 0.45 .. 1.2)
  drawTrueType(str, cx, y, scale = 0.65, col = [255, 255, 255], outline = 2, oCol = [12, 10, 16], overrides = null, align = 'c') {
    const atlas = getAtlas();
    const glyphs = atlas.glyphs;
    const totalW = measureTrueType(str, scale);
    let penX = align === 'c' ? (cx - totalW / 2) : (align === 'r' ? cx - totalW : cx);
    const W = this.W, H = this.H, d = this.d;

    const drawPass = (oxShift, oyShift, passCol, useOverrides) => {
      let xCur = penX;
      for (let idx = 0; idx < str.length; idx++) {
        const ch = str[idx];
        const gl = glyphs[ch] || glyphs['?'];
        const cUse = (useOverrides && overrides && overrides[idx]) ? overrides[idx] : passCol;
        if (gl.w > 0 && gl.h > 0) {
          const dstW = Math.max(1, Math.round(gl.w * scale));
          const dstH = Math.max(1, Math.round(gl.h * scale));
          const xStart = Math.round(xCur + gl.ox * scale + oxShift);
          const yStart = Math.round(y + gl.oy * scale + oyShift);
          const al = gl.alpha;
          for (let py = 0; py < dstH; py++) {
            const dy = yStart + py;
            if (dy < 0 || dy >= H) continue;
            const sy = Math.min(gl.h - 1.001, (py + 0.5) / scale - 0.5);
            const sy0 = Math.max(0, sy | 0), sy1 = Math.min(gl.h - 1, sy0 + 1), ty = Math.max(0, sy - sy0);
            for (let px = 0; px < dstW; px++) {
              const dx = xStart + px;
              if (dx < 0 || dx >= W) continue;
              const sx = Math.min(gl.w - 1.001, (px + 0.5) / scale - 0.5);
              const sx0 = Math.max(0, sx | 0), sx1 = Math.min(gl.w - 1, sx0 + 1), tx = Math.max(0, sx - sx0);
              const a00 = al[sy0 * gl.w + sx0], a10 = al[sy0 * gl.w + sx1];
              const a01 = al[sy1 * gl.w + sx0], a11 = al[sy1 * gl.w + sx1];
              const a = lerp(lerp(a00, a10, tx), lerp(a01, a11, tx), ty) / 255;
              if (a < 0.03) continue;
              const i = (dy * W + dx) * 4;
              d[i] += (cUse[0] - d[i]) * a;
              d[i + 1] += (cUse[1] - d[i + 1]) * a;
              d[i + 2] += (cUse[2] - d[i + 2]) * a;
              d[i + 3] = 255;
            }
          }
        }
        xCur += gl.adv * scale;
      }
    };

    if (outline > 0) {
      const r = outline;
      for (let oy = -r; oy <= r; oy += Math.max(1, r * 0.5)) {
        for (let ox = -r; ox <= r; ox += Math.max(1, r * 0.5)) {
          if (ox * ox + oy * oy > r * r + 0.25) continue;
          if (ox === 0 && oy === 0) continue;
          drawPass(ox, oy, oCol, false);
        }
      }
    }
    drawPass(0, 0, col, true);
  }
  savePNG(filePath) {
    const W = this.W, H = this.H, d = this.d;
    const raw = Buffer.alloc(H * (1 + W * 4));
    for (let y = 0; y < H; y++) {
      raw[y * (1 + W * 4)] = 0;
      Buffer.from(d.buffer, y * W * 4, W * 4).copy(raw, y * (1 + W * 4) + 1);
    }
    const idat = zlib.deflateSync(raw, { level: 3 });
    const crcTable = Canvas._crc || (Canvas._crc = (() => {
      const t = new Int32Array(256);
      for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1); t[n] = c; }
      return t;
    })());
    const crc32 = buf => {
      let c = -1;
      for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
      return (c ^ -1) >>> 0;
    };
    const chunk = (type, data) => {
      const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
      const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
      const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
      return Buffer.concat([len, td, crc]);
    };
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(W, 0); ihdr.writeUInt32BE(H, 4);
    ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    const png = Buffer.concat([
      Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]),
      chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', Buffer.alloc(0)),
    ]);
    fs.writeFileSync(filePath, png);
  }
}

class RenderRealista {
  constructor(W, H) {
    this.W = W; this.H = H;
    this.d = new Uint8ClampedArray(W * H * 4);
    this.depth = new Float32Array(W * H);
    this.depth.fill(1e9);
    // Iluminación lineal por defecto (salón familiar tarde cálida)
    this.sunDir = norm3([0.58, 0.62, 0.52]);
    this.sunCol = [0.68, 0.58, 0.46];
    this.skyCol = [0.16, 0.20, 0.27];
    this.floorCol = [0.18, 0.12, 0.08];
    this.fogCol = [0.16, 0.14, 0.13];
    this.fogNear = 12; this.fogFar = 30; this.fogMax = 0.18;
    this.pointLights = []; // [{ x, y, z, r, g, b, radius }]
    this.shadows = [];     // [{ x, z, rx, rz, yMax, strength }]
    this.time = 0;
  }
  cam(eye, center, fovY) {
    const f = norm3(sub3(center, eye));
    let r = cross3(f, [0, 1, 0]);
    if (len3(r) < 1e-6) r = cross3(f, [0, 0, 1]);
    r = norm3(r);
    const u = cross3(r, f);
    this.eye = eye; this.f = f; this.r = r; this.u = u;
    this.fpx = (this.H / 2) / Math.tan(fovY / 2);
  }
  proj(p) {
    const dx = p[0] - this.eye[0], dy = p[1] - this.eye[1], dz = p[2] - this.eye[2];
    const zv = dx * this.f[0] + dy * this.f[1] + dz * this.f[2];
    if (zv < 0.28) return null;
    const xv = dx * this.r[0] + dy * this.r[1] + dz * this.r[2];
    const yv = dx * this.u[0] + dy * this.u[1] + dz * this.u[2];
    return [(this.W / 2) + this.fpx * xv / zv, (this.H / 2) - this.fpx * yv / zv, zv];
  }
  gradBg(top, mid, hor, split = 0.62) {
    const W = this.W, H = this.H, d = this.d;
    for (let y = 0; y < H; y++) {
      const t = y / H;
      let r, g, b;
      if (t < split) { const q = t / split; r = lerp(top[0], mid[0], q); g = lerp(top[1], mid[1], q); b = lerp(top[2], mid[2], q); }
      else { const q = (t - split) / (1 - split); r = lerp(mid[0], hor[0], q); g = lerp(mid[1], hor[1], q); b = lerp(mid[2], hor[2], q); }
      let i = y * W * 4;
      for (let x = 0; x < W; x++, i += 4) { d[i] = r; d[i + 1] = g; d[i + 2] = b; d[i + 3] = 255; }
    }
  }
  clearDepth() { this.depth.fill(1e9); }

  // Renderiza tris PBR (stride 19) con normales suaves, textura procedural, luces múltiples y tone-mapping ACES
  meshPBR(tris, materials, opts = {}) {
    const W = this.W, H = this.H, depth = this.depth, d = this.d;
    const ZMIN = 0.28;
    const eye = this.eye, rv = this.r, uv = this.u, fv = this.f, fpx = this.fpx;
    const ex = eye[0], ey = eye[1], ez = eye[2];
    const sunX = this.sunDir[0], sunY = this.sunDir[1], sunZ = this.sunDir[2];
    const sunR = this.sunCol[0], sunG = this.sunCol[1], sunB = this.sunCol[2];
    const skyR = this.skyCol[0], skyG = this.skyCol[1], skyB = this.skyCol[2];
    const flR = this.floorCol[0], flG = this.floorCol[1], flB = this.floorCol[2];
    const fogR = this.fogCol[0], fogG = this.fogCol[1], fogB = this.fogCol[2];
    const fogN = this.fogNear, fogF = this.fogFar, fogM = this.fogMax;
    const lights = this.pointLights;
    const nLights = lights.length;
    const shadows = this.shadows;
    const nShad = shadows.length;
    const cullBack = opts.cullBack !== false;
    const tSec = this.time;

    const l0 = nLights > 0 ? lights[0] : null;
    const l1 = nLights > 1 ? lights[1] : null;
    const l2 = nLights > 2 ? lights[2] : null;

    function clipPoly(poly) {
      const out = [];
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        const ain = a.cz >= ZMIN, bin = b.cz >= ZMIN;
        if (ain) out.push(a);
        if (ain !== bin) {
          const t = (ZMIN - a.cz) / (b.cz - a.cz);
          out.push({
            cx: a.cx + (b.cx - a.cx) * t,
            cy: a.cy + (b.cy - a.cy) * t,
            cz: ZMIN,
            wx: a.wx + (b.wx - a.wx) * t,
            wy: a.wy + (b.wy - a.wy) * t,
            wz: a.wz + (b.wz - a.wz) * t,
            nx: a.nx + (b.nx - a.nx) * t,
            ny: a.ny + (b.ny - a.ny) * t,
            nz: a.nz + (b.nz - a.nz) * t,
          });
        }
      }
      return out;
    }

    for (let o = 0; o < tris.length; o += 19) {
      const ax = tris[o], ay = tris[o + 1], az = tris[o + 2];
      const bx = tris[o + 6], by = tris[o + 7], bz = tris[o + 8];
      const cx = tris[o + 12], cy = tris[o + 13], cz = tris[o + 14];

      // Culling rápido en espacio mundo contra eye
      if (cullBack) {
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx - ax, vy = cy - ay, vz = cz - az;
        const fnx = uy * vz - uz * vy, fny = uz * vx - ux * vz, fnz = ux * vy - uy * vx;
        const midx = (ax + bx + cx) / 3 - ex, midy = (ay + by + cy) / 3 - ey, midz = (az + bz + cz) / 3 - ez;
        if (fnx * midx + fny * midy + fnz * midz > 0.05 * Math.hypot(fnx, fny, fnz)) continue;
      }

      const toV = (wx, wy, wz, nx, ny, nz) => {
        const dx = wx - ex, dy = wy - ey, dz = wz - ez;
        return {
          cx: dx * rv[0] + dy * rv[1] + dz * rv[2],
          cy: dx * uv[0] + dy * uv[1] + dz * uv[2],
          cz: dx * fv[0] + dy * fv[1] + dz * fv[2],
          wx, wy, wz, nx, ny, nz,
        };
      };

      const poly = clipPoly([
        toV(ax, ay, az, tris[o + 3], tris[o + 4], tris[o + 5]),
        toV(bx, by, bz, tris[o + 9], tris[o + 10], tris[o + 11]),
        toV(cx, cy, cz, tris[o + 15], tris[o + 16], tris[o + 17]),
      ]);
      if (poly.length < 3) continue;

      for (const v of poly) {
        const iz = 1 / v.cz;
        v.iz = iz;
        v.sx = W / 2 + fpx * v.cx * iz;
        v.sy = H / 2 - fpx * v.cy * iz;
      }

      const mat = materials[tris[o + 18] | 0];
      const baseR = mat.col[0], baseG = mat.col[1], baseB = mat.col[2];
      const emR = mat.emissive[0], emG = mat.emissive[1], emB = mat.emissive[2];
      const rough = mat.roughness;
      const specPow = Math.max(4, Math.round(2 + 96 * (1 - rough) * (1 - rough)));
      const specStrength = (0.04 + 0.55 * (1 - rough)) * (1 + mat.metallic * 1.1);
      const texId = mat.texId;
      const wrap = mat.wrap;
      const unlit = mat.unlit;
      const noShadow = mat.noShadow;

      for (let ti = 1; ti < poly.length - 1; ti++) {
        const v0 = poly[0], v1 = poly[ti], v2 = poly[ti + 1];
        const x0 = v0.sx, y0 = v0.sy, iz0 = v0.iz;
        const x1 = v1.sx, y1 = v1.sy, iz1 = v1.iz;
        const x2 = v2.sx, y2 = v2.sy, iz2 = v2.iz;
        const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (Math.abs(den) < 1e-8) continue;
        const inv = 1 / den;
        const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
        const maxX = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
        const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
        const maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
        if (minX > maxX || minY > maxY) continue;

        // Pre-multiplicación por 1/z para interpolación perspectiva exacta
        const wx0 = v0.wx * iz0, wy0 = v0.wy * iz0, wz0 = v0.wz * iz0;
        const wx1 = v1.wx * iz1, wy1 = v1.wy * iz1, wz1 = v1.wz * iz1;
        const wx2 = v2.wx * iz2, wy2 = v2.wy * iz2, wz2 = v2.wz * iz2;
        const nx0 = v0.nx * iz0, ny0 = v0.ny * iz0, nz0 = v0.nz * iz0;
        const nx1 = v1.nx * iz1, ny1 = v1.ny * iz1, nz1 = v1.nz * iz1;
        const nx2 = v2.nx * iz2, ny2 = v2.ny * iz2, nz2 = v2.nz * iz2;

        for (let py = minY; py <= maxY; py++) {
          const pc = py + 0.5;
          const rowBase = py * W;
          for (let px = minX; px <= maxX; px++) {
            const qx = px + 0.5;
            const b0 = ((y1 - y2) * (qx - x2) + (x2 - x1) * (pc - y2)) * inv;
            if (b0 < 0) continue;
            const b1 = ((y2 - y0) * (qx - x2) + (x0 - x2) * (pc - y2)) * inv;
            if (b1 < 0) continue;
            const b2 = 1 - b0 - b1;
            if (b2 < 0) continue;

            const iz = b0 * iz0 + b1 * iz1 + b2 * iz2;
            const z = 1 / iz;
            const idx = rowBase + px;
            if (z >= depth[idx]) continue;
            depth[idx] = z;

            const wx = (b0 * wx0 + b1 * wx1 + b2 * wx2) * z;
            const wy = (b0 * wy0 + b1 * wy1 + b2 * wy2) * z;
            const wz = (b0 * wz0 + b1 * wz1 + b2 * wz2) * z;

            // Albedo con textura procedural 3D (optimizada sin trig pesada en paredes/telas)
            let ar = baseR, ag = baseG, ab = baseB;
            let localSpecScale = rough < 0.72 ? 1.0 : 0.0;

            if (texId === 1) { // parquet
              const row = Math.floor(wx * 4.8);
              const shift = (row & 1) * 0.5;
              const colIdx = Math.floor(wz * 1.15 + shift);
              const fx = (wx * 4.8) - row;
              const fz = (wz * 1.15 + shift) - colIdx;
              const hash = ((row * 73856093) ^ (colIdx * 19349663)) & 255;
              const tone = 0.86 + (hash * 0.00094);
              const wg = ((wx * 18 + wz * 4 + hash * 0.03) & 3) * 0.015;
              const seam = (fx < 0.035 || fx > 0.965 || fz < 0.018 || fz > 0.982) ? 0.44 : 1.0;
              const k = tone * (0.95 + wg) * seam;
              ar *= k; ag *= k * 0.98; ab *= k * 0.94;
              if (seam < 1) localSpecScale = 0.12;
            } else if (texId === 2) { // plaster
              const aoCeil = wy > 2.65 ? 1 - 0.16 * clamp((wy - 2.65) * 2.85, 0, 1) : 1;
              const aoFloor = wy < 0.25 ? 0.86 + 0.56 * wy : 1;
              const k = aoCeil * aoFloor;
              ar *= k; ag *= k; ab *= k;
            } else if (texId === 3) { // rug
              const dEdge = Math.max(Math.abs(wx) * 0.513, Math.abs(wz + 0.45) * 0.74);
              const wv = (((Math.floor(wx * 38) ^ Math.floor(wz * 38)) & 1) ? 0.94 : 1.02);
              if (dEdge > 0.84 && dEdge < 0.93) {
                ar = 0.32 * wv; ag = 0.12 * wv; ab = 0.09 * wv;
              } else {
                ar *= wv; ag *= wv; ab *= wv;
              }
            } else if (texId === 4) { // fabric
              const wv = ((Math.floor(wx * 36 + wz * 26) + Math.floor(wy * 36)) & 1) ? 0.95 : 1.02;
              ar *= wv; ag *= wv; ab *= wv;
            } else if (texId === 5) { // brick
              const by = Math.floor(wy * 9.5);
              const bx = Math.floor((wx + wz) * 4.5 + (by & 1) * 0.5);
              const fy = wy * 9.5 - by;
              const fx = ((wx + wz) * 4.5 + (by & 1) * 0.5) - bx;
              if (fy < 0.11 || fx < 0.07) {
                ar = 0.46; ag = 0.43; ab = 0.39; localSpecScale = 0.0;
              } else {
                const bh = (((bx * 37) ^ (by * 91)) & 31) * 0.0322;
                const k = 0.80 + 0.32 * bh;
                ar *= k; ag *= k * 0.92; ab *= k * 0.88;
              }
            } else if (texId === 7) { // tv screen animado
              const u = clamp((wx + 0.72) * 0.694, 0, 1);
              const v = clamp((wy - 0.88) * 1.22, 0, 1);
              const scan = (py & 1) ? 0.90 : 1.04;
              const bar = Math.sin(u * 12 + tSec * 2.8) * Math.cos(v * 9 - tSec * 1.7);
              const rTv = (0.18 + 0.45 * Math.max(0, bar)) * scan;
              const gTv = (0.28 + 0.50 * Math.abs(Math.sin(u * 5 + tSec))) * scan;
              const bTv = (0.45 + 0.65 * Math.max(0, -bar + 0.5)) * scan;
              const di = idx * 4;
              d[di] = filmicByte(rTv + emR);
              d[di + 1] = filmicByte(gTv + emG);
              d[di + 2] = filmicByte(bTv + emB);
              d[di + 3] = 255;
              continue;
            } else if (texId === 8) { // sky window exterior soleado
              const h = clamp((wy - 0.8) * 0.625, 0, 1);
              const tree = (wy < 1.38 + 0.14 * Math.sin(wx * 5.2 + 1.1)) ? 1 : 0;
              const rSk = tree ? 0.12 : lerp(0.55, 0.32, h);
              const gSk = tree ? 0.28 : lerp(0.78, 0.62, h);
              const bSk = tree ? 0.10 : lerp(0.96, 1.05, h);
              const di = idx * 4;
              d[di] = filmicByte(rSk * 1.05);
              d[di + 1] = filmicByte(gSk * 1.05);
              d[di + 2] = filmicByte(bSk * 1.05);
              d[di + 3] = 255;
              continue;
            } else if (texId === 9) { // wainscot
              const slat = (((Math.floor((wx + wz) * 18)) & 3) === 0) ? 0.84 : 1.0;
              ar *= slat; ag *= slat; ab *= slat;
            } else if (texId === 10) { // wood_dark
              const gr = 0.90 + (((Math.floor(wx * 22 + wy * 8) ^ Math.floor(wz * 16)) & 3) * 0.035);
              ar *= gr; ag *= gr * 0.96; ab *= gr * 0.92;
            }

            if (unlit) {
              const di = idx * 4;
              d[di] = filmicByte(ar + emR);
              d[di + 1] = filmicByte(ag + emG);
              d[di + 2] = filmicByte(ab + emB);
              d[di + 3] = 255;
              continue;
            }

            // Normal interpolada y normalizada (sqrt rápido en vez de Math.hypot)
            let nx = (b0 * nx0 + b1 * nx1 + b2 * nx2) * z;
            let ny = (b0 * ny0 + b1 * ny1 + b2 * ny2) * z;
            let nz = (b0 * nz0 + b1 * nz1 + b2 * nz2) * z;
            const nInv = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
            nx *= nInv; ny *= nInv; nz *= nInv;

            // Sombra suave de contacto SOLO en suelo (parquet=1 o rug=3)
            let shadFactor = 1.0;
            if (!noShadow && nShad > 0 && (texId === 1 || texId === 3) && ny > 0.6) {
              for (let s = 0; s < nShad; s++) {
                const sh = shadows[s];
                if (wy > sh.yMax) continue;
                const sx = (wx - sh.x) / sh.rx;
                const sz = (wz - sh.z) / sh.rz;
                const d2 = sx * sx + sz * sz;
                if (d2 < 1.0) {
                  const occ = (1 - d2) * (1 - d2) * sh.strength;
                  shadFactor *= (1 - occ);
                }
              }
            }

            // Vector vista V solo si hay specular o rim
            let vx = 0, vy = 0, vz = 0;
            const needV = localSpecScale > 0 || texId === 4 || texId === 6;
            if (needV) {
              vx = ex - wx; vy = ey - wy; vz = ez - wz;
              const vInv = 1 / (Math.sqrt(vx * vx + vy * vy + vz * vz) || 1);
              vx *= vInv; vy *= vInv; vz *= vInv;
            }

            // Hemisferio cielo / suelo
            const hemi = 0.5 + 0.5 * ny;
            let lr = lerp(flR, skyR, hemi) * (0.45 + 0.55 * shadFactor);
            let lg = lerp(flG, skyG, hemi) * (0.45 + 0.55 * shadFactor);
            let lb = lerp(flB, skyB, hemi) * (0.45 + 0.55 * shadFactor);

            // Luz solar / ventana direccional + especular Blinn-Phong
            const ndlRaw = nx * sunX + ny * sunY + nz * sunZ;
            const ndl = wrap > 0 ? Math.max(0, (ndlRaw + wrap) / (1 + wrap)) : Math.max(0, ndlRaw);
            if (ndl > 0) {
              const sAtt = ndl * shadFactor;
              lr += sunR * sAtt; lg += sunG * sAtt; lb += sunB * sAtt;
              if (ndlRaw > 0 && localSpecScale > 0) {
                let hx = sunX + vx, hy = sunY + vy, hz = sunZ + vz;
                const hInv = 1 / (Math.sqrt(hx * hx + hy * hy + hz * hz) || 1);
                const ndh = Math.max(0, nx * (hx * hInv) + ny * (hy * hInv) + nz * (hz * hInv));
                if (ndh > 0.25) {
                  let sp = ndh * ndh; sp *= sp; // ^4
                  if (specPow >= 12) sp *= sp; // ^8
                  if (specPow >= 24) sp *= sp; // ^16
                  if (specPow >= 48) sp *= sp; // ^32
                  const sAmt = sp * specStrength * localSpecScale * shadFactor;
                  lr += sunR * sAmt; lg += sunG * sAmt; lb += sunB * sAmt;
                }
              }
            }

            // Luces puntuales (lámpara cálida, TV, chispas)
            let specR = 0, specG = 0, specB = 0;
            for (let li = 0; li < nLights; li++) {
              const pl = li === 0 ? l0 : (li === 1 ? l1 : l2);
              const ldx = pl.x - wx, ldy = pl.y - wy, ldz = pl.z - wz;
              const d2 = ldx * ldx + ldy * ldy + ldz * ldz;
              const rMax2 = pl.radius * pl.radius;
              if (d2 >= rMax2) continue;
              const dist = Math.sqrt(d2) || 0.01;
              const att = 1 - d2 / rMax2;
              const falloff = (att * att) / (0.40 + d2 * 0.55);
              const invD = 1 / dist;
              const lx = ldx * invD, ly = ldy * invD, lz = ldz * invD;
              const pNdlRaw = nx * lx + ny * ly + nz * lz;
              const pNdl = wrap > 0 ? Math.max(0, (pNdlRaw + wrap) / (1 + wrap)) : Math.max(0, pNdlRaw);
              if (pNdl > 0) {
                const k = pNdl * falloff;
                lr += pl.r * k; lg += pl.g * k; lb += pl.b * k;
                if (pNdlRaw > 0 && localSpecScale > 0) {
                  let hx = lx + vx, hy = ly + vy, hz = lz + vz;
                  const hInv = 1 / (Math.sqrt(hx * hx + hy * hy + hz * hz) || 1);
                  const ndh = Math.max(0, nx * (hx * hInv) + ny * (hy * hInv) + nz * (hz * hInv));
                  if (ndh > 0.3) {
                    let sp = ndh * ndh; sp *= sp; sp *= sp;
                    const sk = sp * specStrength * 0.45 * falloff * localSpecScale;
                    specR += pl.r * sk; specG += pl.g * sk; specB += pl.b * sk;
                  }
                }
              }
            }

            let outR = ar * lr + specR * (0.4 + 0.6 * ar) + emR;
            let outG = ag * lg + specG * (0.4 + 0.6 * ag) + emG;
            let outB = ab * lb + specB * (0.4 + 0.6 * ab) + emB;
            if (needV) {
              const ndv = Math.max(0, nx * vx + ny * vy + nz * vz);
              const fres = 1 - ndv;
              const rim = fres * fres * fres * (texId === 4 ? 0.12 : 0.05);
              outR += skyR * rim; outG += skyG * rim; outB += skyB * rim;
            }

            if (fogM > 0 && z > fogN) {
              const fg = fogM * clamp((z - fogN) / (fogF - fogN), 0, 1);
              outR = lerp(outR, fogR, fg);
              outG = lerp(outG, fogG, fg);
              outB = lerp(outB, fogB, fg);
            }

            const di = idx * 4;
            d[di] = filmicByte(outR);
            d[di + 1] = filmicByte(outG);
            d[di + 2] = filmicByte(outB);
            d[di + 3] = 255;
          }
        }
      }
    }
  }

  billboardGlow(cx, cy, cz, rad, r, g, b, intensity = 0.9) {
    const q = this.proj([cx, cy, cz]);
    if (!q) return;
    const z = q[2];
    const pxRad = Math.min(80, Math.max(2, (rad * this.fpx) / z));
    const W = this.W, H = this.H, d = this.d, depth = this.depth;
    const x0 = Math.max(0, Math.floor(q[0] - pxRad)), x1 = Math.min(W - 1, Math.ceil(q[0] + pxRad));
    const y0 = Math.max(0, Math.floor(q[1] - pxRad)), y1 = Math.min(H - 1, Math.ceil(q[1] + pxRad));
    for (let y = y0; y <= y1; y++) {
      const dy = y - q[1];
      for (let x = x0; x <= x1; x++) {
        const dx = x - q[0];
        const dist = Math.hypot(dx, dy) / pxRad;
        if (dist >= 1) continue;
        const idx = y * W + x;
        if (z > depth[idx] + 0.15) continue;
        const a = (1 - dist) * (1 - dist) * intensity;
        const i = idx * 4;
        d[i] = Math.min(255, d[i] + r * a);
        d[i + 1] = Math.min(255, d[i + 1] + g * a);
        d[i + 2] = Math.min(255, d[i + 2] + b * a);
      }
    }
  }

  blitInto(canvas, yOff = 0, ox = 0, oy = 0) {
    const W = this.W, H = this.H, src = this.d, dst = canvas.d;
    for (let y = 0; y < H; y++) {
      const ty = y + yOff + oy;
      if (ty < 0 || ty >= canvas.H) continue;
      let si = y * W * 4;
      let di = (ty * canvas.W + ox) * 4;
      for (let x = 0; x < W; x++, si += 4, di += 4) {
        dst[di] = src[si]; dst[di + 1] = src[si + 1]; dst[di + 2] = src[si + 2]; dst[di + 3] = 255;
      }
    }
  }
}

function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross3(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function len3(a) { return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
function norm3(a) { const l = len3(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

module.exports = {
  mulberry32, clamp, lerp, easeInOut, easeIn2, easeOutBack,
  Canvas, RenderRealista, textoRepresentableTT, measureTrueType,
  sub3, cross3, len3, norm3,
};
