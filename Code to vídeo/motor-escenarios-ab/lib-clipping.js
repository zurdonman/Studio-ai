'use strict';
// lib-clipping.js — lib.js + RECORTADO NEAR-PLANE REAL (drop-in, mismas exportaciones).
//
// PROBLEMA (descubierto depurando un bosque POV en primera persona): en mesh(), si un
// triángulo tiene CUALQUIER vértice detrás de la cámara (zv < 0.3), se descarta ENTERO.
// Con suelo/pasillos/paredes grandes (cajas de 30 m cuyos vértices quedan tras la cámara)
// esto abre agujeros al cielo/suelo cuando la cámara se acerca o pasa por encima.
//
// SOLUCIÓN (aquí): recorte Sutherland-Hodgman contra el plano zv >= 0.3 en ESPACIO CÁMARA,
// antes de proyectar. Los triángulos cortados se convierten en polígonos y se re-triangulan
// en abanico. Coste: idéntico en la práctica (~27 ms/frame a 432x768 con 1500 tris).
// Con esto ya NO hace falta segmentar pasillos/suelos cada 1.5-2.0 m (el workaround del
// episodio-03-terror): la geometría puede ser continua.
//
// Verificado: render completo de 1800 frames (clip de terror POV de 60 s) + episodio 03
// existente sin cambios. Todo lo demás (fuente, PNG, Canvas, RNG, easings) es igual.
//
// v3 (2026-12-13): DEPTH PERSPECTIVA-CORRECTA en fillTri (interpolar 1/z, no z). El z
// afin en espacio pantalla daba errores de hasta ~0.4 m en quads grandes vistos en
// oblicuo: props pequeños "atravesaban" muros grandes y caras lejanas ganaban al cercano.
// depth[] sigue guardando zv (distancia hacia adelante), misma API para oracle.js.
const zlib = require('zlib');
const fs = require('fs');

// ---------- utilidades ----------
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

// ---------- fuente bitmap 5x7 ----------
const G = (s) => s.split(',');
const FONT = {
  'A': G('01110,10001,10001,11111,10001,10001,10001'),
  'B': G('11110,10001,10001,11110,10001,10001,11110'),
  'C': G('01111,10000,10000,10000,10000,10000,01111'),
  'D': G('11110,10001,10001,10001,10001,10001,11110'),
  'E': G('11111,10000,10000,11110,10000,10000,11111'),
  'F': G('11111,10000,10000,11110,10000,10000,10000'),
  'H': G('10001,10001,10001,11111,10001,10001,10001'),
  'I': G('11111,00100,00100,00100,00100,00100,11111'),
  'J': G('00111,00010,00010,00010,00010,10010,01100'),
  'K': G('10001,10010,10100,11000,10100,10010,10001'),
  'L': G('10000,10000,10000,10000,10000,10000,11111'),
  'M': G('10001,11011,10101,10101,10001,10001,10001'),
  'N': G('10001,11001,10101,10011,10001,10001,10001'),
  'O': G('01110,10001,10001,10001,10001,10001,01110'),
  'P': G('11110,10001,10001,11110,10000,10000,10000'),
  'Q': G('01110,10001,10001,10001,10101,10010,01101'),
  'R': G('11110,10001,10001,11110,10100,10010,10001'),
  'S': G('01111,10000,10000,01110,00001,00001,11110'),
  'T': G('11111,00100,00100,00100,00100,00100,00100'),
  'U': G('10001,10001,10001,10001,10001,10001,01110'),
  'V': G('10001,10001,10001,10001,10001,01010,00100'),
  'W': G('10001,10001,10001,10101,10101,10101,01010'),
  'X': G('10001,10001,01010,00100,01010,10001,10001'),
  'Y': G('10001,10001,01010,00100,00100,00100,00100'),
  'Z': G('11111,00001,00010,00100,01000,10000,11111'),
  'G': G('01111,10000,10000,10111,10001,10001,01111'),
  '0': G('01110,10001,10011,10101,11001,10001,01110'),
  '1': G('00100,01100,00100,00100,00100,00100,01110'),
  '2': G('01110,10001,00001,00110,01000,10000,11111'),
  '3': G('11110,00001,00001,01110,00001,00001,11110'),
  '4': G('00010,00110,01010,10010,11111,00010,00010'),
  '5': G('11111,10000,11110,00001,00001,10001,01110'),
  '6': G('00110,01000,10000,11110,10001,10001,01110'),
  '7': G('11111,00001,00010,00100,01000,01000,01000'),
  '8': G('01110,10001,10001,01110,10001,10001,01110'),
  '9': G('01110,10001,10001,01111,00001,00010,01100'),
  '\u00BF': G('00100,00000,00110,01001,01001,10001,01110'), // ¿
  '?': G('01110,10001,00001,00110,00100,00000,00100'),
  '!': G('00100,00100,00100,00100,00100,00000,00100'),
  '\u00A1': G('00100,00000,00100,00100,00100,00100,00100'), // ¡
  '\u00B7': G('00000,00000,00000,00100,00000,00000,00000'), // ·
  ':': G('00000,00100,00000,00000,00100,00000,00000'),
  '-': G('00000,00000,00000,01110,00000,00000,00000'),
  '.': G('00000,00000,00000,00000,00000,00100,00100'),
  ',': G('00000,00000,00000,00000,00100,00100,01000'),
  ' ': G('00000,00000,00000,00000,00000,00000,00000'),
};
const ACCENTS = { '\u00C1': 'A', '\u00C9': 'E', '\u00CD': 'I', '\u00D3': 'O', '\u00DA': 'U', '\u00D1': 'N' }; // Á É Í Ó Ú Ñ
for (const k of Object.keys(FONT)) {
  const rows = FONT[k];
  if (rows.length !== 7 || rows.some(r => r.length !== 5)) throw new Error('glifo malo: ' + k);
}
// verifica que todos los caracteres de un texto son representables (QA de plan)
function textoRepresentable(str) {
  for (const ch of str) {
    if (FONT[ch] || ACCENTS[ch]) continue;
    return false;
  }
  return true;
}

// ---------- canvas 2D (RGBA, con alpha blending) ----------
class Canvas {
  constructor(W, H) {
    this.W = W; this.H = H;
    this.d = new Uint8ClampedArray(W * H * 4);
  }
  fillRect(x, y, w, h, r, g, b, a = 1) {
    const W = this.W, H = this.H, d = this.d;
    let x0 = Math.max(0, Math.round(x)), y0 = Math.max(0, Math.round(y));
    let x1 = Math.min(W, Math.round(x + w)), y1 = Math.min(H, Math.round(y + h));
    for (let py = y0; py < y1; py++) {
      let i = (py * W + x0) * 4;
      for (let px = x0; px < x1; px++, i += 4) {
        if (a >= 1) { d[i] = r; d[i + 1] = g; d[i + 2] = b; }
        else {
          d[i] = d[i] + (r - d[i]) * a;
          d[i + 1] = d[i + 1] + (g - d[i + 1]) * a;
          d[i + 2] = d[i + 2] + (b - d[i + 2]) * a;
        }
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
  // texto bitmap 5x7 con contorno; overrides = {indice: [r,g,b]}
  drawText(str, cx, y, s, col, outline = 0, oCol = [10, 8, 14], overrides = null, align = 'c') {
    const adv = 6 * s;
    const wpx = str.length * adv - s;
    let x0 = align === 'c' ? Math.round(cx - wpx / 2) : Math.round(cx);
    for (let n = 0; n < str.length; n++) {
      let ch = str[n];
      let accent = null;
      if (ACCENTS[ch] !== undefined) { accent = ch; ch = ACCENTS[ch]; }
      const rows = FONT[ch] || FONT['?'];
      const gx = x0 + n * adv;
      const colN = (overrides && overrides[n]) ? overrides[n] : col;
      for (let dy = -outline; dy <= outline; dy++) {
        for (let dx = -outline; dx <= outline; dx++) {
          if (dy === 0 && dx === 0 && outline > 0) continue;
          this.glyphAt(rows, gx + dx, y + dy, s, oCol);
          if (accent) this.accentAt(accent, gx + dx, y + dy, s, oCol);
        }
      }
      this.glyphAt(rows, gx, y, s, colN);
      if (accent) this.accentAt(accent, gx, y, s, colN);
    }
  }
  glyphAt(rows, gx, y, s, col) {
    for (let r = 0; r < 7; r++) {
      const row = rows[r];
      for (let c = 0; c < 5; c++) {
        if (row[c] === '1') this.fillRect(gx + c * s, y + r * s, s, s, col[0], col[1], col[2]);
      }
    }
  }
  accentAt(kind, gx, y, s, col) {
    if (kind === '\u00D1') this.fillRect(gx, y - s * 0.9, 5 * s, Math.max(1, s * 0.55), col[0], col[1], col[2]); // ñ tilde
    else this.fillRect(gx + s * 2, y - s * 0.95, s, Math.max(1, s * 0.8), col[0], col[1], col[2]); // acento agudo
  }
  savePNG(path) {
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
    fs.writeFileSync(path, png);
  }
}

// ---------- rasterizador 3D (z-buffer, sombreado plano, niebla) ----------
class Render {
  constructor(W, H) {
    this.W = W; this.H = H;
    this.d = new Uint8ClampedArray(W * H * 4);
    this.depth = new Float32Array(W * H);
    this.depth.fill(1e9);
    this.sun = [0, 0, 0];
    this.hor = [255, 150, 95];
    this.fogNear = 8; this.fogFar = 34; this.fogMax = 0.8;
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
    if (zv < 0.3) return null;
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
  skyDisc(p, rad, col) {
    const q = this.proj(p);
    if (!q || q[0] < -60 || q[0] > this.W + 60 || q[1] < -60 || q[1] > this.H + 60) return;
    const cx = q[0], cy = q[1];
    const d = this.d, W = this.W, H = this.H;
    for (let dy = -rad * 2; dy <= rad * 2; dy++) {
      const y = Math.round(cy + dy);
      if (y < 0 || y >= H) continue;
      for (let dx = -rad * 2; dx <= rad * 2; dx++) {
        const x = Math.round(cx + dx);
        if (x < 0 || x >= W) continue;
        const dist = Math.sqrt(dx * dx + dy * dy);
        let a = 0;
        if (dist < rad) a = 1;
        else if (dist < rad * 2) a = 0.35 * (1 - (dist - rad) / rad);
        if (a <= 0) continue;
        const i = (y * W + x) * 4;
        d[i] += (col[0] - d[i]) * a; d[i + 1] += (col[1] - d[i + 1]) * a; d[i + 2] += (col[2] - d[i + 2]) * a;
      }
    }
  }
  // tris: array plano [ax,ay,az,bx,by,bz,cx,cy,cz,r,g,b, ...]
  // Recorta contra el plano cercano en espacio cámara antes de proyectar (ver cabecera).
  mesh(tris) {
    const W = this.W, H = this.H, depth = this.depth, d = this.d;
    const sun = this.sun, hor = this.hor;
    const fogN = this.fogNear, fogF = this.fogFar, fogM = this.fogMax;
    const ZMIN = 0.3;
    const eye = this.eye, rv = this.r, uv = this.u, fv = this.f, fpx = this.fpx;
    function fillTri(v0, v1, v2, sr, sg, sb) {
      const x0 = v0.sx, y0 = v0.sy, z0 = v0.z;
      const x1 = v1.sx, y1 = v1.sy, z1 = v1.z;
      const x2 = v2.sx, y2 = v2.sy, z2 = v2.z;
      const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
      if (Math.abs(den) < 1e-9) return;
      const inv = 1 / den;
      // 1/z es lo que interpola linealmente en espacio pantalla (perspectiva correcta).
      // Interpolar z a secso (afin) hacia errores de hasta ~0.4 m en quads grandes en
      // oblicuo: props "fantasma" a traves de muros y caras que se dibujan en orden mal.
      const w0 = 1 / z0, w1 = 1 / z1, w2 = 1 / z2;
      const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
      const maxX = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
      const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
      const maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
      if (minX > maxX || minY > maxY) return;
      for (let py = minY; py <= maxY; py++) {
        const pc = py + 0.5;
        const rowBase = py * W;
        for (let px = minX; px <= maxX; px++) {
          const qx = px + 0.5;
          const l0 = ((y1 - y2) * (qx - x2) + (x2 - x1) * (pc - y2)) * inv;
          if (l0 < 0) continue;
          const l1 = ((y2 - y0) * (qx - x2) + (x0 - x2) * (pc - y2)) * inv;
          if (l1 < 0) continue;
          const l2 = 1 - l0 - l1;
          if (l2 < 0) continue;
          const z = 1 / (l0 * w0 + l1 * w1 + l2 * w2); // perspectiva correcta
          const idx = rowBase + px;
          if (z < depth[idx]) {
            depth[idx] = z;
            const i = idx * 4;
            d[i] = sr; d[i + 1] = sg; d[i + 2] = sb;
          }
        }
      }
    }
    for (let o = 0; o < tris.length; o += 12) {
      const ax = tris[o], ay = tris[o + 1], az = tris[o + 2];
      const bx = tris[o + 3], by = tris[o + 4], bz = tris[o + 5];
      const cx = tris[o + 6], cy = tris[o + 7], cz = tris[o + 8];
      // normal mundo + sombreado (idéntico a lib.js)
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const diff = Math.abs(nx * sun[0] + ny * sun[1] + nz * sun[2]);
      const sh = 0.40 + 0.74 * diff;
      // a espacio cámara
      const toCam = (p) => {
        const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
        return { x: dx * rv[0] + dy * rv[1] + dz * rv[2], y: dx * uv[0] + dy * uv[1] + dz * uv[2], z: dx * fv[0] + dy * fv[1] + dz * fv[2] };
      };
      let poly = [toCam([ax, ay, az]), toCam([bx, by, bz]), toCam([cx, cy, cz])];
      // Sutherland-Hodgman contra zv >= ZMIN
      const out = [];
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        const ain = a.z >= ZMIN, bin = b.z >= ZMIN;
        if (ain) out.push(a);
        if (ain !== bin) {
          const t = (ZMIN - a.z) / (b.z - a.z);
          out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: ZMIN });
        }
      }
      poly = out;
      if (poly.length < 3) continue;
      for (const v of poly) {
        v.sx = W / 2 + fpx * v.x / v.z;
        v.sy = H / 2 - fpx * v.y / v.z;
      }
      const zvAvg = (poly[0].z + poly[1].z + poly[2].z) / 3;
      const fog = fogM * clamp((zvAvg - fogN) / (fogF - fogN), 0, 1);
      const sr = lerp(tris[o + 9] * sh, hor[0], fog);
      const sg = lerp(tris[o + 10] * sh, hor[1], fog);
      const sb = lerp(tris[o + 11] * sh, hor[2], fog);
      for (let i = 1; i < poly.length - 1; i++) fillTri(poly[0], poly[i], poly[i + 1], sr, sg, sb);
    }
  }
  // quad orientado a cámara (polvo, salpicaduras)
  billboard(cx, cy, cz, s, r, g, b) {
    const rx = this.r, uy = this.u;
    const c = [cx, cy, cz];
    const p1 = [c[0] + (-rx[0] - uy[0]) * s, c[1] + (-rx[1] - uy[1]) * s, c[2] + (-rx[2] - uy[2]) * s];
    const p2 = [c[0] + (rx[0] - uy[0]) * s, c[1] + (rx[1] - uy[1]) * s, c[2] + (rx[2] - uy[2]) * s];
    const p3 = [c[0] + (rx[0] + uy[0]) * s, c[1] + (rx[1] + uy[1]) * s, c[2] + (rx[2] + uy[2]) * s];
    const p4 = [c[0] + (-rx[0] + uy[0]) * s, c[1] + (-rx[1] + uy[1]) * s, c[2] + (-rx[2] + uy[2]) * s];
    this.mesh([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], p3[0], p3[1], p3[2], r, g, b,
      p1[0], p1[1], p1[2], p3[0], p3[1], p3[2], p4[0], p4[1], p4[2], r, g, b]);
  }
  blitInto(canvas, yOff, ox = 0, oy = 0) {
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

// ---------- vec3 ----------
function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross3(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function len3(a) { return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
function norm3(a) { const l = len3(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

module.exports = { mulberry32, clamp, lerp, easeInOut, easeIn2, easeOutBack, Canvas, Render, FONT, ACCENTS, textoRepresentable, sub3, cross3, len3, norm3 };
