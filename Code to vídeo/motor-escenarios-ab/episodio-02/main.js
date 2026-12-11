'use strict';
// main.js — Episodio 02: «¿QUÉ CÚPULA AGUANTA?» (Meteorito en llamas vs Cúpula A / Búnker B)
// Reutiliza lib.js del motor Escenario A/B con física determinista y separación 3D / HUD.

const fs = require('fs');
const path = require('path');
const os = require('os');
const cp = require('child_process');
const { mulberry32, clamp, lerp, easeInOut, easeIn2, easeOutBack, Canvas, Render, textoRepresentable } = require('../lib.js');

const IMPACT_T = 14.2;
const BREAK_T = 14.2;

function validatePlan(p) {
  const err = m => { throw new Error('PLAN INVALIDO: ' + m); };
  for (const k of ['episodio', 'tema', 'titulo_gancho', 'subtitulo', 'etiqueta_a', 'etiqueta_b', 'banner_impacto',
    'pregunta_freeze', 'linea_freeze', 'etiqueta_tarjeta', 'pregunta_tarjeta_a', 'pregunta_tarjeta_b', 'cta_comenta', 'cta_lineas']) {
    if (p[k] === undefined) err('falta la clave ' + k);
  }
  const textos = [p.titulo_gancho, p.subtitulo, p.etiqueta_a, p.etiqueta_b, p.banner_impacto, p.pregunta_freeze, p.linea_freeze,
    p.etiqueta_tarjeta, p.pregunta_tarjeta_a, p.pregunta_tarjeta_b, p.cta_comenta].concat(p.cta_lineas);
  for (const t of textos) {
    if (typeof t !== 'string' || !t.length) err('texto vacío o no string');
    if (!textoRepresentable(t)) err('el texto "' + t + '" tiene caracteres sin glifo en la fuente 5x7');
  }
  for (const k of ['opcion_a', 'opcion_b', 'crema', 'blanco']) {
    const c = p.colores && p.colores[k];
    if (!Array.isArray(c) || c.length !== 3 || c.some(v => v < 0 || v > 255)) err('colores.' + k + ' debe ser [r,g,b]');
  }
  const T = p.tiempos, S = p.salida;
  if (!T || !S) err('faltan tiempos/salida');
  if (Math.abs(T.impacto - IMPACT_T) > 1e-9) err('tiempos.impacto debe coincidir con IMPACT_T=' + IMPACT_T);
  if (T.freeze <= T.impacto || T.cta <= T.freeze || T.duracion <= T.cta) err('orden de tiempos inválido');
  if (S.fps !== 30 || S.ancho !== 540 || S.alto !== 960) err('salida soportada: 540x960@30');
  return p;
}

const PLAN = validatePlan(require('./plan.json'));
const FPS = PLAN.salida.fps, DUR = PLAN.tiempos.duracion, N = Math.round(FPS * DUR);
const W = PLAN.salida.ancho, H = PLAN.salida.alto, HALF = 478, DIV_Y = 478, BOT_Y = 482;
const FREEZE_T = PLAN.tiempos.freeze, CTA_T = PLAN.tiempos.cta;
const AMBER = PLAN.colores.opcion_a, TEAL = PLAN.colores.opcion_b, CREAM = PLAN.colores.crema, WHITE = PLAN.colores.blanco;

const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const SUN = norm([-0.45, -0.78, 0.42]);
const SKY_TOP = [14, 18, 52], SKY_MID = [96, 36, 84], SKY_HOR = [245, 118, 56];

// ---------- geometría ----------
function pushQuad(t, a, b, c, d, col) {
  t.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], col[0], col[1], col[2]);
  t.push(a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2], col[0], col[1], col[2]);
}
function pushTri(t, a, b, c, col) {
  t.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], col[0], col[1], col[2]);
}
function addBox(t, cx, cy, cz, sx, sy, sz, col, xf) {
  const hx = sx / 2, hy = sy / 2, hz = sz / 2;
  const P = (x, y, z) => {
    const p = [cx + x * hx, cy + y * hy, cz + z * hz];
    return xf ? xf(p) : p;
  };
  const c = i => [col[0] * (0.94 + 0.12 * ((i * 2654435761) % 1000) / 1000), col[1], col[2]];
  pushQuad(t, P(-1, 1, -1), P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), c(1));
  pushQuad(t, P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), c(2));
  pushQuad(t, P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), c(3));
  pushQuad(t, P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), c(4));
  pushQuad(t, P(1, -1, -1), P(1, -1, 1), P(1, 1, 1), P(1, 1, -1), c(5));
  pushQuad(t, P(-1, -1, 1), P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), c(6));
}

function buildCrater(rng) {
  const t = [];
  // suelo oscuro del cráter
  addBox(t, 0, -0.5, 0, 32, 1.0, 32, [42, 34, 42]);
  // plataforma base del búnker
  addBox(t, 0, 0.15, 0, 7.6, 0.3, 6.2, [74, 70, 78]);
  // grietas de magma alrededor
  for (let i = 0; i < 12; i++) {
    const ang = (i / 12) * Math.PI * 2 + rng() * 0.25;
    const rad = 5.4 + rng() * 2.5;
    const cx = Math.cos(ang) * rad, cz = Math.sin(ang) * rad;
    addBox(t, cx, 0.04, cz, 1.4 + rng() * 1.2, 0.08, 0.25 + rng() * 0.2, [235, 92, 32]);
  }
  // corona de crestas del cráter
  for (let i = 0; i < 20; i++) {
    const ang = (i / 20) * Math.PI * 2;
    const rad = 11.5 + rng() * 2.0;
    const w = 3.2 + rng() * 2.2, h = 2.4 + rng() * 3.8;
    const col = [76 + rng() * 22, 48 + rng() * 16, 46 + rng() * 14];
    addBox(t, Math.cos(ang) * rad, h / 2 - 0.2, Math.sin(ang) * rad, w, h, w, col);
  }
  // rocas en primer plano
  for (let i = 0; i < 10; i++) {
    const ang = rng() * Math.PI * 2;
    const rad = 4.5 + rng() * 3.2;
    addBox(t, Math.cos(ang) * rad, 0.25, Math.sin(ang) * rad, 0.5 + rng() * 0.6, 0.5 + rng() * 0.4, 0.5 + rng() * 0.6, [84, 76, 80]);
  }
  return t;
}

const STEEL = [132, 148, 162], STEEL_D = [76, 88, 102], TITAN = [192, 146, 84], GLOW_WARM = [255, 206, 110], GLOW_COOL = [96, 224, 236];

function bunkerStatic(variant) {
  const t = [];
  if (variant === 'A') {
    // base octagonal reforzada + visor cálido frontal
    addBox(t, 0, 0.45, 0, 5.4, 0.4, 4.6, [92, 86, 94]);
    addBox(t, 0, 1.15, 0, 4.2, 1.0, 3.4, [66, 70, 82]);
    // franja luminosa del búnker A
    addBox(t, 0, 1.1, 1.72, 2.2, 0.28, 0.08, GLOW_WARM);
    addBox(t, 0, 1.1, -1.72, 2.2, 0.28, 0.08, GLOW_WARM);
    // contrafuertes inclinados en las esquinas
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        addBox(t, sx * 2.35, 0.9, sz * 1.65, 0.65, 1.1, 0.65, TITAN);
      }
    }
  } else {
    // B: 4 pilares gruesos de acero/hormigón + núcleo interior visible
    addBox(t, 0, 0.45, 0, 5.6, 0.4, 4.6, [74, 82, 92]);
    addBox(t, 0, 1.35, 0, 3.6, 1.5, 2.8, [44, 52, 62]);
    addBox(t, 0, 1.35, 1.42, 2.0, 0.3, 0.08, GLOW_COOL);
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        addBox(t, sx * 2.25, 1.7, sz * 1.55, 0.88, 2.4, 0.88, STEEL);
      }
    }
  }
  return t;
}

// física de respuesta de las cúpulas
function compressA(t) {
  const tau = t - IMPACT_T;
  if (tau < 0) return 0;
  return 0.22 * Math.exp(-3.4 * tau) * Math.cos(18 * tau);
}
function collapseB(t) {
  const tau = t - BREAK_T;
  if (tau < 0) return [0, 0];
  return [Math.min(0.68 * tau * tau, 1.18), Math.min(1.4 * tau * tau, 2.15)];
}

function roofTris(variant, tsec) {
  const t = [];
  if (variant === 'A') {
    const dy = -compressA(tsec);
    // Cúpula geodésica / arco triangular en 4 tramos de techo inclinado + costillas en ámbar
    const W2 = 2.6, H0 = 1.55 + dy, H1 = 3.25 + dy, H2 = 4.35 + dy, Z2 = 2.0;
    const colWall = [164, 152, 138], colRib = [232, 168, 76], colCap = [255, 196, 98];
    // faldones inclinados izquierdo y derecho (techo en A / arco facetado)
    const slope = (x0, y0, x1, y1, col) => {
      pushQuad(t, [x0, y0, -Z2], [x0, y0, Z2], [x1, y1, Z2], [x1, y1, -Z2], col);
      pushQuad(t, [x1, y1, -Z2], [x1, y1, Z2], [x0, y0, Z2], [x0, y0, -Z2], [col[0] * 0.8, col[1] * 0.8, col[2] * 0.8]);
    };
    slope(-W2, H0, -1.35, H1, colWall);
    slope(-1.35, H1, 0, H2, [182, 166, 148]);
    slope(W2, H0, 1.35, H1, colWall);
    slope(1.35, H1, 0, H2, [182, 166, 148]);
    // hastiales frontal y trasero (triángulos cerrados)
    for (const z of [-Z2, Z2]) {
      const c = z > 0 ? [150, 140, 128] : [120, 112, 104];
      pushTri(t, [-W2, H0, z], [W2, H0, z], [-1.35, H1, z], c);
      pushTri(t, [W2, H0, z], [1.35, H1, z], [-1.35, H1, z], c);
      pushTri(t, [-1.35, H1, z], [1.35, H1, z], [0, H2, z], c);
    }
    // costillas triangulares externas perfectamente rasantes al faldón (de base a cumbrera)
    const addSlopeBeam = (x0, y0, x1, y1, z, thick, col) => {
      const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy) || 1;
      const nx = (-dy / len) * thick, ny = (dx / len) * thick;
      const hz = 0.13;
      const a0 = [x0, y0, z - hz], a1 = [x1, y1, z - hz], a2 = [x1 + nx, y1 + ny, z - hz], a3 = [x0 + nx, y0 + ny, z - hz];
      const b0 = [x0, y0, z + hz], b1 = [x1, y1, z + hz], b2 = [x1 + nx, y1 + ny, z + hz], b3 = [x0 + nx, y0 + ny, z + hz];
      pushQuad(t, a3, b3, b2, a2, col);
      pushQuad(t, b0, b1, b2, b3, [col[0] * 0.92, col[1] * 0.92, col[2] * 0.92]);
      pushQuad(t, a1, a0, a3, a2, [col[0] * 0.85, col[1] * 0.85, col[2] * 0.85]);
    };
    for (const rz of [-1.88, -0.63, 0.63, 1.88]) {
      addSlopeBeam(-W2, H0, -1.35, H1, rz, 0.14, colRib);
      addSlopeBeam(-1.35, H1, 0, H2, rz, 0.14, colRib);
      addSlopeBeam(1.35, H1, W2, H0, rz, 0.14, colRib);
      addSlopeBeam(0, H2, 1.35, H1, rz, 0.14, colRib);
    }
    // cumbrera reforzada superior
    addBox(t, 0, H2 + 0.08, 0, 0.55, 0.3, Z2 * 2 + 0.2, colCap);
  } else {
    // B: triple losa plana gruesa de acero/hormigón (aparenta ser inexpugnable)
    const [ang, drop] = collapseB(tsec);
    const layers = [
      { y: 3.15, h: 0.42, w: 5.4, col: STEEL_D },
      { y: 3.60, h: 0.42, w: 5.7, col: STEEL },
      { y: 4.05, h: 0.42, w: 5.9, col: [158, 174, 188] }
    ];
    for (const L of layers) {
      if (tsec < BREAK_T) {
        addBox(t, 0, L.y, 0, L.w, L.h, 3.8, L.col);
      } else {
        // se parte por el centro (x=0) y cada mitad cae hacia dentro
        for (const side of [-1, 1]) {
          const hingeX = side * 2.25;
          const phi = -side * ang;
          const halfW = L.w / 2 - 0.12;
          const cx = side * (halfW / 2 + 0.08);
          addBox(t, cx, L.y, 0, halfW, L.h, 3.8, L.col, p => {
            const dx = p[0] - hingeX, dy = p[1] - 3.1;
            return [hingeX + dx * Math.cos(phi) - dy * Math.sin(phi), 3.1 + dx * Math.sin(phi) + dy * Math.cos(phi) - drop, p[2]];
          });
        }
      }
    }
    // borde brillante teal en la cornisa superior antes de romperse
    if (tsec < BREAK_T) {
      addBox(t, 0, 4.30, 1.88, 5.9, 0.12, 0.14, GLOW_COOL);
    }
  }
  return t;
}

// ---------- meteorito en llamas ----------
function buildMeteor(rng) {
  const t = [], R = 0.76, LAT = 8, LON = 12;
  const pt = (i, j) => {
    const th = Math.PI * i / LAT, ph = 2 * Math.PI * j / LON;
    const wob = 1 + 0.18 * Math.sin(3.3 * th + 0.8) * Math.sin(2.7 * ph + 1.1) + 0.08 * rng();
    const r = R * wob;
    return [r * Math.sin(th) * Math.cos(ph), r * Math.cos(th), r * Math.sin(th) * Math.sin(ph)];
  };
  for (let i = 0; i < LAT; i++) {
    for (let j = 0; j < LON; j++) {
      const a = pt(i, j), b = pt(i + 1, j), c = pt(i + 1, j + 1), d = pt(i, j + 1);
      const hot = (i + j) % 3 === 0;
      const col = hot ? [255, 136, 46] : [92, 54, 48];
      if (i > 0) pushQuad(t, a, b, c, d, col);
      else pushQuad(t, [0, R, 0], b, c, d, col);
    }
  }
  return t;
}
function transformTris(src, xf) {
  const out = new Array(src.length);
  for (let o = 0; o < src.length; o += 12) {
    const a = xf([src[o], src[o + 1], src[o + 2]]);
    const b = xf([src[o + 3], src[o + 4], src[o + 5]]);
    const c = xf([src[o + 6], src[o + 7], src[o + 8]]);
    out[o] = a[0]; out[o + 1] = a[1]; out[o + 2] = a[2];
    out[o + 3] = b[0]; out[o + 4] = b[1]; out[o + 5] = b[2];
    out[o + 6] = c[0]; out[o + 7] = c[1]; out[o + 8] = c[2];
    out[o + 9] = src[o + 9]; out[o + 10] = src[o + 10]; out[o + 11] = src[o + 11];
  }
  return out;
}

// trayectoria del meteorito: aparece arriba en el cielo y cae en picado hacia el centro (IMPACT_T = 14.2)
const MET_START = [7.8, 16.0, -9.5];
const MET_HIT = [0.0, 4.75, 0.0];
function meteorState(t, variant) {
  if (t < 5.5) return [MET_START[0], MET_START[1] + 20, MET_START[2], 0, false];
  if (t < IMPACT_T) {
    const u = (t - 5.5) / (IMPACT_T - 5.5);
    const s = Math.pow(u, 1.85);
    return [lerp(MET_START[0], MET_HIT[0], s), lerp(MET_START[1], MET_HIT[1], s), lerp(MET_START[2], MET_HIT[2], s), s * 18, true];
  }
  const tau = t - IMPACT_T;
  if (variant === 'A') {
    // rebota en la cúpula triangular hacia fuera
    const x = -5.2 * tau, y = MET_HIT[1] + 5.8 * tau - 4.9 * tau * tau, z = 2.6 * tau;
    return [x, Math.max(0.75, y), z, 18 + tau * 12, true];
  } else {
    // atraviesa el techo plano y cae al interior del búnker
    const y = Math.max(1.1, MET_HIT[1] - 4.8 * tau - 3.5 * tau * tau);
    return [0.15 * tau, y, 0.2 * tau, 18 + tau * 6, true];
  }
}

function makeParticles(rng) {
  const sparks = [], debris = [], smoke = [];
  for (let i = 0; i < 34; i++) {
    const th = rng() * Math.PI * 2, sp = 2.4 + rng() * 4.2;
    sparks.push({
      vx: Math.cos(th) * sp, vy: 2.2 + rng() * 4.6, vz: Math.sin(th) * sp,
      s: 0.14 + rng() * 0.22, life: 1.5, col: i % 2 ? [255, 198, 74] : [255, 112, 36]
    });
  }
  for (let i = 0; i < 24; i++) {
    const th = rng() * Math.PI * 2, sp = 1.4 + rng() * 3.2;
    debris.push({
      vx: Math.cos(th) * sp, vy: 2.8 + rng() * 4.0, vz: Math.sin(th) * sp,
      s: 0.14 + rng() * 0.24, life: 1.8, col: i % 3 === 0 ? [255, 128, 44] : STEEL
    });
  }
  for (let i = 0; i < 18; i++) {
    smoke.push({
      x: (rng() - 0.5) * 1.4, y: 4.1 + rng() * 0.5, z: (rng() - 0.5) * 1.2,
      vx: (rng() - 0.5) * 0.8, vy: 1.1 + rng() * 0.9, vz: (rng() - 0.5) * 0.8,
      s: 0.28 + rng() * 0.35, life: 1.8
    });
  }
  return { sparks, debris, smoke };
}

// ---------- cámaras ----------
function orbit(az, el, r, cy = 2.3) {
  return [r * Math.sin(az) * Math.cos(el), cy + r * Math.sin(el), r * Math.cos(az) * Math.cos(el)];
}
function cameraFor(t, half) {
  if (t < 3.2) {
    const p = easeInOut(t / 3.2);
    return { eye: orbit(-0.7 + 0.5 * p, 0.42 - 0.12 * p, 10.2 - 1.4 * p, 2.2), center: [0, 2.3, 0], fov: 1.02 };
  }
  if (t < 10.5) {
    const q = easeInOut((t - 3.2) / 7.3);
    if (half === 0) return { eye: orbit(-0.2 + 0.95 * q, 0.26 + 0.08 * q, 8.6 - 0.8 * q, 2.4), center: [0, 2.5, 0], fov: 1.0 };
    return { eye: orbit(0.75 - 0.95 * q, 0.28 + 0.06 * q, 8.8 - 0.8 * q, 2.4), center: [0, 2.4, 0], fov: 1.0 };
  }
  if (t < IMPACT_T) {
    const q = easeInOut((t - 10.5) / (IMPACT_T - 10.5));
    // alza la vista hacia el meteorito que baja y acompaña el impacto
    const lookY = 3.2 + 2.6 * Math.sin(q * Math.PI) * (1 - q * 0.4);
    return { eye: orbit(0.32 + (half ? 0.08 : -0.08), 0.22 - 0.04 * q, 10.6 - 1.4 * q, 2.3), center: [1.6 * (1 - q), lookY, -1.4 * (1 - q)], fov: 1.08 };
  }
  const punch = t < IMPACT_T + 0.6 ? 1 - 0.11 * Math.exp(-5 * (t - IMPACT_T)) : 1;
  return { eye: orbit(0.32, 0.24, 8.4, 2.3), center: [0, 2.4, 0], fov: 1.0 * punch };
}

// ---------- render 3D por mitad ----------
function renderHalf(tSim, variant, ctx) {
  const R = new Render(W, HALF);
  R.cam(ctx.cam.eye, ctx.cam.center, ctx.cam.fov);
  R.sun = SUN; R.hor = SKY_HOR;
  R.gradBg(SKY_TOP, SKY_MID, SKY_HOR);
  R.skyDisc([-32, 28, -68], 11, [255, 224, 178]);

  const tris = [];
  for (const q of ctx.crater) tris.push(q);
  for (const q of ctx.static) tris.push(q);
  for (const q of roofTris(variant, tSim)) tris.push(q);

  const ms = meteorState(tSim, variant);
  if (ms[4]) {
    // estela ardiente del meteorito (partículas pequeñas sin recuadro gigante)
    if (tSim < IMPACT_T + 0.3) {
      for (let k = 1; k <= 12; k++) {
        const tb = Math.max(5.5, tSim - k * 0.055);
        const pb = meteorState(tb, variant);
        const fade = 1 - k / 13;
        const jx = Math.sin(k * 4.1 + tSim * 18) * 0.16 * (1 - fade);
        const jy = Math.cos(k * 3.3 + tSim * 15) * 0.16 * (1 - fade);
        R.billboard(pb[0] + jx, pb[1] + jy, pb[2], 0.24 * fade + 0.06, 255, Math.round(95 + 135 * fade), 24);
      }
    }
    const rot = ms[3], cs = Math.cos(rot), sn = Math.sin(rot);
    const xf = p => [ms[0] + p[0] * cs - p[2] * sn, ms[1] + p[1], ms[2] + p[0] * sn + p[2] * cs];
    for (const q of transformTris(ctx.meteor, xf)) tris.push(q);
  }

  // partículas de impacto
  const age = tSim - IMPACT_T;
  if (age >= 0) {
    for (const p of ctx.parts.sparks) {
      if (age > p.life) continue;
      const yy = MET_HIT[1] + p.vy * age - 4.9 * age * age;
      if (yy < 0.2) continue;
      R.billboard(p.vx * age, yy, p.vz * age, p.s * (1 - 0.5 * age / p.life), p.col[0], p.col[1], p.col[2]);
    }
    for (const p of ctx.parts.smoke) {
      if (age > p.life) continue;
      const col = variant === 'A' ? [190, 178, 168] : [90, 74, 72];
      R.billboard(p.x + p.vx * age, p.y + p.vy * age, p.z + p.vz * age, p.s * (0.6 + age / p.life), col[0], col[1], col[2]);
    }
    if (variant === 'B') {
      for (const p of ctx.parts.debris) {
        if (age > p.life) continue;
        const yy = 3.8 + p.vy * age - 4.9 * age * age;
        if (yy < 0.2) continue;
        addBox(tris, p.vx * age, yy, p.vz * age, p.s, p.s, p.s * 1.8, p.col);
      }
    }
  }
  R.mesh(tris);
  return R;
}

// ---------- HUD ----------
const GRAIN = (() => {
  const rng = mulberry32(4242), tabs = [];
  for (let k = 0; k < 3; k++) { const a = new Uint8Array(W * H); for (let i = 0; i < a.length; i++) a[i] = rng() * 10; tabs.push(a); }
  return tabs;
})();
const VIGN3D = (() => { const m = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const dx = (x - 270) / 270, dy = (y - 480) / 480; m[y * W + x] = 1 - 0.34 * Math.pow(Math.min(1, Math.hypot(dx, dy) / 1.15), 2.1); } return m; })();
const VIGN_CTA = (() => { const m = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const dx = (x - 270) / 270, dy = (y - 480) / 480; m[y * W + x] = 1 - 0.20 * Math.pow(Math.min(1, Math.hypot(dx, dy) / 1.15), 2.1); } return m; })();

function colorize(text) {
  const o = {};
  for (let i = 0; i < text.length; i++) {
    if (text[i] === 'A') o[i] = AMBER;
    if (text[i] === 'B') o[i] = TEAL;
  }
  return o;
}
function arrow(cv, cx, y, s, col) {
  for (const dy of [0, s * 1.6]) {
    for (let i = 0; i < s * 2; i++) cv.fillRect(cx - i, y + dy + i, 2 * i + 1, s, col[0], col[1], col[2]);
  }
}
function overlays(cv, t, frameIdx) {
  cv.fillRect(0, DIV_Y, W, 6, 10, 8, 18);
  cv.fillRect(0, DIV_Y + 2, W, 1, AMBER[0], AMBER[1], AMBER[2], 0.65);

  const badge = (cy, ch, col) => {
    cv.circle(38, cy, 19, 10, 8, 16);
    cv.circle(38, cy, 17, col[0], col[1], col[2]);
    cv.drawText(ch, 38, cy - 7, 2, [16, 12, 8]);
  };
  badge(44, 'A', AMBER);
  badge(522, 'B', TEAL);

  if (t >= 0.25 && t < 4.0) {
    const pop = easeOutBack((t - 0.25) / 0.45);
    cv.drawText(PLAN.titulo_gancho, 270, 72, Math.round(4 * Math.max(0.01, pop)), CREAM, 3);
    if (t >= 1.2) cv.drawText(PLAN.subtitulo, 270, 114, 2, [255, 214, 160], 2);
  }
  if (t >= 3.2 && t < 12.8) {
    cv.drawText(PLAN.etiqueta_a, 290, 38, 2, AMBER, 2);
    cv.drawText(PLAN.etiqueta_b, 290, 516, 2, TEAL, 2);
  }
  if (t >= IMPACT_T + 0.02 && t < IMPACT_T + 1.15) {
    cv.drawText(PLAN.banner_impacto, 270 + (frameIdx % 2 ? 3 : -3), 150, 7, WHITE, 4);
  }
  if (t >= FREEZE_T && t < CTA_T) {
    const ft = t - FREEZE_T;
    cv.fillRect(0, 240, W, 250, 12, 8, 26, 0.56 * clamp(ft / 0.25, 0, 1));
    if (ft > 0.15) {
      const s = Math.round(10 * Math.max(0.01, easeOutBack((ft - 0.15) / 0.4)));
      cv.drawText(PLAN.pregunta_freeze, 270, 268, s, CREAM, 4, [10, 8, 14], colorize(PLAN.pregunta_freeze));
    }
    if (ft > 0.5) cv.drawText(PLAN.linea_freeze, 270, 420, 3, WHITE, 2);
  }
  if (t >= CTA_T) {
    const ct = t - CTA_T;
    cv.gradBg([16, 10, 38], [24, 12, 44], [34, 16, 46], 0.7);
    const rng = mulberry32(888);
    for (let i = 0; i < 24; i++) {
      const x = rng() * W, y0 = rng() * H, s = 1 + rng() * 2.2;
      const y = (y0 - ct * (8 + rng() * 14)) % H;
      cv.fillRect(x, y < 0 ? y + H : y, s, s, 255, 224, 178, 0.35);
    }
    const bob = Math.sin(ct * 1.4) * 3;
    cv.fillRect(56, 244 + bob, 428, 522, 15, 10, 34, 0.94);
    cv.fillRect(56, 244 + bob, 428, 5, CREAM[0], CREAM[1], CREAM[2]);
    cv.fillRect(56, 761 + bob, 428, 5, CREAM[0], CREAM[1], CREAM[2]);
    cv.fillRect(56, 249 + bob, 5, 512, CREAM[0], CREAM[1], CREAM[2]);
    cv.fillRect(479, 249 + bob, 5, 512, CREAM[0], CREAM[1], CREAM[2]);
    cv.fillRect(66, 254 + bob, 408, 1, AMBER[0], AMBER[1], AMBER[2], 0.5);
    cv.fillRect(66, 759 + bob, 408, 1, AMBER[0], AMBER[1], AMBER[2], 0.5);
    const pop = d => easeOutBack(clamp((ct - d) / 0.4, 0, 1));
    if (ct > 0.1) cv.drawText(PLAN.etiqueta_tarjeta, 270, 286 + bob, 2, AMBER, 2);
    if (ct > 0.25) cv.drawText(PLAN.pregunta_tarjeta_a, 270, 342 + bob, Math.round(6 * pop(0.25)), CREAM, 3, [10, 8, 14], colorize(PLAN.pregunta_tarjeta_a));
    if (ct > 0.4) cv.drawText(PLAN.pregunta_tarjeta_b, 270, 408 + bob, Math.round(6 * pop(0.4)), CREAM, 3, [10, 8, 14], colorize(PLAN.pregunta_tarjeta_b));
    if (ct > 0.55) cv.fillRect(190, 482 + bob, 160, 2, AMBER[0], AMBER[1], AMBER[2], 0.8);
    if (ct > 0.6) cv.drawText(PLAN.cta_comenta, 270, 508 + bob, Math.round(3.5 * pop(0.6)), WHITE, 2);
    if (ct > 0.85) arrow(cv, 270, 568 + bob, 7, AMBER);
    if (ct > 1.15 && PLAN.cta_lineas[0]) cv.drawText(PLAN.cta_lineas[0], 270, 676 + bob, 2, [210, 200, 186], 1);
    if (ct > 1.35 && PLAN.cta_lineas[1]) cv.drawText(PLAN.cta_lineas[1], 270, 712 + bob, 2, [160, 150, 140], 1);
  }
}

const CTX_A = { crater: buildCrater(mulberry32(301)), static: bunkerStatic('A'), meteor: buildMeteor(mulberry32(701)), parts: makeParticles(mulberry32(11)), cam: null };
const CTX_B = { crater: CTX_A.crater, static: bunkerStatic('B'), meteor: CTX_A.meteor, parts: makeParticles(mulberry32(22)), cam: null };

function frameStats(cv) {
  const d = cv.d, n = W * H;
  let sum = 0, sum2 = 0, white = 0, cream = 0, amber = 0, teal = 0;
  for (let i = 0; i < n; i++) {
    const j = i * 4, r = d[j], g = d[j + 1], b = d[j + 2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sum += l; sum2 += l * l;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    if (mn > 200 && mx - mn < 25) white++;
    if (r > 130 && r >= g && g >= b && r - b > 50) amber++;
    if (b > 130 && b >= g && g >= r && b - r > 60) teal++;
    if (r > 150 && g > 140 && b > 110 && r >= g && g >= b && r - b > 15 && r - b < 90) cream++;
  }
  const mean = sum / n;
  return { mean, std: Math.sqrt(Math.max(0, sum2 / n - mean * mean)), white, cream, amber, teal };
}

function renderFrame(i, outDir) {
  const save = outDir !== null;
  const t = (i + 0.5) / FPS;
  const cv = new Canvas(W, H);
  const shake = (() => {
    const rng = mulberry32(i * 7919 + 13);
    let amp = 0;
    if (t > IMPACT_T && t < IMPACT_T + 0.9) amp = Math.max(amp, 4.2 * Math.exp(-3.6 * (t - IMPACT_T)));
    if (t >= FREEZE_T && t < FREEZE_T + 1.0) amp = Math.max(amp, 3.5 * Math.exp(-3.0 * (t - FREEZE_T)));
    return amp > 0.3 ? [Math.round((rng() - 0.5) * 2 * amp), Math.round((rng() - 0.5) * 2 * amp)] : [0, 0];
  })();
  if (t < CTA_T) {
    const tSim = Math.min(t, FREEZE_T);
    CTX_A.cam = cameraFor(tSim, 0); CTX_B.cam = cameraFor(tSim, 1);
    const rA = renderHalf(tSim, 'A', CTX_A);
    const rB = renderHalf(tSim, 'B', CTX_B);
    rA.blitInto(cv, 0, shake[0], shake[1]);
    rB.blitInto(cv, BOT_Y, shake[0], shake[1]);
    if (t >= IMPACT_T && t < FREEZE_T) {
      const fl = 0.55 * Math.exp(-8 * (t - IMPACT_T));
      if (fl > 0.01) cv.fillRect(0, 0, W, H, 255, 220, 170, fl);
    }
    if (t >= FREEZE_T) {
      const zoom = 1 + 0.12 * easeInOut((t - FREEZE_T) / (CTA_T - FREEZE_T));
      cv.blitZoom(zoom, 270, 480);
      const fl = 0.8 * Math.exp(-7 * (t - FREEZE_T));
      if (fl > 0.01) cv.fillRect(0, 0, W, H, 255, 250, 240, fl);
    }
    overlays(cv, t, i);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN3D);
  } else {
    overlays(cv, t, i);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN_CTA);
  }
  if (save) cv.savePNG(path.join(outDir, 'f' + String(i).padStart(5, '0') + '.png'));
  return { i, t, stats: frameStats(cv) };
}

function parseArgs(argv) {
  const out = { mode: 'all', outDir: '/tmp/ctv_ep02/frames' };
  for (let k = 0; k < argv.length; k++) {
    if (argv[k] === '--out') out.outDir = argv[++k];
    else if (argv[k] === '--only') { out.mode = 'only'; out.only = argv.slice(k + 1).map(Number); break; }
    else if (argv[k] === '--worker') { out.mode = 'worker'; out.s = Number(argv[k + 1]); out.e = Number(argv[k + 2]); out.outDir = argv[k + 3]; break; }
  }
  return out;
}
function main() {
  const a = parseArgs(process.argv.slice(2));
  if (a.mode === 'only') {
    fs.mkdirSync('/tmp/ctv_ep02/prev', { recursive: true });
    const t0 = Date.now();
    for (const idx of a.only) renderFrame(idx, '/tmp/ctv_ep02/prev');
    console.log('preview ok', a.only.join(','), Date.now() - t0, 'ms');
    return;
  }
  if (a.mode === 'worker') {
    const t0 = Date.now();
    for (let i = a.s; i <= a.e; i++) renderFrame(i, a.outDir);
    console.log('worker', a.s, '-', a.e, 'done in', ((Date.now() - t0) / 1000).toFixed(1), 's');
    return;
  }
  fs.mkdirSync(a.outDir, { recursive: true });
  const nW = Math.min(2, os.cpus().length || 2);
  const per = Math.ceil(N / nW);
  const t0 = Date.now();
  const kids = [];
  for (let k = 0; k < nW; k++) {
    const s = k * per, e = Math.min(N - 1, s + per - 1);
    if (s > e) continue;
    kids.push(cp.fork(__filename, ['--worker', String(s), String(e), a.outDir], { stdio: 'inherit' }));
  }
  let bad = 0;
  for (const k of kids) k.on('exit', c => { if (c) bad++; });
  process.on('exit', () => {
    console.log('TOTAL frames', N, 'en', ((Date.now() - t0) / 1000).toFixed(1), 's', bad ? 'CON ERRORES' : 'OK', '->', a.outDir);
  });
}

if (require.main === module) main();
else module.exports = { renderFrame, validatePlan, PLAN, N, FPS, W, H, CTA_T, FREEZE_T, IMPACT_T, AMBER, TEAL, CREAM, WHITE, frameStats };
