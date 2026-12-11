'use strict';
// main.js — motor «Escenario A/B»: episodios verticales con clímax y cierre ¿A u B?
//
// Arquitectura (siguiendo las claves de integración de ../README.md):
//  - Determinismo absoluto: física en forma cerrada por segundo simulado + RNG con semilla
//    (mulberry32). Nada de relojes ni Math.random() sin semilla. Cada frame es función pura
//    del índice de frame => congelable, reproducible y paralelizable.
//  - Separación de capas: la capa 3D (Render, rasterizador por software en lib.js) nunca
//    conoce los textos; la capa HUD (Canvas + overlays) se define entera en plan.json.
//    Iterar los textos de la tarjeta de decisión NO requiere tocar la física ni re-calibrar.
//  - Plan validado: este archivo valida plan.json al cargar (claves, textos representables
//    en la fuente 5x7 y coherencia con los tiempos de la física). Si el plan está mal, muere
//    antes de renderizar, no a mitad.
//
// Uso:
//   node main.js --out DIR            renderiza todos los frames a DIR (2 procesos)
//   node main.js --only 45 210 ...    renderiza frames concretos a /tmp/ctv_render/prev
//   node main.js --worker 0 359 DIR   (interno) renderiza un rango en un solo proceso
//   node qa.js                        QA de plan + frames + audio (ver qa.js)

const fs = require('fs');
const path = require('path');
const os = require('os');
const cp = require('child_process');
const { mulberry32, clamp, lerp, easeInOut, easeIn2, easeOutBack, Canvas, Render, textoRepresentable } = require('./lib.js');

// ---------- carga y validación del plan ----------
const IMPACT_T = 12.0, BREAK_T = 12.0; // física: instante del golpe y de la rotura (¡no editar sin recalibrar!)
function validatePlan(p) {
  const err = m => { throw new Error('PLAN INVALIDO: ' + m); };
  for (const k of ['episodio', 'tema', 'titulo_gancho', 'subtitulo', 'banner_impacto', 'pregunta_freeze',
    'linea_freeze', 'etiqueta_tarjeta', 'pregunta_tarjeta_a', 'pregunta_tarjeta_b', 'cta_comenta', 'cta_lineas']) {
    if (p[k] === undefined) err('falta la clave ' + k);
  }
  const textos = [p.titulo_gancho, p.subtitulo, p.banner_impacto, p.pregunta_freeze, p.linea_freeze,
    p.etiqueta_tarjeta, p.pregunta_tarjeta_a, p.pregunta_tarjeta_b, p.cta_comenta].concat(p.cta_lineas);
  for (const t of textos) {
    if (typeof t !== 'string' || !t.length) err('texto vacío o no string');
    if (!textoRepresentable(t)) err('el texto "' + t + '" tiene caracteres sin glifo en la fuente 5x7');
  }
  if (!Array.isArray(p.cta_lineas) || p.cta_lineas.length < 1) err('cta_lineas debe ser un array');
  for (const k of ['opcion_a', 'opcion_b', 'crema', 'blanco']) {
    const c = p.colores && p.colores[k];
    if (!Array.isArray(c) || c.length !== 3 || c.some(v => v < 0 || v > 255)) err('colores.' + k + ' debe ser [r,g,b]');
  }
  const T = p.tiempos, S = p.salida;
  if (!T || !S) err('faltan tiempos/salida');
  if (Math.abs(T.impacto - IMPACT_T) > 1e-9) err('tiempos.impacto=' + T.impacto + ' pero la física tiene IMPACT_T=' + IMPACT_T + ' (recalibra la física si cambias esto)');
  if (T.freeze <= T.impacto || T.cta <= T.freeze) err('orden de tiempos: impacto < freeze < cta');
  if (T.duracion <= T.cta) err('la duracion debe ser mayor que cta');
  if (S.fps !== 30 || S.ancho !== 540 || S.alto !== 960) err('salida soportada hoy: 540x960@30 (otras piezas del motor asumen ese formato)');
  return p;
}
const PLAN = validatePlan(require('./plan.json'));

// ---------- constantes derivadas del plan ----------
const FPS = PLAN.salida.fps, DUR = PLAN.tiempos.duracion, N = Math.round(FPS * DUR);
const W = PLAN.salida.ancho, H = PLAN.salida.alto, HALF = 478, DIV_Y = 478, BOT_Y = 482;
const FREEZE_T = PLAN.tiempos.freeze, CTA_T = PLAN.tiempos.cta;
const AMBER = PLAN.colores.opcion_a, TEAL = PLAN.colores.opcion_b, CREAM = PLAN.colores.crema, WHITE = PLAN.colores.blanco;
const SUN = norm([-0.42, -0.72, 0.55]);
const SKY_TOP = [40, 24, 78], SKY_MID = [184, 71, 107], SKY_HOR = [255, 154, 94];

function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

// ---------- builders de geometría (tris plano: 9 coords + 3 color) ----------
function pushQuad(t, a, b, c, d, col) {
  t.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], col[0], col[1], col[2]);
  t.push(a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2], col[0], col[1], col[2]);
}
function addBox(t, cx, cy, cz, sx, sy, sz, col, xf) {
  const hx = sx / 2, hy = sy / 2, hz = sz / 2;
  const P = (x, y, z) => {
    let p = [cx + x * hx, cy + y * hy, cz + z * hz];
    return xf ? xf(p) : p;
  };
  const c = (i) => [col[0] * (0.94 + 0.12 * ((i * 2654435761) % 1000) / 1000), col[1], col[2]];
  pushQuad(t, P(-1, 1, -1), P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), c(1)); // arriba
  pushQuad(t, P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), c(2)); // abajo
  pushQuad(t, P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), c(3)); // frente z+
  pushQuad(t, P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), c(4)); // atrás z-
  pushQuad(t, P(1, -1, -1), P(1, -1, 1), P(1, 1, 1), P(1, 1, -1), c(5)); // derecha x+
  pushQuad(t, P(-1, -1, 1), P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), c(6)); // izquierda x-
}
const WOOD = [181, 122, 68], WOOD_D = [110, 74, 40], STONE = [122, 104, 92], ROCK = [138, 90, 60];

// cañón (compartido por las dos mitades)
function buildCanyon(rng) {
  const t = [];
  // río lecho + orillas
  addBox(t, 0, -1.0, 0, 7.6, 1.8, 18.0, [34, 27, 32]);
  // paredes en terrazas con estratos
  for (const side of [-1, 1]) {
    for (let i = 0; i < 5; i++) {
      const x0 = side * (3.6 + i * 2.2), x1 = side * (3.6 + (i + 1) * 2.2);
      const top = 2.2 + i * 2.1 + rng() * 0.5;
      const strata = [[138, 90, 60], [122, 78, 52], [107, 66, 44], [94, 57, 38], [82, 50, 34]];
      for (let s = 0; s < 3; s++) {
        const yTop = top * (1 - s / 3.2) - 0.6;
        const h = s === 0 ? yTop + 2 : yTop;
        const mid = (yTop + (s === 0 ? -2 : top * (1 - (s - 1) / 3.2) - 0.6)) / 2;
        const col = strata[Math.min(4, s + (i % 2))];
        addBox(t, (x0 + x1) / 2, mid - s * 0.0, 0, Math.abs(x1 - x0), h + 2.4, 32, col);
        break;
      }
      addBox(t, (x0 + x1) / 2, top + 0.35, 0, Math.abs(x1 - x0), 0.7, 32, [148, 100, 66]);
    }
  }
  // pared trasera (ciega por niebla)
  addBox(t, 0, 8, -18.5, 36, 28, 3, [70, 46, 36]);
  // rocas sueltas en orillas
  for (let i = 0; i < 8; i++) {
    const side = i % 2 ? 1 : -1;
    addBox(t, side * (2.9 + rng() * 0.5), 0.45, -7 + rng() * 13, 0.5 + rng() * 0.6, 0.5, 0.5 + rng() * 0.5, [96, 88, 80]);
  }
  // rampa de la roca (lado derecho, sobre el abismo)
  addBox(t, 4.7, 6.3, -6.3, 2.0, 4.4, 3.6, ROCK);
  addBox(t, 5.5, 8.9, -8.3, 1.9, 0.7, 1.7, [148, 100, 66]);
  addBox(t, 4.9, 8.68, -6.8, 1.7, 0.7, 1.7, [140, 94, 62]);
  addBox(t, 4.3, 8.47, -5.3, 1.7, 0.7, 1.7, [132, 88, 58]);
  addBox(t, 3.85, 8.3, -3.9, 1.35, 0.7, 1.5, [126, 84, 56]);
  return t;
}
function waterTris(tsec, rng) {
  const t = [];
  const NX = 25, NZ = 15;
  const x0 = -7.4, x1 = 7.4, z0 = -8.8, z1 = 8.8;
  const Hgt = (x, z) => 0.30 * Math.sin(1.7 * x + 2.1 * tsec) + 0.22 * Math.sin(1.3 * z - 1.6 * tsec) + 0.12 * Math.sin(2.9 * (x + z) + 3.1 * tsec);
  for (let i = 0; i < NX - 1; i++) {
    for (let j = 0; j < NZ - 1; j++) {
      const xa = x0 + (x1 - x0) * i / (NX - 1), xb = x0 + (x1 - x0) * (i + 1) / (NX - 1);
      const za = z0 + (z1 - z0) * j / (NZ - 1), zb = z0 + (z1 - z0) * (j + 1) / (NZ - 1);
      const yA = 0.3 + Hgt(xa, za), yB = 0.3 + Hgt(xb, za), yC = 0.3 + Hgt(xb, zb), yD = 0.3 + Hgt(xa, zb);
      const jit = 0.9 + 0.2 * rng();
      const col = [26 * jit + 6, 88 * jit + 4, 102 * jit];
      pushQuad(t, [xa, yA, za], [xb, yB, za], [xb, yC, zb], [xa, yD, zb], col);
    }
  }
  return t;
}
// esfera irregular de la roca
function buildBoulder(rng) {
  const t = [], R = 0.55, LAT = 9, LON = 14;
  const pt = (i, j) => {
    const th = Math.PI * i / LAT, ph = 2 * Math.PI * j / LON;
    const wob = 1 + 0.16 * Math.sin(3.1 * th + 1.3) * Math.sin(2.3 * ph + 0.7) + 0.08 * rng();
    const r = R * wob;
    return [r * Math.sin(th) * Math.cos(ph), r * Math.cos(th), r * Math.sin(th) * Math.sin(ph)];
  };
  for (let i = 0; i < LAT; i++) {
    for (let j = 0; j < LON; j++) {
      const a = pt(i, j), b = pt(i + 1, j), c = pt(i + 1, j + 1), d = pt(i, j + 1);
      const col = [141 + rng() * 14, 126 + rng() * 12, 112 + rng() * 10];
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

// ---------- física en forma cerrada (determinista, congelable) ----------
const S0 = [5.8, 9.8, -8.6], LIP = [3.85, 9.2, -3.9];
const FV = [-2.65, 2.51, 3.7];           // vuelo lip -> impacto
const HIT = [1.2, 6.81, -0.2];           // punto de impacto (centro de la roca)
function rockState(t, variant) {
  let x, y, z, rot;
  if (t < 7.6) { const k = t / 7.6; x = S0[0]; y = S0[1] - 0.02 * Math.sin(k * 9); z = S0[2]; rot = 0; }
  else if (t < 11.0) {
    const s = easeIn2((t - 7.6) / 3.4);
    x = lerp(S0[0], LIP[0], s); y = lerp(S0[1], LIP[1], s) + 0.04 * Math.sin(s * 20); z = lerp(S0[2], LIP[2], s);
    rot = s * 9;
  } else if (t < IMPACT_T) {
    const tau = t - 11.0;
    x = LIP[0] + FV[0] * tau; y = LIP[1] + FV[1] * tau - 4.9 * tau * tau; z = LIP[2] + FV[2] * tau;
    rot = 9 + 12 * tau;
  } else if (variant === 'A') {
    // rebota en el puente A y se queda encima
    if (t < 12.694) { const tau = t - 12; x = HIT[0] - 1.0 * tau; y = HIT[1] + 3.4 * tau - 4.9 * tau * tau; z = HIT[2] + 1.6 * tau; rot = 21 + 6 * tau; }
    else if (t < 12.918) { const tau = t - 12.694; const px = HIT[0] - 0.694; x = px - 0.5 * tau; y = HIT[1] + 1.1 * tau - 4.9 * tau * tau; z = HIT[2] + 1.108 + 0.6 * tau; rot = 25 + 3 * tau; }
    else { const tau = Math.min(t - 12.918, 1.1); x = HIT[0] - 0.694 - 0.112 - 0.3 * tau; y = HIT[1] - 0.049 - 0.05 * tau * tau; z = HIT[2] + 1.108 + 0.134 + 0.4 * tau; rot = 26.5; }
  } else {
    // B: atraviesa y cae al río
    if (t < 12.59) { const tau = t - 12; x = HIT[0] - 0.7 * tau; y = HIT[1] - 7.29 * tau - 4.9 * tau * tau; z = HIT[2] + 3.7 * tau; rot = 21 + 4 * tau; }
    else { const tau = Math.min(t - 12.59, 1.4); x = HIT[0] - 0.413 - 0.4 * tau; y = Math.max(0.85 - 1.6 * tau, -1.1); z = HIT[2] + 2.168 + 1.2 * tau; rot = 23.3; }
  }
  return [x, y, z, rot];
}
function sagA(t) { // flexión del puente A (aguanta)
  const tau = t - IMPACT_T;
  if (tau < 0) return 0;
  return 0.52 * Math.exp(-2.6 * tau) * Math.cos(14 * tau) + Math.min(0.07, 0.07 * tau);
}
function breakB(t) { // rotación y caída de las mitades del puente B
  const tau = t - BREAK_T;
  if (tau < 0) return [0, 0];
  return [Math.min(0.55 * tau * tau, 1.30), Math.min(0.5 * tau * tau, 3.2)]; // [angulo, caida]
}
// partículas
function particles(rng) {
  const splinters = [], dust = [], splash = [];
  for (let i = 0; i < 26; i++) {
    const th = rng() * Math.PI * 2, ph = rng() * Math.PI;
    const sp = 2.5 + rng() * 2.5;
    splinters.push({ x: HIT[0] + (rng() - 0.5) * 0.6, y: 6.3 + (rng() - 0.5) * 0.4, z: (rng() - 0.5) * 0.6,
      vx: Math.cos(th) * Math.sin(ph) * sp, vy: 2 + rng() * 3, vz: Math.sin(th) * Math.sin(ph) * sp,
      s: 0.05 + rng() * 0.12, spin: rng() * 8, life: 1.8, col: [201 + rng() * 20, 141 + rng() * 15, 78] });
  }
  for (let i = 0; i < 12; i++) {
    dust.push({ x: HIT[0] + (rng() - 0.5) * 1.1, y: 6.3 + rng() * 0.3, z: (rng() - 0.5) * 1.0,
      vx: (rng() - 0.5) * 0.5, vy: 0.55 + rng() * 0.3, vz: (rng() - 0.5) * 0.5, s: 0.2 + rng() * 0.25, life: 1.4 });
  }
  for (let i = 0; i < 18; i++) {
    const ox = i < 6 ? 0.9 : (i < 12 ? -2.5 : 2.8);
    splash.push({ x: ox + (rng() - 0.5) * 0.7, y: 0.4, z: 0.3 + (rng() - 0.5) * 0.9,
      vx: (rng() - 0.5) * 1.1, vy: 2.0 + rng() * 1.3, vz: (rng() - 0.5) * 1.1, s: 0.12 + rng() * 0.2, life: 0.9, t0: i < 6 ? 12.59 : 13.05 });
  }
  return { splinters, dust, splash };
}

// ---------- puentes ----------
const DECK_Y = 6.2, GAP = 7.0; // tablones de x -3.5..3.5
function deckHalfTris(t, variant, tsec, plankPhases) {
  const list = [];
  const sag = variant === 'A' ? sagA(tsec) : 0;
  const [ang, drop] = variant === 'B' ? breakB(tsec) : [0, 0];
  const plank = (cx, col, xf) => addBox(list, cx, DECK_Y, 0, 0.48, 0.12, 1.6, col, xf);
  const beam = (cx, z, col, xf) => addBox(list, cx, DECK_Y - 0.31, z, 0.48, 0.5, 0.18, col, xf);
  const rail = (cx, z, col, xf) => addBox(list, cx, DECK_Y + 0.35, z, 0.48, 0.07, 0.07, col, xf);
  for (let i = 0; i < 14; i++) {
    const cx = -3.5 + 0.5 + i * 0.5;
    const col = [WOOD[0] * (0.9 + 0.2 * plankPhases[i]), WOOD[1] * (0.9 + 0.2 * plankPhases[i]), WOOD[2] * (0.9 + 0.2 * plankPhases[i])];
    if (variant === 'A') {
      plank(cx, col, (p) => [p[0], p[1] - sag * Math.exp(-Math.pow((p[0] - HIT[0]) / 1.25, 2)), p[2]]);
    } else {
      const hinge = cx < 0.85 ? 0.85 : (cx > 1.55 ? 1.55 : null);
      if (hinge === null && tsec >= BREAK_T) continue; // tablón central roto
      if (hinge === null) { plank(cx, col, null); continue; }
      const phi = (cx < 0.85 ? 1 : -1) * ang;
      plank(cx, col, hinge ? (p) => {
        const dx = p[0] - hinge;
        return [hinge + dx * Math.cos(phi), p[1] + dx * Math.sin(phi) - drop, p[2]];
      } : null);
      beam(cx, -0.6, WOOD_D, hinge ? (p) => { const dx = p[0] - hinge; return [hinge + dx * Math.cos(phi), p[1] + dx * Math.sin(phi) - drop, p[2]]; } : null);
      beam(cx, 0.0, WOOD_D, hinge ? (p) => { const dx = p[0] - hinge; return [hinge + dx * Math.cos(phi), p[1] + dx * Math.sin(phi) - drop, p[2]]; } : null);
      beam(cx, 0.6, WOOD_D, hinge ? (p) => { const dx = p[0] - hinge; return [hinge + dx * Math.cos(phi), p[1] + dx * Math.sin(phi) - drop, p[2]]; } : null);
      rail(cx, -0.78, [140, 96, 54], hinge ? (p) => { const dx = p[0] - hinge; return [hinge + dx * Math.cos(phi), p[1] + dx * Math.sin(phi) - drop, p[2]]; } : null);
      rail(cx, 0.78, [140, 96, 54], hinge ? (p) => { const dx = p[0] - hinge; return [hinge + dx * Math.cos(phi), p[1] + dx * Math.sin(phi) - drop, p[2]]; } : null);
    }
  }
  return list;
}
function bridgeStatic(variant) {
  const t = [];
  // estribos de piedra
  addBox(t, -3.55, 5.6, 0, 1.3, 1.5, 2.3, STONE);
  addBox(t, 3.55, 5.6, 0, 1.3, 1.5, 2.3, STONE);
  if (variant === 'A') {
    // arco bajo el tablero (dos planos z=+-0.65) + tirantes + pasamanos
    for (const z of [-0.65, 0.65]) {
      for (let i = 0; i < 14; i++) {
        const cx = -3.5 + 0.5 + i * 0.5;
        const ay = 5.95 - 1.35 * (1 - Math.pow(cx / 3.2, 2));
        addBox(t, cx, ay, z, 0.5, 0.17, 0.15, [160, 106, 52]);
      }
      for (const sx of [-2.6, -1.8, -0.9, 0.9, 1.8, 2.6]) {
        const ay = 5.95 - 1.35 * (1 - Math.pow(sx / 3.2, 2));
        addBox(t, sx, (DECK_Y + ay) / 2 - 0.05, z, 0.12, DECK_Y - ay - 0.12, 0.14, WOOD_D);
      }
    }
    addBox(t, 0, 4.35, 0, 6.4, 0.16, 1.5, [150, 100, 50]); // tirante inferior
    for (const z of [-0.78, 0.78]) {
      addBox(t, 0, DECK_Y + 0.35, z, 7.0, 0.07, 0.07, [140, 96, 54]);
      for (const px of [-3.0, -1.8, -0.6, 0.6, 1.8, 3.0]) addBox(t, px, DECK_Y + 0.18, z, 0.1, 0.36, 0.1, WOOD_D);
    }
  } else {
    // B: pilonas macizos (parecen mas fuertes)
    addBox(t, -1.1, 2.95, 0, 0.95, 5.5, 1.0, STONE);
    addBox(t, 1.1, 2.95, 0, 0.95, 5.5, 1.0, STONE);
    addBox(t, 0, 4.0, 0, 2.6, 0.4, 1.9, [104, 88, 78]);
  }
  return t;
}

// ---------- camaras ----------
function cameraFor(t, half) {
  const jitter = (half * 1.37) % 0.2 - 0.1;
  if (t < 2.8) {
    // descenso aéreo por el eje del cañón (sin chocar con las paredes)
    const p = easeInOut(t / 2.8);
    return { eye: [0, 16.8 - 3.6 * p, -12.0 + 1.8 * p], center: [0, 6.0, 0], fov: 1.02 };
  }
  if (t < 7.5) {
    const q = easeInOut((t - 2.8) / 4.7);
    if (half === 0) return { eye: orbit(-0.62 + 0.95 * q, 0.30 + 0.10 * q, 9.2 - 1.8 * q), center: [0, 5.5, 0], fov: 1.0 };
    return { eye: orbit(0.85 - 0.55 * q, 0.34, 7.6 - 1.1 * q), center: [0, 5.6, 0.3], fov: 1.0 };
  }
  if (t < IMPACT_T) {
    const q = easeInOut((t - 7.5) / 4.5);
    const look = [0, 5.8 + 1.2 * Math.sin(Math.min(1, Math.max(0, (t - 9) / 2)) * Math.PI), 0];
    return { eye: orbit(0.35 + jitter * 0.3, 0.34 - 0.04 * q, 9.6 - 0.8 * q), center: look, fov: 1.0 };
  }
  const punch = t < IMPACT_T + 0.5 ? 1 - 0.10 * Math.exp(-6 * (t - IMPACT_T)) : 1;
  return { eye: orbit(0.35, 0.30, 8.6), center: [0.3, 5.9, 0], fov: 1.0 * punch };
}
function orbit(az, el, r) {
  return [r * Math.sin(az) * Math.cos(el), 5.6 + r * Math.sin(el), r * Math.cos(az) * Math.cos(el)];
}

// ---------- render de una mitad 3D ----------
function renderHalf(tSim, variant, ctx) {
  const R = new Render(W, HALF);
  R.cam(ctx.cam.eye, ctx.cam.center, ctx.cam.fov);
  R.sun = SUN; R.hor = SKY_HOR;
  R.gradBg(SKY_TOP, SKY_MID, SKY_HOR);
  R.skyDisc([40, 34, -70], 16, [255, 216, 140]);
  const tris = [];
  // sombras (quads opacos encima del agua/tablero)
  const rs = rockState(tSim, variant);
  if (Math.abs(rs[0]) < 3.6 && tSim >= 7.6 && (variant === 'A' || tSim < BREAK_T + 0.05)) {
    pushQuad(tris, [rs[0] - 0.5, 6.27, rs[2] - 0.5], [rs[0] + 0.5, 6.27, rs[2] - 0.5], [rs[0] + 0.5, 6.27, rs[2] + 0.5], [rs[0] - 0.5, 6.27, rs[2] + 0.5], [88, 62, 36]);
  } else if (tSim >= 7.6) {
    pushQuad(tris, [rs[0] - 0.6, 0.36, rs[2] - 0.6], [rs[0] + 0.6, 0.36, rs[2] - 0.6], [rs[0] + 0.6, 0.36, rs[2] + 0.6], [rs[0] - 0.6, 0.36, rs[2] + 0.6], [12, 40, 48]);
  }
  pushQuad(tris, [-3.5, 0.34, -1.2], [3.5, 0.34, -1.2], [3.5, 0.34, 1.2], [-3.5, 0.34, 1.2], [14, 44, 54]);
  for (const q of ctx.canyon) tris.push(q);
  const wtris = ctx.water(tSim);
  for (const q of wtris) tris.push(q);
  for (const q of ctx.static) tris.push(q);
  for (const q of deckHalfTris(tSim, variant, tSim, ctx.plankPhases)) tris.push(q);
  // roca
  const rot = rs[3];
  const cs = Math.cos(rot), sn = Math.sin(rot);
  const xf = (p) => [rs[0] + p[0] * cs - p[2] * sn, rs[1] + p[1], rs[2] + p[0] * sn + p[2] * cs];
  for (const q of transformTris(ctx.boulder, xf)) tris.push(q);
  // particulas
  if (variant === 'A') {
    for (const p of ctx.parts.dust) {
      const age = tSim - IMPACT_T;
      if (age < 0 || age > p.life) continue;
      R.billboard(p.x + p.vx * age, p.y + p.vy * age, p.z + p.vz * age, p.s * (0.5 + age / p.life), 210, 190, 160);
    }
  } else {
    for (const p of ctx.parts.splinters) {
      const age = tSim - BREAK_T;
      if (age < 0 || age > p.life) continue;
      const yy = p.y + p.vy * age - 4.9 * age * age;
      if (yy < 0.15) continue;
      addBox(tris, p.x + p.vx * age, yy, p.z + p.vz * age, p.s, p.s, p.s * 2.2, p.col);
    }
    for (const p of ctx.parts.splash) {
      const age = tSim - p.t0;
      if (age < 0 || age > p.life) continue;
      const yy = p.y + p.vy * age - 4.9 * age * age;
      if (yy < 0.05) continue;
      R.billboard(p.x + p.vx * age, yy, p.z + p.vz * age, p.s + age * 0.25, 232, 244, 248);
    }
  }
  R.mesh(tris);
  return R;
}

// ---------- overlays (capa HUD; todos los textos vienen del plan) ----------
const GRAIN = (() => {
  const rng = mulberry32(4242), tabs = [];
  for (let k = 0; k < 3; k++) { const a = new Uint8Array(W * H); for (let i = 0; i < a.length; i++) a[i] = rng() * 11; tabs.push(a); }
  return tabs;
})();
const VIGN3D = (() => { const m = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const dx = (x - 270) / 270, dy = (y - 480) / 480; m[y * W + x] = 1 - 0.36 * Math.pow(Math.min(1, Math.hypot(dx, dy) / 1.15), 2.1); } return m; })();
const VIGN_CTA = (() => { const m = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const dx = (x - 270) / 270, dy = (y - 480) / 480; m[y * W + x] = 1 - 0.20 * Math.pow(Math.min(1, Math.hypot(dx, dy) / 1.15), 2.1); } return m; })();

// pinta de A/B las letras A y B de un texto (índices calculados, robusto a edits del plan)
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
    for (let i = 0; i < s * 2; i++) {
      cv.fillRect(cx - i, y + dy + i, 2 * i + 1, s, col[0], col[1], col[2]);
    }
  }
}
function overlays(cv, t, frameIdx, ctx) {
  // separador mitades
  cv.fillRect(0, DIV_Y, W, 6, 10, 8, 18);
  cv.fillRect(0, DIV_Y + 2, W, 1, AMBER[0], AMBER[1], AMBER[2], 0.65);
  // insignias A/B
  const badge = (cy, ch, col) => {
    cv.circle(38, cy, 19, 10, 8, 16);
    cv.circle(38, cy, 17, col[0], col[1], col[2]);
    cv.drawText(ch, 38, cy - 7, 2, [16, 12, 8]);
  };
  badge(44, 'A', AMBER); badge(522, 'B', TEAL);
  // titulo gancho
  if (t >= 0.3 && t < 7.6) {
    const pop = easeOutBack((t - 0.3) / 0.5);
    const s = Math.round(4 * Math.max(0.01, pop));
    cv.drawText(PLAN.titulo_gancho, 270, 68, s, CREAM, 3);
  }
  if (t >= 2.0 && t < 7.6) {
    cv.drawText(PLAN.subtitulo, 270, 112, 2, [255, 214, 160], 2);
  }
  // banner de impacto
  if (t >= IMPACT_T + 0.02 && t < 12.95) {
    cv.drawText(PLAN.banner_impacto, 270 + (frameIdx % 2 ? 3 : -3), 150, 7, WHITE, 4);
  }
  // freeze ¿A u B?
  if (t >= FREEZE_T && t < CTA_T) {
    const ft = t - FREEZE_T;
    const band = clamp(ft / 0.25, 0, 1);
    cv.fillRect(0, 240, W, 250, 12, 8, 26, 0.55 * band);
    if (ft > 0.15) {
      const pop = easeOutBack((ft - 0.15) / 0.4);
      const s = Math.round(10 * Math.max(0.01, pop));
      cv.drawText(PLAN.pregunta_freeze, 270, 268, s, CREAM, 4, [10, 8, 14], colorize(PLAN.pregunta_freeze));
    }
    if (ft > 0.5) cv.drawText(PLAN.linea_freeze, 270, 420, 3, WHITE, 2);
  }
  // CTA final
  if (t >= CTA_T) return cta(cv, t);
}
function cta(cv, t) {
  const ct = t - CTA_T;
  cv.gradBg([16, 10, 38], [24, 12, 44], [34, 16, 46], 0.7);
  // motas flotando
  const rng = mulberry32(777);
  for (let i = 0; i < 22; i++) {
    const x = rng() * W, y0 = rng() * H, s = 1 + rng() * 2.2;
    const y = (y0 - ct * (8 + rng() * 14)) % H;
    cv.fillRect(x, y < 0 ? y + H : y, s, s, 255, 224, 178, 0.3);
  }
  const bob = Math.sin(ct * 1.4) * 3;
  // tarjeta
  cv.fillRect(56, 244 + bob, 428, 522, 15, 10, 34, 0.94);
  cv.fillRect(56, 244 + bob, 428, 5, CREAM[0], CREAM[1], CREAM[2]);
  cv.fillRect(56, 761 + bob, 428, 5, CREAM[0], CREAM[1], CREAM[2]);
  cv.fillRect(56, 249 + bob, 5, 512, CREAM[0], CREAM[1], CREAM[2]);
  cv.fillRect(479, 249 + bob, 5, 512, CREAM[0], CREAM[1], CREAM[2]);
  cv.fillRect(66, 254 + bob, 408, 1, AMBER[0], AMBER[1], AMBER[2], 0.5);
  cv.fillRect(66, 759 + bob, 408, 1, AMBER[0], AMBER[1], AMBER[2], 0.5);
  const pop = (d) => easeOutBack(clamp((ct - d) / 0.4, 0, 1));
  if (ct > 0.1) cv.drawText(PLAN.etiqueta_tarjeta, 270, 286 + bob, 2, AMBER, 2);
  if (ct > 0.25) cv.drawText(PLAN.pregunta_tarjeta_a, 270, 342 + bob, Math.round(6 * pop(0.25)), CREAM, 3, [10, 8, 14], colorize(PLAN.pregunta_tarjeta_a));
  if (ct > 0.4) cv.drawText(PLAN.pregunta_tarjeta_b, 270, 408 + bob, Math.round(6 * pop(0.4)), CREAM, 3, [10, 8, 14], colorize(PLAN.pregunta_tarjeta_b));
  if (ct > 0.55) cv.fillRect(190, 482 + bob, 160, 2, AMBER[0], AMBER[1], AMBER[2], 0.8);
  if (ct > 0.6) cv.drawText(PLAN.cta_comenta, 270, 508 + bob, Math.round(3.5 * pop(0.6)), WHITE, 2);
  if (ct > 0.85) arrow(cv, 270, 566 + bob, 4, AMBER);
  if (ct > 1.15 && PLAN.cta_lineas[0]) cv.drawText(PLAN.cta_lineas[0], 270, 676 + bob, 2, [210, 200, 186], 1);
  if (ct > 1.35 && PLAN.cta_lineas[1]) cv.drawText(PLAN.cta_lineas[1], 270, 712 + bob, 2, [160, 150, 140], 1);
}

// ---------- frame completo ----------
const CTX_A = {
  canyon: buildCanyon(mulberry32(9001)),
  water: (t) => waterTris(t, mulberry32(31)),
  static: bridgeStatic('A'),
  boulder: buildBoulder(mulberry32(555)),
  parts: particles(mulberry32(12)),
  plankPhases: Array.from({ length: 14 }, (_, i) => 0.85 + 0.3 * (mulberry32(60 + i)())),
  cam: null,
};
const CTX_B = {
  canyon: CTX_A.canyon,
  water: CTX_A.water,
  static: bridgeStatic('B'),
  boulder: CTX_A.boulder,
  parts: particles(mulberry32(99)),
  plankPhases: Array.from({ length: 14 }, (_, i) => 0.85 + 0.3 * (mulberry32(70 + i)())),
  cam: null,
};

// métricas de color robustas a la viñeta (criterios de tono, no color exacto):
//   blanca: canales casi iguales y claros | ámbar: r>g>b | teal: b>g>r | crema: claro cálido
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

function renderFrame(i, outDir, opts) {
  const save = outDir !== null;
  const t = (i + 0.5) / FPS;
  const cv = new Canvas(W, H);
  const shake = (() => {
    const rng = mulberry32(i * 7919 + 13);
    let amp = 0;
    if (t > IMPACT_T && t < IMPACT_T + 0.8) amp = Math.max(amp, 2.5 * Math.exp(-4 * (t - IMPACT_T)));
    if (t > BREAK_T && t < BREAK_T + 0.8) amp = Math.max(amp, 3.5 * Math.exp(-4 * (t - BREAK_T)));
    if (t >= FREEZE_T && t < FREEZE_T + 1.2) amp = Math.max(amp, 4 * Math.exp(-2.5 * (t - FREEZE_T)));
    return amp > 0.3 ? [Math.round((rng() - 0.5) * 2 * amp), Math.round((rng() - 0.5) * 2 * amp)] : [0, 0];
  })();
  if (t < CTA_T) {
    const tSim = Math.min(t, FREEZE_T);
    CTX_A.cam = cameraFor(tSim, 0); CTX_B.cam = cameraFor(tSim, 1);
    const rA = renderHalf(tSim, 'A', CTX_A);
    const rB = renderHalf(tSim, 'B', CTX_B);
    rA.blitInto(cv, 0, shake[0], shake[1]);
    rB.blitInto(cv, BOT_Y, shake[0], shake[1]);
    if (t >= FREEZE_T) {
      const zoom = 1 + 0.12 * easeInOut((t - FREEZE_T) / (CTA_T - FREEZE_T));
      cv.blitZoom(zoom, 270, 480);
      const fl = Math.max(0.25 * Math.exp(-10 * Math.max(0, t - IMPACT_T)), 0.85 * Math.exp(-7 * Math.max(0, t - FREEZE_T)));
      if (fl > 0.01) cv.fillRect(0, 0, W, H, 255, 250, 240, fl);
    }
    overlays(cv, t, i, null);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN3D);
  } else {
    overlays(cv, t, i, null);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN_CTA);
  }
  if (save) cv.savePNG(path.join(outDir, 'f' + String(i).padStart(5, '0') + '.png'));
  return { i, t, stats: frameStats(cv) };
}

// ---------- main ----------
function parseArgs(argv) {
  const out = { mode: 'all', outDir: '/tmp/ctv_render/frames' };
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
    fs.mkdirSync('/tmp/ctv_render/prev', { recursive: true });
    const t0 = Date.now();
    for (const idx of a.only) renderFrame(idx, '/tmp/ctv_render/prev');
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
// exportable para qa.js; como script, ejecuta main
if (require.main === module) main();
else module.exports = { renderFrame, validatePlan, PLAN, N, FPS, W, H, CTA_T, FREEZE_T, IMPACT_T, AMBER, TEAL, CREAM, WHITE, frameStats };
