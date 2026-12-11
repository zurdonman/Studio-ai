'use strict';
// main.js — Episodio 03 (TERROR / SUSPENSE): «PASILLO 404»
// Renderizado en 360x640 @ 30fps (baja resolución para iteración rápida), cámara POV 3D,
// niebla cercana, parpadeo dinámico de fluorescentes, entidad articulada en apagones y cliffhanger sin spoiler.

const fs = require('fs');
const path = require('path');
const os = require('os');
const cp = require('child_process');
const { mulberry32, clamp, lerp, easeInOut, easeOutBack, Canvas, Render, textoRepresentable } = require('../lib.js');

const IMPACT_T = 19.85;
function validatePlan(p) {
  const err = m => { throw new Error('PLAN INVALIDO: ' + m); };
  for (const k of ['episodio', 'tema', 'titulo_gancho', 'subtitulo', 'alerta_luz', 'etiqueta_a', 'etiqueta_b',
    'banner_sustos', 'pregunta_freeze', 'linea_freeze', 'etiqueta_tarjeta', 'pregunta_tarjeta_a', 'pregunta_tarjeta_b', 'cta_comenta', 'cta_lineas']) {
    if (p[k] === undefined) err('falta la clave ' + k);
  }
  const textos = [p.titulo_gancho, p.subtitulo, p.alerta_luz, p.etiqueta_a, p.etiqueta_b, p.banner_sustos,
    p.pregunta_freeze, p.linea_freeze, p.etiqueta_tarjeta, p.pregunta_tarjeta_a, p.pregunta_tarjeta_b, p.cta_comenta].concat(p.cta_lineas);
  for (const t of textos) {
    if (typeof t !== 'string' || !t.length) err('texto vacío');
    if (!textoRepresentable(t)) err('texto sin glifo 5x7: "' + t + '"');
  }
  const T = p.tiempos, S = p.salida;
  if (!T || !S) err('faltan tiempos/salida');
  if (Math.abs(T.impacto - IMPACT_T) > 1e-9) err('tiempos.impacto debe ser ' + IMPACT_T);
  if (T.freeze <= T.impacto || T.cta <= T.freeze || T.duracion <= T.cta) err('orden de tiempos inválido');
  if (S.fps !== 30 || S.ancho !== 360 || S.alto !== 640) err('salida esperada 360x640@30');
  return p;
}

const PLAN = validatePlan(require('./plan.json'));
const FPS = PLAN.salida.fps, DUR = PLAN.tiempos.duracion, N = Math.round(FPS * DUR);
const W = PLAN.salida.ancho, H = PLAN.salida.alto;
const FREEZE_T = PLAN.tiempos.freeze, CTA_T = PLAN.tiempos.cta;
const AMBER = PLAN.colores.opcion_a, TEAL = PLAN.colores.opcion_b, CREAM = PLAN.colores.crema, WHITE = PLAN.colores.blanco, RED = PLAN.colores.rojo;

// ---------- helpers de geometría ----------
function pushQuad(t, a, b, c, d, col) {
  t.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], col[0], col[1], col[2]);
  t.push(a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2], col[0], col[1], col[2]);
}
function addBox(t, cx, cy, cz, sx, sy, sz, col, xf) {
  const hx = sx / 2, hy = sy / 2, hz = sz / 2;
  const P = (x, y, z) => {
    const p = [cx + x * hx, cy + y * hy, cz + z * hz];
    return xf ? xf(p) : p;
  };
  const c = i => [col[0] * (0.92 + 0.14 * ((i * 2654435761) % 1000) / 1000), col[1], col[2]];
  pushQuad(t, P(-1, 1, -1), P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), c(1));
  pushQuad(t, P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), c(2));
  pushQuad(t, P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), c(3));
  pushQuad(t, P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), c(4));
  pushQuad(t, P(1, -1, -1), P(1, -1, 1), P(1, 1, 1), P(1, 1, -1), c(5));
  pushQuad(t, P(-1, -1, 1), P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), c(6));
}

// ---------- iluminación de parpadeo / apagón / estrobo rojo ----------
function lightState(t) {
  // devuelve { level: 0..1, emergencyRed: 0..1 }
  if (t >= 8.2 && t < 8.6) return { level: 0.04, emergencyRed: 0.0 };
  if (t >= 9.8 && t < 10.2) return { level: 0.04, emergencyRed: 0.0 };
  if (t >= 19.45 && t < 19.85) return { level: 0.03, emergencyRed: 0.0 };
  if (t >= 19.85) {
    // estrobo rojo de emergencia al congelar
    const pulse = 0.65 + 0.35 * Math.sin(t * 28);
    return { level: 0.28, emergencyRed: pulse };
  }
  // zumbido fluorescente con microparpadeos
  const f1 = Math.sin(t * 37) * Math.sin(t * 13);
  let level = f1 > 0.72 ? 0.25 : 0.85 + 0.15 * Math.sin(t * 6.5);
  if (t > 5.4 && t < 5.75) level = 0.12;
  if (t > 14.9 && t < 15.15) level = 0.18;
  return { level, emergencyRed: 0.0 };
}

// pasillo segmentado cada 2 m (evita clipping de plano cercano en el rasterizador)
function buildCorridor(light, t) {
  const tr = [];
  const L = light.level, R = light.emergencyRed;
  const tint = c => [
    clamp(c[0] * (0.20 + 0.85 * L) + R * 130, 0, 255),
    clamp(c[1] * (0.18 + 0.82 * L) + R * 12, 0, 255),
    clamp(c[2] * (0.24 + 0.80 * L) + R * 18, 0, 255),
  ];

  for (let z = -19; z <= 9; z += 2) {
    const checker = ((Math.round((z + 20) / 2)) % 2 === 0);
    // suelo ajedrezado sucio
    addBox(tr, -1.2, -0.05, z, 2.4, 0.1, 1.98, tint(checker ? [62, 68, 72] : [42, 46, 52]));
    addBox(tr, 1.2, -0.05, z, 2.4, 0.1, 1.98, tint(checker ? [42, 46, 52] : [62, 68, 72]));
    // techo + paredes laterales
    addBox(tr, 0, 3.65, z, 5.0, 0.18, 1.98, tint([36, 40, 48]));
    addBox(tr, -2.55, 1.8, z, 0.22, 3.6, 1.98, tint([66, 74, 80]));
    addBox(tr, 2.55, 1.8, z, 0.22, 3.6, 1.98, tint([66, 74, 80]));
    // zócalo oscuro inferior
    addBox(tr, -2.40, 0.45, z, 0.08, 0.9, 1.96, tint([38, 42, 48]));
    addBox(tr, 2.40, 0.45, z, 0.08, 0.9, 1.96, tint([38, 42, 48]));
  }
  // pilastras y tubos fluorescentes cada 4 m
  for (let z = -16; z <= 8; z += 4) {
    addBox(tr, -2.30, 1.8, z, 0.34, 3.6, 0.38, tint([54, 58, 66]));
    addBox(tr, 2.30, 1.8, z, 0.34, 3.6, 0.38, tint([54, 58, 66]));
    addBox(tr, 0, 3.45, z, 4.6, 0.22, 0.32, tint([44, 48, 56]));
    // lámpara fluorescente del techo
    const lampOn = L > 0.35;
    const lampCol = R > 0.2 ? [255, 58, 62] : (lampOn ? [216, 244, 224] : [36, 44, 42]);
    addBox(tr, 0, 3.30, z, 1.5, 0.09, 0.18, lampCol);
  }

  // pared final del pasillo (z = -20.2) con dos salidas: A (izquierda) y B (derecha)
  addBox(tr, 0, 1.8, -20.2, 5.2, 3.8, 0.3, tint([50, 56, 64]));
  // columna central entre las dos puertas
  addBox(tr, 0, 1.6, -19.85, 0.55, 3.2, 0.4, tint([44, 48, 54]));

  // PUERTA A (izquierda x=-1.28): marco + puerta entreabierta + luz ámbar interior + arañazos
  addBox(tr, -1.28, 1.35, -19.95, 1.48, 2.7, 0.22, tint([96, 74, 52]));
  // rendija iluminada en ámbar cálido (no depende tanto del apagón)
  addBox(tr, -0.92, 1.32, -19.92, 0.42, 2.48, 0.14, [255, 182, 74]);
  // hoja entreabierta pivotada
  addBox(tr, -1.52, 1.32, -19.65, 0.92, 2.48, 0.12, tint([132, 92, 54]), p => {
    const dx = p[0] + 1.98;
    return [-1.98 + dx * 0.85, p[1], p[2] + dx * 0.45];
  });
  // señal superior A
  addBox(tr, -1.28, 2.95, -19.8, 0.72, 0.28, 0.12, AMBER);
  // reflejo cálido en suelo ante puerta A
  addBox(tr, -1.1, 0.02, -18.8, 0.9, 0.03, 1.8, [168, 108, 42]);

  // PUERTA B (derecha x=+1.28): acero pesado + neón teal + escalera descendente oscura
  addBox(tr, 1.28, 1.35, -19.95, 1.48, 2.7, 0.22, tint([70, 88, 98]));
  // hueco oscuro con escalones bajando
  addBox(tr, 1.28, 1.32, -19.92, 1.18, 2.48, 0.14, [10, 18, 24]);
  for (let s = 0; s < 4; s++) {
    addBox(tr, 1.28, 0.18 + s * 0.22, -19.8 + s * 0.16, 1.0, 0.14, 0.26, tint([60, 84, 96]));
  }
  // señal superior B (teal frío)
  addBox(tr, 1.28, 2.95, -19.8, 0.72, 0.28, 0.12, TEAL);
  // barra metálica rota en el suelo delante de B
  addBox(tr, 1.28, 0.06, -18.7, 0.85, 0.08, 0.16, [118, 210, 222]);

  return tr;
}

// ---------- entidad 3D en la oscuridad ----------
function entityState(t) {
  // devuelve { visible, z, x, armUp }
  if (t < 5.5) return { visible: false, z: -15, x: 0, armUp: 0 };
  if (t < 8.4) return { visible: true, z: -14.5, x: 0, armUp: 0.05 };
  if (t < 10.0) return { visible: true, z: -9.5, x: 0, armUp: 0.3 };
  if (t < 11.7) return { visible: true, z: -5.5, x: 0, armUp: 0.55 };
  if (t < 19.55) return { visible: false, z: -17, x: 0, armUp: 0 };
  // t >= 19.55: se lanza frente a las puertas (entre z=-17.2 y -15.0)
  const u = clamp((t - 19.55) / (FREEZE_T - 19.55), 0, 1);
  return { visible: true, z: lerp(-17.4, -15.1, easeInOut(u)), x: 0, armUp: 0.85 };
}

function addEntity(tr, R, t) {
  const es = entityState(t);
  if (!es.visible) return;
  const z = es.z;
  const sway = es.x + Math.sin(t * 7.5) * 0.07;
  const tilt = 0.22 * Math.sin(t * 1.9);
  const dark = [14, 12, 18];
  const limb = [22, 20, 28];

  const stride = t > 19.55 ? Math.sin(t * 24) * 0.40 : 0.10;
  addBox(tr, sway - 0.22, 0.72, z + stride * 0.28, 0.18, 1.44, 0.18, limb);
  addBox(tr, sway + 0.22, 0.72, z - stride * 0.28, 0.18, 1.44, 0.18, limb);
  addBox(tr, sway, 1.85, z, 0.62, 0.96, 0.32, dark);
  addBox(tr, sway - 0.44, 1.65 + es.armUp * 0.42, z + es.armUp * 0.35, 0.14, 1.05, 0.14, limb);
  addBox(tr, sway + 0.44, 1.65 + es.armUp * 0.42, z + es.armUp * 0.35, 0.14, 1.05, 0.14, limb);
  addBox(tr, sway + tilt * 0.25, 2.52, z, 0.36, 0.44, 0.34, dark);

  // ojos rojos brillantes mirando hacia la cámara (+z)
  const eyeZ = z + 0.20;
  R.billboard(sway + tilt * 0.25 - 0.08, 2.56, eyeZ, 0.055, 255, 62, 62);
  R.billboard(sway + tilt * 0.25 + 0.08, 2.56, eyeZ, 0.055, 255, 62, 62);
}

// ---------- cámara POV en primera persona ----------
function cameraFor(t) {
  const bobY = 1.62 + Math.sin(t * 5.2) * 0.035;
  const bobX = Math.cos(t * 2.6) * 0.04;
  if (t < 6.0) {
    const p = easeInOut(t / 6.0);
    const z = lerp(6.0, -0.5, p);
    return { eye: [bobX, bobY, z], center: [0, 1.55, z - 10], fov: 1.08 };
  }
  if (t < 11.7) {
    const z = -0.5;
    const micro = Math.sin(t * 11) * 0.025;
    return { eye: [micro, 1.64, z], center: [0, 1.72, z - 10], fov: 1.0 - 0.06 * clamp((t - 6.0) / 5.5, 0, 1) };
  }
  if (t < 19.45) {
    const q = (t - 11.7) / 7.75;
    const z = lerp(-0.5, -12.4, easeInOut(q));
    let lookX = 0;
    if (t > 13.8 && t < 16.5) lookX = -0.95 * Math.sin(clamp((t - 13.8) / 2.7, 0, 1) * Math.PI);
    else if (t >= 16.5 && t < 19.2) lookX = 0.95 * Math.sin(clamp((t - 16.5) / 2.7, 0, 1) * Math.PI);
    return { eye: [bobX * 1.4, bobY, z], center: [lookX, 1.48, -20.0], fov: 1.06 };
  }
  const z = -12.4;
  const u = clamp((t - 19.85) / (FREEZE_T - 19.85), 0, 1);
  return { eye: [0, 1.66, z], center: [0, 1.92, -16.8], fov: 1.10 - 0.06 * u };
}

// ---------- render ----------
const GRAIN = (() => {
  const rng = mulberry32(9911), tabs = [];
  for (let k = 0; k < 4; k++) { const a = new Uint8Array(W * H); for (let i = 0; i < a.length; i++) a[i] = rng() * 14; tabs.push(a); }
  return tabs;
})();
const VIGN = (() => {
  const m = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const dx = (x - W / 2) / (W / 2), dy = (y - H / 2) / (H / 2);
    m[y * W + x] = 1 - 0.44 * Math.pow(Math.min(1, Math.hypot(dx, dy) / 1.08), 1.9);
  }
  return m;
})();

// colorea solo la letra de opción aislada ('A' o 'B' al final o rodeada de espacios/signos)
function colorizeOption(text) {
  const o = {};
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch !== 'A' && ch !== 'B') continue;
    const prev = i > 0 ? text[i - 1] : ' ';
    const next = i < text.length - 1 ? text[i + 1] : ' ';
    if (!/[A-ZÁÉÍÓÚÑ]/.test(prev) && !/[A-ZÁÉÍÓÚÑ]/.test(next)) {
      o[i] = ch === 'A' ? AMBER : TEAL;
    }
  }
  return o;
}

function arrow(cv, cx, y, s, col) {
  for (const dy of [0, s * 1.5]) {
    for (let i = 0; i < s * 2; i++) cv.fillRect(cx - i, y + dy + i, 2 * i + 1, s, col[0], col[1], col[2]);
  }
}

function overlays(cv, t, frameIdx) {
  if (t >= 0.2 && t < 5.4) {
    const pop = easeOutBack((t - 0.2) / 0.4);
    const s = Math.max(1, Math.round(2 * pop));
    cv.drawText(PLAN.titulo_gancho, W / 2, 34, s, CREAM, 2);
    if (t >= 1.2) cv.drawText(PLAN.subtitulo, W / 2, 64, 2, RED, 2);
  }
  if (t >= 6.0 && t < 11.7 && lightState(t).level > 0.3) {
    cv.drawText(PLAN.alerta_luz, W / 2, 46, 2, RED, 2);
  }
  if (t >= 12.6 && t < 19.45) {
    cv.circle(28, 48, 14, 10, 8, 14);
    cv.circle(28, 48, 12, AMBER[0], AMBER[1], AMBER[2]);
    cv.drawText('A', 28, 41, 2, [16, 12, 8]);
    cv.drawText(PLAN.etiqueta_a, 50, 41, 2, AMBER, 2, [10, 8, 14], null, 'l');

    cv.circle(214, 48, 14, 10, 8, 14);
    cv.circle(214, 48, 12, TEAL[0], TEAL[1], TEAL[2]);
    cv.drawText('B', 214, 41, 2, [16, 12, 8]);
    cv.drawText(PLAN.etiqueta_b, 236, 41, 2, TEAL, 2, [10, 8, 14], null, 'l');
  }
  if (t >= IMPACT_T && t < FREEZE_T) {
    cv.drawText(PLAN.banner_sustos, W / 2 + (frameIdx % 2 ? 3 : -3), 90, 5, RED, 3, [255, 255, 255]);
  }
  if (t >= FREEZE_T && t < CTA_T) {
    const ft = t - FREEZE_T;
    cv.fillRect(0, 270, W, 170, 10, 4, 10, 0.65 * clamp(ft / 0.2, 0, 1));
    if (ft > 0.12) {
      const s = Math.max(1, Math.round(6 * easeOutBack((ft - 0.12) / 0.35)));
      cv.drawText(PLAN.pregunta_freeze, W / 2, 294, s, CREAM, 3, [10, 6, 12], colorizeOption(PLAN.pregunta_freeze));
    }
    if (ft > 0.45) cv.drawText(PLAN.linea_freeze, W / 2, 392, 2, WHITE, 2);
  }
  if (t >= CTA_T) {
    const ct = t - CTA_T;
    cv.gradBg([10, 6, 18], [18, 8, 22], [24, 8, 18], 0.68);
    const rng = mulberry32(404);
    for (let i = 0; i < 18; i++) {
      const x = rng() * W, y0 = rng() * H, s = 1 + rng() * 1.8;
      const y = (y0 - ct * (7 + rng() * 11)) % H;
      cv.fillRect(x, y < 0 ? y + H : y, s, s, 232, 84, 72, 0.28);
    }
    const bob = Math.sin(ct * 1.6) * 2;
    cv.fillRect(28, 152 + bob, W - 56, 356, 12, 8, 20, 0.94);
    cv.fillRect(28, 152 + bob, W - 56, 4, RED[0], RED[1], RED[2]);
    cv.fillRect(28, 504 + bob, W - 56, 4, RED[0], RED[1], RED[2]);
    cv.fillRect(28, 156 + bob, 4, 348, RED[0], RED[1], RED[2]);
    cv.fillRect(W - 32, 156 + bob, 4, 348, RED[0], RED[1], RED[2]);
    const pop = d => easeOutBack(clamp((ct - d) / 0.35, 0, 1));
    if (ct > 0.1) cv.drawText(PLAN.etiqueta_tarjeta, W / 2, 182 + bob, 1.5, RED, 1);
    if (ct > 0.22) cv.drawText(PLAN.pregunta_tarjeta_a, W / 2, 220 + bob, Math.round(4 * pop(0.22)), CREAM, 2, [10, 8, 14], colorizeOption(PLAN.pregunta_tarjeta_a));
    if (ct > 0.36) cv.drawText(PLAN.pregunta_tarjeta_b, W / 2, 266 + bob, Math.round(4 * pop(0.36)), CREAM, 2, [10, 8, 14], colorizeOption(PLAN.pregunta_tarjeta_b));
    if (ct > 0.5) cv.fillRect(105, 318 + bob, W - 210, 2, RED[0], RED[1], RED[2], 0.85);
    if (ct > 0.55) cv.drawText(PLAN.cta_comenta, W / 2, 340 + bob, Math.round(2 * pop(0.55)), WHITE, 2);
    if (ct > 0.78) arrow(cv, W / 2, 378 + bob, 5, AMBER);
    if (ct > 1.0 && PLAN.cta_lineas[0]) cv.drawText(PLAN.cta_lineas[0], W / 2, 444 + bob, 1.5, [215, 200, 190], 1);
    if (ct > 1.2 && PLAN.cta_lineas[1]) cv.drawText(PLAN.cta_lineas[1], W / 2, 470 + bob, 1.5, [160, 145, 140], 1);
  }
}

function frameStats(cv) {
  const d = cv.d, n = W * H;
  let sum = 0, sum2 = 0, red = 0, cream = 0, amber = 0, teal = 0;
  for (let i = 0; i < n; i++) {
    const j = i * 4, r = d[j], g = d[j + 1], b = d[j + 2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sum += l; sum2 += l * l;
    if (r > 135 && g < 90 && b < 95) red++;
    if (r > 125 && r >= g && g >= b && r - b > 45) amber++;
    if (b > 125 && b >= g && g >= r && b - r > 55) teal++;
    if (r > 145 && g > 135 && b > 105 && r >= g && g >= b && r - b > 15 && r - b < 90) cream++;
  }
  const mean = sum / n;
  return { mean, std: Math.sqrt(Math.max(0, sum2 / n - mean * mean)), red, cream, amber, teal };
}

function renderFrame(i, outDir) {
  const save = outDir !== null;
  const t = (i + 0.5) / FPS;
  const cv = new Canvas(W, H);

  if (t < CTA_T) {
    const tSim = Math.min(t, FREEZE_T);
    const L = lightState(tSim);
    const R = new Render(W, H);
    R.cam(cameraFor(tSim).eye, cameraFor(tSim).center, cameraFor(tSim).fov);
    R.sun = [0.15, -0.85, 0.5];
    R.hor = [Math.round(8 + L.emergencyRed * 50), Math.round(7 + L.level * 10), Math.round(14 + L.level * 14)];
    R.fogNear = 4.0; R.fogFar = 22.0; R.fogMax = 0.92;
    R.gradBg([6, 5, 12], [12, 9, 18], R.hor);

    const tris = buildCorridor(L, tSim);
    const lookingAtEntity = (tSim >= 5.5 && tSim < 11.7) || tSim >= 19.5;
    addEntity(tris, R, tSim);
    R.mesh(tris);

    // vibración de cámara en susto/apagón
    let ox = 0, oy = 0;
    if (t >= IMPACT_T && t < FREEZE_T + 0.6) {
      const rng = mulberry32(i * 6173 + 7);
      const amp = 4.5 * Math.exp(-3.0 * Math.max(0, t - IMPACT_T));
      ox = Math.round((rng() - 0.5) * 2 * amp);
      oy = Math.round((rng() - 0.5) * 2 * amp);
    }
    R.blitInto(cv, 0, clamp(ox, 0, 4), oy);

    if (t >= FREEZE_T) {
      const zoom = 1 + 0.14 * easeInOut((t - FREEZE_T) / (CTA_T - FREEZE_T));
      cv.blitZoom(zoom, W / 2, H / 2);
      const fl = 0.72 * Math.exp(-7 * (t - FREEZE_T));
      if (fl > 0.01) cv.fillRect(0, 0, W, H, 255, 220, 220, fl);
    }
    if (lookingAtEntity && L.level < 0.1 && t < IMPACT_T) {
      // refuerzo tenue de oscuridad
      cv.fillRect(0, 0, W, H, 4, 3, 8, 0.25);
    }
    overlays(cv, t, i);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN);
  } else {
    overlays(cv, t, i);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN);
  }

  if (save) cv.savePNG(path.join(outDir, 'f' + String(i).padStart(5, '0') + '.png'));
  return { i, t, stats: frameStats(cv) };
}

function parseArgs(argv) {
  const out = { mode: 'all', outDir: '/tmp/ctv_ep03/frames' };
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
    fs.mkdirSync('/tmp/ctv_ep03/prev', { recursive: true });
    const t0 = Date.now();
    for (const idx of a.only) renderFrame(idx, '/tmp/ctv_ep03/prev');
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
else module.exports = { renderFrame, validatePlan, PLAN, N, FPS, W, H, CTA_T, FREEZE_T, IMPACT_T, AMBER, TEAL, CREAM, WHITE, RED, frameStats };
