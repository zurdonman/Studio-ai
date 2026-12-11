'use strict';
// main.js — Episodio 04 (2:00 / 120.0s): «LA ESTACIÓN CERO»
// Thriller/Terror subterráneo multi-escena en 432x768 @ 24fps (2880 frames) usando:
//  - lib-clipping.js (recorte near-plane Sutherland-Hodgman real)
//  - 5 escenarios 3D distintos + 32 cortes dinámicos (<= 4.5s cada uno)
//  - Diálogo en español a 2 voces (Marta + Lucas) con subtítulos karaoke palabra a palabra
//  - Oráculo de escena 3D (oracle.js) para verificar visibilidad, colisiones, cortes y tarjeta A/B

const fs = require('fs');
const path = require('path');
const os = require('os');
const cp = require('child_process');
const { mulberry32, clamp, lerp, easeInOut, easeOutBack, Canvas, Render, textoRepresentable } = require('../lib-clipping.js');
const oracle = require('../oracle.js');

const IMPACT_T = 106.5;
function validatePlan(p) {
  const err = m => { throw new Error('PLAN INVALIDO: ' + m); };
  for (const k of ['episodio', 'tema', 'titulo_gancho', 'subtitulo', 'cam_tag', 'alerta_cam', 'alerta_vagon',
    'alerta_sub', 'etiqueta_a', 'etiqueta_b', 'banner_climax', 'pregunta_freeze', 'linea_freeze',
    'etiqueta_tarjeta', 'pregunta_tarjeta', 'opcion_a_texto', 'opcion_b_texto', 'cta_comenta', 'cta_lineas']) {
    if (p[k] === undefined) err('falta ' + k);
  }
  const textos = [p.titulo_gancho, p.subtitulo, p.cam_tag, p.alerta_cam, p.alerta_vagon, p.alerta_sub,
    p.etiqueta_a, p.etiqueta_b, p.banner_climax, p.pregunta_freeze, p.linea_freeze, p.etiqueta_tarjeta,
    p.pregunta_tarjeta, p.opcion_a_texto, p.opcion_b_texto, p.cta_comenta].concat(p.cta_lineas);
  for (const t of textos) {
    if (typeof t !== 'string' || !t.length) err('texto vacío');
    if (!textoRepresentable(t)) err('sin glifo 5x7: "' + t + '"');
  }
  const T = p.tiempos, S = p.salida;
  if (Math.abs(T.impacto - IMPACT_T) > 1e-9) err('tiempos.impacto debe ser ' + IMPACT_T);
  if (T.freeze <= T.impacto || T.cta <= T.freeze || T.duracion <= T.cta) err('orden tiempos inválido');
  if (S.fps !== 24 || S.ancho !== 432 || S.alto !== 768) err('esperado 432x768@24');
  return p;
}

const PLAN = validatePlan(require('./plan.json'));
const FPS = PLAN.salida.fps, DUR = PLAN.tiempos.duracion, N = Math.round(FPS * DUR);
const W = PLAN.salida.ancho, H = PLAN.salida.alto;
const FREEZE_T = PLAN.tiempos.freeze, CTA_T = PLAN.tiempos.cta;
const AMBER = PLAN.colores.opcion_a, TEAL = PLAN.colores.opcion_b, CREAM = PLAN.colores.crema, WHITE = PLAN.colores.blanco, RED = PLAN.colores.rojo;

// ---------- tabla de cortes (todos <= 4.5s salvo tarjeta final) ----------
const CUTS = [
  // Acto 1: Bajada al Andén Cero + Sala de Control + primeros pasos (0..27.5s)
  { id: 'hook_bajada',    t0: 0.0,   t1: 4.0,   scene: 'anden',       mode: 'pov_stairs',   fov: 1.08 },
  { id: 'anden_walk1',    t0: 4.0,   t1: 8.2,   scene: 'anden',       mode: 'pov_walk1',    fov: 1.06 },
  { id: 'anden_wide',     t0: 8.2,   t1: 9.8,   scene: 'anden',       mode: 'wide_vagon',   fov: 1.02 },
  { id: 'ctrl_intro',     t0: 9.8,   t1: 14.0,  scene: 'control',     mode: 'desk_wide',    fov: 0.98 },
  { id: 'ctrl_radar',     t0: 14.0,  t1: 17.8,  scene: 'control',     mode: 'desk_radar',   fov: 0.92 },
  { id: 'anden_vagon1',   t0: 17.8,  t1: 22.0,  scene: 'anden',       mode: 'pov_to_train', fov: 1.05 },
  { id: 'anden_vagon2',   t0: 22.0,  t1: 26.2,  scene: 'anden',       mode: 'pov_listen',   fov: 1.00 },
  { id: 'anden_pasos',    t0: 26.2,  t1: 28.0,  scene: 'anden',       mode: 'low_rails',    fov: 0.95 },

  // Acto 2: CÁM 02 detecta a la entidad + huida hacia el vagón (28.0..45.0s)
  { id: 'cam02_reveal',   t0: 28.0,  t1: 32.2,  scene: 'cam02',       mode: 'cam_top',      fov: 1.04 },
  { id: 'ctrl_panic',     t0: 32.2,  t1: 35.8,  scene: 'control',     mode: 'desk_alert',   fov: 0.92 },
  { id: 'cam02_closer',   t0: 35.8,  t1: 39.2,  scene: 'cam02',       mode: 'cam_zoom',     fov: 0.94 },
  { id: 'anden_sprint1',  t0: 39.2,  t1: 42.2,  scene: 'anden',       mode: 'pov_sprint',   fov: 1.12 },
  { id: 'anden_door',     t0: 42.2,  t1: 45.0,  scene: 'anden',       mode: 'pov_enter_car',fov: 1.10 },

  // Acto 3: Interior del Vagón + golpes en cristal + apagón + túnel (45.0..75.5s)
  { id: 'vagon_lock',     t0: 45.0,  t1: 49.0,  scene: 'vagon',       mode: 'car_lookback', fov: 1.04 },
  { id: 'vagon_flicker',  t0: 49.0,  t1: 52.8,  scene: 'vagon',       mode: 'car_aisle',    fov: 1.06 },
  { id: 'vagon_window',   t0: 52.8,  t1: 56.8,  scene: 'vagon',       mode: 'car_window',   fov: 0.96 },
  { id: 'ctrl_blackout',  t0: 56.8,  t1: 60.8,  scene: 'control',     mode: 'desk_red',     fov: 0.95 },
  { id: 'vagon_run',      t0: 60.8,  t1: 64.8,  scene: 'vagon',       mode: 'car_sprint',   fov: 1.12 },
  { id: 'vagon_exit',     t0: 64.8,  t1: 68.0,  scene: 'vagon',       mode: 'car_end_door', fov: 1.08 },
  { id: 'tunel_run1',     t0: 68.0,  t1: 71.8,  scene: 'tunel',       mode: 'tun_sprint',   fov: 1.12 },
  { id: 'tunel_look',     t0: 71.8,  t1: 75.5,  scene: 'tunel',       mode: 'tun_glance',   fov: 1.08 },

  // Acto 4: La Subestación Subterránea — Opción A vs Opción B (75.5..98.2s)
  { id: 'sub_enter',      t0: 75.5,  t1: 79.5,  scene: 'subestacion', mode: 'sub_wide',     fov: 1.06 },
  { id: 'sub_panA',       t0: 79.5,  t1: 83.5,  scene: 'subestacion', mode: 'sub_lookA',    fov: 0.98 },
  { id: 'ctrl_timer',     t0: 83.5,  t1: 86.8,  scene: 'control',     mode: 'desk_timer',   fov: 0.92 },
  { id: 'sub_detailA',    t0: 86.8,  t1: 90.6,  scene: 'subestacion', mode: 'sub_closeA',   fov: 0.96 },
  { id: 'sub_detailB',    t0: 90.6,  t1: 94.6,  scene: 'subestacion', mode: 'sub_closeB',   fov: 0.96 },
  { id: 'sub_silence',    t0: 94.6,  t1: 98.2,  scene: 'subestacion', mode: 'sub_grate',    fov: 1.02 },

  // Acto 5: Clímax + Blackout + Freeze + Tarjeta A/B (98.2..120.0s)
  { id: 'sub_breach',     t0: 98.2,  t1: 102.2, scene: 'subestacion', mode: 'sub_breach',   fov: 1.08 },
  { id: 'sub_chase',      t0: 102.2, t1: 105.0, scene: 'subestacion', mode: 'sub_advance',  fov: 1.06 },
  { id: 'sub_blackout',   t0: 105.0, t1: 107.2, scene: 'subestacion', mode: 'sub_lunge',    fov: 1.12 },
  { id: 'sub_freeze',     t0: 107.2, t1: 111.5, scene: 'subestacion', mode: 'sub_freeze',   fov: 1.02 },
  { id: 'cta_card',       t0: 111.5, t1: 120.0, scene: 'cta',         mode: 'cta',          fov: 1.00 },
];

// ---------- diálogos sincronizados con los WAV medidos (@1.08x) ----------
const DIALOGUES = [
  { id: 'd01', speaker: 'MARTA', t0: 1.00,  t1: 7.78,  text: 'Lucas, ya estoy en el andén cero. Este túnel lleva sellado desde 1998 y hace un frío que corta.' },
  { id: 'd02', speaker: 'LUCAS', t0: 9.20,  t1: 17.08, text: 'Te recibo, Marta. Quédate bajo la luz de la escalera. Algo acaba de activar los sensores en la vía dos.' },
  { id: 'd03', speaker: 'MARTA', t0: 18.60, t1: 25.52, text: '¿Peso en la vía? Si aquí no hay ningún tren en marcha, solo un vagón oxidado. Espera, oigo pasos.' },
  { id: 'd04', speaker: 'LUCAS', t0: 27.80, t1: 35.83, text: '¡Marta, no te gires! Te veo en la cámara dos. Hay una silueta altísima detrás de ti. ¡Corre al vagón!' },
  { id: 'd05', speaker: 'MARTA', t0: 45.20, t1: 51.93, text: '¡Maldita sea, cerré la puerta del vagón! Lucas, las luces parpadean... y algo golpea el cristal.' },
  { id: 'd06', speaker: 'LUCAS', t0: 57.20, t1: 66.21, text: 'Se cayó la red del sector norte. ¡Sal por la puerta trasera y cruza al túnel de la subestación!' },
  { id: 'd07', speaker: 'MARTA', t0: 75.80, t1: 82.31, text: '¡Llegué a la subestación! Hay una caja eléctrica activa a la izquierda y una escotilla abierta.' },
  { id: 'd08', speaker: 'LUCAS', t0: 83.80, t1: 94.23, text: 'Escúchame rápido. Opción A, restaura la luz y ciégalo, pero hará ruido. Opción B, baja al túnel.' },
  { id: 'd09', speaker: 'MARTA', t0: 98.50, t1: 104.30, text: '¡Lucas, ha reventado la reja del túnel! ¡Está aquí delante! ¡Dime qué hago, A o B, rápido!' },
  { id: 'd10', speaker: 'LUCAS', t0: 107.60, t1: 118.99, text: '¡No hay tiempo! Comenta A si quieres que dé la luz o B si baja al túnel. El más votado decide el capítulo dos.' },
];

// ---------- chunks de subtítulos (<= 21 chars por línea, <= 2 líneas por bloque) ----------
function wrapLines(words, maxCh = 20) {
  const lines = [];
  let cur = '';
  for (const w of words) {
    const test = cur ? cur + ' ' + w : w;
    if (test.length <= maxCh) cur = test;
    else { if (cur) lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  return lines;
}

const SUB_CHUNKS = (() => {
  const chunks = [];
  for (const d of DIALOGUES) {
    const words = d.text.split(/\s+/);
    const totalLen = words.reduce((a, w) => a + w.length + 1, 0);
    // agrupar en bloques de hasta 2 líneas (~38 chars)
    const allLines = wrapLines(words, 20);
    const blocks = [];
    for (let i = 0; i < allLines.length; i += 2) blocks.push(allLines.slice(i, i + 2));
    let curT = d.t0;
    const span = d.t1 - d.t0;
    for (const blk of blocks) {
      const blkWords = blk.join(' ').split(/\s+/);
      const blkLen = blkWords.reduce((a, w) => a + w.length + 1, 0);
      const blkDur = span * (blkLen / totalLen);
      // tiempos por palabra dentro del bloque (proporcional a longitud, fórmula 0.42s media)
      const wTimes = [];
      let wt = curT;
      for (const w of blkWords) {
        const wd = blkDur * ((w.length + 1) / blkLen);
        wTimes.push({ word: w, t0: wt, t1: wt + wd });
        wt += wd;
      }
      chunks.push({ speaker: d.speaker, t0: curT, t1: curT + blkDur, lines: blk, wTimes });
      curT += blkDur;
    }
  }
  return chunks;
})();

function activeCut(t) {
  for (const c of CUTS) if (t >= c.t0 && t < c.t1) return c;
  return CUTS[CUTS.length - 1];
}

// ---------- helpers de geometría 3D ----------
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
  const c = i => [
    clamp(col[0] * (0.92 + 0.12 * ((i * 2654435761) % 1000) / 1000), 0, 255),
    clamp(col[1] * (0.94 + 0.10 * ((i * 1597334677) % 1000) / 1000), 0, 255),
    col[2],
  ];
  pushQuad(t, P(-1, 1, -1), P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), c(1));
  pushQuad(t, P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), c(2));
  pushQuad(t, P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), c(3));
  pushQuad(t, P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), c(4));
  pushQuad(t, P(1, -1, -1), P(1, -1, 1), P(1, 1, 1), P(1, 1, -1), c(5));
  pushQuad(t, P(-1, -1, 1), P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), c(6));
}

function addEntityMesh(tr, R, x, z, yaw, t, eyesOnly, scale = 1.0) {
  const rot = p => {
    const dx = p[0] - x, dz = p[2] - z;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    return [x + dx * c - dz * s, p[1], z + dx * s + dz * c];
  };
  const tilt = 0.18 * Math.sin(t * 2.1);
  if (!eyesOnly) {
    const dark = [14, 14, 20], limb = [22, 22, 30];
    const stride = Math.sin(t * 16) * 0.18;
    addBox(tr, x - 0.22 * scale, 0.8 * scale, z + stride * 0.2, 0.18 * scale, 1.6 * scale, 0.18 * scale, limb, rot);
    addBox(tr, x + 0.22 * scale, 0.8 * scale, z - stride * 0.2, 0.18 * scale, 1.6 * scale, 0.18 * scale, limb, rot);
    addBox(tr, x, 2.05 * scale, z, 0.60 * scale, 1.05 * scale, 0.30 * scale, dark, rot);
    addBox(tr, x - 0.42 * scale, 1.80 * scale, z + 0.15 * scale, 0.13 * scale, 1.25 * scale, 0.13 * scale, limb, rot);
    addBox(tr, x + 0.42 * scale, 1.80 * scale, z + 0.15 * scale, 0.13 * scale, 1.25 * scale, 0.13 * scale, limb, rot);
    addBox(tr, x + tilt * 0.18, 2.75 * scale, z, 0.34 * scale, 0.44 * scale, 0.32 * scale, dark, rot);
  }
  // ojos emisivos blancos/ámbar cálidos
  const e1 = rot([x + tilt * 0.18 - 0.08 * scale, 2.78 * scale, z + 0.19 * scale]);
  const e2 = rot([x + tilt * 0.18 + 0.08 * scale, 2.78 * scale, z + 0.19 * scale]);
  R.billboard(e1[0], e1[1], e1[2], 0.052 * scale, 255, 225, 165);
  R.billboard(e2[0], e2[1], e2[2], 0.052 * scale, 255, 225, 165);
  return { min: [x - 0.55 * scale, 0, z - 0.35 * scale], max: [x + 0.55 * scale, 3.0 * scale, z + 0.35 * scale] };
}

function addMartaSilhouette(tr, x, z, facingYaw) {
  const rot = p => {
    const dx = p[0] - x, dz = p[2] - z;
    const c = Math.cos(facingYaw), s = Math.sin(facingYaw);
    return [x + dx * c - dz * s, p[1], z + dx * s + dz * c];
  };
  addBox(tr, x - 0.14, 0.46, z, 0.15, 0.92, 0.15, [48, 56, 72], rot);
  addBox(tr, x + 0.14, 0.46, z, 0.15, 0.92, 0.15, [48, 56, 72], rot);
  addBox(tr, x, 1.25, z, 0.46, 0.72, 0.24, [185, 128, 52], rot); // chaleco reflectante ámbar
  addBox(tr, x, 1.76, z, 0.25, 0.28, 0.25, [205, 170, 145], rot);
  addBox(tr, x, 1.90, z, 0.28, 0.12, 0.28, [220, 195, 70], rot); // casco técnico
}

// ---------- constructores de las 5 escenas 3D ----------
function buildAnden(R, t, cut) {
  const tr = [];
  const flk = Math.sin(t * 29) * Math.sin(t * 11) > 0.75 ? 0.35 : 0.95;
  // andén izquierdo (x=-4..+1), foso de vías (x=+1..+5.5), pared derecha (x=+5.8)
  addBox(tr, -1.5, -0.05, -14, 5.2, 0.1, 36, [68, 76, 82]); // suelo andén
  addBox(tr, 0.95, 0.02, -14, 0.26, 0.05, 36, [188, 152, 48]); // línea amarilla seguridad
  addBox(tr, 3.3, -0.65, -14, 4.6, 0.12, 36, [28, 32, 38]); // lecho de vías
  addBox(tr, 2.2, -0.54, -14, 0.12, 0.12, 36, [95, 102, 110]); // raíl 1
  addBox(tr, 4.2, -0.54, -14, 0.12, 0.12, 36, [95, 102, 110]); // raíl 2
  addBox(tr, -4.1, 2.1, -14, 0.25, 4.4, 36, [54, 62, 70]); // pared andén
  addBox(tr, 5.7, 2.1, -14, 0.25, 4.6, 36, [44, 50, 58]); // pared túnel
  addBox(tr, 0.8, 4.3, -14, 10.0, 0.22, 36, [36, 40, 48]); // techo

  for (let z = 0; z >= -28; z -= 5) {
    addBox(tr, -0.8, 2.1, z, 0.42, 4.2, 0.42, [64, 72, 82]); // columnas
    const lcol = (z === -15 && flk < 0.5) ? [48, 52, 54] : [188, 224, 212];
    addBox(tr, -1.5, 4.05, z, 1.4, 0.10, 0.20, lcol);
    addBox(tr, 3.2, -0.58, z * 0.5, 2.8, 0.08, 0.25, [52, 44, 38]); // traviesas
  }
  // cartel "ESTACIÓN CERO" (desplazado a z=-4.5 para no tapar los ojos en CÁM 02)
  addBox(tr, -1.5, 3.45, -4.5, 2.4, 0.50, 0.16, [24, 32, 42]);
  addBox(tr, -1.5, 3.45, -4.40, 2.2, 0.34, 0.04, [215, 165, 68]);

  // vagón abandonado detenido en vía 2 (x=+3.2, z=-18..-6)
  addBox(tr, 3.2, 1.05, -12.5, 2.5, 2.9, 11.5, [76, 84, 92]);
  addBox(tr, 3.2, 2.55, -12.5, 2.58, 0.22, 11.6, [56, 62, 68]);
  // puerta abierta del vagón hacia el andén (x=+1.9, z=-9.2)
  addBox(tr, 1.94, 0.95, -9.2, 0.12, 2.1, 1.35, [12, 14, 18]);
  addBox(tr, 1.92, 2.08, -9.2, 0.14, 0.14, 1.5, [220, 128, 48]);

  let entityBox = null;
  if (cut.scene === 'cam02') {
    addMartaSilhouette(tr, -1.1, -6.5, Math.PI);
    const ez = cut.mode === 'cam_zoom' ? -9.5 : -11.4;
    entityBox = addEntityMesh(tr, R, -1.2, ez, 0, t, false, 1.05);
  }
  R.mesh(tr);
  return { entityBox, colliders: [{ name: 'pared_izq', min: [-4.3, 0, -32], max: [-3.9, 4.5, 4] }] };
}

function buildControl(R, t, cut) {
  const tr = [];
  const isRed = cut.mode === 'desk_red' || cut.mode === 'desk_alert';
  // cabina pequeña
  addBox(tr, 0, -0.05, 0, 5.2, 0.1, 5.2, [44, 48, 56]);
  addBox(tr, 0, 2.85, 0, 5.2, 0.15, 5.2, [34, 38, 46]);
  addBox(tr, 0, 1.4, -2.5, 5.2, 2.8, 0.2, [50, 56, 66]);
  addBox(tr, -2.5, 1.4, 0, 0.2, 2.8, 5.2, [46, 52, 60]);
  addBox(tr, 2.5, 1.4, 0, 0.2, 2.8, 5.2, [46, 52, 60]);
  // mesa de control + consola
  addBox(tr, 0, 0.78, -1.4, 3.6, 0.14, 1.1, [68, 72, 78]);
  addBox(tr, 0, 0.92, -1.65, 3.2, 0.18, 0.55, [42, 46, 52]);
  // 3 monitores CRT
  const m1Col = isRed ? [220, 48, 54] : [82, 212, 165];
  const m2Col = isRed ? [240, 62, 58] : [235, 175, 72];
  addBox(tr, -1.05, 1.38, -1.75, 0.95, 0.72, 0.42, [34, 38, 44]);
  addBox(tr, -1.05, 1.38, -1.52, 0.80, 0.56, 0.04, m1Col);
  addBox(tr, 0.0, 1.42, -1.82, 1.05, 0.78, 0.42, [34, 38, 44]);
  addBox(tr, 0.0, 1.42, -1.59, 0.90, 0.62, 0.04, m2Col);
  addBox(tr, 1.05, 1.38, -1.75, 0.95, 0.72, 0.42, [34, 38, 44]);
  addBox(tr, 1.05, 1.38, -1.52, 0.80, 0.56, 0.04, [72, 185, 205]);
  // punto radar parpadeando en monitor central
  if (Math.sin(t * 7) > 0) R.billboard(0.12, 1.45, -1.55, 0.07, 255, 70, 70);
  // operador Lucas sentado de espaldas
  addBox(tr, 0.1, 0.95, -0.65, 0.56, 0.72, 0.30, [48, 62, 82]);
  addBox(tr, 0.1, 1.48, -0.65, 0.28, 0.32, 0.28, [170, 145, 130]);
  // baliza de alarma en techo
  const beacon = isRed && Math.sin(t * 14) > 0 ? [255, 60, 60] : [90, 35, 38];
  addBox(tr, 0, 2.68, -1.5, 0.34, 0.18, 0.34, beacon);

  R.mesh(tr);
  return { entityBox: null, colliders: [] };
}

function buildVagon(R, t, cut) {
  const tr = [];
  const flk = (t > 49.0 && t < 52.8 && Math.sin(t * 34) > 0.4) ? 0.22 : 0.92;
  const wallCol = [74 * flk + 22, 78 * flk + 18, 84 * flk + 22];
  // interior de vagón (x=-1.35..+1.35, z=2..-14)
  addBox(tr, 0, -0.05, -6, 2.7, 0.1, 16, [52, 56, 62]);
  addBox(tr, 0, 2.55, -6, 2.7, 0.14, 16, [44, 48, 56]);
  addBox(tr, -1.35, 1.25, -6, 0.16, 2.5, 16, wallCol);
  // lado derecho con ventanillas oscuras (hueco amplio y=1.0..1.95)
  for (let z = 1; z >= -13; z -= 2.5) {
    addBox(tr, 1.35, 0.48, z, 0.16, 0.96, 2.45, wallCol);
    addBox(tr, 1.35, 2.24, z, 0.16, 0.56, 2.45, wallCol);
    addBox(tr, 1.35, 1.48, z - 1.1, 0.18, 1.15, 0.32, wallCol);
    // asientos metálicos rotos + barras
    addBox(tr, -1.0, 0.45, z, 0.55, 0.14, 1.4, [96, 68, 48]);
    addBox(tr, 1.0, 0.45, z, 0.55, 0.14, 1.4, [96, 68, 48]);
    addBox(tr, -0.45, 1.25, z, 0.05, 2.4, 0.05, [155, 162, 170]);
    addBox(tr, 0.45, 1.25, z, 0.05, 2.4, 0.05, [155, 162, 170]);
    // luz roja emergencia techo
    addBox(tr, 0, 2.42, z, 0.65, 0.08, 0.14, flk < 0.4 ? [220, 48, 54] : [188, 215, 200]);
  }
  // puerta trasera abierta hacia túnel en z=-14
  addBox(tr, -0.95, 1.25, -14.0, 0.85, 2.5, 0.18, wallCol);
  addBox(tr, 0.95, 1.25, -14.0, 0.85, 2.5, 0.18, wallCol);
  addBox(tr, 0, 2.25, -14.0, 1.1, 0.5, 0.18, wallCol);

  let entityBox = null;
  if (cut.mode === 'car_window') {
    // entidad agachada justo fuera de la ventanilla derecha (yaw=+PI/2 -> ojos mirando hacia -x, dentro del vagón)
    entityBox = addEntityMesh(tr, R, 1.95, -4.5, Math.PI / 2, t, false, 0.58);
  } else if (cut.mode === 'car_lookback') {
    entityBox = addEntityMesh(tr, R, 0, -11.5, 0, t, true, 0.95);
  }
  R.mesh(tr);
  return { entityBox, colliders: [] };
}

function buildTunel(R, t, cut) {
  const tr = [];
  for (let z = 0; z >= -26; z -= 4) {
    addBox(tr, 0, -0.05, z, 3.6, 0.1, 4.0, [44, 48, 54]);
    addBox(tr, 0, 3.1, z, 3.6, 0.16, 4.0, [38, 42, 48]);
    addBox(tr, -1.85, 1.5, z, 0.2, 3.1, 4.0, [58, 62, 68]);
    addBox(tr, 1.85, 1.5, z, 0.2, 3.1, 4.0, [58, 62, 68]);
    addBox(tr, -1.65, 2.4, z, 0.12, 0.12, 4.0, [130, 86, 48]); // tubería lateral
    addBox(tr, 0, 2.95, z, 0.8, 0.08, 0.18, Math.sin(t * 20 + z) > 0 ? [225, 155, 68] : [55, 42, 34]);
  }
  let entityBox = null;
  if (cut.mode === 'tun_glance') {
    entityBox = addEntityMesh(tr, R, 0, -17.0, 0, t, false, 1.0);
  }
  R.mesh(tr);
  return { entityBox, colliders: [] };
}

function buildSubestacion(R, t, cut) {
  const tr = [];
  const isRed = t >= 98.2 && t < CTA_T;
  const strobe = isRed ? (0.55 + 0.45 * Math.sin(t * 24)) : 0.0;
  const tint = c => [
    clamp(c[0] * 0.9 + strobe * 145, 0, 255),
    clamp(c[1] * 0.9 + strobe * 14, 0, 255),
    clamp(c[2] * 0.95 + strobe * 20, 0, 255),
  ];
  // cámara industrial (x=-4..+4, z=2..-16)
  addBox(tr, 0, -0.05, -7, 8.2, 0.1, 18.5, tint([54, 60, 66]));
  addBox(tr, 0, 4.1, -7, 8.2, 0.18, 18.5, tint([42, 46, 54]));
  addBox(tr, -4.1, 2.0, -7, 0.22, 4.1, 18.5, tint([66, 72, 80]));
  addBox(tr, 4.1, 2.0, -7, 0.22, 4.1, 18.5, tint([66, 72, 80]));
  addBox(tr, 0, 2.0, -16.2, 8.2, 4.1, 0.25, tint([52, 58, 66]));

  // tuberías techo y transformadores traseros
  addBox(tr, -2.5, 3.6, -7, 0.26, 0.26, 18, tint([120, 96, 62]));
  addBox(tr, 2.5, 3.6, -7, 0.26, 0.26, 18, tint([76, 128, 136]));

  // REJA DEL TÚNEL AL FONDO (z = -15.6): intacta antes de 98.2, doblada/rota después
  const breach = clamp((t - 98.2) / 1.4, 0, 1);
  for (let bx = -1.1; bx <= 1.1; bx += 0.44) {
    const bend = breach * (bx < 0 ? -0.9 : 0.9);
    addBox(tr, bx + bend, 1.4, -15.6 + breach * 0.7, 0.10, 2.7, 0.10, tint([96, 102, 110]));
  }
  addBox(tr, 0, 2.85, -15.6, 2.8, 0.28, 0.2, tint([72, 78, 86]));

  // OPCIÓN A (izquierda x=-3.6, z=-9.5): CAJA ELÉCTRICA ÁMBAR + palanca roja
  addBox(tr, -3.75, 1.55, -9.5, 0.45, 1.35, 0.95, [86, 76, 54]);
  addBox(tr, -3.50, 1.95, -9.5, 0.08, 0.28, 0.62, AMBER); // piloto A brillante
  addBox(tr, -3.45, 1.42, -9.5, 0.16, 0.50, 0.12, [228, 58, 52]); // palanca roja
  addBox(tr, -3.2, 0.02, -9.5, 1.1, 0.03, 1.4, [180, 120, 44]); // reflejo ámbar en suelo

  // OPCIÓN B (derecha x=+2.2, z=-9.5): ESCOTILLA AL DESAGÜE TEAL + peldaños bajando
  addBox(tr, 2.2, 0.08, -9.5, 1.7, 0.16, 1.7, [58, 92, 102]);
  addBox(tr, 2.2, 0.10, -9.5, 1.32, 0.18, 1.32, [8, 16, 22]); // pozo oscuro
  addBox(tr, 2.2, 0.75, -10.25, 1.35, 1.35, 0.10, [68, 118, 128]); // tapa abierta
  addBox(tr, 2.2, 1.45, -10.20, 0.72, 0.24, 0.08, TEAL); // baliza B teal
  addBox(tr, 2.2, 0.05, -8.35, 1.2, 0.06, 0.18, TEAL); // borde luminoso suelo

  let entityBox = null;
  if (t >= 98.2) {
    // entidad irrumpiendo y avanzando hacia el centro
    let ez = -14.8;
    if (t >= 102.2 && t < 105.0) ez = lerp(-14.8, -11.2, easeInOut((t - 102.2) / 2.8));
    else if (t >= 105.0) ez = lerp(-11.2, -8.4, clamp((Math.min(t, FREEZE_T) - 105.0) / (FREEZE_T - 105.0), 0, 1));
    const eyesOnly = t >= 105.0 && t < 106.2;
    entityBox = addEntityMesh(tr, R, 0, ez, 0, t, eyesOnly, 1.12);
  }
  R.mesh(tr);
  return { entityBox, colliders: [] };
}

// ---------- cámaras por corte (continuidad y movimiento constante <= 4.5s) ----------
function cameraFor(t, cut) {
  const u = clamp((t - cut.t0) / Math.max(0.01, cut.t1 - cut.t0), 0, 1);
  const bob = Math.sin(t * 5.8) * 0.035;
  switch (cut.mode) {
    case 'pov_stairs':    return { eye: [0, lerp(2.8, 1.65, u) + bob, lerp(3.5, -1.0, u)], center: [-0.8, 1.4, -10], fov: cut.fov };
    case 'pov_walk1':     return { eye: [-1.2, 1.65 + bob, lerp(-1.0, -5.5, u)], center: [0.5, 1.5, -13], fov: cut.fov };
    case 'wide_vagon':    return { eye: [-2.8, 1.75, -2.5], center: [2.8, 1.2, -12.5 + u * 1.2], fov: cut.fov };
    case 'desk_wide':     return { eye: [1.5, 1.85, 1.1 - u * 0.4], center: [-0.1, 1.32, -1.7], fov: cut.fov };
    case 'desk_radar':    return { eye: [0.25, 1.55, -0.35 - u * 0.35], center: [0.0, 1.42, -1.8], fov: cut.fov };
    case 'pov_to_train':  return { eye: [-1.0 + u * 0.5, 1.65 + bob, lerp(-5.5, -8.0, u)], center: [2.2, 1.25, -11.0], fov: cut.fov };
    case 'pov_listen':    return { eye: [-0.4, 1.65, -8.0], center: [lerp(1.5, -1.5, u), 1.5, -16], fov: cut.fov };
    case 'low_rails':     return { eye: [2.6, 0.38, -2.0 - u * 1.2], center: [3.1, 0.9, -12.0], fov: cut.fov };
    case 'cam_top':       return { eye: [-3.3, 3.45, -1.8], center: [-1.1, 1.55, -8.5 + u * 0.6], fov: cut.fov };
    case 'desk_alert':    return { eye: [-0.8, 1.52, -0.4], center: [0.0, 1.45, -1.8], fov: cut.fov - 0.08 * u };
    case 'cam_zoom':      return { eye: [-3.0, 3.25, -2.4], center: [-1.1, 1.75, -9.2], fov: cut.fov - 0.12 * u };
    case 'pov_sprint':    return { eye: [lerp(-0.8, 1.1, u), 1.65 + Math.sin(t * 14) * 0.07, lerp(-7.5, -8.9, u)], center: [2.0, 1.25, -9.2], fov: cut.fov };
    case 'pov_enter_car': return { eye: [lerp(1.1, 2.3, u), 1.65 + bob, -9.2], center: [3.2, 1.2, -10.5], fov: cut.fov };
    case 'car_lookback':  return { eye: [0, 1.52, -2.0], center: [0, 1.55, -12.0], fov: cut.fov - 0.06 * u };
    case 'car_aisle':     return { eye: [Math.sin(t * 3) * 0.05, 1.55 + bob, lerp(-2.0, -5.5, u)], center: [0.3, 1.45, -12.0], fov: cut.fov };
    case 'car_window':    return { eye: [-0.45, 1.52, -4.5], center: [1.95, 1.52, -4.5 - u * 0.15], fov: cut.fov };
    case 'desk_red':      return { eye: [0.9, 1.65, 0.5 - u * 0.4], center: [-0.1, 1.45, -1.7], fov: cut.fov };
    case 'car_sprint':    return { eye: [0, 1.55 + Math.sin(t * 13) * 0.07, lerp(-5.5, -10.5, u)], center: [0, 1.42, -14.5], fov: cut.fov };
    case 'car_end_door':  return { eye: [0, 1.55 + bob, lerp(-10.5, -13.6, u)], center: [0, 1.45, -18.0], fov: cut.fov };
    case 'tun_sprint':    return { eye: [0, 1.55 + Math.sin(t * 14) * 0.07, lerp(-1.5, -9.0, u)], center: [0, 1.45, -20.0], fov: cut.fov };
    case 'tun_glance':    return { eye: [0, 1.60, -9.0], center: [0, 1.65, -17.5], fov: cut.fov - 0.08 * u };
    case 'sub_wide':      return { eye: [0, 1.68 + bob, lerp(1.0, -4.5, u)], center: [0, 1.45, -12.0], fov: cut.fov };
    case 'sub_lookA':     return { eye: [-0.6, 1.65, -4.5 - u * 1.2], center: [-3.4, 1.55, -9.5], fov: cut.fov };
    case 'desk_timer':    return { eye: [0.75, 1.62, 0.45 - u * 0.3], center: [-0.05, 1.40, -1.75], fov: cut.fov };
    case 'sub_closeA':    return { eye: [-1.4, 1.62, -7.2], center: [-3.6, 1.55, -9.5], fov: cut.fov - 0.07 * u };
    case 'sub_closeB':    return { eye: [0.2, 1.65, -6.8], center: [2.2, 0.55, -9.5], fov: cut.fov - 0.06 * u };
    case 'sub_grate':     return { eye: [0, 1.65, -5.5 - u * 0.6], center: [0, 1.55, -15.6], fov: cut.fov };
    case 'sub_breach':    return { eye: [0, 1.65, -6.0], center: [0, 1.68, -15.0], fov: cut.fov - 0.08 * u };
    case 'sub_advance':   return { eye: [0, 1.66, -5.5], center: [0, 1.75, -13.0], fov: cut.fov };
    case 'sub_lunge':     return { eye: [0, 1.72, -5.0], center: [0, 1.98, -10.0], fov: cut.fov - 0.06 * u };
    case 'sub_freeze':    return { eye: [0, 1.72, -5.0], center: [0, 1.98, -10.0], fov: 1.00 };
    default:              return { eye: [0, 1.65, 0], center: [0, 1.65, -10], fov: 1.0 };
  }
}

// ---------- postprocesado: linterna / IR / exposición ----------
function applyExposureAndFlashlight(cv, mode, t, i) {
  const d = cv.d;
  const isIR = mode.startsWith('cam_');
  const isFlash = mode.startsWith('pov_') || mode.startsWith('car_') || mode.startsWith('tun_') || mode.startsWith('sub_');
  const cx = W * 0.5 + Math.sin(t * 2.7) * 14;
  const cy = H * 0.46 + Math.cos(t * 3.4) * 10;
  for (let y = 0; y < H; y++) {
    const dy = (y - cy) / (H * 0.5);
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      let r = d[idx] * 1.45, g = d[idx + 1] * 1.45, b = d[idx + 2] * 1.45;
      if (isFlash) {
        const dx = (x - cx) / (W * 0.55);
        const rad = Math.hypot(dx, dy);
        const core = Math.max(0, 1 - rad / 1.15);
        const beam = 0.54 + 0.68 * core * core;
        r *= beam; g *= beam; b *= beam;
      } else if (isIR) {
        const l = 0.25 * r + 0.65 * g + 0.10 * b;
        r = l * 0.72; g = l * 1.28; b = l * 0.82;
      }
      d[idx] = clamp(r, 0, 255);
      d[idx + 1] = clamp(g, 0, 255);
      d[idx + 2] = clamp(b, 0, 255);
    }
  }
  if (isIR && (mulberry32(i * 4999 + 3)() < 0.08)) {
    const bandY = Math.floor(mulberry32(i * 991)() * (H - 22));
    for (let y = bandY; y < bandY + 14; y++) {
      for (let x = W - 1; x >= 14; x--) {
        const dst = (y * W + x) * 4, src = (y * W + x - 14) * 4;
        d[dst] = d[src]; d[dst + 1] = clamp(d[src + 1] + 25, 0, 255); d[dst + 2] = d[src + 2];
      }
    }
  }
}

const GRAIN = (() => {
  const rng = mulberry32(2026), tabs = [];
  for (let k = 0; k < 4; k++) { const a = new Uint8Array(W * H); for (let i = 0; i < a.length; i++) a[i] = rng() * 14; tabs.push(a); }
  return tabs;
})();
const VIGN = (() => {
  const m = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const dx = (x - W / 2) / (W / 2), dy = (y - H / 2) / (H / 2);
    m[y * W + x] = 1 - 0.40 * Math.pow(Math.min(1, Math.hypot(dx, dy) / 1.08), 1.85);
  }
  return m;
})();

function drawSubtitles(cv, t) {
  let ch = null;
  for (const c of SUB_CHUNKS) if (t >= c.t0 && t < c.t1) { ch = c; break; }
  if (!ch) return;
  const spCol = ch.speaker === 'MARTA' ? AMBER : TEAL;
  cv.fillRect(18, 588, W - 36, 98, 8, 8, 14, 0.72);
  cv.drawText(ch.speaker + ':', W / 2, 594, 2, spCol, 2, [6, 6, 10]);
  const baseY = 620;
  ch.lines.forEach((line, li) => {
    const up = line.toUpperCase();
    const y = baseY + li * 26;
    // construir colores por letra según palabra activa
    const charCols = {};
    let cursor = 0;
    const lineWords = line.split(/\s+/);
    for (const lw of lineWords) {
      const upw = lw.toUpperCase();
      const pos = up.indexOf(upw, cursor);
      const wt = ch.wTimes.find(x => x.word === lw && t >= x.t0 - 0.05 && t <= x.t1 + 0.12);
      if (wt && t >= wt.t0 && t <= wt.t1 + 0.15) {
        for (let k = 0; k < upw.length; k++) charCols[pos + k] = spCol;
      }
      cursor = pos + upw.length;
    }
    cv.drawText(up, W / 2, y, 2, WHITE, 2, [6, 6, 10], charCols);
  });
}

function overlays(cv, t, cut, frameIdx) {
  if (t < 3.6) {
    // Gancho legible desde el frame 0
    cv.drawText(PLAN.titulo_gancho, W / 2, 42, 2.5, CREAM, 2);
    cv.drawText(PLAN.subtitulo, W / 2, 74, 2, RED, 2);
  }
  if (cut.scene === 'cam02') {
    cv.fillRect(16, 18, W - 32, 30, 8, 14, 10, 0.65);
    if (Math.floor(t * 2) % 2 === 0) cv.circle(34, 33, 7, 232, 48, 52);
    cv.drawText('REC · ' + PLAN.cam_tag, 52, 25, 2, [190, 245, 200], 2, [6, 10, 8], null, 'l');
    cv.drawText(PLAN.alerta_cam, W / 2, 62, 2.5, RED, 2);
  }
  if (cut.mode === 'car_window') {
    cv.drawText(PLAN.alerta_vagon, W / 2, 56, 2, RED, 2);
  }
  if (cut.scene === 'subestacion' && t < IMPACT_T && t >= 76.0) {
    cv.circle(30, 56, 15, 10, 8, 14);
    cv.circle(30, 56, 13, AMBER[0], AMBER[1], AMBER[2]);
    cv.drawText('A', 30, 49, 2, [16, 12, 8]);
    cv.drawText(PLAN.etiqueta_a, 54, 49, 2, AMBER, 2, [8, 8, 12], null, 'l');

    cv.circle(236, 56, 15, 10, 8, 14);
    cv.circle(236, 56, 13, TEAL[0], TEAL[1], TEAL[2]);
    cv.drawText('B', 236, 49, 2, [16, 12, 8]);
    cv.drawText(PLAN.etiqueta_b, 260, 49, 2, TEAL, 2, [8, 8, 12], null, 'l');
  }
  if (t >= IMPACT_T && t < FREEZE_T) {
    cv.drawText(PLAN.banner_climax, W / 2 + (frameIdx % 2 ? 3 : -3), 88, 5, RED, 3, WHITE);
  }
  if (t >= FREEZE_T && t < CTA_T) {
    const ft = t - FREEZE_T;
    cv.fillRect(0, 290, W, 185, 8, 6, 12, 0.72 * clamp(ft / 0.25, 0, 1));
    if (ft > 0.1) cv.drawText(PLAN.pregunta_freeze, W / 2, 314, Math.round(6 * easeOutBack((ft - 0.1) / 0.3)), CREAM, 3, [8, 6, 12], { 1: AMBER, 5: TEAL });
    if (ft > 0.4) cv.drawText(PLAN.linea_freeze, W / 2, 418, 2.5, WHITE, 2);
  }
  if (t >= CTA_T) {
    const ct = t - CTA_T;
    cv.gradBg([10, 8, 18], [18, 10, 24], [24, 10, 20], 0.68);
    // tarjeta A/B validada (contraste caja vs texto, solo Opción A pulsa sutilmente)
    cv.fillRect(28, 128, W - 56, 422, 14, 10, 22, 0.94);
    cv.fillRect(28, 128, W - 56, 4, RED[0], RED[1], RED[2]);
    cv.fillRect(28, 546, W - 56, 4, RED[0], RED[1], RED[2]);
    cv.drawText(PLAN.etiqueta_tarjeta, W / 2, 154, 1.5, RED, 1);
    cv.drawText(PLAN.pregunta_tarjeta, W / 2, 192, 3, CREAM, 2);

    const pulseA = 1 + 0.04 * Math.sin(ct * 5.0);
    cv.fillRect(54, 248, W - 108, 62, 44, 30, 12, 0.96);
    cv.fillRect(54, 248, W - 108, 3, AMBER[0], AMBER[1], AMBER[2]);
    cv.drawText(PLAN.opcion_a_texto, W / 2, 268, 2.5 * pulseA, AMBER, 2, [16, 12, 8]);

    cv.fillRect(54, 326, W - 108, 62, 12, 34, 40, 0.96);
    cv.fillRect(54, 326, W - 108, 3, TEAL[0], TEAL[1], TEAL[2]);
    cv.drawText(PLAN.opcion_b_texto, W / 2, 346, 2.5, TEAL, 2, [8, 14, 18]);

    cv.drawText(PLAN.cta_comenta, W / 2, 416, 3, WHITE, 2);
    cv.drawText(PLAN.cta_lineas[0], W / 2, 474, 2, CREAM, 1);
    cv.drawText(PLAN.cta_lineas[1], W / 2, 504, 1.5, [175, 165, 160], 1);
  }
  drawSubtitles(cv, t);
}

function buildChoiceCardSpec() {
  return {
    question: PLAN.pregunta_tarjeta,
    options: [
      { label: PLAN.opcion_a_texto, boxColor: '#2C1E0C', textColor: '#FFB84E' },
      { label: PLAN.opcion_b_texto, boxColor: '#0C2228', textColor: '#5EE0E8' },
    ],
    cta: PLAN.cta_comenta,
    promise: PLAN.cta_lineas.join(' '),
    duration: DUR - CTA_T,
  };
}

function renderFrame(i, outDir) {
  const save = outDir !== null;
  const t = (i + 0.5) / FPS;
  const cut = activeCut(t);
  const cv = new Canvas(W, H);
  let oracleInfo = null;

  if (t < CTA_T) {
    const tSim = Math.min(t, FREEZE_T);
    const cam = cameraFor(tSim, cut);
    const R = new Render(W, H);
    R.cam(cam.eye, cam.center, cam.fov);
    R.sun = [0.2, -0.82, 0.55];
    R.hor = cut.scene === 'control' ? [18, 22, 32] : [8, 10, 18];
    R.fogNear = cut.scene === 'control' ? 6.0 : 3.5;
    R.fogFar = cut.scene === 'control' ? 18.0 : 24.0;
    R.fogMax = cut.scene === 'control' ? 0.45 : 0.85;
    R.gradBg([6, 6, 14], [10, 12, 22], R.hor);

    let res = { entityBox: null, colliders: [] };
    if (cut.scene === 'anden' || cut.scene === 'cam02') res = buildAnden(R, tSim, cut);
    else if (cut.scene === 'control') res = buildControl(R, tSim, cut);
    else if (cut.scene === 'vagon') res = buildVagon(R, tSim, cut);
    else if (cut.scene === 'tunel') res = buildTunel(R, tSim, cut);
    else if (cut.scene === 'subestacion') res = buildSubestacion(R, tSim, cut);

    R.blitInto(cv, 0, 0, 0);
    applyExposureAndFlashlight(cv, cut.mode, tSim, i);
    // apagón súbito de 1.2s antes del impacto (105.0..106.2)
    if (tSim >= 105.0 && tSim < 106.2) cv.fillRect(0, 0, W, H, 4, 4, 8, 0.78);
    if (t >= FREEZE_T) {
      const zoom = 1 + 0.12 * easeInOut((t - FREEZE_T) / (CTA_T - FREEZE_T));
      cv.blitZoom(zoom, W / 2, H / 2);
      const fl = 0.65 * Math.exp(-7 * (t - FREEZE_T));
      if (fl > 0.01) cv.fillRect(0, 0, W, H, 255, 225, 220, fl);
    }
    overlays(cv, t, cut, i);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN);

    if (!save) {
      oracleInfo = {
        cut: cut.id,
        scene: cut.scene,
        depthCov: Number(oracle.depthCoverage(R).toFixed(3)),
        wallHits: oracle.checkCameraWalls(cam.eye, res.colliders),
        entityVis: res.entityBox ? oracle.inspectEntityVisibility(R, res.entityBox) : null,
      };
    }
  } else {
    overlays(cv, t, cut, i);
    cv.applyGrain(GRAIN, i);
    cv.applyVignette(VIGN);
    if (!save) oracleInfo = { cut: cut.id, scene: 'cta', depthCov: 1, wallHits: [], entityVis: null };
  }

  if (save) cv.savePNG(path.join(outDir, 'f' + String(i).padStart(5, '0') + '.png'));
  // estadísticas rápidas
  const d = cv.d, n = W * H;
  let sum = 0, sum2 = 0, amber = 0, teal = 0, red = 0, cream = 0;
  for (let k = 0; k < n; k++) {
    const j = k * 4, r = d[j], g = d[j + 1], b = d[j + 2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sum += l; sum2 += l * l;
    if (r > 135 && g < 90 && b < 95) red++;
    if (r > 125 && r >= g && g >= b && r - b > 45) amber++;
    if (b > 125 && b >= g && g >= r && b - r > 55) teal++;
    if (r > 145 && g > 135 && b > 105 && r >= g && g >= b && r - b > 15 && r - b < 90) cream++;
  }
  const mean = sum / n;
  return { i, t, oracleInfo, stats: { mean, std: Math.sqrt(Math.max(0, sum2 / n - mean * mean)), amber, teal, red, cream } };
}

function parseArgs(argv) {
  const out = { mode: 'all', outDir: '/tmp/ctv_ep04/frames' };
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
    fs.mkdirSync('/tmp/ctv_ep04/prev', { recursive: true });
    const t0 = Date.now();
    for (const idx of a.only) renderFrame(idx, '/tmp/ctv_ep04/prev');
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
else module.exports = { renderFrame, validatePlan, buildChoiceCardSpec, PLAN, CUTS, DIALOGUES, SUB_CHUNKS, N, FPS, W, H, CTA_T, FREEZE_T, IMPACT_T };
