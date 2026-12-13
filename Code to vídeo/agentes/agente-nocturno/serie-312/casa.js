'use strict';
// casa.js — «LA REGLA DE LAS 3:12» (serie nueva desde 0, 180.0 s, 540x960 @24 fps)
// Lore: en 1987 el pueblo de Rocalba recibe una carta: a las 3:12 nadie abre la puerta.
// Hoy la familia Navarro la romperá. Los golpes codifican la hora (3+12=15 golpes).
// Detalle viral: la foto de familia tapada del pasillo («Somos la familia de la foto»).
//
// Motor: lib-clipping.js (v3: depth perspectiva-correcta) + glb-loader.js + props sculta-3d.
// Determinismo: RNG por frame, forma cerrada, R.clearDepth() cada frame, cero relojes.
//
// node casa.js frames/ | node casa.js --only f1 f2... | FORK=0/1 worker

const fs = require('fs');
const path = require('path');
const { clamp, mulberry32, validateChoiceCard } = require('/home/user/Studio-ai/Code to vídeo/formulas/snippet-semilla.js');
const { easeInOut, easeOutBack, Canvas, Render, textoRepresentable } = require('/home/user/Studio-ai/Code to vídeo/motor-escenarios-ab/lib-clipping.js');
const { loadGLB, transformTris, concatTris } = require('/home/user/Studio-ai/Code to vídeo/motor-escenarios-ab/glb-loader.js');

const W = 540, H = 960, FPS = 24, DUR = 180.0, NF = Math.round(DUR * FPS);
const OUT = process.argv[2] || 'frames';
const ONLY = process.argv.includes('--only') ? process.argv.slice(process.argv.indexOf('--only') + 1).map(Number) : null;
const T_CARD = 172.0;

// ---------------------------------------------------------------- audio real medido
const DURS = JSON.parse(fs.readFileSync(path.join(__dirname, 'durs.json'), 'utf8'));
const LINES = [
  { id: 'n1', at: 5.0,   who: 'N', text: 'En 1987, el pueblo de Rocalba recibió una carta sin remitente.' },
  { id: 'n2', at: 11.0,  who: 'N', text: 'La regla era una sola. A las 3:12 de la madrugada, nadie abre.' },
  { id: 'n3', at: 16.0,  who: 'N', text: 'Quienes ignoraron la regla desaparecieron. El pueblo obedece.' },
  { id: 'n4', at: 21.0,  who: 'N', text: 'Hoy es la noche en que la familia Navarro romperá la regla.' },
  { id: 'p1', at: 27.2,  who: 'P', text: 'Otra noche sin dormir. Tres menos cuarto.' },
  { id: 'p2', at: 75.8,  who: 'P', text: '¿Quién puede tocar aquí a estas horas?' },
  { id: 'p3', at: 87.6,  who: 'P', text: 'No pienso abrir. La regla es clara.' },
  { id: 'p4', at: 100.0, who: 'P', text: 'Niños, subid a dormir. Ahora.' },
  { id: 'p5', at: 121.5, who: 'P', text: 'La cerradura está girando sola.' },
  { id: 'v1', at: 96.0,  who: 'V', text: 'Abre, Ramón. Somos la familia de la foto.' },
];
for (const L of LINES) L.end = L.at + DURS[L.id];

// golpes: 3 + 12 (codifican la hora)
const KNOCKS3 = [67.8, 68.6, 69.4];
const KNOCKS12 = Array.from({ length: 12 }, (_, i) => 91.0 + i * 0.36);
const KNOCK_ALL = [...KNOCKS3, ...KNOCKS12];

// ---------------------------------------------------------------- cortes
const CUTS = [
  { t0: 0.0,   t1: 4.0,   cam: 'hook_ext' },
  { t0: 4.0,   t1: 7.6,   cam: 'street' },
  { t0: 7.6,   t1: 11.2,  cam: 'letter' },
  { t0: 11.2,  t1: 15.8,  cam: 'letter2' },
  { t0: 15.8,  t1: 19.4,  cam: 'street_empty' },
  { t0: 19.4,  t1: 23.0,  cam: 'street2' },
  { t0: 23.0,  t1: 27.0,  cam: 'push_door' },
  { t0: 27.0,  t1: 31.0,  cam: 'salon_wide' },
  { t0: 31.0,  t1: 34.6,  cam: 'tv_side' },
  { t0: 34.6,  t1: 38.2,  cam: 'clock_cu' },
  { t0: 38.2,  t1: 41.8,  cam: 'dad_rise' },
  { t0: 41.8,  t1: 45.4,  cam: 'kitchen' },
  { t0: 45.4,  t1: 49.0,  cam: 'photos_pan' },
  { t0: 49.0,  t1: 52.6,  cam: 'sofa_sit' },
  { t0: 52.6,  t1: 56.2,  cam: 'clock_cu' },
  { t0: 56.2,  t1: 60.0,  cam: 'quiet_wide' },
  { t0: 60.0,  t1: 64.0,  cam: 'dad_cu' },
  { t0: 64.0,  t1: 67.5,  cam: 'door_hall' },
  { t0: 67.5,  t1: 71.0,  cam: 'knocks3' },
  { t0: 71.0,  t1: 75.5,  cam: 'door_cu' },
  { t0: 75.5,  t1: 79.0,  cam: 'dad_rise2' },
  { t0: 79.0,  t1: 83.0,  cam: 'peephole' },
  { t0: 83.0,  t1: 87.0,  cam: 'photos_cu' },
  { t0: 87.0,  t1: 90.5,  cam: 'dad_cu2' },
  { t0: 90.5,  t1: 95.5,  cam: 'knocks12' },
  { t0: 95.5,  t1: 99.5,  cam: 'door_dark' },
  { t0: 99.5,  t1: 103.5, cam: 'kids_stairs' },
  { t0: 103.5, t1: 108.0, cam: 'clock_cu2' },
  { t0: 108.0, t1: 112.0, cam: 'dad_walk_door' },
  { t0: 112.0, t1: 116.0, cam: 'door_cu2' },
  { t0: 116.0, t1: 120.0, cam: 'salon_quiet' },
  { t0: 120.0, t1: 125.0, cam: 'lock_cu' },
  { t0: 125.0, t1: 129.0, cam: 'lights_out' },
  { t0: 129.0, t1: 133.0, cam: 'dark_clock' },
  { t0: 133.0, t1: 138.5, cam: 'sheet_fall' },
  { t0: 138.5, t1: 142.5, cam: 'photo_cu' },
  { t0: 142.5, t1: 146.0, cam: 'dad_back' },
  { t0: 146.0, t1: 150.5, cam: 'door_open' },
  { t0: 150.5, t1: 155.0, cam: 'doorway' },
  { t0: 155.0, t1: 160.0, cam: 'hall_sil' },
  { t0: 160.0, t1: 165.0, cam: 'sil_closer' },
  { t0: 165.0, t1: 172.0, cam: 'final_push' },
  { t0: 172.0, t1: 180.0, cam: 'card', card: true },
];
const EXEMPT = { card: 8.5, lock_cu: 5.2, sheet_fall: 5.7, final_push: 7.2, knocks12: 5.2, hall_sil: 5.0, sil_closer: 5.0, doorway: 4.5, door_open: 4.5, photo_cu: 4.0, clock_cu: 3.7, dark_clock: 4.0, peephole: 4.0 };
function validateCuts() {
  const errs = [];
  for (const c of CUTS) {
    const d = c.t1 - c.t0;
    const lim = c.cam in EXEMPT ? EXEMPT[c.cam] : 4.65;
    if (d > lim) errs.push(`corte ${c.cam}: ${d.toFixed(2)} s > ${lim}`);
  }
  for (let i = 1; i < CUTS.length; i++) if (Math.abs(CUTS[i].t0 - CUTS[i - 1].t1) > 1e-9) errs.push(`hueco ${CUTS[i - 1].cam}->${CUTS[i].cam}`);
  if (Math.abs(CUTS[0].t0) > 1e-9 || Math.abs(CUTS[CUTS.length - 1].t1 - DUR) > 1e-9) errs.push('cortes no cubren 0..DUR');
  if (KNOCK_ALL.length !== 15) errs.push('los golpes deben ser 15 (3+12)');
  return errs;
}
function cutAt(t) { return CUTS.find((c) => t >= c.t0 && t < c.t1) || CUTS[CUTS.length - 1]; }

// ---------------------------------------------------------------- tarjeta A/B
const CARD = {
  pregunta: '¿QUÉ HACE RAMÓN?',
  opciones: [
    { texto: 'ROMPE LA REGLA', colorTexto: [255, 130, 100], colorCaja: [26, 10, 10] },
    { texto: 'ESCONDE A SU FAMILIA', colorTexto: [130, 220, 255], colorCaja: [8, 22, 30] },
  ],
  cta: 'COMENTA A O B',
  promesa: 'LA PARTE 2 SALE DE TU COMENTARIO',
  segundosEnPantalla: 8.0,
};
function validateCard() {
  const errs = validateChoiceCard(CARD);
  for (const o of CARD.opciones) if (!textoRepresentable(o.texto)) errs.push(`glifo en "${o.texto}"`);
  if (!textoRepresentable(CARD.pregunta + CARD.cta + 'PISTA: CUENTA LOS GOLPES')) errs.push('glifo tarjeta');
  return errs;
}

// ---------------------------------------------------------------- subtítulos
function subBlocks(text, at, end) {
  const words = text.toUpperCase().split(/\s+/);
  const lines = [];
  let cur = '';
  for (const w of words) {
    const cand = cur ? cur + ' ' + w : w;
    if (cand.length <= 21) cur = cand;
    else { lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  const blocks = [];
  for (let i = 0; i < lines.length; i += 2) blocks.push({ l1: lines[i], l2: lines[i + 1] || null });
  const total = blocks.reduce((n, b) => n + (b.l1 + (b.l2 || '')).length, 0);
  let acc = at;
  for (const b of blocks) {
    b.t0 = acc; b.t1 = acc + (end - at) * ((b.l1 + (b.l2 || '')).length / total); acc = b.t1;
    if (!textoRepresentable(b.l1) || (b.l2 && !textoRepresentable(b.l2))) throw new Error(`glifo "${b.l1}"`);
    if (b.l1.length > 21 || (b.l2 && b.l2.length > 21)) throw new Error(`línea >21 "${b.l1}"`);
  }
  return blocks;
}
const SUBS = [];
for (const L of LINES) for (const b of subBlocks(L.text, L.at, L.end)) SUBS.push({ ...b, who: L.who });
const COL_N = [235, 225, 205], COL_P = [255, 210, 140], COL_V = [255, 120, 110];

// ---------------------------------------------------------------- Ramón (forma cerrada)
function ramonPos(t) {
  const seat = [-0.4, 2.45], kitchen = [1.9, 2.1], hall = [-0.35, 6.6], door = [-0.1, 8.3], back = [-0.75, 6.9], fin = [-0.75, 6.6];
  const lerp2 = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
  const mid = [0.85, 1.4];
  if (t < 38.2) return { p: seat, sitting: true };
  if (t < 40.2) return { p: lerp2(seat, mid, easeInOut(clamp((t - 38.2) / 2.0))), walking: true };
  if (t < 42.2) return { p: lerp2(mid, kitchen, easeInOut(clamp((t - 40.2) / 2.0))), walking: true };
  if (t < 48.4) return { p: kitchen };
  if (t < 50.4) return { p: lerp2(kitchen, mid, easeInOut(clamp((t - 48.4) / 2.0))), walking: true };
  if (t < 52.6) return { p: lerp2(mid, seat, easeInOut(clamp((t - 50.4) / 2.2))), walking: true };
  if (t < 75.5) return { p: seat, sitting: true };
  if (t < 79.0) return { p: lerp2(seat, hall, easeInOut(clamp((t - 75.5) / 3.0))), walking: true };
  if (t < 108.0) return { p: hall };
  if (t < 114.0) return { p: lerp2(hall, door, clamp((t - 108) / 6)), walking: true };
  if (t < 142.5) return { p: door };
  if (t < 146.0) return { p: lerp2(door, back, easeInOut(clamp((t - 142.5) / 3.0))), walking: true };
  if (t < 152.0) return { p: lerp2(back, fin, easeInOut(clamp((t - 146) / 6))), walking: true };
  return { p: fin };
  return { p: fin };
}

// ---------------------------------------------------------------- props: colocación EXPLÍCITA (sin prefijos)
const PALETA = {
  sofa: [64, 78, 75], sofa_claro: [84, 100, 96], madera: [126, 92, 62], madera_oscura: [66, 48, 33],
  negro: [18, 18, 20], pantalla: [14, 16, 24], metal: [120, 122, 126], tela_lamp: [152, 122, 86],
  bombilla: [255, 220, 155], granito: [72, 74, 78], blanco: [212, 214, 216], crema: [176, 172, 158],
  foto_a: [148, 128, 98], foto_b: [128, 120, 110], foto_c: [140, 118, 90], foto_d: [134, 126, 116],
  foto_e: [122, 110, 100], papel: [168, 166, 158], sepia: [154, 130, 92], oscuro_foto: [154, 130, 92],
  silueta: [58, 48, 42], laton: [196, 156, 88], alfombra: [86, 58, 46], libros: [104, 72, 56],
  libros2: [72, 84, 80],
};
const GLB = loadGLB(path.join(__dirname, 'casa.glb'), { colorMap: PALETA });

// grupos: [nombre, at(x,y,z), ry, extra por-parte {sufijo: [tx,ty,tz]}] — ry rota la pieza sobre su origen local
const GROUPS = [
  { pre: 'sofa',   at: [0.0, 0, 2.42], ry: Math.PI },
  { pre: 'cojin',  at: [0.0, 0, 2.42], ry: Math.PI },
  { pre: 'pata_sf', at: [0.0, 0, 2.42], ry: Math.PI },
  { pre: 'mesa_tapa', at: [0.0, 0, 1.5] },
  { pre: 'pata_mc', at: [0.0, 0, 1.5] },
  { pre: 'tv_',    at: [0.0, 0, 0.5] },
  { pre: 'lamp_',  at: [-2.18, 0, 0.85] },
  { pre: 'coc_',   at: [2.24, 0, 2.0], ry: Math.PI / 2 },
  { pre: 'nevera', at: [2.16, 0, 0.62], ry: Math.PI / 2 },
  { pre: 'nev_tira', at: [2.16, 0, 0.62], ry: Math.PI / 2 },
  { pre: 'mesa_com', at: [-1.75, 0, 3.9] },
  { pre: 'pata_mg', at: [-1.75, 0, 3.9] },
  { pre: 'silla',  at: [-1.75, 0, 3.9] },
  { pre: 'reloj_', at: [0.0, 2.05, 0.10] },
  { pre: 'marco1', at: [-0.865, 1.52, 6.9], ry: Math.PI / 2 },
  { pre: 'foto1',  at: [-0.820, 1.52, 6.9], ry: Math.PI / 2 },
  { pre: 'marco2', at: [-0.865, 1.52, 6.9], ry: Math.PI / 2 },   // la columna baja sola (offsets del modelo)
  { pre: 'foto2',  at: [-0.820, 1.52, 6.9], ry: Math.PI / 2 },
  { pre: 'marco3', at: [-0.865, 1.52, 6.9], ry: Math.PI / 2 },
  { pre: 'foto3',  at: [-0.820, 1.52, 6.9], ry: Math.PI / 2 },
  { pre: 'puerta',  at: [0.0, 0, 9.62] },                 // puerta EN la fachada (visible fuera y dentro)
  { pre: 'puer_',   at: [0.0, 0, 9.62] },
  { pre: 'esc',     at: [0.55, 0, 6.35], fix: { '1': [0, 0, -0.55], '2': [0, 0, -0.28], '3': [0, 0, 0], '4': [0, 0, 0.28] } },
  { pre: 'alfombra', at: [0.0, 0, 1.6] },
  { pre: 'est_',    at: [-2.38, 0, 3.3], ry: Math.PI / 2 },
  { pre: 'ff_',     at: [-0.845, 1.52, 8.08], ry: Math.PI / 2, fix: { 'f1': [0.070, 0, 0], 'f2': [0.070, 0, 0], 'f3': [0.070, 0, 0], 'f4': [0.070, 0, 0], 'marco': [0, 0, 0] } },
  { pre: 'hoja',    at: [-0.758, 1.52, 8.08], ry: Math.PI / 2, fix: { '': [0, 0, 0] } }, // hoja DELANTE de la foto-tapada
];
function placePart(name, tris) {
  for (const g of GROUPS) {
    if (!name.startsWith(g.pre)) continue;
    const o = { tx: g.at[0], ty: g.at[1], tz: g.at[2], ry: g.ry || 0 };
    if (g.fix) {
      const suf = name.slice(g.pre.length);
      const k = suf in g.fix ? suf : '';
      if (g.fix[k]) { o.tx += g.fix[k][0]; o.ty += g.fix[k][1]; o.tz += g.fix[k][2]; }
    }
    return transformTris(tris, o);
  }
  return null; // pieza no colocada deliberadamente (marco4, foto4, marco_tap, foto_tap)
}
const SKIP = new Set(['marco4', 'foto4', 'marco_tap', 'foto_tap', 'pata_sofa', 'pata_mesa', 'pata_mcom', 's_asiento', 's_resp', 's_pata', 'cojin', 'ff_fondo', 'ff_techo', 'ff_casa']);
const DYNAMIC_NAMES = new Set(['hoja', 'puer_cerr', 'puerta', 'puer_panel', 'puer_tira', 'reloj_aro', 'reloj_cara']);
const STATIC_PARTS = [];
const DYN = {};
for (const [name, part] of Object.entries(GLB.parts)) {
  if (SKIP.has(name)) continue;
  const placed = placePart(name, part.tris);
  if (!placed) { if (process.env.DEBUG_PARTS) console.log('SIN COLOCAR:', name); continue; }
  if (process.env.DEBUG_PARTS) {
    let mz = 1e9, Mz = -1e9, mr = 255,Mgr=255,Mb=255, nr=255,ng=255,nb=255;
    for (let i = 0; i < placed.length; i += 12) {
      for (let v = 0; v < 3; v++) { mz = Math.min(mz, placed[i + v * 3 + 2]); Mz = Math.max(Mz, placed[i + v * 3 + 2]); }
      nr = Math.min(nr, placed[i + 9]); ng = Math.min(ng, placed[i + 10]); nb = Math.min(nb, placed[i + 11]);
      mr = Math.min(mr, placed[i + 9]);
    }
    console.log(name.padEnd(12), 'z', mz.toFixed(2) + '..' + Mz.toFixed(2), 'rgb~', Math.round(nr), Math.round(ng), Math.round(nb), DYNAMIC_NAMES.has(name) ? 'DINAMICA' : 'estatica');
  }
  if (DYNAMIC_NAMES.has(name)) DYN[name] = placed;
  else STATIC_PARTS.push(placed);
}
if (process.env.DEBUG_PARTS) console.log('statics:', STATIC_PARTS.length, 'dinamicas:', Object.keys(DYN).join(','));

// ---------------------------------------------------------------- muros (paneles con micro-variación)
function buildWalls() {
  const t = [];
  const B = (cx, cy, cz, sx, sy, sz, col) => {
    const [r, g, b] = col;
    const x0 = cx - sx / 2, x1 = cx + sx / 2, y0 = cy - sy / 2, y1 = cy + sy / 2, z0 = cz - sz / 2, z1 = cz + sz / 2;
    t.push(x0,y0,z0, x1,y0,z0, x1,y1,z0, r,g,b, x0,y0,z0, x1,y1,z0, x0,y1,z0, r,g,b);
    t.push(x0,y0,z1, x1,y1,z1, x1,y0,z1, r,g,b, x0,y0,z1, x0,y1,z1, x1,y1,z1, r,g,b);
    t.push(x0,y0,z0, x0,y0,z1, x1,y0,z1, r,g,b, x0,y0,z0, x1,y0,z1, x1,y0,z0, r,g,b);
    t.push(x0,y1,z0, x1,y1,z0, x1,y1,z1, r,g,b, x0,y1,z0, x1,y1,z1, x0,y1,z1, r,g,b);
    t.push(x0,y0,z0, x0,y1,z0, x0,y1,z1, r,g,b, x0,y0,z0, x0,y1,z1, x0,y0,z1, r,g,b);
    t.push(x1,y0,z0, x1,y0,z1, x1,y1,z1, r,g,b, x1,y0,z0, x1,y1,z1, x1,y1,z0, r,g,b);
  };
  const rng = mulberry32(19870312);
  const panelWall = (axis, fixed, from, to, h0, h1, base) => {
    for (let v = from; v < to - 1e-6; v += 0.9) {
      for (let y = h0; y < h1 - 1e-6; y += 0.9) {
        const j = (rng() - 0.5) * 14;
        const col = [clamp(base[0] + j, 0, 255) | 0, clamp(base[1] + j, 0, 255) | 0, clamp(base[2] + j, 0, 255) | 0];
        const y1 = Math.min(h1, y + 0.9), v1 = Math.min(to, v + 0.9);
        const jcol = [Math.max(0, base[0] - 26), Math.max(0, base[1] - 26), Math.max(0, base[2] - 26)];
        if (axis === 'x') {
          B(fixed, (y + y1) / 2, (v + v1) / 2, 0.12, y1 - y - 0.04, v1 - v - 0.04, col);
          B(fixed, y1 - 0.02, (v + v1) / 2, 0.13, 0.04, v1 - v, jcol);
        } else {
          B((v + v1) / 2, (y + y1) / 2, fixed, v1 - v - 0.04, y1 - y - 0.04, 0.12, col);
          B((v + v1) / 2, y1 - 0.02, fixed, v1 - v, 0.04, 0.13, jcol);
        }
      }
    }
  };
  panelWall('z', 0.0, -2.6, 2.6, 0.0, 2.6, [122, 108, 92]);
  panelWall('x', -2.6, 0, 5.2, 0, 2.6, [116, 104, 90]);
  panelWall('x', 2.6, 0, 5.2, 0, 2.6, [116, 104, 90]);
  panelWall('z', 5.2, -2.6, -0.95, 0, 2.6, [110, 100, 88]);
  panelWall('z', 5.2, 0.95, 2.6, 0, 2.6, [110, 100, 88]);
  panelWall('z', 5.2, -0.95, 0.95, 2.1, 2.6, [110, 100, 88]);
  panelWall('x', -0.95, 5.2, 9.4, 0, 2.6, [104, 96, 84]);
  panelWall('x', 0.95, 5.2, 9.4, 0, 2.6, [104, 96, 84]);
  panelWall('z', 9.4, -0.95, -0.52, 0, 2.6, [98, 90, 80]);
  panelWall('z', 9.4, 0.52, 0.95, 0, 2.6, [98, 90, 80]);
  panelWall('z', 9.4, -0.52, 0.52, 2.12, 2.6, [98, 90, 80]);
  B(0, -0.06, 2.6, 5.4, 0.12, 5.4, [96, 78, 58]);
  B(0, -0.06, 7.3, 2.1, 0.12, 4.4, [88, 72, 54]);
  B(0, 2.72, 2.6, 5.4, 0.12, 5.4, [72, 62, 52]);
  B(0, 2.72, 7.3, 2.1, 0.12, 4.4, [68, 60, 50]);
  // FACHADA con hueco de puerta (x ±0.55, y 0..2.12) — la puerta GLB vive ahí
  B(-2.125, 1.4, 9.62, 3.15, 2.9, 0.22, [86, 76, 66]);   // fachada izq (x -3.7..-0.55)
  B(2.125, 1.4, 9.62, 3.15, 2.9, 0.22, [86, 76, 66]);    // fachada der
  B(0, 2.485, 9.62, 1.3, 0.73, 0.22, [86, 76, 66]);      // dintel sobre la puerta
  B(0, 3.15, 9.62, 7.8, 0.7, 0.3, [70, 62, 56]);         // tejado
  B(-2.6, 1.7, 9.52, 1.1, 1.3, 0.1, [26, 30, 44]);
  B(2.6, 1.7, 9.52, 1.1, 1.3, 0.1, [26, 30, 44]);
  B(-1.6, 1.7, 9.52, 1.1, 1.3, 0.1, [30, 34, 48]);
  B(1.6, 1.7, 9.52, 1.1, 1.3, 0.1, [30, 34, 48]);
  B(0, -0.06, 24, 26, 0.12, 30, [40, 44, 50]);
  for (const hx of [-14, -7, 7, 14]) {
    B(hx, 1.5, 32, 5.4, 3.0, 4.0, [58, 54, 52]);
    B(hx - 1.2, 1.6, 29.9, 0.9, 1.1, 0.1, [20, 24, 34]);
    B(hx + 1.2, 1.6, 29.9, 0.9, 1.1, 0.1, [20, 24, 34]);
  }
  for (const hx of [-16, -8, 8, 16]) B(hx, 1.5, 13.5, 5.0, 3.0, 3.0, [54, 50, 50]);
  B(12, 1.5, 26, 5.0, 3.0, 4.5, [56, 52, 50]);
  B(18.5, 1.6, 27.5, 5.5, 3.2, 4.0, [52, 50, 48]);
  B(12 - 1.1, 1.6, 23.7, 0.9, 1.1, 0.1, [22, 26, 36]);
  B(18.5 - 1.2, 1.7, 25.4, 0.9, 1.1, 0.1, [22, 26, 36]);
  B(-20, 4, 52, 30, 8, 12, [20, 24, 30]);
  B(22, 5, 55, 34, 10, 12, [18, 22, 28]);
  return t;
}
const WALLS = buildWalls();

// ---------------------------------------------------------------- figuras articuladas
function limbTris(cx, cy, cz, sx, sy, sz, col, rx, pivotY) {
  const [r, g, bl] = col;
  const x0 = cx - sx / 2, x1 = cx + sx / 2, z0 = cz - sz / 2, z1 = cz + sz / 2;
  const y0 = cy - sy / 2, y1 = cy + sy / 2;
  const py = pivotY, pz = cz;
  const rr = (y, z) => [py + (y - py) * Math.cos(rx) - (z - pz) * Math.sin(rx), pz + (y - py) * Math.sin(rx) + (z - pz) * Math.cos(rx)];
  const out = [];
  // Formato motor: 12 floats por triángulo (3 posiciones + color al final del triángulo).
  const tri = (p0, p1, p2) => out.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], r, g, bl);
  const quad = (q0, q1, q2, q3) => { tri(q0, q1, q2); tri(q0, q2, q3); };
  const [a0y, a0z] = rr(y0, z0), [a1y, a1z] = rr(y1, z0), [a2y, a2z] = rr(y1, z1), [a3y, a3z] = rr(y0, z1);
  const [b0y, b0z] = rr(y0, z0), [b1y, b1z] = rr(y1, z0), [b2y, b2z] = rr(y1, z1), [b3y, b3z] = rr(y0, z1);
  quad([x0, a0y, a0z], [x1, a1y, a1z], [x1, b1y, b1z], [x0, b0y, b0z]);
  quad([x0, a3y, a3z], [x1, a2y, a2z], [x1, b2y, b2z], [x0, b3y, b3z]);
  quad([x0, a0y, a0z], [x0, a1y, a1z], [x0, a2y, a2z], [x0, a3y, a3z]);
  quad([x1, b0y, b0z], [x1, b1y, b1z], [x1, b2y, b2z], [x1, b3y, b3z]);
  quad([x0, a0y, a0z], [x1, a1y, a1z], [x1, a2y, a2z], [x0, a3y, a3z]);
  quad([x0, b0y, b0z], [x1, b1y, b1z], [x1, b2y, b2z], [x0, b3y, b3z]);
  return out;
}
function buildRamon(t, frame) {
  const st = ramonPos(t);
  const [px, pz] = st.p;
  const tris = [];
  const breath = Math.sin(t * 1.7) * 0.008;
  const CARDI = [72, 64, 56], PANTS = [38, 40, 46], SKIN = [120, 98, 82], HAIR = [36, 32, 28];
  let hipY, legRx = 0, torsoY;
  if (st.sitting) { hipY = 0.50; torsoY = 0.78 + breath; legRx = -1.35; }
  else {
    hipY = 0.92; torsoY = 1.18 + breath;
    if (st.walking) legRx = Math.sin(t * 7.0) * 0.32;
  }
  const bob = st.walking ? Math.abs(Math.sin(t * 7.0)) * 0.03 : 0;
  for (const sign of [-1, 1]) {
    const hx = px + sign * 0.10;
    const rxT = st.sitting ? 1.45 : (st.walking ? legRx * sign : 0.06 * sign);
    // muslo: caja centrada DEBAJO del pivote (pivote = cadera)
    tris.push(...limbTris(hx, hipY - 0.20 - bob, pz, 0.15, 0.40, 0.16, PANTS, rxT, hipY - bob));
    const kneeY = hipY - 0.40 * Math.cos(rxT) - bob;
    const kneeZ = pz - 0.40 * Math.sin(rxT);
    // espinilla: pivote = rodilla; sentado cuelga casi vertical, andando sigue al muslo
    tris.push(...limbTris(hx, kneeY - 0.19, kneeZ, 0.13, 0.38, 0.14, PANTS, st.sitting ? 0.12 : rxT * 0.3, kneeY));
  }
  tris.push(...limbTris(px, torsoY, pz, 0.42, 0.52, 0.26, CARDI, 0, torsoY));
  const lookDoor = (t >= 60 && t < 64) || (t >= 83 && t < 87) || t >= 155;
  const headZ = pz + (lookDoor ? 0.05 : -0.03);
  tris.push(...limbTris(px, torsoY + 0.40, headZ, 0.24, 0.28, 0.22, SKIN, 0, torsoY + 0.40));
  tris.push(...limbTris(px, torsoY + 0.42, headZ - 0.02, 0.26, 0.10, 0.24, HAIR, 0, torsoY + 0.40));
  const shY = torsoY + 0.22;
  const armSwing = st.walking ? Math.sin(t * 7.0) * 0.26 : 0;
  const armTense = (t >= 64 && t < 79) || (t >= 87 && t < 95) ? -0.35 : 0;
  for (const sign of [-1, 1]) {
    const ax = px + sign * 0.27;
    const rxU = st.sitting ? 1.30 : (-armSwing * sign + armTense);
    tris.push(...limbTris(ax, shY - 0.16, pz, 0.11, 0.32, 0.13, CARDI, rxU, shY));
    const elbY = shY - 0.32 * Math.cos(rxU);
    const elbZ = pz - 0.32 * Math.sin(rxU);
    tris.push(...limbTris(ax, elbY - 0.14, elbZ, 0.10, 0.30, 0.12, CARDI, st.sitting ? 1.55 : 0.15 * sign, elbY));
  }
  return tris;
}
function buildKids(t) {
  if (t < 99.5 || t >= 108) return [];
  const tris = [];
  const GOWN = [116, 118, 128];
  for (const [kx, kz, ky] of [[0.75, 5.47, 0.40], [0.78, 6.03, 0.70]]) {
    tris.push(...limbTris(kx, ky + 0.28, kz, 0.18, 0.34, 0.14, GOWN, 0, ky + 0.28));
    tris.push(...limbTris(kx, ky + 0.52, kz, 0.13, 0.16, 0.12, [128, 104, 86], 0, ky + 0.28));
  }
  return tris;
}
function buildVisitor(t) {
  if (t < 155) return [];
  let vz = 8.85;
  if (t >= 160) vz = 7.9;
  if (t >= 165) vz = 7.35;
  const tris = [];
  const DARK = [14, 14, 16], FACE = [70, 66, 64];
  tris.push(...limbTris(0.0, 0.62, vz, 0.30, 0.80, 0.22, DARK, 0, 0.62));
  tris.push(...limbTris(0.0, 1.24, vz, 0.38, 0.62, 0.26, DARK, 0, 1.24));
  tris.push(...limbTris(0.0, 1.62, vz, 0.21, 0.24, 0.19, DARK, 0, 1.55));
  tris.push(...limbTris(0.0, 1.63, vz + 0.06, 0.13, 0.16, 0.02, FACE, 0, 1.55));
  tris.push(...limbTris(-0.22, 1.10, vz, 0.10, 0.55, 0.12, DARK, 0.05, 1.38));
  tris.push(...limbTris(0.22, 1.10, vz, 0.10, 0.55, 0.12, DARK, -0.05, 1.38));
  return tris;
}

// ---------------------------------------------------------------- piezas animadas
function wallClockHands(t) {
  const k = clamp((t - 34.6) / (129 - 34.6));
  const minutes = 177 + k * 15;
  const mm = minutes % 60, hh = Math.floor(minutes / 60) % 12;
  const hourAng = ((hh + mm / 60) / 12) * Math.PI * 2 - Math.PI / 2;
  const minAng = (mm / 60) * Math.PI * 2 - Math.PI / 2;
  const c = t >= 129 ? [150, 152, 162] : [86, 74, 60];
  const hand = (len, ang, w) => {
    const cx = 0, cy = 2.05, cz = 0.14;
    const x1 = cx + Math.cos(ang) * len, y1 = cy + Math.sin(ang) * len;
    const px = cx - Math.sin(ang) * w, py = cy + Math.cos(ang) * w;
    const qx = cx + Math.sin(ang) * w, qy = cy - Math.cos(ang) * w;
    const o = [];
    for (const p of [[cx, cy], [px, py], [x1, y1], [qx, qy], [cx, cy], [x1, y1]]) o.push(p[0], p[1], cz, c[0], c[1], c[2]);
    return o;
  };
  return [...hand(0.09, hourAng, 0.012), ...hand(0.13, minAng, 0.008)];
}
function animatedParts(t, frame) {
  const out = [];
  out.push(wallClockHands(t));
  // cerradura gira 120-124.5 (en la puerta, plano z 9.54)
  if (t >= 120 && t < 132) {
    const k = easeInOut(clamp((t - 120) / 4.5));
    out.push(transformTris(DYN['puer_cerr'], { rz: k * 1.6, px: 0.44, py: 1.35, pz: 9.54, ty: -0.02 * k }));
  } else out.push(DYN['puer_cerr']);
  // hoja de la foto: cuelga hasta 133, cae 133-138.5
  if (t < 133) {
    out.push(DYN['hoja']);
  } else {
    const k = clamp((t - 133) / 4.5);
    const fall = easeInOut(k);
    out.push(transformTris(DYN['hoja'], {
      rz: fall * 1.9, rx: fall * 0.12,
      px: -0.80, py: 1.56, pz: 8.08,
      ty: -fall * 1.42, tz: fall * 0.10, tx: fall * 0.06,
    }));
  }
  // puerta se abre 146-150.5 (bisagra x=-0.51, plano z 9.62) — se abre hacia dentro
  if (t >= 146) {
    const k = easeInOut(clamp((t - 146) / 4.0)) * 0.85;
    for (const name of ['puerta', 'puer_panel', 'puer_tira']) {
      out.push(transformTris(DYN[name], { ry: k, px: -0.51, py: 0, pz: 9.62 }));
    }
  } else {
    for (const name of ['puerta', 'puer_panel', 'puer_tira']) out.push(DYN[name]);
  }
  // aro y cara del reloj (estáticos pero dinámicos por nombre)
  out.push(DYN['reloj_aro']);
  if (t >= 129) out.push(transformTris(DYN['reloj_cara'], { tint: [0.30, 0.30, 0.36] }));
  else out.push(DYN['reloj_cara']);
  return out;
}

// ---------------------------------------------------------------- cámaras
function camFor(c, t) {
  const q = (t - c.t0) / (c.t1 - c.t0);
  const RD = ramonPos(t).p;
  const DOOR_Z = 9.55;
  switch (c.cam) {
    case 'hook_ext':   return { eye: [-3.4 + 0.3 * q, 1.75, 14.8 - 0.5 * q], center: [0.2, 1.5, 9.62], fov: 1.0 };
    case 'street':     return { eye: [-9, 2.3, 26 - 1 * q], center: [6, 1.0, 26], fov: 1.05 };
    case 'letter':     return { eye: [-2.2, 1.9, 30.5], center: [0, 1.2, 30], fov: 1.1 };
    case 'letter2':    return { eye: [-1.2, 1.7, 29.8], center: [0, 1.2, 30], fov: 1.05 };
    case 'street_empty': return { eye: [8, 1.9, 27], center: [-6, 1.1, 27], fov: 1.05 };
    case 'street2':    return { eye: [-6.5, 2.0, 24 + 1.2 * q], center: [2, 1.2, 10.8], fov: 1.0 };
    case 'push_door':  return { eye: [0.3, 1.65, 14.5 - 2.5 * easeInOut(q)], center: [0, 1.4, 9.62], fov: 0.95 };
    case 'salon_wide': return { eye: [1.7, 1.85, 4.35 - 0.2 * q], center: [-0.7, 0.85, 1.3], fov: 1.04 };
    case 'tv_side':    return { eye: [2.05, 1.25, 3.9], center: [-0.05, 0.85, 0.5], fov: 0.95 };
    case 'clock_cu':   return { eye: [0.0, 2.04, 1.35 - 0.25 * q], center: [0, 2.05, 0.10], fov: 0.62 };
    case 'dad_rise':   return { eye: [2.45, 1.9, 1.7], center: [RD[0], 1.2, RD[1]], fov: 0.85 };
    case 'kitchen':    return { eye: [-1.7, 1.6, 0.3], center: [2.3, 1.0, 2.05], fov: 0.8 };
    case 'photos_pan': return { eye: [0.6, 1.55, 7.1 - 0.5 * q], center: [-0.85, 1.45, 6.8], fov: 0.8 };
    case 'sofa_sit':   return { eye: [1.75, 1.45, 3.95 - 0.2 * q], center: [-0.4, 1.0, 2.4], fov: 0.98 };
    case 'quiet_wide': return { eye: [-1.9, 1.85, 4.8], center: [0.4, 0.9, 1.6], fov: 1.04 };
    case 'dad_cu':     return { eye: [1.95, 1.6, 3.8], center: [-0.4, 1.3, 2.45], fov: 0.78 };
    case 'door_hall':  return { eye: [0.25, 1.5, 5.75], center: [0, 1.3, DOOR_Z], fov: 0.98 };
    case 'knocks3':    return { eye: [0.25, 1.5, 6.3], center: [0, 1.3, DOOR_Z], fov: 0.98 };
    case 'door_cu':    return { eye: [0.55, 1.4, 8.55], center: [0.25, 1.25, DOOR_Z], fov: 0.85 };
    case 'dad_rise2':  return { eye: [0.6, 2.35, 1.2], center: [RD[0], 1.15, RD[1]], fov: 0.85 };
    case 'peephole':   return { eye: [0.3, 1.55, 10.4], center: [-2.5, 0.9, 24], fov: 1.3 };
    case 'photos_cu':  return { eye: [-0.35, 1.55, 9.4], center: [-0.86, 1.5, 8.1], fov: 0.9 };
    case 'dad_cu2':    return { eye: [1.1, 1.7, 3.0], center: [-0.35, 1.3, 6.7], fov: 0.8 };
    case 'knocks12':   return { eye: [-0.05, 1.48, 5.0], center: [0.05, 1.3, DOOR_Z], fov: 0.9 };
    case 'door_dark':  return { eye: [0.55, 1.45, 7.3], center: [0.05, 1.3, DOOR_Z], fov: 0.95 };
    case 'kids_stairs':return { eye: [-0.6, 1.6, 4.7], center: [0.78, 1.15, 5.8], fov: 0.9 };
    case 'clock_cu2':  return { eye: [0.0, 2.04, 1.2], center: [0, 2.05, 0.10], fov: 0.58 };
    case 'dad_walk_door': return { eye: [0.4, 1.6, 5.3], center: [RD[0], 1.2, RD[1] + 0.6], fov: 0.95 };
    case 'door_cu2':   return { eye: [0.5, 1.5, 7.2], center: [0.05, 1.35, 9.5], fov: 0.85 };
    case 'salon_quiet':return { eye: [-2.0, 1.9, 4.9], center: [0.5, 0.9, 1.8], fov: 1.05 };
    case 'lock_cu':    return { eye: [0.30, 1.42, 8.72 + 0.04 * q], center: [0.44, 1.35, 9.54], fov: 0.62 };
    case 'lights_out': return { eye: [1.9, 1.75, 4.5], center: [-0.6, 0.95, 1.4], fov: 1.06 };
    case 'dark_clock': return { eye: [0.0, 2.05, 0.9], center: [0, 2.05, 0.10], fov: 0.52 };
    case 'sheet_fall': return { eye: [-0.28, 1.58, 9.3], center: [-0.86, 1.35, 8.15], fov: 0.85 };
    case 'photo_cu':   return { eye: [-0.25, 1.52, 9.2], center: [-0.88, 1.52, 8.15], fov: 0.72 };
    case 'dad_back':   return { eye: [0.52, 1.5, 6.9], center: [RD[0], 1.2, RD[1]], fov: 0.9 };
    case 'door_open':  return { eye: [0.4, 1.5, 7.7], center: [0, 1.4, 9.55], fov: 0.95 };
    case 'doorway':    return { eye: [0.15, 1.5, 7.3], center: [0, 1.42, 9.6], fov: 1.0 };
    case 'hall_sil':   return { eye: [0.28, 1.5, 5.45], center: [0.0, 1.35, 9.0], fov: 0.95 };
    case 'sil_closer': return { eye: [0.3, 1.5, 5.95], center: [0.0, 1.4, 8.35], fov: 0.95 };
    case 'final_push': return { eye: [0.15, 1.5, 5.5 - 0.6 * q], center: [0.05, 1.35, 8.0], fov: 0.9 };
    case 'card':       return { eye: [0.3, 1.5, 5.9], center: [0.0, 1.3, 7.5], fov: 0.9 };
  }
}

// ---------------------------------------------------------------- render
const R = new Render(W, H);
const NIGHT_T = [10, 18, 36], NIGHT_M = [22, 38, 66], NIGHT_H = [74, 92, 122];
const FOGC = [74, 92, 122];
const INNER_CAMS = new Set(['salon_wide', 'tv_side', 'clock_cu', 'dad_rise', 'kitchen', 'photos_pan', 'sofa_sit', 'quiet_wide', 'dad_cu', 'door_hall', 'knocks3', 'door_cu', 'dad_rise2', 'photos_cu', 'dad_cu2', 'knocks12', 'door_dark', 'kids_stairs', 'clock_cu2', 'dad_walk_door', 'door_cu2', 'salon_quiet', 'lock_cu', 'lights_out', 'dark_clock', 'sheet_fall', 'photo_cu', 'dad_back', 'door_open', 'doorway', 'hall_sil', 'sil_closer', 'final_push', 'card']);
const STREET_CAMS = new Set(['street', 'letter', 'letter2', 'street_empty', 'street2', 'peephole']);
const LAMP_POS = [-2.18, 1.62, 0.85];
const TV_POS = [0, 0.98, 0.42];

function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }

function renderScene(t, frame) {
  const c = cutAt(t);
  const cam = camFor(c, t);
  const rng = mulberry32(frame * 104729 + 7);
  let shake = 0;
  for (const kt of KNOCK_ALL) { const d = t - kt; if (d >= 0 && d < 0.3) shake = Math.max(shake, (0.3 - d) * 0.05); }
  if (t >= 146 && t < 150.5) shake = 0.012;
  R.cam([cam.eye[0] + (rng() - 0.5) * shake, cam.eye[1] + (rng() - 0.5) * shake, cam.eye[2]], cam.center, cam.fov);
  R.sun = norm3([-0.5, -0.6, 0.3]);
  R.hor = FOGC;
  R.fogNear = 6; R.fogFar = 40; R.fogMax = 0.55;
  R.gradBg(NIGHT_T, NIGHT_M, NIGHT_H);
  if (INNER_CAMS.has(c.cam)) {
    R.gradBg([26, 20, 16], [34, 26, 20], [58, 42, 30]);
    R.hor = [58, 42, 30];
    R.fogNear = 5; R.fogFar = 26; R.fogMax = 0.35;
  }
  R.clearDepth();
  // OJO: [...arrDeChunks] NO aplana — deja objetos Float32Array dentro del array y mesh()
  // lee NaN. Usar concatTris (aplanado real a Float32Array).
  const tris = concatTris(
    WALLS,
    ...STATIC_PARTS,
    ...animatedParts(t, frame),
    buildRamon(t, frame),
    buildKids(t),
    buildVisitor(t),
  );
  if (process.env.DEBUG_OCC) {
    // informe de ocupación de pantalla por chunk: identifica bloqueos de cámara
    const times = process.env.DEBUG_OCC.split(',').map(Number);
    const tn = Number(t.toFixed(2));
    if (times.includes(tn)) {
      const groups = [['WALLS', [WALLS]], ...STATIC_PARTS.map((p, i) => ['S' + i + ':' + Object.keys(GLB.parts).filter((n) => !SKIP.has(n) && !DYNAMIC_NAMES.has(n))[i] || 'S' + i, [p]]), ...animatedParts(t, frame).map((p, i) => ['D' + i, [p]]), ['RAMON', [buildRamon(t, frame)]], ['KIDS', [buildKids(t)]], ['VISIT', [buildVisitor(t)]]];
      console.log(`--- ocupacion t=${tn} cam=${c.cam}`);
      for (const [nm, ch] of groups) {
        if (!ch.length || (ch[0].length || 0) === 0) continue;
        let mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
        for (const arr of ch) for (let i = 0; i < arr.length; i += 12) for (let v = 0; v < 3; v++) for (let a = 0; a < 3; a++) { const val = arr[i + v * 3 + a]; if (Number.isFinite(val)) { mn[a] = Math.min(mn[a], val); mx[a] = Math.max(mx[a], val); } }
        R.clearDepth();
        for (const arr of ch) R.mesh(arr);
        let n = 0, sx = 0, sy = 0, x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
        for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) {
          if (R.depth[y * W + x] < 1e8) { n++; sx += x; sy += y; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
        }
        if (n > 60) console.log(`  ${nm.padEnd(10)} px=${String(n).padStart(6)} centro=(${(sx / n) | 0},${(sy / n) | 0}) caja=[${x0},${y0}..${x1},${y1}] mundo x ${mn[0].toFixed(2)}..${mx[0].toFixed(2)} y ${mn[1].toFixed(2)}..${mx[1].toFixed(2)} z ${mn[2].toFixed(2)}..${mx[2].toFixed(2)}`);
      }
    }
  }
  R.mesh(tris);
  if (STREET_CAMS.has(c.cam)) {
    R.billboard(18, 26, 60, 2.8, 215, 224, 248);
    for (let i = 0; i < 5; i++) R.billboard(-12 + i * 6, 3.4, 22 + (i % 2) * 4, 0.14, 255, 206, 130);
    for (const hx of [-14, -7, 7, 14]) R.billboard(hx - 1.2, 1.85, 29.85, 0.07, 210, 190, 150);
    if (c.cam === 'peephole') R.billboard(-4.5, 3.1, 24, 0.55, 235, 210, 160);
  }
}

// ---------------------------------------------------------------- post
function post(t, frame) {
  const d = R.d;
  const rng = mulberry32(frame * 2654435761 + 9);
  const c = cutAt(t);
  const lampOn = t < 125 ? 1 : (t < 129 ? 1 - (t - 125) / 4 : 0);
  const lampFlick = (t >= 116 && t < 120) || t >= 160 ? (rng() < 0.12 ? 0.3 : 1) : 1;
  const tvOn = t >= 27 && t < 56 ? 1 : 0;
  const darkScene = t >= 129 && t < 172;
  const expo = darkScene ? 1.38 : 1.62;
  for (let i = 0; i < W * H; i++) {
    const j = i * 4;
    d[j] = Math.min(255, d[j] * expo);
    d[j + 1] = Math.min(255, d[j + 1] * expo * 0.985);
    d[j + 2] = Math.min(255, d[j + 2] * expo * 1.06);
  }
  const glow = (pos, rad, amp, col) => {
    const pr = R.proj(pos);
    if (!pr || pr[0] < -80 || pr[0] > W + 80 || pr[1] < -80 || pr[1] > H + 80) return;
    const cx = pr[0], cy = pr[1], zfall = clamp(1 - pr[2] / 14);
    for (let y = Math.max(0, cy - rad * 2) | 0; y < Math.min(H, cy + rad * 2); y++) {
      for (let x = Math.max(0, cx - rad * 2) | 0; x < Math.min(W, cx + rad * 2); x++) {
        const dx = x - cx, dy = (y - cy) * 1.1;
        const dist = Math.sqrt(dx * dx + dy * dy) / rad;
        if (dist > 2) continue;
        const a = amp * clamp(1 - dist / 2) * zfall;
        if (a <= 0.004) continue;
        const j = (y * W + x) * 4;
        d[j] = Math.min(255, d[j] + col[0] * a);
        d[j + 1] = Math.min(255, d[j + 1] + col[1] * a);
        d[j + 2] = Math.min(255, d[j + 2] + col[2] * a);
      }
    }
  };
  if (INNER_CAMS.has(c.cam)) {
    if (lampOn > 0) glow(LAMP_POS, 90, 0.22 * lampOn * lampFlick, [255, 190, 120]);
    if (tvOn) glow(TV_POS, 70, 0.10 + 0.06 * rng(), [130, 160, 210]);
  }
  if (c.cam === 'peephole') {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const dx = (x / W - 0.5) * 2, dy = (y / H - 0.5) * 2;
      const rr = Math.sqrt(dx * dx + dy * dy);
      if (rr > 0.72) { const k = clamp((rr - 0.72) / 0.35); const j = (y * W + x) * 4; const q2 = 1 - k * k;
        d[j] *= q2; d[j + 1] *= q2; d[j + 2] = Math.min(255, d[j + 2] * q2 + 8 * k); }
      else if (rr > 0.55) { const k = (rr - 0.55) / 0.17; const j = (y * W + x) * 4; const q2 = 1 - 0.25 * k * k;
        d[j] *= q2; d[j + 1] *= q2; d[j + 2] *= q2; }
    }
  }
  // bloom
  const bw = W >> 2, bh = H >> 2;
  const bl = new Float32Array(bw * bh * 3);
  for (let y = 0; y < H; y += 4) for (let x = 0; x < W; x += 4) {
    const j = (y * W + x) * 4;
    if (d[j] + d[j + 1] + d[j + 2] > 660) { const bi = ((y >> 2) * bw + (x >> 2)) * 3; bl[bi] = d[j]; bl[bi + 1] = d[j + 1]; bl[bi + 2] = d[j + 2]; }
  }
  for (let pass = 0; pass < 2; pass++) {
    const cp = Float32Array.from(bl);
    for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) {
      const i = (y * bw + x) * 3;
      for (let k = 0; k < 3; k++) bl[i + k] = (cp[i - 3 + k] + cp[i + 3 + k] + cp[i - bw * 3 + k] + cp[i + bw * 3 + k] + cp[i + k] * 2) / 6;
    }
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const bi = ((y >> 2) * bw + (x >> 2)) * 3;
    const j = (y * W + x) * 4;
    d[j] = Math.min(255, d[j] + bl[bi] * 0.30);
    d[j + 1] = Math.min(255, d[j + 1] + bl[bi + 1] * 0.30);
    d[j + 2] = Math.min(255, d[j + 2] + bl[bi + 2] * 0.30);
  }
  const grain = (rng() - 0.5) * 2;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const j = (y * W + x) * 4;
    const dx = (x / W - 0.5) * 2, dy = (y / H - 0.5) * 2;
    const v = 1 - 0.42 * clamp((dx * dx + dy * dy - 0.22) / 1.1);
    const gn = 1 + 0.009 * grain;
    d[j] = Math.min(255, d[j] * v * gn); d[j + 1] = Math.min(255, d[j + 1] * v * gn); d[j + 2] = Math.min(255, d[j + 2] * v * gn);
    d[j + 3] = 255;
  }
}

// ---------------------------------------------------------------- overlays
function overlays(cv, t, frame) {
  const c = cutAt(t);
  if (t < 4.0) {
    cv.drawText('A LAS 3:12, NADIE ABRE.', W / 2, 120, 3, [242, 236, 220], 4, [10, 8, 10], null, 'c');
    cv.drawText('LA REGLA DE LAS 3:12', W / 2, 190, 2, [255, 190, 110], 3, [10, 8, 10], null, 'c');
    cv.drawText('LORE · UN PUEBLO. UNA REGLA.', W / 2, 830, 1, [200, 206, 220], 2, [10, 8, 10], null, 'c');
  }
  if (c.cam === 'letter' || c.cam === 'letter2') {
    const dark = Math.min(1, (t - 7.6) / 0.5);
    cv.fillRect(0, 0, W, H, 6, 6, 8, 0.55 * dark);
    const px = 46, py = 200, pw = W - 92, ph = 560;
    cv.fillRect(px, py, pw, ph, 214, 206, 188, 0.94 * dark);
    cv.fillRect(px, py, pw, 8, 120, 100, 80, 0.9 * dark);
    cv.fillRect(px, py + ph - 8, pw, 8, 120, 100, 80, 0.9 * dark);
    const n1w = clamp((t - 5.0) / DURS.n1), n2w = clamp((t - 11.0) / DURS.n2);
    const lines1 = ['14 DE MARZO DE 1987', '', 'A TODAS LAS FAMILIAS', 'DE ROCALBA.'];
    const lines2 = ['LA REGLA ES UNA:', '', 'A LAS 3:12 DE LA', 'MADRUGADA, NADIE', 'ABRE LA PUERTA.'];
    let shown1 = Math.floor(n1w * lines1.join('\n').length);
    let shown2 = Math.floor(n2w * lines2.join('\n').length);
    let y = py + 70;
    for (const ln of lines1) {
      const vis = ln.slice(0, Math.max(0, shown1)); shown1 -= ln.length + 1;
      if (vis) cv.drawText(vis, W / 2, y, 2, [40, 32, 24], 0, [0, 0, 0], null, 'c');
      y += 46;
    }
    y += 26;
    for (const ln of lines2) {
      const vis = ln.slice(0, Math.max(0, shown2)); shown2 -= ln.length + 1;
      if (vis) cv.drawText(vis, W / 2, y, 2, [120, 40, 32], 0, [0, 0, 0], null, 'c');
      y += 46;
    }
    if (t > 15) cv.drawText('ROCALBA', W / 2, py + ph - 60, 2, [90, 70, 55], 0, [0, 0, 0], null, 'c');
  }
  if (t >= 27 && t < T_CARD) {
    let hhmm = '02:57';
    if (t >= 56) hhmm = '02:59';
    if (t >= 104) hhmm = '03:09';
    if (t >= 129) hhmm = '03:12';
    const blink = Math.floor(t * 2) % 2 === 0 ? 255 : 150;
    cv.drawText(hhmm, W - 70, 56, 1, [blink, 220, 190], 2, [8, 8, 10], null, 'c');
  }
  const sub = SUBS.find((b) => t >= b.t0 && t < b.t1);
  if (sub) {
    const col = sub.who === 'N' ? COL_N : (sub.who === 'P' ? COL_P : COL_V);
    const pop = clamp((t - sub.t0) / 0.12);
    const sc = 0.85 + 0.15 * easeOutBack(pop);
    const y = 806;
    if (sub.l2) {
      cv.drawText(sub.l1, W / 2, y - Math.round(13 * sc), 2, col, 3, [8, 6, 8], null, 'c');
      cv.drawText(sub.l2, W / 2, y + Math.round(15 * sc), 2, col, 3, [8, 6, 8], null, 'c');
    } else cv.drawText(sub.l1, W / 2, y, 2, col, 3, [8, 6, 8], null, 'c');
  }
  if (t >= 150.8 && t < 155 && Math.floor(t * 1.5) % 2 === 0) {
    cv.drawText('SON LAS 3:12.', W / 2, 500, 3, [255, 110, 100], 4, [10, 6, 8], null, 'c');
  }
  if (t >= T_CARD) {
    const ct = t - T_CARD;
    cv.fillRect(0, 0, W, H, 8, 8, 12, 0.62);
    if (ct > 0.1) cv.drawText(CARD.pregunta, W / 2, 170, 3, [245, 240, 225], 4, [10, 8, 12], null, 'c');
    if (ct > 0.5) {
      const pu = 1 + 0.04 * Math.sin(ct * 3.1);
      const bw = Math.round(300 * pu), bh = 56, by = 300;
      cv.fillRect(W / 2 - bw / 2, by - bh / 2, bw, bh, 26, 10, 10, 0.96);
      cv.drawText('A', W / 2 - bw / 2 - 26, by, 3, [255, 130, 100], 3, [10, 8, 12], null, 'c');
      cv.drawText(CARD.opciones[0].texto, W / 2 + 6, by, 2, [255, 130, 100], 3, [0, 0, 0], null, 'c');
    }
    if (ct > 0.8) {
      const bw = 300, bh = 56, by = 396;
      cv.fillRect(W / 2 - bw / 2, by - bh / 2, bw, bh, 8, 22, 30, 0.96);
      cv.drawText('B', W / 2 - bw / 2 - 26, by, 3, [130, 220, 255], 3, [10, 8, 12], null, 'c');
      cv.drawText(CARD.opciones[1].texto, W / 2 + 6, by, 2, [130, 220, 255], 3, [0, 0, 0], null, 'c');
    }
    if (ct > 1.4) cv.drawText(CARD.cta, W / 2, 500, 3, [255, 214, 120], 4, [12, 9, 6], null, 'c');
    if (ct > 2.0) {
      cv.drawText('LA PARTE 2 SALE DE', W / 2, 570, 2, [215, 219, 232], 2, [10, 8, 12], null, 'c');
      cv.drawText('TU COMENTARIO', W / 2, 604, 2, [215, 219, 232], 2, [10, 8, 12], null, 'c');
      cv.drawText('PISTA: CUENTA LOS GOLPES', W / 2, 680, 1, [190, 196, 210], 2, [10, 8, 12], null, 'c');
    }
  }
}

function renderFrame(frame, outPath) {
  const t = frame / FPS;
  const cv = new Canvas(W, H);
  renderScene(t, frame);
  if (process.env.DEBUG_PIX) {
    for (const s of process.env.DEBUG_PIX.split(';')) {
      const [x, y] = s.split(',').map(Number);
      console.log(`  (${x},${y}) depth=${R.depth[y * W + x].toFixed(3)} rgb=${R.d[(y * W + x) * 4]},${R.d[(y * W + x) * 4 + 1]},${R.d[(y * W + x) * 4 + 2]}`);
    }
  }
  post(t, frame);
  R.blitInto(cv, 0);
  overlays(cv, t, frame);
  cv.savePNG(outPath);
}

// ---------------------------------------------------------------- CLI
if (ONLY) {
  fs.mkdirSync('prev', { recursive: true });
  for (const f of ONLY) {
    renderFrame(f, `prev/casa_${String(f).padStart(5, '0')}.png`);
    console.log(`frame ${f} (t=${(f / FPS).toFixed(2)}) ok`);
  }
  process.exit(0);
}
if (!process.env.FORK) {
  const errs = [...validateCuts(), ...validateCard()];
  for (const L of LINES) if (L.end > T_CARD) errs.push(`clip ${L.id} cruza tarjeta`);
  for (const kt of KNOCK_ALL) if (kt >= T_CARD) errs.push('golpe tras tarjeta');
  if (errs.length) { console.error('VALIDACIÓN:\n' + errs.join('\n')); process.exit(1); }
  console.log(`LA REGLA DE LAS 3:12 · ${NF} frames · ${DUR} s · ${CUTS.length} cortes · ${Object.keys(GLB.parts).length} piezas sculta · validación OK`);
  const { fork } = require('child_process');
  const T0 = Date.now();
  fs.mkdirSync(OUT, { recursive: true });
  let done = 0;
  for (const w of ['0', '1']) {
    fork(__filename, [], { env: { ...process.env, FORK: w } }).on('exit', () => {
      if (++done === 2) console.log(`TOTAL ${NF} frames ${((Date.now() - T0) / 1000).toFixed(1)} s OK`);
    });
  }
} else {
  const half = Math.ceil(NF / 2);
  const w = Number(process.env.FORK);
  const a = w === 0 ? 0 : half, b = w === 0 ? half : NF;
  fs.mkdirSync(OUT, { recursive: true });
  for (let f = a; f < b; f++) renderFrame(f, path.join(OUT, `f${String(f).padStart(5, '0')}.png`));
  console.log(`worker ${w}: frames ${a}..${b - 1} OK`);
}
