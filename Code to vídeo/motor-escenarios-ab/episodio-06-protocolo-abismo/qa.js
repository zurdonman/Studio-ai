'use strict';
// qa.js — Validacion integral de PROTOCOLO ABISMO EP. 1 (plan, textos, cortes, dialogos, oraculo 3D, PNGs y WAV)
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const { textoRepresentable } = require('../lib-clipping');
const oracle = require('../oracle');
const { renderFrame, CUTS, DIALOGUES, SUBTITLES, HERO_CHECKPOINTS, makeAssets } = require('./main');

const dir = __dirname;
const plan = JSON.parse(fs.readFileSync(path.join(dir, 'plan.json'), 'utf8'));

for (const k of Object.keys(plan.textos)) {
  assert(typeof plan.textos[k] === 'string' && plan.textos[k].length > 0, 'falta texto ' + k);
  assert(textoRepresentable(plan.textos[k].toUpperCase()), 'glifo faltante en ' + k + ': ' + plan.textos[k]);
}
for (const sb of SUBTITLES) {
  assert(sb.text.length <= 21, 'subtitulo supera 21 chars: ' + sb.text);
  assert(textoRepresentable(sb.text.toUpperCase()), 'glifo faltante en subtitulo: ' + sb.text);
}

const T = plan.tiempos;
assert(T.lore_fin < T.climax && T.climax < T.freeze && T.freeze < T.cta && T.cta < plan.salida.duracion, 'orden de tiempos invalido');

// Oraculo: cortes <= 4.5 s, dialogos sin solape
const cutErrs = oracle.validateCuts(CUTS.map((c, i) => ({ id: 'c' + i, ...c })), plan.salida.duracion, T.cta, 4.5);
assert.strictEqual(cutErrs.length, 0, 'errores en CUTS: ' + cutErrs.join('; '));

const dlgErrs = oracle.validateDialogueTimeline(DIALOGUES.map(d => ({ ...d, lines: [] })), 21);
assert.strictEqual(dlgErrs.length, 0, 'errores en DIALOGUES: ' + dlgErrs.join('; '));

const choiceErrs = oracle.validateChoiceCard({
  question: plan.textos.freeze_pregunta,
  options: [
    { label: plan.textos.opcion_a, boxColor: [16, 22, 32], textColor: plan.colores.A },
    { label: plan.textos.opcion_b, boxColor: [16, 22, 32], textColor: plan.colores.B },
  ],
  cta: plan.textos.cta_pregunta,
  promise: plan.textos.cta_pie,
  duration: plan.salida.duracion - T.freeze,
});
assert.strictEqual(choiceErrs.length, 0, 'errores en ChoiceCard: ' + choiceErrs.join('; '));

function lumaStats(buf, x0, y0, x1, y1, W) {
  let sum = 0, sum2 = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * W + x) * 4;
      const l = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
      sum += l; sum2 += l * l; n++;
    }
  }
  const m = sum / n;
  return { mean: m, std: Math.sqrt(Math.max(0, sum2 / n - m * m)) };
}

const W = plan.salida.ancho, H = plan.salida.alto, fps = plan.salida.fps;
const assets = makeAssets();

const checkMap = [
  { f: Math.round(1.5 * fps), name: 'hook_bridge' },
  { f: Math.round(10.0 * fps), name: 'lore_dome' },
  { f: Math.round(52.5 * fps), name: 'sub_descent' },
  { f: Math.round(65.5 * fps), name: 'reto_sonar' },
  { f: Math.round(84.5 * fps), name: 'corridor_buoy' },
  { f: Math.round(130.0 * fps), name: 'entity_mid' },
  { f: Math.round(142.0 * fps), name: 'hatch_wheel' },
  { f: Math.round(161.0 * fps), name: 'climax' },
  { f: Math.round(169.0 * fps), name: 'freeze_ab' },
  { f: Math.round(175.0 * fps), name: 'cta' },
];

for (const cp of checkMap) {
  const { canvas, R, heroBoxes, eye } = renderFrame(cp.f, assets);
  const st = lumaStats(canvas.d, 0, 0, W, H, W);
  assert(st.mean > 4 && st.mean < 230, `luminancia anomala en ${cp.name}: ${st.mean.toFixed(1)}`);
  assert(st.std > 6, `imagen plana en ${cp.name}: std=${st.std.toFixed(1)}`);
  if (eye && (cp.name === 'corridor_buoy' || cp.name === 'entity_mid' || cp.name === 'hatch_wheel' || cp.name === 'climax')) {
    const wallErr = oracle.checkCameraWalls(eye, [
      { min: [-4.0, -1.0, -16.0], max: [-1.85, 3.5, 4.0], name: 'muro_izq' },
      { min: [1.85, -1.0, -16.0], max: [4.0, 3.5, 4.0], name: 'muro_der' },
    ], 0.12);
    if (wallErr.length) throw new Error(cp.name + ': ' + wallErr[0]);
  }
  if (HERO_CHECKPOINTS[cp.name] && heroBoxes[HERO_CHECKPOINTS[cp.name]]) {
    const vis = oracle.inspectEntityVisibility(R, heroBoxes[HERO_CHECKPOINTS[cp.name]]);
    assert(vis.visible && vis.unoccluded >= 1, `oraculo 3D: objeto clave "${HERO_CHECKPOINTS[cp.name]}" ocluido o fuera de cuadro en ${cp.name} (unoccluded=${vis.unoccluded})`);
  }
}

function getArg(name) { const i = process.argv.indexOf(name); return i >= 0 ? process.argv[i + 1] : null; }
const framesDir = getArg('--frames-dir');
if (framesDir) {
  const total = Math.round(plan.salida.duracion * fps);
  const pngs = fs.readdirSync(framesDir).filter(f => /^f\d{5}\.png$/.test(f)).sort();
  assert.strictEqual(pngs.length, total, `se esperaban ${total} PNGs y hay ${pngs.length}`);
  console.log(`frames OK: ${pngs.length}/${total} + oraculo 3D`);
}
const audioPath = getArg('--audio');
if (audioPath) {
  const wav = fs.readFileSync(audioPath);
  assert.strictEqual(wav.toString('ascii', 0, 4), 'RIFF', 'WAV invalido');
  const sr = wav.readUInt32LE(24);
  const dataBytes = wav.readUInt32LE(40);
  const dur = dataBytes / (sr * 2);
  assert(Math.abs(dur - plan.salida.duracion) < 0.08, `duracion audio ${dur.toFixed(2)} != ${plan.salida.duracion}`);
  let peak = 0, sum2 = 0;
  for (let i = 44; i + 1 < wav.length; i += 2) {
    const s = Math.abs(wav.readInt16LE(i) / 32768);
    if (s > peak) peak = s;
    sum2 += s * s;
  }
  const rms = Math.sqrt(sum2 / (dataBytes / 2));
  assert(peak > 0.35 && peak <= 0.99, `pico audio fuera de rango: ${peak.toFixed(3)}`);
  assert(rms > 0.025, `audio demasiado bajo: rms=${rms.toFixed(3)}`);
  console.log(`audio OK: ${dur.toFixed(2)}s, sr=${sr}Hz, peak=${peak.toFixed(3)}, rms=${rms.toFixed(3)}`);
}
console.log('QA EP06 (PROTOCOLO ABISMO EP.1): TODO CORRECTO');
