'use strict';
// qa.js — QA + Oráculo de Escena 3D (oracle.js) para Episodio 04 «LA ESTACIÓN CERO» (120s, 432x768@24).
const fs = require('fs');
const engine = require('./main.js');
const oracle = require('../oracle.js');

const FAILS = [];
function check(name, ok, detail) {
  console.log((ok ? '  OK  ' : '  FAIL') + ' ' + name + (detail ? ' — ' + detail : ''));
  if (!ok) FAILS.push(name);
}

console.log('1. PLAN + ORÁCULO ESTRUCTURAL');
try {
  engine.validatePlan(engine.PLAN);
  check('plan.json válido', true, 'episodio ' + engine.PLAN.episodio + ' · ' + engine.PLAN.tema +
    ' · ' + engine.N + ' frames (' + engine.W + 'x' + engine.H + '@' + engine.FPS + ')');
} catch (e) {
  check('plan.json válido', false, e.message);
  process.exit(1);
}

const cutErrs = oracle.validateCuts(engine.CUTS, engine.PLAN.tiempos.duracion, engine.CTA_T, 4.5);
check('oráculo de cortes (<= 4.5s)', cutErrs.length === 0, cutErrs.length ? cutErrs.join('; ') : engine.CUTS.length + ' cortes OK');

const dlgErrs = oracle.validateDialogueTimeline(engine.DIALOGUES, 21);
check('oráculo de diálogos (sin solapes)', dlgErrs.length === 0, dlgErrs.length ? dlgErrs.join('; ') : engine.DIALOGUES.length + ' diálogos OK');

const subErrs = oracle.validateDialogueTimeline(engine.SUB_CHUNKS, 21);
check('oráculo de subtítulos (<= 21 chars)', subErrs.length === 0, subErrs.length ? subErrs.join('; ') : engine.SUB_CHUNKS.length + ' bloques OK');

const cardErrs = oracle.validateChoiceCard(engine.buildChoiceCardSpec());
check('oráculo tarjeta A/B (contraste y reglas)', cardErrs.length === 0, cardErrs.length ? cardErrs.join('; ') : 'contraste y CTA OK');

// muestras clave en los 5 escenarios (frame -> expectativa de oráculo)
const SAMPLES = [
  ['frame 0 gancho andén', 0, r => {
    check('andén f0: cobertura depth > 0.6', r.oracleInfo.depthCov > 0.6, 'cov=' + r.oracleInfo.depthCov);
    check('andén f0: sin colisión cámara', r.oracleInfo.wallHits.length === 0, 'hits=' + r.oracleInfo.wallHits.length);
  }],
  ['sala de control', 260, r => check('control: escena visible', r.stats.std > 12 && r.oracleInfo.depthCov > 0.7, 'std=' + r.stats.std.toFixed(1) + ' cov=' + r.oracleInfo.depthCov)],
  ['CÁM 02 entidad visible', 710, r => {
    check('cam02: entidad visible en Z-buffer', r.oracleInfo.entityVis && r.oracleInfo.entityVis.visible, JSON.stringify(r.oracleInfo.entityVis));
    check('cam02: HUD REC rojo', r.stats.red > 80, 'red=' + r.stats.red);
  }],
  ['vagón ventanilla', 1310, r => check('vagón: entidad en ventanilla visible', r.oracleInfo.entityVis && r.oracleInfo.entityVis.visible, JSON.stringify(r.oracleInfo.entityVis))],
  ['túnel persecución', 1760, r => check('túnel: entidad al fondo visible', r.oracleInfo.entityVis && r.oracleInfo.entityVis.visible, JSON.stringify(r.oracleInfo.entityVis))],
  ['subestación A/B', 2080, r => check('subestación: A ámbar y B teal presentes', r.stats.amber > 200 && r.stats.teal > 200, 'A=' + r.stats.amber + ' B=' + r.stats.teal)],
  ['clímax irrupción', 2400, r => check('clímax: entidad visible + rojo', r.oracleInfo.entityVis && r.oracleInfo.entityVis.visible && r.stats.red > 500, 'red=' + r.stats.red)],
  ['freeze A u B', 2600, r => check('freeze: A y B coloreados', r.stats.amber > 300 && r.stats.teal > 300, 'A=' + r.stats.amber + ' B=' + r.stats.teal)],
  ['tarjeta CTA', 2780, r => check('CTA: tarjeta crema/A/B/rojo', r.stats.cream > 500 && r.stats.amber > 200 && r.stats.teal > 200, 'cream=' + r.stats.cream)],
];

let framesDir = null, audioPath = null;
const argv = process.argv.slice(2);
for (let k = 0; k < argv.length; k++) {
  if (argv[k] === '--frames-dir') framesDir = argv[++k];
  else if (argv[k] === '--audio') audioPath = argv[++k];
}

console.log('2. FRAMES');
if (framesDir) {
  try {
    const files = fs.readdirSync(framesDir).filter(f => f.startsWith('f') && f.endsWith('.png'));
    check('número de PNGs', files.length === engine.N, files.length + '/' + engine.N);
  } catch (e) { check('número de PNGs', false, e.message); }
} else check('número de PNGs', true, '(omitido: sin --frames-dir)');

console.log('3. ORÁCULO 3D POR FOTOGRAMAS');
for (const [tag, idx, asserts] of SAMPLES) {
  const r = engine.renderFrame(idx, null);
  check(tag + ': luminancia sana', r.stats.mean > 4 && r.stats.mean < 240, 'mean=' + r.stats.mean.toFixed(1));
  asserts(r);
}

console.log('4. AUDIO');
if (!audioPath) {
  check('audio', true, '(omitido: sin --audio)');
} else {
  try {
    const buf = fs.readFileSync(audioPath);
    let off = 12, fmt = null, data = null;
    while (off + 8 <= buf.length) {
      const id = buf.toString('ascii', off, off + 4);
      const size = buf.readUInt32LE(off + 4);
      if (id === 'fmt ') fmt = { sr: buf.readUInt32LE(off + 8 + 4) };
      if (id === 'data') { data = buf.subarray(off + 8, off + 8 + size); break; }
      off += 8 + size + (size % 2);
    }
    const n = Math.floor(data.length / 2);
    let peak = 0, sum2 = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.abs(data.readInt16LE(i * 2)) / 32767;
      if (v > peak) peak = v;
      sum2 += v * v;
    }
    const rms = Math.sqrt(sum2 / n);
    const dur = n / fmt.sr;
    check('audio: duración', Math.abs(dur - engine.PLAN.tiempos.duracion) < 0.5, dur.toFixed(2) + 's');
    check('audio: pico sin clipear', peak >= 0.5 && peak <= 1.0, 'peak=' + peak.toFixed(3));
    check('audio: nivel medio audible', rms > 0.02, 'rms=' + rms.toFixed(3));
  } catch (e) { check('audio', false, e.message); }
}

console.log('');
if (FAILS.length) { console.log('QA: ' + FAILS.length + ' FALLOS -> ' + FAILS.join(' | ')); process.exit(1); }
console.log('QA: TODO CORRECTO');
