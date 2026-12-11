'use strict';
// qa.js — QA automático para Episodio 02 (plan + PNGs + fotogramas en memoria + WAV).
const fs = require('fs');
const engine = require('./main.js');

const FAILS = [];
function check(name, ok, detail) {
  console.log((ok ? '  OK  ' : '  FAIL') + ' ' + name + (detail ? ' — ' + detail : ''));
  if (!ok) FAILS.push(name);
}

console.log('1. PLAN');
try {
  engine.validatePlan(engine.PLAN);
  check('plan.json válido', true, 'episodio ' + engine.PLAN.episodio + ' · ' + engine.PLAN.tema +
    ' · ' + engine.N + ' frames · impacto=' + engine.IMPACT_T + ' freeze=' + engine.FREEZE_T + ' cta=' + engine.CTA_T);
} catch (e) {
  check('plan.json válido', false, e.message);
  process.exit(1);
}

const SAMPLES = [
  ['intro cráter', 45, s => check('intro: escena con estructura', s.std > 6, 'std=' + s.std.toFixed(1)) ||
                            check('intro: insignias A y B', s.amber > 60 && s.teal > 60, 'A=' + s.amber + ' B=' + s.teal)],
  ['comparativa A/B', 220, s => check('comparativa: escena con estructura', s.std > 6, 'std=' + s.std.toFixed(1))],
  ['meteorito en caída', 390, s => check('caída: escena con estructura', s.std > 6, 'std=' + s.std.toFixed(1))],
  ['impacto', 429, s => check('impacto: banner blanco grande', s.white > 800, 'white=' + s.white)],
  ['freeze A u B', 500, s => check('freeze: letras A y B coloreadas', s.amber > 200 && s.teal > 200, 'A=' + s.amber + ' B=' + s.teal)],
  ['tarjeta CTA', 640, s => check('CTA: tarjeta crema visible', s.cream > 1500, 'cream=' + s.cream)],
  ['último frame', engine.N - 1, s => check('final: tarjeta crema visible', s.cream > 1500, 'cream=' + s.cream)],
];

function lumaCheck(tag, s) {
  check(tag + ': luminancia sana', s.mean > 4 && s.mean < 250, 'mean=' + s.mean.toFixed(1));
  check(tag + ': no plano', s.std > 2.5, 'std=' + s.std.toFixed(1));
}

let framesDir = null, audioPath = null, audioOnly = false;
const argv = process.argv.slice(2);
for (let k = 0; k < argv.length; k++) {
  if (argv[k] === '--frames-dir') framesDir = argv[++k];
  else if (argv[k] === '--audio') { audioPath = argv[++k]; audioOnly = audioPath === 'solo-audio'; }
}

console.log('2. FRAMES');
if (framesDir) {
  try {
    const files = fs.readdirSync(framesDir).filter(f => f.startsWith('f') && f.endsWith('.png'));
    check('número de PNGs', files.length === engine.N, files.length + '/' + engine.N);
  } catch (e) { check('número de PNGs', false, e.message); }
} else check('número de PNGs', true, '(omitido: sin --frames-dir)');

if (!audioOnly) {
  console.log('3. FOTOGRAMAS (muestra re-renderizada en memoria)');
  for (const [tag, idx, asserts] of SAMPLES) {
    const r = engine.renderFrame(idx, null);
    lumaCheck(tag, r.stats);
    asserts(r.stats);
  }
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
      if (id === 'fmt ') fmt = { ch: buf.readUInt16LE(off + 8 + 2), sr: buf.readUInt32LE(off + 8 + 4), bits: buf.readUInt16LE(off + 8 + 14) };
      if (id === 'data') { data = buf.subarray(off + 8, off + 8 + size); break; }
      off += 8 + size + (size % 2);
    }
    if (!fmt || !data) throw new Error('WAV sin fmt/data');
    const n = Math.floor(data.length / 2);
    let peak = 0, sum2 = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.abs(data.readInt16LE(i * 2)) / 32767;
      if (v > peak) peak = v;
      sum2 += v * v;
    }
    const rms = Math.sqrt(sum2 / n);
    const dur = n / fmt.sr;
    check('audio: duración', Math.abs(dur - engine.PLAN.tiempos.duracion) < 0.5, dur.toFixed(2) + 's vs plan ' + engine.PLAN.tiempos.duracion + 's');
    check('audio: pico sin clipear pero con cuerpo', peak >= 0.5 && peak <= 1.0, 'peak=' + peak.toFixed(3));
    check('audio: nivel medio audible', rms > 0.02, 'rms=' + rms.toFixed(3));
  } catch (e) { check('audio', false, e.message); }
}

console.log('');
if (FAILS.length) { console.log('QA: ' + FAILS.length + ' FALLOS -> ' + FAILS.join(' | ')); process.exit(1); }
console.log('QA: TODO CORRECTO');
