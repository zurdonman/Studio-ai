'use strict';
// qa.js — QA para Episodio 03 (Terror / Suspense: Pasillo 404, 360x640 @ 30fps).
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
    ' · ' + engine.N + ' frames (' + engine.W + 'x' + engine.H + ')');
} catch (e) {
  check('plan.json válido', false, e.message);
  process.exit(1);
}

const SAMPLES = [
  ['hook pasillo', 45, s => check('hook: escena con contraste', s.std > 5, 'std=' + s.std.toFixed(1))],
  ['figura lejos', 225, s => check('entidad lejos: escena visible', s.std > 4, 'std=' + s.std.toFixed(1))],
  ['apagón ojos', 252, s => check('apagón: oscuro pero no negro absoluto', s.mean > 2 && s.mean < 35, 'mean=' + s.mean.toFixed(1))],
  ['dos puertas A/B', 460, s => check('puertas: insignias A y B visibles', s.amber > 50 && s.teal > 50, 'A=' + s.amber + ' B=' + s.teal)],
  ['susto rojo', 602, s => check('susto: alerta roja presente', s.red > 250, 'red=' + s.red)],
  ['freeze A u B', 635, s => check('freeze: letras A y B coloreadas', s.amber > 120 && s.teal > 120, 'A=' + s.amber + ' B=' + s.teal)],
  ['tarjeta CTA', 730, s => check('CTA: tarjeta visible', s.cream > 400 && s.red > 200, 'cream=' + s.cream + ' red=' + s.red)],
];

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
  console.log('3. FOTOGRAMAS');
  for (const [tag, idx, asserts] of SAMPLES) {
    const r = engine.renderFrame(idx, null);
    check(tag + ': luminancia sana', r.stats.mean > 2 && r.stats.mean < 245, 'mean=' + r.stats.mean.toFixed(1));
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
    check('audio: pico sin clipear', peak >= 0.5 && peak <= 1.0, 'peak=' + peak.toFixed(3));
    check('audio: nivel medio audible', rms > 0.02, 'rms=' + rms.toFixed(3));
  } catch (e) { check('audio', false, e.message); }
}

console.log('');
if (FAILS.length) { console.log('QA: ' + FAILS.length + ' FALLOS -> ' + FAILS.join(' | ')); process.exit(1); }
console.log('QA: TODO CORRECTO');
