'use strict';
// qa.js — QA del motor «Escenario A/B» (filosofía plan_lint / frame_qa / audio_qa de las
// skills investigadas en ../README.md, implementada sin dependencias):
//   1. PLAN: revalida plan.json (claves, glifos 5x7, coherencia de tiempos con la física).
//   2. FRAMES: comprueba el número exacto de PNGs de un render.
//   3. FOTOGRAMAS: re-renderiza en memoria una muestra y afirma que cada zona del formato
//      tiene lo esperado (luminancia/varianza sanas, insignias A/B, banner blanco de
//      impacto, tarjeta crema del CTA...).
//   4. AUDIO: pico, RMS y duración del WAV (sin ffmpeg).
//
// Uso:
//   node qa.js --frames-dir /tmp/ctv_render/frames --audio /tmp/ctv_render/audio.wav
//   node qa.js --audio solo-audio
//   node qa.js            (solo validación de plan)

const fs = require('fs');
const engine = require('./main.js');

const FAILS = [];
function check(name, ok, detail) {
  console.log((ok ? '  OK  ' : '  FAIL') + ' ' + name + (detail ? ' — ' + detail : ''));
  if (!ok) FAILS.push(name);
}

// ---------- 1. plan ----------
console.log('1. PLAN');
try {
  engine.validatePlan(engine.PLAN);
  check('plan.json válido', true, 'episodio ' + engine.PLAN.episodio + ' · ' + engine.PLAN.tema +
    ' · ' + engine.N + ' frames · impacto=' + engine.IMPACT_T + ' freeze=' + engine.FREEZE_T + ' cta=' + engine.CTA_T);
} catch (e) {
  check('plan.json válido', false, e.message);
  process.exit(1);
}

// zonas de fotogramas a samplear: [etiqueta, índice, asertos]
const A = engine.AMBER, T = engine.TEAL;
const SAMPLES = [
  ['intro puentes', 45, s => check('intro: escena con estructura', s.std > 6, 'std=' + s.std.toFixed(1)) ||
                          check('intro: insignias A y B', s.amber > 60 && s.teal > 60, 'A=' + s.amber + ' B=' + s.teal)],
  ['planos A/B', 210, s => check('planos: escena con estructura', s.std > 6, 'std=' + s.std.toFixed(1))],
  ['vuelo roca', 240, s => check('vuelo: escena con estructura', s.std > 6, 'std=' + s.std.toFixed(1))],
  ['impacto', 363, s => check('impacto: banner blanco grande', s.white > 1000, 'white=' + s.white)],
  ['freeze A u B', 405, s => check('freeze: letras A y B coloreadas', s.amber > 200 && s.teal > 200, 'A=' + s.amber + ' B=' + s.teal)],
  ['tarjeta CTA', 600, s => check('CTA: tarjeta crema visible', s.cream > 1500, 'cream=' + s.cream)],
  ['último frame', engine.N - 1, s => check('final: tarjeta crema visible', s.cream > 1500, 'cream=' + s.cream)],
];

function lumaCheck(tag, s) {
  check(tag + ': luminancia sana', s.mean > 4 && s.mean < 250, 'mean=' + s.mean.toFixed(1));
  check(tag + ': no plano', s.std > 2.5, 'std=' + s.std.toFixed(1));
}

// ---------- 2/3. frames ----------
let framesDir = null, audioPath = null, audioOnly = false;
const argv = process.argv.slice(2);
for (let k = 0; k < argv.length; k++) {
  if (argv[k] === '--frames-dir') framesDir = argv[++k];
  else if (argv[k] === '--audio') { audioPath = argv[++k]; audioOnly = audioPath === 'solo-audio'; }
}

console.log('2. FRAMES');
let haveFrames = false;
if (framesDir) {
  try {
    const files = fs.readdirSync(framesDir).filter(f => f.startsWith('f') && f.endsWith('.png'));
    check('número de PNGs', files.length === engine.N, files.length + '/' + engine.N);
    haveFrames = files.length === engine.N;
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

// ---------- 4. audio ----------
console.log('4. AUDIO');
if (!audioPath) {
  check('audio', true, '(omitido: sin --audio)');
} else {
  try {
    const buf = fs.readFileSync(audioPath);
    // cabecera RIFF/WAVE: localizar chunk 'data'
    let off = 12, fmt = null, data = null;
    while (off + 8 <= buf.length) {
      const id = buf.toString('ascii', off, off + 4);
      const size = buf.readUInt32LE(off + 4);
      if (id === 'fmt ') fmt = { ch: buf.readUInt16LE(off + 8 + 2), sr: buf.readUInt32LE(off + 8 + 4), bits: buf.readUInt16LE(off + 8 + 14) };
      if (id === 'data') { data = buf.subarray(off + 8, off + 8 + size); break; }
      off += 8 + size + (size % 2);
    }
    if (!fmt || !data) throw new Error('WAV sin fmt/data');
    if (fmt.bits !== 16 || fmt.ch !== 1) throw new Error('se espera PCM16 mono');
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
    check('audio: pico sin clipear pero con cuerpo', peak >= 0.5 && peak <= 1.0, 'peak=' + peak.toFixed(3) + ' (' + (20 * Math.log10(peak)).toFixed(1) + ' dBFS)');
    check('audio: nivel medio audible', rms > 0.02, 'rms=' + rms.toFixed(3));
  } catch (e) { check('audio', false, e.message); }
}

console.log('');
if (FAILS.length) { console.log('QA: ' + FAILS.length + ' FALLOS -> ' + FAILS.join(' | ')); process.exit(1); }
console.log('QA: TODO CORRECTO');
