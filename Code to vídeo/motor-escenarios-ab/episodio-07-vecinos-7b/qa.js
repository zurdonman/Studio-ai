'use strict';
// qa.js — Validación determinista completa para Episodio 07 (Los Vecinos del 7B - Ep. 1)
const fs = require('fs');
const path = require('path');
const { textoRepresentableTT } = require('../lib-realista.js');
const oracle = require('../oracle.js');

const DIR = __dirname;
const plan = JSON.parse(fs.readFileSync(path.join(DIR, 'plan.json'), 'utf8'));

function assert(cond, msg) {
  if (!cond) { console.error('QA FALLÓ:', msg); process.exit(1); }
}

// 1. Textos del plan representables en DejaVuSans-Bold
const textsToCheck = [
  plan.serie, plan.titulo, plan.subtitulo_lore,
  plan.gancho.linea1, plan.gancho.linea2,
  plan.freeze.pregunta, plan.freeze.cta, plan.freeze.promesa,
  plan.freeze.opcionA.letra, plan.freeze.opcionA.titulo, plan.freeze.opcionA.sub,
  plan.freeze.opcionB.letra, plan.freeze.opcionB.titulo, plan.freeze.opcionB.sub,
];
for (const s of textsToCheck) {
  assert(textoRepresentableTT(s), 'Glifo no soportado en plan.json: ' + s);
}

// 2. Tiempos coherentes
const T = plan.tiempos;
assert(T.loreFin > 30 && T.loreFin < 60, 'loreFin fuera de rango');
assert(T.loreFin < T.climax && T.climax < T.freeze && T.freeze < T.cta && T.cta < T.duracion, 'Orden de tiempos inválido');
assert(Math.abs(T.duracion - 180.0) < 0.01, 'Duración debe ser 180.0 s');
assert(plan.reto_conteo.instantes_s.length === plan.reto_conteo.cantidad_real, 'Instantes de parpadeo no coinciden con cantidad_real');

// 3. Contraste de tarjeta A/B (oracle.js)
const cardErrs = oracle.validateChoiceCard({
  question: plan.freeze.pregunta,
  options: [
    { label: plan.freeze.opcionA.titulo, boxColor: plan.freeze.opcionA.cajaColor.join(','), textColor: plan.freeze.opcionA.textoColor.join(',') },
    { label: plan.freeze.opcionB.titulo, boxColor: plan.freeze.opcionB.cajaColor.join(','), textColor: plan.freeze.opcionB.textoColor.join(',') },
  ],
  cta: plan.freeze.cta,
  promise: plan.freeze.promesa,
  duration: plan.tiempos.duracion - plan.tiempos.cta,
});
assert(cardErrs.length === 0, 'validateChoiceCard falló: ' + cardErrs.join('; '));

// 4. Validar cortes y diálogos exportados por main.js (dry-run)
const ep = require('./main.js');
assert(Array.isArray(ep.CUTS) && ep.CUTS.length >= 40, 'Pocos cortes para 180 s');
for (let i = 0; i < ep.CUTS.length; i++) {
  const c = ep.CUTS[i];
  const dt = c.t1 - c.t0;
  assert(dt > 0 && dt <= 4.501, `Corte ${i} (${c.cam}) dura ${dt.toFixed(2)}s > 4.5s`);
  assert(textoRepresentableTT(c.label), 'Glifo inválido en CUTS.label: ' + c.label);
}
assert(Math.abs(ep.CUTS[0].t0) < 1e-6 && Math.abs(ep.CUTS[ep.CUTS.length - 1].t1 - T.duracion) < 1e-6, 'CUTS no cubren [0..180]');

const dlgErrs = oracle.validateDialogueTimeline(ep.DIALOGUES, 26);
assert(dlgErrs.length === 0, 'validateDialogueTimeline falló: ' + dlgErrs.join('; '));
for (const d of ep.DIALOGUES) {
  for (const ln of d.lines) {
    assert(textoRepresentableTT(ln), 'Glifo inválido en subtítulo: ' + ln);
  }
}

// 5. Si se pasan --frames-dir y --audio, validar PNGs y WAV
const args = process.argv.slice(2);
const fIdx = args.indexOf('--frames-dir');
const aIdx = args.indexOf('--audio');
if (fIdx !== -1) {
  const fDir = args[fIdx + 1];
  const expected = Math.round(plan.tiempos.duracion * plan.salida.fps);
  const files = fs.readdirSync(fDir).filter(f => /^f\d{5}\.png$/.test(f)).sort();
  assert(files.length === expected, `Se esperaban ${expected} PNGs, hay ${files.length}`);
  for (const f of [files[0], files[Math.floor(files.length / 2)], files[files.length - 1]]) {
    assert(fs.statSync(path.join(fDir, f)).size > 25000, 'Frame sospechosamente pequeño: ' + f);
  }
  console.log(`Frames OK: ${files.length}/${expected}`);
}
if (aIdx !== -1) {
  const wavPath = args[aIdx + 1];
  const buf = fs.readFileSync(wavPath);
  assert(buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WAVE', 'No es WAV válido');
  const sr = buf.readUInt32LE(24);
  const ch = buf.readUInt16LE(22);
  const dataLen = buf.readUInt32LE(40);
  const dur = dataLen / (sr * ch * 2);
  assert(sr === 48000, 'Sample rate debe ser 48000 Hz, es ' + sr);
  assert(Math.abs(dur - plan.tiempos.duracion) < 0.05, `Duración audio ${dur.toFixed(3)}s != ${plan.tiempos.duracion}s`);
  let peak = 0, sumSq = 0;
  const n = dataLen / 2;
  for (let i = 44; i < 44 + dataLen; i += 2) {
    const s = buf.readInt16LE(i) / 32768;
    const a = Math.abs(s);
    if (a > peak) peak = a;
    sumSq += s * s;
  }
  const rms = Math.sqrt(sumSq / n);
  assert(peak > 0.35 && peak <= 0.99, `Pico audio fuera de rango: ${peak.toFixed(3)}`);
  assert(rms > 0.015, `RMS demasiado bajo: ${rms.toFixed(4)}`);
  console.log(`Audio OK: ${dur.toFixed(2)}s @ ${sr}Hz, peak=${peak.toFixed(3)}, rms=${rms.toFixed(3)}`);
}

console.log('QA EP07 (LOS VECINOS DEL 7B EP.1): TODO CORRECTO');
