'use strict';
// make_audio.js — música temática original «LA REGLA DE LAS 3:12» + SFX, sintetizados a mano.
// Estética: caja de música celesta (motivo de nana en Re menor) sobre drone grave; el motivo
// se desintegra tras los golpes y queda un tick de reloj en la oscuridad. 180.0 s exactos.
// node make_audio.js -> music.wav (44100 Hz stereo 16-bit)

const fs = require('fs');
const SR = 44100, DUR = 180.0, N = Math.round(SR * DUR);
const L = new Float32Array(N), Rr = new Float32Array(N);
const TAU = Math.PI * 2;

function addSample(t, v, pan = 0) {
  const i = t * SR | 0;
  if (i < 0 || i >= N) return;
  L[i] += v * (1 - Math.max(0, pan));
  Rr[i] += v * (1 + Math.min(0, pan));
}
// celesta: seno + parcial 4x decaída exponencial (timbre caja de música)
function celesta(t, freq, dur, amp, pan) {
  for (let s = 0; s < dur * SR; s++) {
    const tt = s / SR;
    const env = Math.exp(-tt * 3.2) * Math.min(1, tt * 300);
    const v = amp * env * (Math.sin(TAU * freq * tt) * 0.6 + Math.sin(TAU * freq * 4 * tt) * 0.22 + Math.sin(TAU * freq * 2.01 * tt) * 0.18);
    addSample(t + tt, v, pan);
  }
}
// golpe grave (puerta): ruido + seno descendente
function knock(t, amp = 1) {
  for (let s = 0; s < 0.35 * SR; s++) {
    const tt = s / SR;
    const env = Math.exp(-tt * 14) * Math.min(1, tt * 900);
    const v = amp * env * (Math.sin(TAU * (62 - tt * 40) * tt) * 0.7 + (Math.random() * 2 - 1) * 0.28);
    addSample(t + tt, v * 0.9, -0.15);
  }
}
// cerradura: chasquidos metálicos girando
function lockTick(t, amp) {
  for (let s = 0; s < 0.05 * SR; s++) {
    const tt = s / SR;
    const env = Math.exp(-tt * 90) * Math.min(1, tt * 2500);
    addSample(t + tt, amp * env * (Math.sin(TAU * 3100 * tt) * 0.4 + (Math.random() * 2 - 1) * 0.5), 0.3);
  }
}
// hoja de foto cayendo: rasgueo suave
function sheetFall(t) {
  for (let s = 0; s < 0.5 * SR; s++) {
    const tt = s / SR;
    const env = Math.min(1, tt * 40) * Math.exp(-tt * 5);
    addSample(t + tt, 0.12 * env * (Math.random() * 2 - 1) * (0.5 + 0.5 * Math.sin(TAU * 220 * tt)), 0.1);
  }
}

// ---- drone grave Re menor con evolución por secciones
const freqs = [73.42, 110.0, 146.83]; // D2 A2 D3
for (let i = 0; i < N; i++) {
  const t = i / SR;
  let gain = 0.0;
  if (t < 4) gain = t / 4 * 0.045;                       // hook: se abre
  else if (t < 23) gain = 0.045;
  else if (t < 27) gain = 0.045 * (1 - (t - 23) / 4);    // funde a negro... entra casa
  else if (t < 64) gain = 0.032;
  else if (t < 67.5) gain = 0.032 * (1 - (t - 64) / 3.5);// silencio antes de los golpes
  else if (t < 116) gain = 0.040;
  else if (t < 120) gain = 0.040 * (1 - (t - 116) / 4);  // flicker: el drone muere
  else if (t < 146) gain = 0.016;                        // oscuridad: solo cimiento
  else if (t < 172) gain = 0.020;
  else gain = 0.016 * Math.max(0, 1 - (t - 172) / 6);
  const wob = 1 + 0.003 * Math.sin(TAU * 0.13 * t);
  let v = 0;
  for (let k = 0; k < freqs.length; k++) {
    const det = 1 + (k - 1) * 0.0016;
    v += Math.sin(TAU * freqs[k] * wob * det * t + Math.sin(TAU * 0.05 * t + k) * 1.2) / (k + 1.4);
  }
  addSample(t, v * gain * 0.5, 0);
}

// ---- motivo de caja de música (Re menor): D5 F5 A5 G5 F5 E5 — la nana de Rocalba
const MOTIF = [
  [587.33, 0.45], [698.46, 0.45], [880.0, 0.75], [783.99, 0.45], [698.46, 0.45], [659.25, 0.9],
];
function playMotif(t0, amp, dec) {
  let tt = t0;
  for (const [f, d] of MOTIF) { celesta(tt, f, Math.min(d + 0.6, 2.2), amp, 0.12); tt += d * dec; }
}
// secciones del motivo: lore (2x, lejano) · vida familiar · se apaga tras golpes · clímax
playMotif(6.0, 0.16, 1.0);
playMotif(13.0, 0.13, 1.0);
playMotif(28.0, 0.15, 1.0);
playMotif(45.0, 0.11, 1.0);
playMotif(56.2, 0.09, 1.0);
playMotif(95.5, 0.06, 0.92);   // tras 12 golpes: más rápido y débil (el pueblo obedece)
playMotif(129.0, 0.045, 0.85); // oscuridad
playMotif(165.0, 0.08, 0.9);   // final_push: el motivo entero una última vez
// nota final suspendida en la tarjeta
celesta(172.2, 587.33, 6.0, 0.10, 0);
celesta(172.5, 880.0, 6.0, 0.07, -0.2);

// ---- golpes 3 + 12 con SFX
const KNOCKS3 = [67.8, 68.6, 69.4];
const KNOCKS12 = Array.from({ length: 12 }, (_, i) => 91.0 + i * 0.36);
for (const k of KNOCKS3) { knock(k, 1.0); knock(k + 0.012, 0.6); }
for (const k of KNOCKS12) { knock(k, 0.85); }
// cerradura girando 120..124.5
for (let i = 0; i < 26; i++) lockTick(120.2 + i * 0.167, 0.5 + 0.3 * Math.sin(i));
// hoja cae 133..138.5
sheetFall(133.2);
// sting puerta abre
knock(146.1, 0.9);
for (let s = 0; s < 0.9 * SR; s++) {
  const tt = s / SR;
  const env = Math.min(1, tt * 8) * Math.exp(-tt * 2.2);
  addSample(146.1 + tt, 0.16 * env * (Math.random() * 2 - 1) * Math.sin(TAU * 90 * tt) * 0.5 + 0.16 * env * (Math.random() * 2 - 1) * 0.4, -0.25);
}
// pulso grave del visitante 155..172
for (let t = 155; t < 172; t += 1.55) {
  for (let s = 0; s < 0.6 * SR; s++) {
    const tt = s / SR;
    const env = Math.exp(-tt * 4.5) * Math.min(1, tt * 120);
    addSample(t + tt, 0.16 * env * Math.sin(TAU * 49 * tt), 0);
  }
}
// tick de reloj en la oscuridad 129..172 (protagonista sonoro)
for (let t = 129.2; t < 171.8; t += 1.0) {
  for (let s = 0; s < 0.03 * SR; s++) {
    const tt = s / SR;
    const env = Math.exp(-tt * 160) * Math.min(1, tt * 3000);
    addSample(t + tt, 0.09 * env * (Math.sin(TAU * 1800 * tt) * 0.5 + (Math.random() * 2 - 1) * 0.3), (Math.floor(t) % 2) * 0.4 - 0.2);
  }
}

// ---- masterizar: soft clip + normalizar a -1.5 dBFS
let peak = 0;
for (let i = 0; i < N; i++) peak = Math.max(peak, Math.abs(L[i]), Math.abs(Rr[i]));
const g = Math.pow(10, -1.5 / 20) / peak;
const buf = Buffer.alloc(44 + N * 4);
buf.write('RIFF', 0); buf.writeUInt32LE(36 + N * 4, 4); buf.write('WAVEfmt ', 8);
buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(2, 22);
buf.writeUInt32LE(SR, 24); buf.writeUInt32LE(SR * 4, 28); buf.writeUInt16LE(4, 32); buf.writeUInt16LE(16, 34);
buf.write('data', 36); buf.writeUInt32LE(N * 4, 40);
for (let i = 0; i < N; i++) {
  const l = Math.max(-1, Math.min(1, L[i] * g));
  const r = Math.max(-1, Math.min(1, Rr[i] * g));
  buf.writeInt16LE(Math.round(l * 32767), 44 + i * 4);
  buf.writeInt16LE(Math.round(r * 32767), 46 + i * 4);
}
fs.writeFileSync('music.wav', buf);
console.log('music.wav OK', (N / SR).toFixed(1), 's, pico normalizado a -1.5 dBFS, g=' + g.toFixed(3));
