/**
 * Snippets de producción verificados en este repo.
 * Node.js puro, cero dependencias. Copiar y adaptar.
 *
 * Todo lo de aquí cumple la regla de oro: cada función es PURA respecto al frame.
 * Mismo frame -> mismo resultado, siempre.
 */

// ----------------------------------------------------------------- 1. RNG con semilla
/** mulberry32: rápido, determinista, 32 bits. Uso: rng(frame) -> [0,1) */
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// Uso correcto: el ruido depende del FRAME, no del reloj.
const grainAt = (frame) => { const r = mulberry32(frame * 2654435761); return (r() - 0.5) * 2; };

// ----------------------------------------------------------------- 2. Física en forma cerrada
/** Balística exacta: posición de un proyectil en t, sin integración numérica acumulada. */
function projectile(t, p0, v0, g = -9.81) {
  return {
    x: p0.x + v0.x * t,
    y: p0.y + v0.y * t + 0.5 * g * t * t,
    z: p0.z + v0.z * t,
  };
}

/** Rebote con restitución: resuelve en forma cerrada cuántos botes han ocurrido en t. */
function bouncingY(t, y0, v0, restitution = 0.55, g = 9.81) {
  let y = y0, v = v0, tt = t;
  for (let i = 0; i < 8; i++) {              // 8 botes como máximo, sin bucles infinitos
    const tHit = (v + Math.sqrt(v * v + 2 * g * y)) / g;
    if (tt < tHit) return y + v * tt - 0.5 * g * tt * tt;
    tt -= tHit; v = -(v - g * tHit) * restitution; y = 0;
    if (Math.abs(v) < 0.05) return 0;        // se ha parado: no seguir rebotando
  }
  return 0;
}

// ----------------------------------------------------------------- 3. Easing (las curvas son el 80% del "feel")
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const easeOutCubic = (x) => 1 - Math.pow(1 - clamp(x), 3);
const easeInOutCubic = (x) => x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
const easeOutBack = (x) => { const c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); };

/** Pop de entrada de un elemento de HUD: escala + opacidad con retardo. */
function popIn(t, start, dur = 0.18) {
  const k = clamp((t - start) / dur);
  return { scale: 0.72 + 0.28 * easeOutBack(k), alpha: k };
}

// ----------------------------------------------------------------- 4. Cámara: nevera de "cámara flotando"
/**
 * Regla: la cámara solo se mueve si el movimiento DICE algo.
 * - hold: quieta (deja leer)
 * - push: se acerca (tensión)
 * - pull: se aleja (revelación)
 * - whip: corte rápido (cambio de acto)
 */
function camMove(kind, t, from, to, dur) {
  const k = clamp((t - from) / dur);
  const e = kind === 'whip' ? easeOutCubic(k) : easeInOutCubic(k);
  return { lerp: e, kind };
}

// Nada de esto: cámara con ruido perpetuo, oscilación de 0.5 Hz sin motivo,
// o movimiento que empieza y acaba en el mismo sitio sin contar nada.

// ----------------------------------------------------------------- 5. Subtítulos palabra a palabra
/**
 * Reparte la duración de un bloque entre sus palabras POR LONGITUD, no uniformemente.
 * Medido: ~0.42 s por palabra de media en narración natural en español.
 */
function wordTimings(text, start, end) {
  const words = text.split(/\s+/).filter(Boolean);
  const total = words.reduce((n, w) => n + w.length + 1, 0);
  let acc = start;
  return words.map((w) => {
    const dur = ((end - start) * (w.length + 1)) / total;
    const out = { word: w, start: acc, end: acc + dur };
    acc += dur;
    return out;
  });
}

/** Palabras visibles ahora: las últimas N, las más recientes resaltadas 0.4 s. */
function visibleWords(timings, t, maxWords = 9, highlightFor = 0.4) {
  const past = timings.filter((w) => t >= w.start).slice(-maxWords);
  return past.map((w) => ({ ...w, active: t - w.start < highlightFor }));
}

// ----------------------------------------------------------------- 6. Regla de la tarjeta A/B: lo que NO puede pasar
function validateChoiceCard(card) {
  const errs = [];
  if (card.opciones.length !== 2) errs.push('Deben ser exactamente 2 opciones.');
  card.opciones.forEach((o, i) => {
    const n = o.texto.trim().split(/\s+/).length;
    if (n > 5) errs.push(`Opción ${i === 0 ? 'A' : 'B'}: ${n} palabras (máximo 5).`);
    // El fallo clásico: color de texto igual al de la caja.
    const dist = Math.abs(o.colorTexto[0] - o.colorCaja[0]) + Math.abs(o.colorTexto[1] - o.colorCaja[1])
               + Math.abs(o.colorTexto[2] - o.colorCaja[2]);
    if (dist < 120) errs.push(`Opción ${i === 0 ? 'A' : 'B'}: texto y caja demasiado parecidos (dist=${dist}).`);
  });
  if (card.pregunta.trim().split(/\s+/).length > 4) errs.push('La pregunta debe caber en 4 palabras.');
  if (card.segundosEnPantalla < 3) errs.push('La tarjeta debe estar al menos 3 s en pantalla.');
  if (!card.cta || !/comenta/i.test(card.cta)) errs.push('Falta un CTA de comentario ("COMENTA A o B").');
  return errs;
}

// ----------------------------------------------------------------- 7. Reparto de frames entre procesos
/** Rangos disjuntos: nunca dos procesos escriben el mismo frame. */
function frameRanges(total, workers) {
  const out = [];
  const per = Math.ceil(total / workers);
  for (let w = 0; w < workers; w++) {
    const a = w * per, b = Math.min(total, a + per);
    if (a < b) out.push([a, b]);
  }
  return out;
}

module.exports = {
  mulberry32, grainAt, projectile, bouncingY, clamp, smoothstep, easeOutCubic,
  easeInOutCubic, easeOutBack, popIn, camMove, wordTimings, visibleWords,
  validateChoiceCard, frameRanges,
};
