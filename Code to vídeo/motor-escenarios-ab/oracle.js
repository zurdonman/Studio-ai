'use strict';
// oracle.js — Oráculo determinista de escena 3D, visibilidad en Z-buffer, cortes y contratos HUD
// Inspirado en la arquitectura de inspección de grafo de escena de paprika3d (src/inject/geometry.js)
// y en las reglas de producción de Code to vídeo/formulas/README.md.
// Funciona 100 % en Node.js sobre lib.js / lib-clipping.js sin requerir Chrome ni WebGL.

function inspectEntityVisibility(R, bounds) {
  // bounds = { min: [x,y,z], max: [x,y,z] }
  const xs = [bounds.min[0], bounds.max[0]];
  const ys = [bounds.min[1], bounds.max[1]];
  const zs = [bounds.min[2], bounds.max[2]];
  let inFront = 0, onScreen = 0, unoccluded = 0;
  let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9, minZ = 1e9;

  for (const x of xs) for (const y of ys) for (const z of zs) {
    const p = R.proj([x, y, z]);
    if (!p) continue;
    inFront++;
    minZ = Math.min(minZ, p[2]);
    minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
    minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
    if (p[0] >= 0 && p[0] < R.W && p[1] >= 0 && p[1] < R.H) {
      onScreen++;
      const px = Math.round(p[0]), py = Math.round(p[1]);
      const zBuf = R.depth[py * R.W + px];
      if (p[2] <= zBuf + 0.35) unoccluded++;
    }
  }
  // muestrear también el centro de la caja
  const c = [(xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2, (zs[0] + zs[1]) / 2];
  const pc = R.proj(c);
  let centerVisible = false;
  if (pc && pc[0] >= 0 && pc[0] < R.W && pc[1] >= 0 && pc[1] < R.H) {
    const px = Math.round(pc[0]), py = Math.round(pc[1]);
    centerVisible = pc[2] <= R.depth[py * R.W + px] + 0.45;
  }
  return {
    inFront,
    onScreen,
    unoccluded,
    centerVisible,
    visible: centerVisible || unoccluded > 0,
    bboxScreen: inFront ? [Math.round(minX), Math.round(minY), Math.round(maxX), Math.round(maxY)] : null,
    minDepth: inFront ? Number(minZ.toFixed(2)) : null,
  };
}

function checkCameraWalls(eye, colliders, margin = 0.22) {
  const hits = [];
  for (const b of colliders) {
    if (eye[0] >= b.min[0] - margin && eye[0] <= b.max[0] + margin &&
        eye[1] >= b.min[1] - margin && eye[1] <= b.max[1] + margin &&
        eye[2] >= b.min[2] - margin && eye[2] <= b.max[2] + margin) {
      hits.push(b.name || 'unnamed');
    }
  }
  return hits;
}

function validateCuts(cuts, totalDur, ctaStart, maxCutSec = 4.6) {
  const errs = [];
  if (!cuts.length) return ['CUTS vacío'];
  if (Math.abs(cuts[0].t0) > 1e-6) errs.push(`primer corte empieza en ${cuts[0].t0} (esperado 0)`);
  for (let i = 0; i < cuts.length; i++) {
    const c = cuts[i];
    const d = c.t1 - c.t0;
    if (d <= 0) errs.push(`corte ${i} (${c.id}) duración <= 0`);
    if (c.t0 < ctaStart && d > maxCutSec) errs.push(`corte ${i} (${c.id}) dura ${d.toFixed(2)}s > ${maxCutSec}s`);
    if (i > 0 && Math.abs(c.t0 - cuts[i - 1].t1) > 1e-6) {
      errs.push(`hueco/solape entre corte ${i - 1} (${cuts[i - 1].t1}) y ${i} (${c.t0})`);
    }
  }
  if (Math.abs(cuts[cuts.length - 1].t1 - totalDur) > 1e-4) {
    errs.push(`último corte acaba en ${cuts[cuts.length - 1].t1} vs duración ${totalDur}`);
  }
  return errs;
}

function validateDialogueTimeline(dialogues, maxLineChars = 22) {
  const errs = [];
  for (let i = 0; i < dialogues.length; i++) {
    const d = dialogues[i];
    if (d.t1 <= d.t0) errs.push(`diálogo ${i} duración inválida`);
    if (i > 0 && d.t0 < dialogues[i - 1].t1 - 0.02) {
      errs.push(`solape de voz entre ${dialogues[i - 1].id} (${dialogues[i - 1].t1}) y ${d.id} (${d.t0})`);
    }
    for (const line of d.lines || []) {
      if (line.length > maxLineChars) errs.push(`subtítulo largo (${line.length}>${maxLineChars}): "${line}"`);
    }
  }
  return errs;
}

function validateChoiceCard(card) {
  const errs = [];
  if (!card.question || card.question.trim().split(/\s+/).length > 4) errs.push('pregunta > 4 palabras');
  if (!card.options || card.options.length !== 2) errs.push('debe haber exactamente 2 opciones');
  else {
    card.options.forEach((o, i) => {
      if (!o.label || o.label.trim().split(/\s+/).length > 5) errs.push(`opción ${i} > 5 palabras`);
      if (o.boxColor === o.textColor) errs.push(`opción ${i}: texto del mismo color que la caja (${o.boxColor})`);
    });
  }
  if (!card.cta || !/\bA\b.*\bB\b/i.test(card.cta)) errs.push('CTA debe mencionar A y B');
  if (!card.promise) errs.push('falta promesa de capítulo 2');
  if (card.duration < 3.0) errs.push('tarjeta < 3.0s');
  return errs;
}

function depthCoverage(R) {
  let hit = 0;
  const d = R.depth;
  for (let i = 0; i < d.length; i++) if (d[i] < 1e8) hit++;
  return hit / d.length;
}

module.exports = {
  inspectEntityVisibility,
  checkCameraWalls,
  validateCuts,
  validateDialogueTimeline,
  validateChoiceCard,
  depthCoverage,
};
