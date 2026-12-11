'use strict';
// check-text.js — verifica que todos los textos de un plan.json tienen glifos en lib.js
// y comprueba que caben en el ancho (por defecto el de salida.ancho del plan).
// Uso: node check-text.js [ruta/a/plan.json]

const path = require('path');
const { textoRepresentable } = require('./lib.js');

const planPath = path.resolve(process.argv[2] || path.join(__dirname, 'plan.json'));
const plan = require(planPath);
const W = (plan.salida && plan.salida.ancho) || 540;

const fields = [];
for (const [k, v] of Object.entries(plan)) {
  if (typeof v === 'string' && !['episodio', 'tema', 'escenario'].includes(k)) fields.push([k, v]);
  else if (Array.isArray(v)) v.forEach((item, idx) => { if (typeof item === 'string') fields.push([`${k}[${idx}]`, item]); });
}

let errors = 0;
console.log(`Comprobando ${fields.length} textos para ${path.basename(path.dirname(planPath))}/${path.basename(planPath)} (ancho=${W}px):`);
for (const [key, text] of fields) {
  const ok = textoRepresentable(text);
  const w2 = text.length * 12 - 2;
  const w3 = text.length * 18 - 3;
  const w4 = text.length * 24 - 4;
  if (!ok) {
    console.log(`  FAIL ${key}: "${text}" contiene caracteres sin glifo 5x7`);
    errors++;
  } else {
    const fits = w3 <= W - 16 ? 'cabe s=3' : (w2 <= W - 12 ? 'cabe s=2' : 'SOLO s=1');
    console.log(`  OK   ${key}: "${text}" (${text.length} ch, s2=${w2}px, s3=${w3}px, s4=${w4}px -> ${fits})`);
  }
}
if (errors) process.exit(1);
