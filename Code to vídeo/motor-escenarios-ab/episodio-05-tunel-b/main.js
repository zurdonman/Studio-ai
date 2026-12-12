'use strict';
// Episodio 05 — LA ESTACION CERO · EP. 2: EL TUNEL B
// 540x960 @ 24 fps, 65.0 s (1560 frames), assets 3D Sculta (.glb) animados por pivotes,
// 2 voces en español (Marta + Lucas), subtitulos karaoke, oraculo 3D y cierre A o B.
const fs = require('fs');
const path = require('path');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const { mulberry32, clamp, lerp, easeInOut, Canvas, Render } = require('../lib-clipping');
const { loadGLB, concatTris, transformTris } = require('../glb-loader');

const PLAN = JSON.parse(fs.readFileSync(path.join(__dirname, 'plan.json'), 'utf8'));
const W = PLAN.salida.ancho, H = PLAN.salida.alto, FPS = PLAN.salida.fps, DUR = PLAN.salida.duracion;
const TOTAL_FRAMES = Math.round(DUR * FPS);

// 18 cortes <= 4.5s (excepto freeze/CTA finales)
const CUTS = [
  { t0: 0.00, t1: 3.40, cam: 'pov_walk', label: 'ACCESO · TUNEL B' },
  { t0: 3.40, t1: 6.80, cam: 'fan_slow', label: 'EXTRACTOR B-04' },
  { t0: 6.80, t1: 10.60, cam: 'control_desk', label: 'SALA CONTROL · LUCAS' },
  { t0: 10.60, t1: 13.60, cam: 'door_locked', label: 'COMPUERTA ESTANCA' },
  { t0: 13.60, t1: 17.50, cam: 'cart_approach', label: 'VIA 02 · VAGONETA' },
  { t0: 17.50, t1: 20.60, cam: 'pov_dodge', label: 'ANDEN TECNICO' },
  { t0: 20.60, t1: 24.40, cam: 'control_alert', label: 'TERMICO · ALERTA' },
  { t0: 24.40, t1: 28.10, cam: 'cam02_ir', label: 'CAM 02 · IR' },
  { t0: 28.10, t1: 31.80, cam: 'fan_stalker', label: 'EXTRACTOR · HUECO' },
  { t0: 31.80, t1: 35.40, cam: 'cam02_close', label: 'CAM 02 · IR' },
  { t0: 35.40, t1: 39.20, cam: 'door_wheel', label: 'DESBLOQUEO MANUAL' },
  { t0: 39.20, t1: 42.60, cam: 'control_urgent', label: 'SALA CONTROL · LUCAS' },
  { t0: 42.60, t1: 46.20, cam: 'door_opening', label: 'COMPUERTA ABIERTA' },
  { t0: 46.20, t1: 49.70, cam: 'stalker_chase', label: 'PERSECUCION · VIA 02' },
  { t0: 49.70, t1: 51.50, cam: 'blackout_breath', label: 'SIN SENAL' },
  { t0: 51.50, t1: 56.00, cam: 'climax_lunge', label: 'EMERGENCIA · TUNEL B' },
  { t0: 56.00, t1: 60.50, cam: 'freeze_ab', label: 'DECISION · A O B' },
  { t0: 60.50, t1: 65.00, cam: 'cta_card', label: 'COMENTA A O B' },
];

const DIALOGUES = [
  { id: 'd01', who: 'marta', t0: 0.70, t1: 6.532 },
  { id: 'd02', who: 'lucas', t0: 7.20, t1: 13.274 },
  { id: 'd03', who: 'marta', t0: 14.00, t1: 20.365 },
  { id: 'd04', who: 'lucas', t0: 21.10, t1: 27.708 },
  { id: 'd05', who: 'marta', t0: 28.50, t1: 35.068 },
  { id: 'd06', who: 'lucas', t0: 35.80, t1: 42.348 },
  { id: 'd07', who: 'marta', t0: 43.10, t1: 49.441 },
  { id: 'd08', who: 'lucas', t0: 52.00, t1: 60.175 },
];

// Bloques karaoke <= 21 caracteres cada uno
const SUBTITLES = [
  // d01 (0.70 .. 6.532)
  { t0: 0.70, t1: 2.55, who: 'marta', text: 'ELEGISTEIS BAJAR' },
  { t0: 2.55, t1: 4.30, who: 'marta', text: 'AL TUNEL B.' },
  { t0: 4.30, t1: 6.53, who: 'marta', text: 'EL EXTRACTOR SE PARO' },
  // d02 (7.20 .. 13.274)
  { t0: 7.20, t1: 9.25, who: 'lucas', text: 'MARTA, EL VOLTIMETRO' },
  { t0: 9.25, t1: 11.20, who: 'lucas', text: 'MARCA SUBIDA EN' },
  { t0: 11.20, t1: 13.27, who: 'lucas', text: 'LA COMPUERTA ESTANCA.' },
  // d03 (14.00 .. 20.365)
  { t0: 14.00, t1: 16.25, who: 'marta', text: 'LA VAGONETA ENCENDIO' },
  { t0: 16.25, t1: 18.25, who: 'marta', text: 'EL FOCO SOLA...' },
  { t0: 18.25, t1: 20.36, who: 'marta', text: 'Y VIENE HACIA MI.' },
  // d04 (21.10 .. 27.708)
  { t0: 21.10, t1: 23.25, who: 'lucas', text: 'APARTATE AL ANDEN.' },
  { t0: 23.25, t1: 25.45, who: 'lucas', text: 'EL TERMICO DETECTA' },
  { t0: 25.45, t1: 27.71, who: 'lucas', text: 'ALGO TRAS LA TURBINA.' },
  // d05 (28.50 .. 35.068)
  { t0: 28.50, t1: 30.55, who: 'marta', text: 'NO ES UN OBRERO...' },
  { t0: 30.55, t1: 32.85, who: 'marta', text: 'TIENE BRAZOS LARGOS' },
  { t0: 32.85, t1: 35.07, who: 'marta', text: 'Y ME MIRA DESDE AHI.' },
  // d06 (35.80 .. 42.348)
  { t0: 35.80, t1: 37.90, who: 'lucas', text: 'CORRE A LA COMPUERTA.' },
  { t0: 37.90, t1: 40.10, who: 'lucas', text: 'EL VOLANTE YA GIRO.' },
  { t0: 40.10, t1: 42.35, who: 'lucas', text: 'TIENES DIEZ SEGUNDOS.' },
  // d07 (43.10 .. 49.441)
  { t0: 43.10, t1: 45.20, who: 'marta', text: 'SE ESTAN ABRIENDO,' },
  { t0: 45.20, t1: 47.30, who: 'marta', text: 'PERO VIENE DETRAS.' },
  { t0: 47.30, t1: 49.44, who: 'marta', text: 'OIGO SUS GARRAS.' },
  // d08 (52.00 .. 60.175)
  { t0: 52.00, t1: 54.00, who: 'lucas', text: 'ELIGE YA.' },
  { t0: 54.00, t1: 56.50, who: 'lucas', text: 'A: CRUZA LA COMPUERTA' },
  { t0: 56.50, t1: 60.17, who: 'lucas', text: 'B: SALTA AL EXTRACTOR' },
];

const HERO_CHECKPOINTS = {
  control_lucas: 'console',
  vagoneta: 'cart',
  turbina_entidad: 'fan',
  compuerta_volante: 'door',
  persecucion_entidad: 'stalker',
  climax: 'stalker',
};

function makeAssets() {
  const dir = path.join(__dirname, 'assets');
  const tunnel = loadGLB(path.join(dir, 'tunnel_bay.glb'));
  const fan = loadGLB(path.join(dir, 'turbine_fan.glb'));
  const door = loadGLB(path.join(dir, 'blast_door.glb'));
  const cart = loadGLB(path.join(dir, 'drain_cart.glb'));
  const consoleDesk = loadGLB(path.join(dir, 'console_desk.glb'));
  const stalker = loadGLB(path.join(dir, 'entity_stalker.glb'));

  // 4 modulos de tunel continuos: Z = [-2, -8, -14, -20] -> cubre Z = [+1.0 .. -23.0]
  const bayOffsets = [-2.0, -8.0, -14.0, -20.0];
  const tunnelStatic = concatTris(...bayOffsets.map(tz => transformTris(tunnel.allTris, { tz })));

  // Carcasa fija del extractor gigante montada en el lateral derecho del tunel en z=-11.2
  const fanStaticRaw = concatTris(
    fan.parts.housing.tris,
    fan.parts.bolts.tris,
    fan.parts.guard_ring.tris,
    fan.parts.guard_cross.tris
  );
  const fanStatic = transformTris(fanStaticRaw, {
    tx: 1.88, ty: 1.56, tz: -11.2,
    ry: -Math.PI / 2, sx: 0.72, sy: 0.72, sz: 0.72,
  });

  // Marco fijo de la compuerta estanca en z=-18.5 (ry=0 deja el volante rojo en +Z hacia Marta!)
  const doorFrame = concatTris(
    door.parts.frame_l.tris,
    door.parts.frame_r.tris,
    door.parts.frame_top.tris
  );
  const doorFrameWorld = transformTris(doorFrame, {
    tx: 0.15, ty: 0.0, tz: -18.5, ry: 0,
  });

  // Sala de control: consola + pared trasera con paneles
  const controlStatic = consoleDesk.allTris;

  // Vagoneta rotada ry=PI para que su faro apunte hacia +Z (hacia Marta)
  const cartStatic = transformTris(cart.allTris, { ry: Math.PI });

  // Precalcular tablas de grano y viñeta (deterministas)
  const grain = Array.from({ length: 8 }, (_, k) => {
    const rng = mulberry32(701 + k * 97);
    const a = new Int8Array(W * H);
    for (let i = 0; i < a.length; i++) a[i] = Math.round((rng() - 0.5) * 14);
    return a;
  });
  const vig = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const ny = (y / H - 0.5) * 2;
    for (let x = 0; x < W; x++) {
      const nx = (x / W - 0.5) * 2;
      vig[y * W + x] = clamp(1.06 - 0.44 * (nx * nx + ny * ny), 0.34, 1.0);
    }
  }

  return { tunnelStatic, fan, fanStatic, door, doorFrameWorld, controlStatic, cartStatic, stalker, grain, vig };
}

function getCut(t) {
  for (const c of CUTS) if (t >= c.t0 && t < c.t1) return c;
  return CUTS[CUTS.length - 1];
}

// Dibuja la entidad articulada Sculta en (x, y, z) mirando a yaw
function buildStalkerPose(assets, t, opts) {
  const { stalker } = assets;
  const x = opts.x, y = opts.y || 0, z = opts.z, yaw = opts.yaw || 0;
  const walk = opts.walkSpeed ? Math.sin(t * opts.walkSpeed) : 0;
  const headTilt = opts.headTilt ?? Math.sin(t * 2.4) * 0.22;
  const armReach = opts.armReach ?? 0.35;

  // Cada parte en su pivote local -> ensamblamos en pose local del monstruo -> movemos a mundo
  const headLocal = transformTris(stalker.parts.head.tris, {
    px: 0, py: 2.08, pz: -0.05,
    rx: -0.10 + Math.sin(t * 3.1) * 0.05,
    rz: headTilt,
  });
  const eyesLocal = transformTris(stalker.parts.eyes.tris, {
    px: 0, py: 2.08, pz: -0.05,
    rx: -0.10 + Math.sin(t * 3.1) * 0.05,
    rz: headTilt,
  });
  const armLLocal = transformTris(stalker.parts.arm_l.tris, {
    px: -0.23, py: 1.72, pz: 0.06,
    rx: armReach + walk * 0.45,
    rz: -0.10,
  });
  const armRLocal = transformTris(stalker.parts.arm_r.tris, {
    px: 0.23, py: 1.72, pz: 0.06,
    rx: armReach - walk * 0.45,
    rz: 0.10,
  });
  const bodyLocal = concatTris(stalker.parts.legs.tris, stalker.parts.torso.tris, headLocal, armLLocal, armRLocal);
  const tint = opts.tint || null;
  return {
    body: transformTris(bodyLocal, { tx: x, ty: y, tz: z, ry: yaw, tint }),
    eyes: transformTris(eyesLocal, { tx: x, ty: y, tz: z, ry: yaw }),
  };
}

// Post-FX en framebuffer: linterna radial, tinte IR, glitch, estrobo rojo y bloom suave
function applyAtmosphereFX(R, mode, t, frameIdx, cartScreen, eyeGlowScreen) {
  const d = R.d;
  if (mode === 'ir') {
    const rng = mulberry32(frameIdx * 104729 + 19);
    const hasGlitch = rng() < 0.16;
    const gy0 = Math.floor(rng() * (H - 42));
    const shift = Math.round((rng() - 0.5) * 28);
    if (hasGlitch) {
      const src = new Uint8ClampedArray(d);
      for (let y = gy0; y < gy0 + 28 && y < H; y++) {
        for (let x = 0; x < W; x++) {
          const sx = clamp(x + shift, 0, W - 1);
          const di = (y * W + x) * 4, si = (y * W + sx) * 4;
          d[di] = src[si]; d[di + 1] = src[si + 1]; d[di + 2] = src[si + 2];
        }
      }
    }
    for (let y = 0; y < H; y++) {
      const scan = (y & 3) === 0 ? 0.78 : 1.06;
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        const boost = Math.min(255, lum * 2.25 * scan);
        d[i] = boost * 0.28;
        d[i + 1] = Math.min(255, boost * 1.15);
        d[i + 2] = boost * 0.42;
      }
    }
    return;
  }

  // Modo linterna + exposicion + estrobo rojo en climax
  const cx = W * 0.50 + Math.sin(t * 2.1) * 18;
  const cy = H * 0.48 + Math.cos(t * 1.7) * 14;
  const radMax = W * 0.62;
  const strobe = mode === 'strobe' ? (0.5 + 0.5 * Math.sin(t * 26.0)) : 0.0;

  for (let y = 0; y < H; y++) {
    const dy = y - cy;
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const q = clamp(1 - dist / radMax, 0, 1);
      const spot = mode === 'control' ? 1.50 : (0.64 + 1.18 * q * q);
      const i = (y * W + x) * 4;
      let r = d[i] * spot;
      let g = d[i + 1] * spot;
      let b = d[i + 2] * spot;

      // Halo calido del faro de la vagoneta si esta en pantalla
      if (cartScreen) {
        const lx = x - cartScreen[0], ly = y - cartScreen[1];
        const ld = Math.sqrt(lx * lx + ly * ly);
        if (ld < 90) {
          const w = Math.pow(1 - ld / 90, 2.2) * 110;
          r += w; g += w * 0.88; b += w * 0.52;
        }
      }
      // Halo rojo en ojos de la entidad
      if (eyeGlowScreen) {
        const ex = x - eyeGlowScreen[0], ey = y - eyeGlowScreen[1];
        const ed = Math.sqrt(ex * ex + ey * ey);
        if (ed < 46) {
          const w = Math.pow(1 - ed / 46, 2.0) * 85;
          r += w; g += w * 0.08; b += w * 0.08;
        }
      }
      if (strobe > 0) {
        r = r * (1.0 + 0.95 * strobe) + 42 * strobe;
        g *= (1.0 - 0.35 * strobe);
        b *= (1.0 - 0.35 * strobe);
      }
      d[i] = clamp(r, 0, 255);
      d[i + 1] = clamp(g, 0, 255);
      d[i + 2] = clamp(b, 0, 255);
    }
  }
}

function drawSubtitles(canvas, t) {
  let sub = null;
  for (const s of SUBTITLES) if (t >= s.t0 && t < s.t1) { sub = s; break; }
  if (!sub) return;
  const txt = sub.text.toUpperCase();
  const words = txt.split(' ');
  const prog = clamp((t - sub.t0) / Math.max(0.15, sub.t1 - sub.t0), 0, 1);
  const activeWord = Math.min(words.length - 1, Math.floor(prog * words.length));

  const overrides = {};
  let charPos = 0;
  const baseCol = sub.who === 'lucas' ? PLAN.colores.lucas : PLAN.colores.marta;
  const hiCol = [255, 224, 92];
  for (let w = 0; w < words.length; w++) {
    const col = w === activeWord ? hiCol : baseCol;
    for (let k = 0; k < words[w].length; k++) overrides[charPos + k] = col;
    charPos += words[w].length + 1;
  }

  const s = 3;
  const wpx = txt.length * 6 * s - s;
  const padX = 16;
  const bx = Math.round(W / 2 - wpx / 2 - padX);
  const by = H - 150;
  canvas.fillRect(bx, by, wpx + padX * 2, 42, 8, 10, 15, 0.78);
  canvas.drawText(txt, W / 2, by + 10, s, baseCol, 2, [5, 6, 10], overrides, 'c');
}

function drawHUD(canvas, t, cut) {
  // Badge superior del hablante activo o camara
  let activeDia = null;
  for (const d of DIALOGUES) if (t >= d.t0 && t < d.t1) { activeDia = d; break; }

  canvas.fillRect(18, 20, W - 36, 40, 10, 12, 18, 0.72);
  if (cut.cam.startsWith('cam02')) {
    const blink = Math.floor(t * 2) % 2 === 0;
    if (blink) canvas.circle(38, 40, 7, 238, 46, 46, 1);
    canvas.drawText('REC · ' + cut.label, 56, 31, 2, [140, 245, 165], 1, [4, 12, 6], null, 'l');
  } else {
    canvas.drawText(cut.label, 30, 31, 2, [205, 215, 228], 1, [6, 8, 12], null, 'l');
  }
  const mm = String(Math.floor(t / 60)).padStart(2, '0');
  const ss = String(Math.floor(t % 60)).padStart(2, '0');
  canvas.drawText(mm + ':' + ss, W - 92, 31, 2, [220, 190, 120], 1, [6, 8, 12], null, 'l');

  if (activeDia) {
    const isLucas = activeDia.who === 'lucas';
    const bTxt = isLucas ? PLAN.textos.badge_lucas : PLAN.textos.badge_marta;
    const bCol = isLucas ? PLAN.colores.lucas : PLAN.colores.marta;
    canvas.fillRect(18, 70, 260, 30, 12, 15, 22, 0.80);
    canvas.fillRect(18, 70, 6, 30, bCol[0], bCol[1], bCol[2], 1);
    canvas.drawText(bTxt.toUpperCase(), 32, 77, 2, bCol, 1, [6, 8, 12], null, 'l');
  }

  // Hook titulo al inicio (0..4.2 s)
  if (t < 4.2) {
    const a = t < 3.4 ? 0.92 : clamp((4.2 - t) / 0.8, 0, 1) * 0.92;
    canvas.fillRect(24, 126, W - 48, 86, 10, 12, 18, 0.80 * a);
    canvas.drawText(PLAN.textos.hook_titulo.toUpperCase(), W / 2, 140, 3, [246, 200, 86], 2, [6, 8, 12]);
    canvas.drawText(PLAN.textos.hook_sub.toUpperCase(), W / 2, 178, 2, [232, 236, 242], 1, [6, 8, 12]);
  }

  // Banner de impacto en climax (51.5..55.4 s)
  if (t >= PLAN.tiempos.climax && t < PLAN.tiempos.freeze - 0.5) {
    canvas.fillRect(20, 122, W - 40, 46, 175, 22, 22, 0.90);
    canvas.drawText(PLAN.textos.impacto_banner.toUpperCase(), W / 2, 136, 2, [255, 248, 240], 2, [24, 6, 6]);
  }
}

function drawChoiceOverlay(canvas, t) {
  const T = PLAN.tiempos;
  if (t < T.freeze) return;
  const cA = PLAN.colores.A, cB = PLAN.colores.B;

  if (t < T.cta) {
    // Freeze interactivo sobre la escena congelada
    canvas.fillRect(0, 290, W, 330, 12, 16, 24, 0.84);
    canvas.drawText(PLAN.textos.freeze_pregunta.toUpperCase(), W / 2, 314, 3, [250, 246, 238], 2, [8, 10, 14]);

    // Tarjeta A
    canvas.fillRect(34, 376, W - 68, 92, 24, 30, 42, 0.95);
    canvas.fillRect(34, 376, 14, 92, cA[0], cA[1], cA[2], 1);
    canvas.drawText('A: ' + PLAN.textos.opcion_a.toUpperCase(), W / 2 + 6, 408, 3, cA, 2, [8, 10, 14]);

    // Tarjeta B
    canvas.fillRect(34, 488, W - 68, 92, 24, 30, 42, 0.95);
    canvas.fillRect(34, 488, 14, 92, cB[0], cB[1], cB[2], 1);
    canvas.drawText('B: ' + PLAN.textos.opcion_b.toUpperCase(), W / 2 + 6, 520, 3, cB, 2, [8, 10, 14]);
  } else {
    // Tarjeta CTA final (60.5..65.0 s)
    canvas.fillRect(26, 220, W - 52, 490, 18, 22, 30, 0.95);
    canvas.fillRect(26, 220, W - 52, 10, cA[0], cA[1], cA[2], 1);
    canvas.drawText(PLAN.serie.toUpperCase(), W / 2, 250, 2, [190, 200, 214], 1, [6, 8, 12]);
    canvas.drawText(PLAN.textos.cta_pregunta.toUpperCase(), W / 2, 294, 4, [252, 246, 236], 2, [6, 8, 12]);

    canvas.fillRect(46, 372, W - 92, 108, 28, 34, 46, 1);
    canvas.fillRect(46, 372, 14, 108, cA[0], cA[1], cA[2], 1);
    canvas.drawText('OPCION A', W / 2, 388, 2, cA, 1, [8, 10, 14]);
    canvas.drawText(PLAN.textos.opcion_a.toUpperCase(), W / 2, 422, 3, [250, 246, 238], 2, [8, 10, 14]);

    canvas.fillRect(46, 502, W - 92, 108, 28, 34, 46, 1);
    canvas.fillRect(46, 502, 14, 108, cB[0], cB[1], cB[2], 1);
    canvas.drawText('OPCION B', W / 2, 518, 2, cB, 1, [8, 10, 14]);
    canvas.drawText(PLAN.textos.opcion_b.toUpperCase(), W / 2, 552, 3, [250, 246, 238], 2, [8, 10, 14]);

    canvas.drawText(PLAN.textos.cta_pie.toUpperCase(), W / 2, 650, 2, [242, 204, 104], 1, [6, 8, 12]);
  }
}

function renderFrame(frameIdx, assets) {
  const T = PLAN.tiempos;
  const rawT = frameIdx / FPS;
  const simT = rawT >= T.freeze ? T.freeze : rawT;
  const cut = getCut(rawT);
  const rng = mulberry32(frameIdx * 104729 + 17);

  const R = new Render(W, H);
  const canvas = new Canvas(W, H);
  const heroBoxes = {};
  let eye = [0.15, 1.55, -1.0];
  let center = [0.15, 1.45, -10.0];
  let fov = 1.05;
  let fxMode = 'flashlight';
  let cartScreen = null;
  let eyeGlowScreen = null;

  if (cut.cam === 'control_desk' || cut.cam === 'control_alert' || cut.cam === 'control_urgent') {
    fxMode = 'control';
    R.gradBg([10, 14, 20], [16, 22, 30], [22, 28, 36]);
    R.hor = [20, 26, 34];
    R.fogNear = 4; R.fogFar = 14; R.fogMax = 0.55;
    R.sun = [0.3, 0.85, 0.45];

    const pan = Math.sin((simT - cut.t0) * 0.9) * 0.25;
    eye = [pan, 1.66, 3.25];
    center = [0.0, 0.98, 0.0];
    fov = 0.96;
    R.cam(eye, center, fov);
    R.mesh(assets.controlStatic);

    // Baliza roja parpadeante sobre console_desk (Z-up Sculta y=-0.26 -> GLB z=+0.26)
    const pulse = 0.5 + 0.5 * Math.sin(simT * 9.0);
    if (pulse > 0.40) {
      R.billboard(1.02, 1.06, 0.26, 0.15, 255, 65, 55);
    }
    heroBoxes.console = { min: [-1.0, 0.1, -0.3], max: [1.0, 1.45, 0.45] };
    R.blitInto(canvas, 0);

    // Superponer grafica viva sobre las pantallas CRT
    const scrLP = R.proj([-0.50, 1.20, 0.04]);
    if (scrLP && cut.cam === 'control_alert') {
      canvas.drawText('2 SILUETAS', Math.round(scrLP[0]), Math.round(scrLP[1]) - 8, 1, [245, 255, 210], 1, [6, 20, 10]);
    }
  } else {
    // Escena principal: Tunel B completo (tunnel_bay x4 + turbina animada + compuerta animada + vagoneta + entidad)
    const isIR = cut.cam === 'cam02_ir' || cut.cam === 'cam02_close';
    const isBlackout = cut.cam === 'blackout_breath';
    const isClimax = cut.cam === 'climax_lunge' || rawT >= T.freeze;

    if (isIR) {
      fxMode = 'ir';
      R.gradBg([6, 16, 10], [10, 24, 14], [14, 30, 18]);
      R.hor = [14, 30, 18];
      R.fogNear = 5; R.fogFar = 26; R.fogMax = 0.72;
    } else if (isBlackout) {
      fxMode = 'flashlight';
      R.gradBg([2, 3, 5], [4, 5, 8], [5, 6, 10]);
      R.hor = [4, 5, 8];
      R.fogNear = 2.5; R.fogFar = 10; R.fogMax = 0.94;
    } else if (isClimax) {
      fxMode = 'strobe';
      R.gradBg([18, 4, 6], [26, 6, 10], [34, 8, 12]);
      R.hor = [30, 8, 10];
      R.fogNear = 4; R.fogFar = 22; R.fogMax = 0.80;
    } else {
      fxMode = 'flashlight';
      R.gradBg([7, 9, 14], [12, 15, 22], [18, 22, 30]);
      R.hor = [16, 20, 28];
      R.fogNear = 4.5; R.fogFar = 23.0; R.fogMax = 0.84;
    }
    R.sun = [0.22, 0.88, 0.42];

    // Seleccion de camara cinematografica por corte
    const u = clamp((simT - cut.t0) / Math.max(0.2, cut.t1 - cut.t0), 0, 1);
    const bob = Math.sin(simT * 7.2) * 0.04;
    const jit = (rng() - 0.5) * 0.014;

    if (cut.cam === 'pov_walk') {
      eye = [-0.45 + u * 0.40, 1.56 + bob, -0.5 - u * 4.5];
      center = [0.25, 1.52, -11.5];
    } else if (cut.cam === 'fan_slow') {
      eye = [-0.55, 1.58, -7.2 - u * 1.4];
      center = [1.55, 1.58, -11.2];
      fov = 0.92;
    } else if (cut.cam === 'door_locked') {
      eye = [0.15, 1.50, -14.0 - u * 1.5];
      center = [0.15, 1.42, -18.5];
      fov = 0.94;
    } else if (cut.cam === 'cart_approach') {
      eye = [-1.15, 1.38, -3.2];
      center = [0.15, 0.85, -13.0 + u * 5.0];
      fov = 0.98;
    } else if (cut.cam === 'pov_dodge') {
      eye = [-1.42, 1.52 + bob, -4.5];
      center = [0.15, 1.15, -7.0 + u * 3.0];
    } else if (cut.cam === 'cam02_ir') {
      eye = [-1.55, 2.55, -6.2];
      center = [0.45, 1.35, -12.8];
      fov = 1.04;
    } else if (cut.cam === 'fan_stalker') {
      eye = [-0.25, 1.55 + jit, -8.2];
      center = [0.75, 1.65, -12.6];
      fov = 0.90;
    } else if (cut.cam === 'cam02_close') {
      eye = [-1.25, 2.38, -8.8];
      center = [0.35, 1.48, -12.5];
      fov = 0.88;
    } else if (cut.cam === 'door_wheel') {
      eye = [0.15, 1.38, -15.4 + u * 0.4];
      center = [0.15, 1.25, -18.5];
      fov = 0.88;
    } else if (cut.cam === 'door_opening') {
      eye = [-0.20, 1.54 + bob * 1.5, -14.2 - u * 1.8];
      center = [0.15, 1.44, -18.5];
      fov = 0.98;
    } else if (cut.cam === 'stalker_chase') {
      eye = [0.15 + jit * 2, 1.52 + bob * 2, -12.2 - u * 3.2];
      center = [0.15, 1.55, -8.0 - u * 4.2]; // Mirando hacia atras mientras corre!
      fov = 1.06;
    } else if (cut.cam === 'blackout_breath') {
      eye = [0.15, 1.48, -15.5];
      center = [0.15, 1.62, -12.0];
      fov = 0.96;
    } else {
      // climax_lunge / freeze_ab / cta_card: plano tenso mostrando cabeza, ojos y garras bajo el banner
      eye = [0.15 + jit * 2, 1.44, -16.8];
      center = [0.15, 1.52, -13.2];
      fov = 0.98;
    }

    R.cam(eye, center, fov);

    // 1) Tunel curvo continuo + carcasa turbina + marco compuerta
    if (!isBlackout) {
      R.mesh(assets.tunnelStatic);
      R.mesh(assets.fanStatic);
      R.mesh(assets.doorFrameWorld);
    }

    // 2) Rotor del extractor gigante animandose (gira rapido y frena hasta t=5.4 s)
    const rotorAngle = simT < 5.4 ? (simT * 9.5 - (simT * simT) * 0.88) : (5.4 * 9.5 - 5.4 * 5.4 * 0.88);
    const rotorTris = transformTris(assets.fan.parts.rotor.tris, {
      tx: 1.88, ty: 1.56, tz: -11.2,
      rz: rotorAngle, // gira en plano XY local antes de ry=-PI/2! Wait: en GLB rotor gira alrededor de Z local -> rotamos rz primero, luego ry!
    });
    // Componer transformacion de montaje sobre el rotor ya girado
    const rotorMounted = transformTris(
      transformTris(assets.fan.parts.rotor.tris, { rz: rotorAngle }),
      { tx: 1.88, ty: 1.56, tz: -11.2, ry: -Math.PI / 2, sx: 0.72, sy: 0.72, sz: 0.72 }
    );
    if (!isBlackout) R.mesh(rotorMounted);
    heroBoxes.fan = { min: [1.5, 0.4, -12.4], max: [2.2, 2.7, -10.0] };

    // 3) Compuerta estanca animada (ry=0 deja el volante rojo en +Z hacia Marta!)
    const wheelAngle = simT < 35.4 ? 0 : easeInOut(clamp((simT - 35.4) / 3.8, 0, 1)) * Math.PI * 3.5;
    const doorOpen = simT < 39.2 ? 0 : easeInOut(clamp((simT - 39.2) / 5.2, 0, 1)) * 0.96;

    const wheelTris = transformTris(
      transformTris(assets.door.parts.valve_wheel.tris, { px: 0, py: 1.25, pz: 0.16, rz: wheelAngle }),
      { tx: 0.15 - doorOpen, ty: 0, tz: -18.5, ry: 0 }
    );
    const leafL = transformTris(assets.door.parts.leaf_l.tris, { tx: 0.15 - doorOpen, ty: 0, tz: -18.5, ry: 0 });
    const leafR = transformTris(assets.door.parts.leaf_r.tris, { tx: 0.15 + doorOpen, ty: 0, tz: -18.5, ry: 0 });
    if (!isBlackout) {
      R.mesh(leafL);
      R.mesh(leafR);
      R.mesh(wheelTris);
    }
    heroBoxes.door = { min: [-0.8, 0.4, -18.5], max: [1.0, 2.5, -18.22] };

    // 4) Vagoneta electrica avanzando por los railes (de z=-16.5 en t=13.5 hacia z=-3.2 en t=20.6)
    const cartZ = simT < 13.5 ? -16.5 : (simT < 21.0 ? lerp(-16.5, -2.5, easeInOut((simT - 13.5) / 7.5)) : -2.5);
    if (!isBlackout && cartZ < 1.5) {
      const cartTris = transformTris(assets.cartStatic, { tx: 0.15, ty: 0.12, tz: cartZ });
      R.mesh(cartTris);
      heroBoxes.cart = { min: [-0.5, 0.12, cartZ - 1.2], max: [0.8, 1.05, cartZ + 1.2] };
      if (simT >= 13.5 && simT < 20.8) {
        const lp = R.proj([0.15, 0.70, cartZ + 1.28]);
        if (lp && lp[0] >= 0 && lp[0] < W && lp[1] >= 0 && lp[1] < H) cartScreen = lp;
      }
    }

    // 5) Entidad articulada Sculta (avanza segun el acto)
    let stalkerPose = null;
    if (simT >= 24.4 && simT < 35.4) {
      // Acechando junto al extractor gigante (mirando hacia el pasillo)
      stalkerPose = buildStalkerPose(assets, simT, {
        x: 0.92, y: 0.02, z: -12.3, yaw: -0.35,
        headTilt: Math.sin(simT * 2.5) * 0.25,
        armReach: 0.28 + Math.sin(simT * 1.8) * 0.12,
      });
      heroBoxes.stalker = { min: [0.5, 0.1, -12.7], max: [1.3, 2.3, -11.9] };
    } else if (simT >= 45.5 && simT < 49.7) {
      // Persecucion por la via!
      const p = clamp((simT - 45.5) / 4.2, 0, 1);
      const sz = lerp(-6.8, -11.4, p);
      stalkerPose = buildStalkerPose(assets, simT, {
        x: 0.15, y: 0.06, z: sz, yaw: Math.PI, // mirando hacia -Z (persiguiendo a Marta hacia la compuerta!)
        walkSpeed: 10.5,
        armReach: 0.95,
      });
      heroBoxes.stalker = { min: [-0.3, 0.1, sz - 0.5], max: [0.6, 2.3, sz + 0.5] };
    } else if (simT >= 49.7 && simT < 51.5) {
      // Apagon: solo brillan los ojos rojos acercandose
      stalkerPose = buildStalkerPose(assets, simT, {
        x: 0.15, y: 0.06, z: -13.0, yaw: Math.PI, armReach: 1.05,
      });
    } else if (simT >= 51.5) {
      // Climax y Freeze: encima en primer plano con los brazos extendidos!
      const p = clamp((simT - 51.5) / 4.5, 0, 1);
      const sz = lerp(-13.8, -13.3, p);
      stalkerPose = buildStalkerPose(assets, simT, {
        x: 0.15, y: 0.06, z: sz, yaw: Math.PI,
        headTilt: 0.28 * Math.sin(simT * 5.0),
        armReach: 1.25 + Math.sin(simT * 7.0) * 0.15,
      });
      heroBoxes.stalker = { min: [-0.3, 0.1, sz - 0.5], max: [0.6, 2.3, sz + 0.5] };
    }

    if (stalkerPose) {
      if (!isBlackout) R.mesh(stalkerPose.body);
      R.mesh(stalkerPose.eyes);
      // Centro exacto de los ojos ya transformados en mundo
      const et = stalkerPose.eyes;
      let ex = 0, ey = 0, ez = 0, ec = 0;
      for (let k = 0; k < et.length; k += 12) { ex += et[k]; ey += et[k + 1]; ez += et[k + 2]; ec++; }
      if (ec > 0) {
        const ep = R.proj([ex / ec, ey / ec, ez / ec]);
        if (ep && ep[0] >= 0 && ep[0] < W && ep[1] >= 0 && ep[1] < H) eyeGlowScreen = ep;
      }
    }

    applyAtmosphereFX(R, fxMode, simT, frameIdx, cartScreen, eyeGlowScreen);
    R.blitInto(canvas, 0);
  }

  canvas.applyGrain(assets.grain, frameIdx);
  canvas.applyVignette(assets.vig);
  drawHUD(canvas, rawT, cut);
  drawSubtitles(canvas, rawT);
  drawChoiceOverlay(canvas, rawT);

  return { canvas, R, heroBoxes, eye };
}

if (isMainThread && require.main === module) {
  const args = process.argv.slice(2);
  const onlyIdx = args.indexOf('--only');
  const outIdx = args.indexOf('--out');
  const assets = makeAssets();

  if (onlyIdx >= 0) {
    const outDir = '/tmp/ep05/prev';
    fs.mkdirSync(outDir, { recursive: true });
    const frames = [];
    for (let i = onlyIdx + 1; i < args.length && !args[i].startsWith('--'); i++) frames.push(parseInt(args[i], 10));
    const t0 = Date.now();
    for (const f of frames) {
      const { canvas } = renderFrame(f, assets);
      canvas.savePNG(path.join(outDir, `f${String(f).padStart(5, '0')}.png`));
    }
    console.log(`preview ${frames.length} frames en ${Date.now() - t0} ms -> ${outDir}`);
  } else {
    const outDir = outIdx >= 0 ? args[outIdx + 1] : '/tmp/ep05/frames';
    fs.mkdirSync(outDir, { recursive: true });
    const workers = 2;
    const step = Math.ceil(TOTAL_FRAMES / workers);
    const t0 = Date.now();
    let done = 0;
    for (let w = 0; w < workers; w++) {
      const a = w * step, b = Math.min(TOTAL_FRAMES, a + step);
      const wk = new Worker(__filename, { workerData: { a, b, outDir } });
      wk.on('message', () => {
        done++;
        if (done === workers) console.log(`render completo ${TOTAL_FRAMES} frames en ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${outDir}`);
      });
      wk.on('error', err => { console.error(err); process.exit(1); });
    }
  }
} else if (!isMainThread) {
  const { a, b, outDir } = workerData;
  const assets = makeAssets();
  for (let f = a; f < b; f++) {
    const { canvas } = renderFrame(f, assets);
    canvas.savePNG(path.join(outDir, `f${String(f).padStart(5, '0')}.png`));
  }
  parentPort.postMessage('ok');
}

module.exports = { renderFrame, CUTS, DIALOGUES, SUBTITLES, HERO_CHECKPOINTS, makeAssets };
