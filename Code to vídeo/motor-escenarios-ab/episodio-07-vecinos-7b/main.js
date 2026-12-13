'use strict';
// main.js — Episodio 07: LOS VECINOS DEL 7B - Ep. 1 («EL SOFÁ PROHIBIDO»)
// Motor realista PBR-lite (lib-realista.js) + Sculta 3D + Lip-Sync 24fps + TrueType
const fs = require('fs');
const path = require('path');
const { fork } = require('child_process');
const { loadGLBPBR, transformTrisPBR } = require('../glb-pbr-loader.js');
const {
  mulberry32, clamp, lerp, easeInOut, easeOutBack,
  Canvas, RenderRealista, measureTrueType,
} = require('../lib-realista.js');

const DIR = __dirname;
const ASSETS = path.join(DIR, 'assets');
const plan = JSON.parse(fs.readFileSync(path.join(DIR, 'plan.json'), 'utf8'));
const W = plan.salida.ancho;
const H = plan.salida.alto;
const FPS = plan.salida.fps;
const DUR = plan.tiempos.duracion;
const TOTAL_FRAMES = Math.round(DUR * FPS);

// 48 cortes (todos <= 4.5 s) que recorren el salón realista y garantizan visibilidad de los 4 parpadeos
const CUTS = [
  // ACTO 1: LORE INICIAL (0 .. 45.2 s)
  { t0: 0.0,   t1: 4.5,   cam: 'wide_lore',    label: 'LORE · CASA FAMILIA VEGA' },
  { t0: 4.5,   t1: 8.9,   cam: 'bruno_cu',     label: 'LORE · REGLAS DE LA CASA' },
  { t0: 8.9,   t1: 13.4,  cam: 'sofa_pan',     label: 'REGLA 1 · EL SOFÁ ITALIANO' },
  { t0: 13.5,  t1: 17.6,  cam: 'paco_stairs',  label: 'REGLA 2 · CERO ENCHUFES' },
  { t0: 17.6,  t1: 21.8,  cam: 'bruno_cu',     label: 'LORE · HACE SEIS MESES' },
  { t0: 21.8,  t1: 26.2,  cam: 'flashback_fp', label: 'ARCHIVO · INCIDENTE TOSTADORA' },
  { t0: 26.2,  t1: 30.2,  cam: 'flashback_tv', label: 'ARCHIVO · 4 MANZANAS SIN LUZ' },
  { t0: 30.2,  t1: 34.2,  cam: 'bruno_mug',    label: 'BRUNO · ÚNICO SER SENSATO' },
  { t0: 34.2,  t1: 38.6,  cam: 'wide_entry',   label: 'HOY · LAURA SALIÓ 20 MIN' },
  { t0: 38.6,  t1: 42.4,  cam: 'paco_box',     label: 'EL TRASTERO · WALLAPOP' },
  { t0: 42.4,  t1: 45.2,  cam: 'bruno_react',  label: '¿QUÉ HAS TRAÍDO, PACO?' },

  // ACTO 2: EL INVENTO Y EL RETO DE LOS 4 PARPADEOS (45.2 .. 87.2 s)
  { t0: 45.2,  t1: 49.6,  cam: 'paco_gadget',  label: 'TURBO-CALDERA WIFI 3000' },
  { t0: 49.6,  t1: 54.0,  cam: 'wide_center',  label: 'MASAJE TÉRMICO EN EL SOFÁ' },
  { t0: 54.0,  t1: 58.2,  cam: 'bruno_side',   label: 'BRUNO · LAVADORA SOVIÉTICA' },
  { t0: 58.2,  t1: 62.0,  cam: 'gadget_cu',    label: 'ETIQUETA · NO EN INTERIORES' },
  { t0: 62.0,  t1: 66.2,  cam: 'lamp_wide',    label: 'SALÓN · PRUEBA DE ENCENDIDO' }, // Parpadeo #1 (62.4)
  { t0: 66.2,  t1: 70.5,  cam: 'lamp_paco',    label: 'PACO · ARRANCA SUAVE' },        // Parpadeo #2 (66.8)
  { t0: 70.5,  t1: 74.8,  cam: 'lamp_wide',    label: 'PACO · CERO PROBLEMAS' },       // Parpadeo #3 (71.2)
  { t0: 74.8,  t1: 78.8,  cam: 'lamp_paco',    label: '¡CHISPAZO EN LA LÁMPARA!' },    // Parpadeo #4 (75.8)
  { t0: 78.8,  t1: 83.0,  cam: 'tv_reverse',   label: 'TELEVISOR · EMISORA RUSA' },
  { t0: 83.0,  t1: 87.2,  cam: 'bruno_warn',   label: '¡DESENCHÚFALO YA, PACO!' },

  // ACTO 3: LLEGA LAURA Y SE DESATA EL CAOS (87.2 .. 134.0 s)
  { t0: 87.2,  t1: 91.2,  cam: 'laura_enter',  label: '¡LLEGÓ LAURA!' },
  { t0: 91.2,  t1: 95.4,  cam: 'laura_cu',     label: 'LAURA · HUMO EN EL RECIBIDOR' },
  { t0: 95.4,  t1: 99.6,  cam: 'paco_sweat',   label: 'PACO · EXCUSA DE EMERGENCIA' },
  { t0: 99.6,  t1: 103.8, cam: 'wide_trio',    label: 'AMBIENTADOR DE PINO INDUSTRIAL' },
  { t0: 103.8, t1: 107.8, cam: 'laura_point',  label: 'LAURA · ¡MI SOFÁ VIBRA!' },
  { t0: 107.8, t1: 112.0, cam: 'sofa_shake',   label: 'SOFÁ ITALIANO EN PELIGRO' },
  { t0: 112.0, t1: 116.2, cam: 'laura_furious',label: '¡APAGA ESE TRASTO AHORA!' },
  { t0: 116.2, t1: 120.5, cam: 'bruno_fourth', label: 'BRUNO · COARTADA LEGAL' },
  { t0: 120.5, t1: 125.0, cam: 'bruno_mug',    label: 'BRUNO · MI CAFÉ NO TIENE CULPA' },
  { t0: 125.0, t1: 129.5, cam: 'paco_lever',   label: 'PACO · MODO TURBO PARA CALMAR' },
  { t0: 129.5, t1: 134.0, cam: 'gadget_red',   label: 'PRESIÓN SUBIENDO · PELIGRO' },

  // ACTO 4: SOBRECARGA, SILENCIO Y CLÍMAX (134.0 .. 167.5 s)
  { t0: 134.0, t1: 138.2, cam: 'laura_alarm',  label: '¡SALTÓ EL CUADRO ELÉCTRICO!' },
  { t0: 138.2, t1: 142.6, cam: 'door_locked',  label: 'PUERTA BLOQUEADA · ZONA ROJA' },
  { t0: 142.6, t1: 146.8, cam: 'wide_chaos',   label: 'SALÓN TEMBLANDO · ALERTA' },
  { t0: 146.8, t1: 151.2, cam: 'bruno_panic',  label: '¡O CORTAS EL CABLE O VOLAMOS!' },
  { t0: 151.2, t1: 155.4, cam: 'gadget_shake', label: 'NÚCLEO EN SOBRECARGA CRÍTICA' },
  { t0: 155.4, t1: 159.4, cam: 'paco_dilemma', label: 'PACO · CABLE ROJO O PALANCA' },
  { t0: 159.4, t1: 163.6, cam: 'laura_scream', label: '¡NI SE TE OCURRA SUBIRLA!' },
  { t0: 163.6, t1: 166.2, cam: 'lever_macro',  label: 'SILENCIO · ÚLTIMO SEGUNDO' },
  { t0: 166.2, t1: 167.5, cam: 'climax_boom',  label: '¡CORTOCIRCUITO EN EL 7B!' },

  // ACTO 5: FREEZE + TARJETA A/B (167.5 .. 180.0 s)
  { t0: 167.5, t1: 171.2, cam: 'freeze_cam',   label: 'DECISIÓN FINAL · OPCIÓN A O B' },
  { t0: 171.2, t1: 175.6, cam: 'freeze_cam',   label: 'COMENTA TU ELECCIÓN' },
  { t0: 175.6, t1: 180.0, cam: 'freeze_cam',   label: 'EL EP. 2 LO DECIDES TÚ' },
];

// Diálogos sincronizados exactamente con trim_01..trim_17 (<= 26 caracteres por línea)
const DIALOGUES = [
  { id: '01', spk: 'bruno', t0: 0.60,   t1: 9.45,   lines: ['Esta es la casa Vega.', 'Hipoteca a 40 años', 'y dos reglas sagradas', 'que mantienen la paz.'] },
  { id: '02', spk: 'bruno', t0: 10.20,  t1: 21.04,  lines: ['Regla uno: nadie toca', 'el sofá blanco italiano.', 'Regla dos: Paco tiene', 'prohibido cada enchufe.'] },
  { id: '03', spk: 'bruno', t0: 21.80,  t1: 33.36,  lines: ['Puenteó la tostadora', 'con papel de aluminio', 'y apagó cuatro manzanas.', 'Yo solo tomo mi café.'] },
  { id: '04', spk: 'bruno', t0: 34.20,  t1: 43.24,  lines: ['Pero Laura salió', 'veinte minutos al súper', 'y Paco bajó del trastero', 'una caja sin manual.'] },
  { id: '05', spk: 'paco',  t0: 45.60,  t1: 54.65,  lines: ['¡Escúchame, Bruno!', 'Turbo-Caldera con wifi', 'y masaje para el sofá.', '¡Cincuenta euros, ganga!'] },
  { id: '06', spk: 'bruno', t0: 55.40,  t1: 65.36,  lines: ['Pesa como una lavadora,', 'huele a cobre quemado', 'y pone literalmente:', 'NO USAR EN INTERIORES.'] },
  { id: '07', spk: 'paco',  t0: 66.20,  t1: 74.87,  lines: ['Bah, mira qué suave va.', '¿Ves? La luz del salón', 'ni siquiera parpadea.', '¡Ingeniería de primera!'] },
  { id: '08', spk: 'bruno', t0: 76.20,  t1: 84.70,  lines: ['Saltó un chispazo hasta', 'la chimenea y la tele', 'sintonizó radio rusa.', '¡Desenchúfalo ya!'] },
  { id: '09', spk: 'laura', t0: 87.50,  t1: 94.99,  lines: ['¡Ya estoy en casa!', '¿Por qué huele a humo', 'y suena la pared como', 'una turbina de avión?'] },
  { id: '10', spk: 'paco',  t0: 95.80,  t1: 104.88, lines: ['¡Cariño, qué pronto!', 'Estaba probando un...', 'ambientador de pino', 'industrial para el sofá.'] },
  { id: '11', spk: 'laura', t0: 105.70, t1: 115.19, lines: ['¡Está conectado al', 'cuadro eléctrico y mi', 'sofá está vibrando solo!', '¡Apaga ese trasto ya!'] },
  { id: '12', spk: 'bruno', t0: 116.40, t1: 124.97, lines: ['Laura, que conste que', 'yo intenté detenerlo.', 'Si volamos por el tejado,', 'mi café es inocente.'] },
  { id: '13', spk: 'paco',  t0: 126.20, t1: 133.67, lines: ['¡Un segundo! Si apago', 'se reinicia el contador.', 'Le doy un toque al modo', 'turbo para estabilizar.'] },
  { id: '14', spk: 'laura', t0: 135.20, t1: 142.72, lines: ['¡Saltó el diferencial!', '¡La puerta de entrada se', 'ha bloqueado y la aguja', 'pasó de la zona roja!'] },
  { id: '15', spk: 'bruno', t0: 144.40, t1: 152.07, lines: ['¡Todo el parqué tiembla!', '¡O cortas ese cable rojo', 'o salimos esta noche', 'en el telediario!'] },
  { id: '16', spk: 'paco',  t0: 155.80, t1: 162.95, lines: ['¡Calma todos! O corto', 'el cable rojo maestro...', '¡o subo al máximo para', 'que pare por vergüenza!'] },
  { id: '17', spk: 'bruno', t0: 169.80, t1: 179.16, lines: ['¿Qué hace Paco ahora?', 'Comenta A o B y cuántas', 'veces parpadeó la luz.', '¡Tú decides el Ep. 2!'] },
];

const FLICKERS = plan.reto_conteo.instantes_s;
const SPK_INFO = {
  bruno: { name: 'BRUNO', badge: [34, 134, 152], accent: [110, 228, 245] },
  paco:  { name: 'PACO',  badge: [54, 146, 72],  accent: [152, 242, 130] },
  laura: { name: 'LAURA', badge: [204, 72, 62],  accent: [255, 168, 148] },
};

// Cargar assets 3D y envolventes de lip-sync
let ASSETS_CACHE = null;
function initAssets() {
  if (ASSETS_CACHE) return ASSETS_CACHE;
  const mats = [];
  const ov = {
    floor_oak: { tex: 'parquet', roughness: 0.28 },
    wall_cream: { tex: 'plaster', roughness: 0.88 },
    wainscot_white: { tex: 'wainscot', roughness: 0.62 },
    rug_woven: { tex: 'rug', roughness: 0.92 },
    brick_hearth: { tex: 'brick', roughness: 0.90 },
    wood_walnut: { tex: 'wood_dark', roughness: 0.32 },
    wood_oak_med: { tex: 'wood_dark', roughness: 0.36 },
    sofa_linen: { tex: 'fabric', roughness: 0.88 },
    curtain_teal: { tex: 'fabric', roughness: 0.90 },
    pillow_teal: { tex: 'fabric', roughness: 0.86 },
    pillow_rust: { tex: 'fabric', roughness: 0.86 },
    skin_paco: { tex: 'skin', wrap: 0.38, roughness: 0.50 },
    skin_laura: { tex: 'skin', wrap: 0.38, roughness: 0.46 },
    tv_screen: { tex: 'tv', emissive: [0.22, 0.38, 0.56], roughness: 0.12 },
    window_sky: { tex: 'sky_window', unlit: true },
    lamp_shade: { emissive: [0.55, 0.40, 0.18], roughness: 0.72 },
    ember_glow: { emissive: [1.1, 0.40, 0.08], unlit: true },
    turbo_core: { emissive: [0.18, 0.72, 1.05], roughness: 0.15 },
  };
  const room = loadGLBPBR(path.join(ASSETS, 'living_room.glb'), { materials: mats, materialOverrides: ov });
  const sofa = loadGLBPBR(path.join(ASSETS, 'sofa_armchair.glb'), { materials: mats, materialOverrides: ov });
  const tv = loadGLBPBR(path.join(ASSETS, 'tv_cabinet.glb'), { materials: mats, materialOverrides: ov });
  const gadget = loadGLBPBR(path.join(ASSETS, 'turbo_gadget.glb'), { materials: mats, materialOverrides: ov });
  const paco = loadGLBPBR(path.join(ASSETS, 'paco_dad.glb'), { materials: mats, materialOverrides: ov });
  const laura = loadGLBPBR(path.join(ASSETS, 'laura_mom.glb'), { materials: mats, materialOverrides: ov });
  const bruno = loadGLBPBR(path.join(ASSETS, 'bruno_dog.glb'), { materials: mats, materialOverrides: ov });

  // Índice del material del core del gadget y lamp_shade para animar emissive
  const matIdx = {};
  mats.forEach((m, i) => { if (!matIdx[m.name]) matIdx[m.name] = []; matIdx[m.name].push(i); });

  let mouthEnv = null;
  const envPath = '/tmp/ep07_casa/mouth_env.json';
  if (fs.existsSync(envPath)) mouthEnv = JSON.parse(fs.readFileSync(envPath, 'utf8'));

  // Tablas de grano fino (bajo bitrate pero toque fílmico) y viñeta
  const rng = mulberry32(202607);
  const grainTables = Array.from({ length: 4 }, () => {
    const g = new Int8Array(W * H);
    for (let i = 0; i < g.length; i++) g[i] = Math.round((rng() - 0.5) * 7);
    return g;
  });
  const vigMask = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = (x / W - 0.5) * 2, dy = (y / H - 0.5) * 2;
      const d2 = dx * dx * 0.85 + dy * dy * 0.95;
      vigMask[y * W + x] = clamp(1.0 - 0.24 * Math.max(0, d2 - 0.35), 0.72, 1.0);
    }
  }

  ASSETS_CACHE = { mats, ov, room, sofa, tv, gadget, paco, laura, bruno, matIdx, mouthEnv, grainTables, vigMask };
  return ASSETS_CACHE;
}

function getCut(t) {
  for (const c of CUTS) if (t >= c.t0 && t < c.t1) return c;
  return CUTS[CUTS.length - 1];
}

function getSubtitle(t) {
  for (const d of DIALOGUES) {
    if (t >= d.t0 && t <= d.t1) {
      const u = clamp((t - d.t0) / Math.max(0.1, d.t1 - d.t0), 0, 0.999);
      // 2 líneas por página si hay 4 líneas
      const pairIdx = d.lines.length > 2 ? (u < 0.5 ? 0 : 1) : 0;
      const shownLines = d.lines.slice(pairIdx * 2, pairIdx * 2 + 2);
      const localU = d.lines.length > 2 ? (pairIdx === 0 ? u * 2 : (u - 0.5) * 2) : u;
      return { spk: d.spk, lines: shownLines, u: localU };
    }
  }
  return null;
}

function lampFlickerStrength(t) {
  let maxF = 0;
  for (const ft of FLICKERS) {
    const dt = t - ft;
    if (dt >= 0 && dt < 0.40) {
      const env = Math.sin((dt / 0.40) * Math.PI);
      const pulse = dt < 0.14 ? 1.0 : (dt < 0.26 ? 0.35 : 0.85);
      if (env * pulse > maxF) maxF = env * pulse;
    }
  }
  return maxF;
}

function drawCharacter(R, charAsset, mats, opts) {
  const { tx, ty = 0, tz, ry = 0, headRy = 0, headRx = 0, armLRx = 0, armRRx = 0, armLRz = 0, armRRz = 0, legPhase = 0, mouthOpen = 0, isBruno = false, isLaura = false } = opts;
  const parts = charAsset.parts;
  const mouthKey = isBruno ? 'mouth_bruno' : (isLaura ? 'mouth_laura' : 'mouth_paco');
  const mouthPivotZ = isBruno ? -0.215 : (isLaura ? -0.152 : -0.188);
  const mouthPivotY = isBruno ? 0.825 : (isLaura ? 1.46 : 1.485);

  const headParts = isBruno ? ['head', 'nose_eyes', mouthKey] : (isLaura ? ['head', 'hair_laura', 'eyes_laura', 'pupils_laura', mouthKey] : ['head', 'hair_paco', 'eyes_paco', 'pupils_paco', mouthKey]);
  const headCenterY = isBruno ? 0.86 : 1.50;
  const armPivotY = isBruno ? 0.66 : 1.32;
  const legPivotY = isBruno ? 0.35 : 0.72;

  for (const [name, part] of Object.entries(parts)) {
    let tris = part.tris;
    if (name === mouthKey && mouthOpen > 0.02) {
      tris = transformTrisPBR(tris, { py: mouthPivotY, pz: -mouthPivotZ, sy: 1 + mouthOpen * 2.1, sx: 1 + mouthOpen * 0.2 });
    }
    if (headParts.includes(name) && (headRy || headRx)) {
      tris = transformTrisPBR(tris, { py: headCenterY, ry: headRy, rx: headRx });
    } else if ((name === 'arm_l' || name === 'paw_l') && (armLRx || armLRz)) {
      tris = transformTrisPBR(tris, { py: armPivotY, rx: armLRx, rz: armLRz });
    } else if ((name === 'arm_r' || name === 'paw_r' || name === 'mug_bruno') && (armRRx || armRRz)) {
      tris = transformTrisPBR(tris, { py: armPivotY, rx: armRRx, rz: armRRz });
    } else if (name === 'leg_l' && legPhase) {
      tris = transformTrisPBR(tris, { py: legPivotY, rx: Math.sin(legPhase) * 0.35 });
    } else if (name === 'leg_r' && legPhase) {
      tris = transformTrisPBR(tris, { py: legPivotY, rx: -Math.sin(legPhase) * 0.35 });
    }
    R.meshPBR(transformTrisPBR(tris, { tx, ty, tz, ry }), mats, { cullBack: true });
  }
}

function setupCameraAndActors(tRaw, cut, mouthFrame) {
  // En el freeze congelamos la acción física en t = 166.38 s (justo en el cortocircuito)
  const isFreeze = tRaw >= plan.tiempos.freeze;
  const t = isFreeze ? 166.38 : tRaw;
  const cam = cut.cam;
  const uCut = clamp((tRaw - cut.t0) / Math.max(0.2, cut.t1 - cut.t0), 0, 1);

  // Shake de sobrecarga (134..167) y cortocircuito (166.2)
  const overload = clamp((t - 134.0) / 32.0, 0, 1);
  const boomShock = (t >= 166.2 && t <= 167.4) ? Math.exp(-(t - 166.2) * 3.5) * 0.055 : 0;
  const vib = (overload * 0.012 + boomShock) * Math.sin(t * 48);

  // Posiciones de personajes según acto
  let paco = { tx: 1.05, tz: -0.35, ry: -0.35, headRy: 0, headRx: 0, armLRx: 0, armRRx: 0, armLRz: 0, armRRz: 0, legPhase: 0, mouthOpen: mouthFrame.paco };
  let bruno = { tx: -1.18, tz: 0.32, ry: 0.25, headRy: 0, headRx: 0, armLRx: 0, armRRx: 0.15, armLRz: 0, armRRz: 0, legPhase: 0, mouthOpen: mouthFrame.bruno, isBruno: true };
  let laura = { tx: 3.15, tz: 0.12, ry: -1.1, headRy: 0, headRx: 0, armLRx: 0, armRRx: 0, armLRz: 0, armRRz: 0, legPhase: 0, mouthOpen: mouthFrame.laura, isLaura: true };
  let showLaura = false;
  let showGadget = false;
  let gadgetPos = { tx: 0.96, tz: 0.20, ry: -0.35 };
  let sofaVib = 0;

  if (t < 35.0) {
    // Lore: Bruno en primer plano mirando a cámara, Paco al fondo cerca de la escalera / chimenea
    paco.tx = 1.15; paco.tz = -0.25; paco.ry = -0.3 + Math.sin(t * 0.7) * 0.15;
    bruno.headRy = Math.sin(t * 1.4) * 0.08;
    bruno.armRRx = -0.22 + Math.sin(t * 2.0) * 0.06; // levantando taza de café
    if (cam === 'flashback_fp') {
      // Gag flashback de la tostadora junto a la chimenea
      paco.tx = -1.65; paco.tz = -0.55; paco.ry = 0.75; paco.armLRx = -0.65; paco.armRRx = -0.55;
    }
  } else if (t < 45.2) {
    // Paco entra desde la derecha con la Turbo-Caldera
    const enterU = easeInOut(clamp((t - 35.0) / 8.5, 0, 1));
    showGadget = true;
    paco.tx = lerp(2.55, 0.32, enterU);
    paco.tz = lerp(-0.15, 0.18, enterU);
    paco.ry = enterU < 0.95 ? -1.1 : 0.20;
    paco.legPhase = enterU < 0.95 ? t * 7.5 : 0;
    paco.armRRx = -0.52;
    gadgetPos.tx = paco.tx + 0.62; gadgetPos.tz = paco.tz + 0.04;
    bruno.tx = -1.18; bruno.tz = 0.30; bruno.ry = 0.42; bruno.headRy = 0.25;
  } else if (t < 87.2) {
    // Acto 2: Paco enseña la caldera junto al sofá; Bruno avisa; 4 parpadeos de lámpara
    showGadget = true;
    paco.tx = 0.28; paco.tz = 0.18; paco.ry = 0.18;
    paco.armLRx = -0.28 - 0.35 * Math.max(0, Math.sin(t * 3.2));
    paco.armRRx = -0.45 - 0.35 * Math.max(0, Math.cos(t * 2.7));
    paco.headRy = Math.sin(t * 1.8) * 0.16;
    bruno.tx = -1.15; bruno.tz = 0.28; bruno.ry = 0.48;
    bruno.armLRx = -0.25 * Math.max(0, Math.sin(t * 2.5));
    bruno.armRRx = -0.28;
    gadgetPos.tx = 0.95; gadgetPos.tz = 0.18;
  } else if (t < 134.0) {
    // Acto 3: Llega Laura por la puerta derecha y confronta a Paco
    showGadget = true; showLaura = true;
    const wU = easeInOut(clamp((t - 87.2) / 3.8, 0, 1));
    laura.tx = lerp(2.95, 1.56, wU);
    laura.tz = lerp(0.05, 0.12, wU);
    laura.ry = lerp(-1.35, -0.78, wU);
    laura.legPhase = wU < 0.98 ? t * 8.0 : 0;
    laura.armLRx = wU < 0.98 ? 0 : -0.58 - 0.22 * Math.sin(t * 4.5); // manos en jarras / señalando!
    laura.armRRx = wU < 0.98 ? 0 : -0.62 - 0.20 * Math.cos(t * 4.2);

    paco.tx = 0.24; paco.tz = 0.14; paco.ry = 0.36;
    paco.armLRx = -0.38; paco.armRRx = -0.48 + 0.18 * Math.sin(t * 5);
    paco.headRy = 0.22 + Math.sin(t * 2.8) * 0.12;
    bruno.tx = -1.24; bruno.tz = 0.24; bruno.ry = 0.56; bruno.armRRx = -0.35;
    sofaVib = t > 105 ? 0.014 * Math.sin(t * 38) : 0;
  } else {
    // Acto 4 + Clímax: sobrecarga eléctrica, Laura aterrada, Paco agarra la palanca
    showGadget = true; showLaura = true;
    laura.tx = 1.54; laura.tz = 0.12; laura.ry = -0.72;
    laura.armLRx = -0.95 - 0.2 * Math.sin(t * 7); laura.armRRx = -0.95 + 0.2 * Math.sin(t * 7);
    paco.tx = 0.32; paco.tz = 0.16; paco.ry = 0.42;
    paco.armRRx = -0.92; paco.armLRx = -0.65;
    bruno.tx = -1.24; bruno.tz = 0.26; bruno.ry = 0.45; bruno.armRRx = -0.48; bruno.armLRx = -0.42;
    sofaVib = 0.022 * Math.sin(t * 45);
    gadgetPos.tx = 0.95 + Math.sin(t * 52) * 0.018 * overload;
    gadgetPos.tz = 0.18 + Math.cos(t * 47) * 0.015 * overload;
  }

  // Cámaras cinematográficas 9:16
  let eye = [0.15, 1.50, 2.98], target = [-0.10, 1.02, -0.55], fov = 0.84;
  let showTV = false;
  switch (cam) {
    case 'wide_lore':
      eye = [lerp(0.35, -0.15, uCut), 1.54, 3.02];
      target = [-0.20, 1.04, -0.55];
      fov = 0.86;
      break;
    case 'bruno_cu':
      eye = [-0.88, 1.06, 1.58];
      target = [-1.18, 0.82, 0.28];
      fov = 0.64;
      break;
    case 'sofa_pan':
      eye = [lerp(-0.90, 0.90, uCut), 1.38, 2.15];
      target = [0.0, 0.82, -0.55];
      fov = 0.78;
      break;
    case 'paco_stairs':
      eye = [0.25, 1.48, 1.75];
      target = [1.22, 1.15, -0.45];
      fov = 0.76;
      break;
    case 'flashback_fp':
      eye = [-0.35, 1.35, 1.25];
      target = [-1.95, 1.08, -0.68];
      fov = 0.78;
      break;
    case 'flashback_tv':
      showTV = true;
      eye = [0.22, 1.34, 0.48];
      target = [0.18, 0.96, 3.10];
      fov = 0.78;
      break;
    case 'bruno_mug':
      eye = [-0.75, 0.92, 1.38];
      target = [-1.16, 0.68, 0.28];
      fov = 0.58;
      break;
    case 'wide_entry':
      eye = [0.45, 1.55, 2.95];
      target = [0.90, 1.05, -0.30];
      fov = 0.84;
      break;
    case 'paco_box':
      eye = [1.45, 1.36, 1.75];
      target = [paco.tx + 0.25, 1.02, paco.tz];
      fov = 0.72;
      break;
    case 'bruno_react':
      eye = [-0.72, 1.04, 1.45];
      target = [-1.18, 0.82, 0.28];
      fov = 0.60;
      break;
    case 'paco_gadget':
      eye = [0.35, 1.32, 2.05];
      target = [0.58, 0.96, 0.16];
      fov = 0.74;
      break;
    case 'wide_center':
    case 'wide_trio':
    case 'wide_chaos':
      eye = [lerp(0.25, -0.10, uCut), 1.56, 3.04];
      target = [0.10, 1.00, -0.25];
      fov = 0.88;
      break;
    case 'bruno_side':
    case 'bruno_warn':
    case 'bruno_fourth':
    case 'bruno_panic':
      eye = [-0.70, 1.02, 1.56];
      target = [-1.16, 0.78, 0.26];
      fov = 0.64;
      break;
    case 'gadget_cu':
    case 'gadget_red':
    case 'gadget_shake':
      eye = [0.42, 0.98, 1.58];
      target = [0.96, 0.68, 0.18];
      fov = 0.64;
      break;
    case 'lamp_wide':
      eye = [-0.15, 1.50, 3.16];
      target = [-0.48, 1.08, -0.42];
      fov = 0.94;
      break;
    case 'lamp_paco':
      eye = [-0.22, 1.48, 3.04];
      target = [-0.60, 1.12, -0.35];
      fov = 0.92;
      break;
    case 'tv_reverse':
      showTV = true;
      eye = [0.22, 1.34, 0.48];
      target = [0.18, 0.96, 3.10];
      fov = 0.78;
      break;
    case 'laura_enter':
    case 'door_locked':
      eye = [0.55, 1.48, 2.45];
      target = [1.85, 1.15, -0.05];
      fov = 0.78;
      break;
    case 'laura_cu':
    case 'laura_point':
    case 'laura_furious':
    case 'laura_alarm':
    case 'laura_scream':
      eye = [0.75, 1.48, 1.72];
      target = [1.54, 1.32, 0.12];
      fov = 0.62;
      break;
    case 'paco_sweat':
    case 'paco_lever':
    case 'paco_dilemma':
      eye = [0.05, 1.46, 1.72];
      target = [0.36, 1.24, 0.16];
      fov = 0.66;
      break;
    case 'sofa_shake':
      eye = [-0.15, 1.18, 1.85];
      target = [0.0, 0.62, -0.52];
      fov = 0.74;
      break;
    case 'lever_macro':
      eye = [0.58, 1.02, 1.42];
      target = [1.05, 0.68, 0.18];
      fov = 0.64;
      break;
    case 'climax_boom':
    case 'freeze_cam':
      eye = [0.22, 1.54, 2.98];
      target = [0.20, 1.02, -0.15];
      fov = 0.88;
      break;
  }

  eye = [eye[0] + vib, eye[1] + vib * 0.6, eye[2]];
  target = [target[0] + vib * 0.5, target[1], target[2]];

  return { t, isFreeze, eye, target, fov, paco, bruno, laura, showLaura, showGadget, gadgetPos, sofaVib, showTV, overload };
}

function renderFrame(fi) {
  const A = initAssets();
  const tRaw = fi / FPS;
  const cut = getCut(tRaw);
  const mouthFrame = A.mouthEnv ? {
    paco: A.mouthEnv.paco[fi] || 0,
    laura: A.mouthEnv.laura[fi] || 0,
    bruno: A.mouthEnv.bruno[fi] || 0,
  } : { paco: 0, laura: 0, bruno: 0 };

  const st = setupCameraAndActors(tRaw, cut, mouthFrame);
  const t = st.t;
  const R = new RenderRealista(W, H);
  R.time = t;
  R.cam(st.eye, st.target, st.fov);

  // Iluminación dinámica realista + 4 parpadeos de la lámpara + sobrecarga roja
  const flick = lampFlickerStrength(t);
  const flashbackTint = cut.cam === 'flashback_fp' || cut.cam === 'flashback_tv';
  const silDrop = (t >= 164.4 && t < 166.2) ? 0.45 : 1.0;
  const boomFlash = (t >= 166.2 && t < 166.7) ? 1.8 * (1 - (t - 166.2) / 0.5) : 0;

  if (flashbackTint) {
    R.sunCol = [0.76, 0.52, 0.30];
    R.skyCol = [0.18, 0.15, 0.12];
  } else {
    R.sunCol = [0.68 * silDrop, 0.58 * silDrop, 0.46 * silDrop];
    R.skyCol = [0.16, 0.20, 0.27];
  }

  const lampMul = flick > 0 ? (flick < 0.5 ? 0.15 : 2.3) : 1.0;
  const lampLight = {
    x: -1.72, y: 1.52, z: -0.74,
    r: 0.85 * lampMul * silDrop + boomFlash,
    g: 0.58 * lampMul * silDrop + boomFlash * 0.65,
    b: 0.28 * lampMul * silDrop + boomFlash * 0.3,
    radius: 4.5,
  };
  const lights = [lampLight];
  if (st.showGadget) {
    const redMode = st.overload > 0.05;
    const pulse = 0.75 + 0.45 * Math.sin(t * (redMode ? 14 : 5));
    lights.push({
      x: st.gadgetPos.tx, y: 0.82, z: st.gadgetPos.tz + 0.05,
      r: (redMode ? 1.15 : 0.16) * pulse + boomFlash,
      g: (redMode ? 0.22 : 0.60) * pulse + boomFlash * 0.4,
      b: (redMode ? 0.12 : 0.85) * pulse,
      radius: redMode ? 3.2 : 2.3,
    });
  } else {
    lights.push({ x: -2.95, y: 0.42, z: -1.35, r: 0.65, g: 0.28, b: 0.09, radius: 2.6 });
  }
  R.pointLights = lights;

  // Actualizar emisión del núcleo de la caldera y pantalla de lámpara en sobrecarga/parpadeo
  for (const idx of (A.matIdx.lamp_shade || [])) {
    A.mats[idx].emissive = [0.55 * lampMul, 0.40 * lampMul, 0.18 * lampMul];
  }
  for (const idx of (A.matIdx.turbo_core || [])) {
    A.mats[idx].emissive = st.overload > 0.05 ? [1.25, 0.22, 0.12] : [0.18, 0.72, 1.05];
  }

  // Sombras suaves de contacto en parqué y alfombra
  R.shadows = [
    { x: 0, z: -0.52, rx: 1.35, rz: 0.58, yMax: 0.06, strength: 0.44 },
    { x: 0, z: 0.73, rx: 0.74, rz: 0.44, yMax: 0.06, strength: 0.40 },
    { x: -1.72, z: -0.74, rx: 0.26, rz: 0.26, yMax: 0.06, strength: 0.42 },
    { x: st.paco.tx, z: st.paco.tz, rx: 0.34, rz: 0.28, yMax: 0.06, strength: 0.46 },
    { x: st.bruno.tx, z: st.bruno.tz, rx: 0.26, rz: 0.26, yMax: 0.06, strength: 0.42 },
  ];
  if (st.showLaura) R.shadows.push({ x: st.laura.tx, z: st.laura.tz, rx: 0.30, rz: 0.26, yMax: 0.06, strength: 0.44 });
  if (st.showGadget) R.shadows.push({ x: st.gadgetPos.tx, z: st.gadgetPos.tz, rx: 0.48, rz: 0.38, yMax: 0.06, strength: 0.46 });

  // Render Front-to-Back (personajes -> caldera -> sofá -> TV si contraplano -> salón)
  R.gradBg([38, 46, 58], [56, 52, 48], [40, 34, 28], 0.6);
  drawCharacter(R, A.paco, A.mats, st.paco);
  drawCharacter(R, A.bruno, A.mats, st.bruno);
  if (st.showLaura) drawCharacter(R, A.laura, A.mats, st.laura);
  if (st.showGadget) {
    // Palanca bajada o subida en el último tramo
    const gParts = A.gadget.parts;
    const leverAng = t > 126.0 ? lerp(0.0, -0.55, clamp((t - 126.0) / 3.0, 0, 1)) : 0;
    for (const [pname, part] of Object.entries(gParts)) {
      let ptris = part.tris;
      if ((pname === 'lever_arm' || pname === 'lever_knob') && leverAng) {
        ptris = transformTrisPBR(ptris, { py: 0.48, pz: 0.08, rx: leverAng });
      }
      R.meshPBR(transformTrisPBR(ptris, st.gadgetPos), A.mats, { cullBack: true });
    }
  }
  R.meshPBR(transformTrisPBR(A.sofa.allTris, { tx: st.sofaVib, tz: -0.52 }), A.mats, { cullBack: true });
  if (st.showTV) R.meshPBR(transformTrisPBR(A.tv.allTris, { ry: 0, tz: 3.10 }), A.mats, { cullBack: true });
  R.meshPBR(A.room.allTris, A.mats, { cullBack: true });

  // Destellos de lámpara (reto viral) + chispa de sobrecarga + brasa de chimenea
  if (flick > 0.2) R.billboardGlow(-1.72, 1.55, -0.74, 0.72 * flick, 255, 225, 145, 0.65 * flick);
  else R.billboardGlow(-1.72, 1.55, -0.74, 0.36, 255, 200, 120, 0.24 * silDrop);

  if (st.showGadget) {
    const colG = st.overload > 0.05 ? [255, 70, 50] : [80, 225, 255];
    R.billboardGlow(st.gadgetPos.tx - 0.10, 0.80, st.gadgetPos.tz - 0.04, 0.26, colG[0], colG[1], colG[2], 0.28 + 0.32 * st.overload);
  }
  if (t >= 166.2 && t <= 167.4) {
    R.billboardGlow(st.gadgetPos.tx, 0.90, st.gadgetPos.tz, 0.95, 255, 210, 120, 0.65 * (1 - (t - 166.2) / 1.2));
  }

  // Composición 2D: Bloom + Viñeta + Grano + HUD TrueType + Subtítulos Karaoke + Tarjeta A/B
  const C = new Canvas(W, H);
  R.blitInto(C, 0);
  C.applyBloom(232, 0.22);
  C.applyVignette(A.vigMask);
  C.applyGrain(A.grainTables, fi);

  // Gancho frame 0 (0 .. 4.5 s)
  if (tRaw < 4.5) {
    const aHook = tRaw > 3.9 ? 1 - (tRaw - 3.9) / 0.6 : 1;
    C.fillRoundRect(24, 72, W - 48, 72, 12, 16, 18, 26, 0.84 * aHook);
    C.drawTrueType(plan.gancho.linea1, W / 2, 82, 0.56, [255, 220, 120], 2.0, [10, 10, 14]);
    C.drawTrueType(plan.gancho.linea2, W / 2, 114, 0.52, [255, 255, 255], 2.0, [10, 10, 14]);
  }

  // Subtítulos karaoke (antes del freeze o durante el cierre CTA en y distinto)
  const sub = getSubtitle(tRaw);
  if (sub && !st.isFreeze) {
    const info = SPK_INFO[sub.spk];
    const boxY = 768;
    const boxH = sub.lines.length === 2 ? 78 : 48;
    C.fillRoundRect(30, boxY - 24, 98, 24, 7, info.badge[0], info.badge[1], info.badge[2], 0.92);
    C.drawTrueType(info.name, 79, boxY - 20, 0.42, [255, 255, 255], 1.0, [10, 10, 14]);
    C.fillRoundRect(26, boxY, W - 52, boxH, 12, 12, 14, 20, 0.84);

    // Resaltar palabra activa
    const allWords = sub.lines.join(' ').split(' ');
    const activeW = Math.min(allWords.length - 1, Math.floor(sub.u * allWords.length));
    let wCursor = 0;
    sub.lines.forEach((ln, li) => {
      const words = ln.split(' ');
      const ov = {};
      let cPos = 0;
      words.forEach((w) => {
        if (wCursor === activeW) {
          for (let k = 0; k < w.length; k++) ov[cPos + k] = info.accent;
        }
        cPos += w.length + 1;
        wCursor++;
      });
      C.drawTrueType(ln, W / 2, boxY + 12 + li * 34, 0.54, [255, 255, 255], 2.0, [8, 8, 12], ov);
    });
  }

  // Tarjeta Freeze A / B (167.5 .. 180.0 s)
  if (st.isFreeze) {
    const fzT = tRaw - plan.tiempos.freeze;
    const zoom = 1 + 0.04 * easeInOut(clamp(fzT / 2.2, 0, 1));
    C.blitZoom(zoom, W / 2, H * 0.45);
    C.fillRect(0, 0, W, H, 8, 10, 16, 0.72);

    const cardIn = easeOutBack(clamp(fzT / 0.45, 0, 1));
    const yShift = Math.round((1 - cardIn) * 40);

    C.drawTrueType(plan.freeze.pregunta, W / 2, 145 + yShift, 0.92, [255, 232, 145], 2.5, [10, 10, 16]);

    // Opción A
    const Aopt = plan.freeze.opcionA;
    C.fillRoundRect(34, 238 + yShift, W - 68, 162, 16, Aopt.cajaColor[0], Aopt.cajaColor[1], Aopt.cajaColor[2], 0.94);
    C.drawTrueType(`OPCIÓN ${Aopt.letra}`, W / 2, 256 + yShift, 0.56, [215, 240, 255], 1.5, [10, 24, 42]);
    C.drawTrueType(Aopt.titulo, W / 2, 298 + yShift, 0.72, Aopt.textoColor, 2.0, [8, 22, 38]);
    C.drawTrueType(Aopt.sub, W / 2, 348 + yShift, 0.46, [230, 245, 255], 1.5, [8, 22, 38]);

    // Opción B (resaltada con pulso sutil)
    const Bopt = plan.freeze.opcionB;
    const pulse = 1 + 0.02 * Math.sin(tRaw * 6.5);
    const bw = Math.round((W - 68) * pulse);
    const bx = Math.round((W - bw) / 2);
    C.fillRoundRect(bx, 428 + yShift, bw, 162, 16, Bopt.cajaColor[0], Bopt.cajaColor[1], Bopt.cajaColor[2], 0.96);
    C.drawTrueType(`OPCIÓN ${Bopt.letra}`, W / 2, 446 + yShift, 0.56, [255, 225, 215], 1.5, [42, 10, 10]);
    C.drawTrueType(Bopt.titulo, W / 2, 488 + yShift, 0.72, Bopt.textoColor, 2.0, [42, 10, 10]);
    C.drawTrueType(Bopt.sub, W / 2, 538 + yShift, 0.46, [255, 236, 228], 1.5, [42, 10, 10]);

    // CTA + Promesa + Subtítulo corto de Bruno en el freeze
    if (tRaw >= plan.tiempos.cta) {
      C.fillRoundRect(26, 628, W - 52, 108, 14, 18, 22, 32, 0.90);
      C.drawTrueType(plan.freeze.cta, W / 2, 646, 0.48, [255, 228, 128], 1.8, [8, 8, 12]);
      C.drawTrueType(plan.freeze.promesa, W / 2, 686, 0.42, [225, 238, 252], 1.5, [8, 8, 12]);
    }
    if (sub) {
      C.fillRoundRect(36, 772, W - 72, 68, 12, 12, 14, 20, 0.84);
      sub.lines.forEach((ln, li) => C.drawTrueType(ln, W / 2, 782 + li * 28, 0.46, [255, 255, 255], 1.5, [8, 8, 12]));
    }
  }

  // Barra superior segura (y = 22..56) siempre por encima del velo del freeze
  const isDanger = t >= 134.0 && t < plan.tiempos.freeze;
  const pillCol = isDanger ? [155, 32, 28] : [18, 20, 28];
  C.fillRoundRect(16, 22, Math.min(430, Math.round(measureTrueType(cut.label, 0.46) + 34)), 34, 9, pillCol[0], pillCol[1], pillCol[2], 0.86);
  if (isDanger && (Math.floor(t * 4) % 2 === 0)) C.circle(30, 39, 5, 255, 95, 80, 1);
  C.drawTrueType(cut.label, isDanger ? 42 : 30, 30, 0.46, [255, 240, 205], 1.2, [10, 10, 14], null, 'l');

  // Indicador flashback sepia si aplica
  if (flashbackTint) {
    C.fillRoundRect(16, 66, 210, 28, 7, 165, 92, 24, 0.84);
    C.drawTrueType('FLASHBACK · HACE 6 MESES', 26, 72, 0.36, [255, 242, 210], 1.0, [14, 10, 8], null, 'l');
  }

  return C;
}

if (require.main === module) {
  const args = process.argv.slice(2);

  if (args.includes('--worker')) {
    const outDir = args[args.indexOf('--out') + 1];
    const f0 = parseInt(args[args.indexOf('--from') + 1], 10);
    const f1 = parseInt(args[args.indexOf('--to') + 1], 10);
    for (let fi = f0; fi < f1; fi++) {
      const C = renderFrame(fi);
      C.savePNG(path.join(outDir, `f${String(fi + 1).padStart(5, '0')}.png`));
      if ((fi - f0 + 1) % 240 === 0) process.send && process.send({ done: fi - f0 + 1 });
    }
    process.exit(0);
  }

  const onlyIdx = args.indexOf('--only');
  if (onlyIdx !== -1) {
    const outDir = args.includes('--out') ? args[args.indexOf('--out') + 1] : '/tmp/ep07_casa/stills';
    fs.mkdirSync(outDir, { recursive: true });
    const frames = [];
    for (let i = onlyIdx + 1; i < args.length && !args[i].startsWith('--'); i++) frames.push(parseInt(args[i], 10));
    for (const fi of frames) {
      const t0 = Date.now();
      const C = renderFrame(fi);
      const p = path.join(outDir, `still_${String(fi).padStart(5, '0')}.png`);
      C.savePNG(p);
      console.log(`Rendered ${p} (${(fi / FPS).toFixed(2)}s) in ${Date.now() - t0} ms`);
    }
    process.exit(0);
  }

  const outIdx = args.indexOf('--out');
  if (outIdx !== -1) {
    const outDir = args[outIdx + 1];
    fs.mkdirSync(outDir, { recursive: true });
    const mid = Math.floor(TOTAL_FRAMES / 2);
    const tStart = Date.now();
    console.log(`Renderizando ${TOTAL_FRAMES} frames (${W}x${H} @ ${FPS}fps) en 2 workers...`);
    const ranges = [[0, mid], [mid, TOTAL_FRAMES]];
    let finished = 0;
    for (const [f0, f1] of ranges) {
      const child = fork(__filename, ['--worker', '--out', outDir, '--from', String(f0), '--to', String(f1)]);
      child.on('exit', code => {
        if (code !== 0) process.exit(code);
        finished++;
        if (finished === 2) {
          console.log(`Render completo (${TOTAL_FRAMES} frames) en ${((Date.now() - tStart) / 1000).toFixed(1)}s`);
        }
      });
    }
  }
}

module.exports = { CUTS, DIALOGUES, renderFrame };
