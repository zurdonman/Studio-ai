'use strict';
// Episodio 01 — PROTOCOLO ABISMO · LA FOSA DEL FARO 9
// 540x960 @ 24 fps, 180.0 s (4320 frames), 7 assets 3D Sculta (.glb) animados por pivotes,
// Apertura Lore (1994), reto viral de destellos de sonar, 2 voces en español, oraculo 3D y cierre A o B.
const fs = require('fs');
const path = require('path');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const { mulberry32, clamp, lerp, easeInOut, Canvas, Render } = require('../lib-clipping');
const { loadGLB, concatTris, transformTris } = require('../glb-loader');

const PLAN = JSON.parse(fs.readFileSync(path.join(__dirname, 'plan.json'), 'utf8'));
const W = PLAN.salida.ancho, H = PLAN.salida.alto, FPS = PLAN.salida.fps, DUR = PLAN.salida.duracion;
const TOTAL_FRAMES = Math.round(DUR * FPS);

// 45 cortes cinematograficos <= 4.5s (excepto CTA final)
const CUTS = [
  { t0: 0.00, t1: 4.00, cam: 'hook_bridge', label: 'NAUTILUS IV · PUENTE', act: 'HOOK' },
  { t0: 4.00, t1: 8.00, cam: 'hook_dome_deep', label: 'FOSA MARIANA · -4200M', act: 'HOOK' },
  { t0: 8.00, t1: 12.00, cam: 'lore_dome_orbit', label: 'ARCHIVO 1994 · HELIOS', act: 'LORE' },
  { t0: 12.00, t1: 16.00, cam: 'lore_dome_collar', label: 'FARO ABISMO 9 · ACOPLE', act: 'LORE' },
  { t0: 16.00, t1: 20.00, cam: 'lore_corridor_empty', label: '14 NOV 1994 · SECTOR A', act: 'LORE' },
  { t0: 20.00, t1: 24.00, cam: 'lore_buoy_close', label: 'CAJA NEGRA · 1994', act: 'LORE' },
  { t0: 24.00, t1: 28.00, cam: 'lore_dome_tower', label: 'ECO ACUSTICO · ALERTA', act: 'LORE' },
  { t0: 28.00, t1: 32.00, cam: 'lore_entity_shadow', label: 'SENAL NO HUMANA', act: 'LORE' },
  { t0: 32.00, t1: 36.00, cam: 'lore_sonar_1994', label: 'REGISTRO SELLADO', act: 'LORE' },
  { t0: 36.00, t1: 40.00, cam: 'lore_dome_blackout', label: '32 ANOS DE SILENCIO', act: 'LORE' },
  { t0: 40.00, t1: 44.00, cam: 'lore_bridge_wake', label: 'HOY · 03:14 UTC', act: 'LORE' },
  { t0: 44.00, t1: 47.40, cam: 'lore_dome_ping', label: 'BALIZA ACTIVA', act: 'LORE' },
  { t0: 47.40, t1: 50.60, cam: 'sub_launch', label: 'DESCENSO · ELENA', act: 'ACTO 2' },
  { t0: 50.60, t1: 54.60, cam: 'sub_descent_wide', label: 'BATISCAFO · -3100M', act: 'ACTO 2' },
  { t0: 54.60, t1: 58.60, cam: 'sub_descent_front', label: 'PRESION · 420 ATM', act: 'ACTO 2' },
  { t0: 58.60, t1: 62.60, cam: 'sub_approach_dome', label: 'FARO 9 A LA VISTA', act: 'ACTO 2' },
  { t0: 62.60, t1: 66.60, cam: 'bridge_alert_1', label: 'RETO · CUENTA DESTELLOS', act: 'RETO' },
  { t0: 66.60, t1: 70.60, cam: 'bridge_alert_2', label: 'RETO · BALIZA SONAR', act: 'RETO' },
  { t0: 70.60, t1: 74.60, cam: 'bridge_alert_3', label: 'RETO · PUENTE NAUTILUS', act: 'RETO' },
  { t0: 74.60, t1: 78.60, cam: 'sub_docked', label: 'ESCLUSA ACOPLADA', act: 'ACTO 2' },
  { t0: 78.60, t1: 82.60, cam: 'corridor_entry', label: 'CORREDOR INUNDADO', act: 'ACTO 2' },
  { t0: 82.60, t1: 86.60, cam: 'corridor_buoy_find', label: 'SONDA 1994 DETECTADA', act: 'ACTO 2' },
  { t0: 86.60, t1: 90.60, cam: 'bridge_radar_loss', label: 'TRANSPONDEDOR PERDIDO', act: 'ACTO 2' },
  { t0: 90.60, t1: 94.60, cam: 'corridor_look_back', label: 'ALGO DETRAS · -4200M', act: 'ACTO 2' },
  { t0: 94.60, t1: 98.00, cam: 'buoy_pickup', label: 'CAJA NEGRA · CINTA', act: 'ACTO 2' },
  { t0: 98.00, t1: 101.00, cam: 'bridge_echo', label: 'SEGUNDO ECO EN LINEA', act: 'ACTO 2' },
  { t0: 101.00, t1: 105.00, cam: 'tape_corridor', label: 'CINTA 94 · REPRODUCCION', act: 'ACTO 3' },
  { t0: 105.00, t1: 109.00, cam: 'tape_buoy_ir', label: 'ARCHIVO ACUSTICO', act: 'ACTO 3' },
  { t0: 109.00, t1: 112.50, cam: 'corridor_dark', label: 'APAGON PARCIAL', act: 'ACTO 3' },
  { t0: 112.50, t1: 116.50, cam: 'bridge_two_signals', label: 'DOS SENALES IDENTICAS', act: 'ACTO 3' },
  { t0: 116.50, t1: 120.50, cam: 'corridor_headlight', label: 'APAGA EL FOCO', act: 'ACTO 3' },
  { t0: 120.50, t1: 124.50, cam: 'corridor_sonar_ir', label: 'MODO INFRARROJO', act: 'ACTO 3' },
  { t0: 124.50, t1: 128.00, cam: 'entity_reveal_far', label: 'EL MIMETICO · SECTOR 4', act: 'ACTO 3' },
  { t0: 128.00, t1: 132.20, cam: 'entity_reveal_mid', label: 'SENUELO BIOLUMINISCENTE', act: 'ACTO 3' },
  { t0: 132.20, t1: 136.40, cam: 'entity_head_tilt', label: 'IMITA LUCES DE RESCATE', act: 'ACTO 3' },
  { t0: 136.40, t1: 140.40, cam: 'hatch_intro', label: 'ESCLUSA · SECTOR 4', act: 'ACTO 3' },
  { t0: 140.40, t1: 144.40, cam: 'hatch_wheel_spin', label: 'CIERRE HIDRAULICO', act: 'ACTO 3' },
  { t0: 144.40, t1: 148.60, cam: 'chase_corridor', label: 'HUIDA · CORREDOR B', act: 'ACTO 3' },
  { t0: 148.60, t1: 152.60, cam: 'chase_lookback', label: 'DETRAS DE TI', act: 'ACTO 3' },
  { t0: 152.60, t1: 155.40, cam: 'hatch_closing', label: 'ESCLUSA CERRANDOSE', act: 'ACTO 4' },
  { t0: 155.40, t1: 159.40, cam: 'bridge_split', label: 'CANAL DIVIDIDO · ALERTA', act: 'ACTO 4' },
  { t0: 159.40, t1: 163.40, cam: 'entity_porthole', label: 'IMPACTO EN OJO DE BUEY', act: 'ACTO 4' },
  { t0: 163.40, t1: 167.40, cam: 'climax_voice_trap', label: 'VOZ TRAS LA COMPUERTA', act: 'ACTO 4' },
  { t0: 167.40, t1: 171.50, cam: 'freeze_ab', label: 'DECISION · A O B', act: 'DECISION' },
  { t0: 171.50, t1: 180.00, cam: 'cta_card', label: 'COMENTA A O B', act: 'CTA' },
];

const DIALOGUES = [
  { id: 'd01', who: 'elena', t0: 0.50, t1: 9.231 },
  { id: 'd02', who: 'elena', t0: 10.10, t1: 21.454 },
  { id: 'd03', who: 'elena', t0: 22.30, t1: 35.479 },
  { id: 'd04', who: 'mateo', t0: 36.30, t1: 50.123 },
  { id: 'd05', who: 'elena', t0: 51.00, t1: 62.200 },
  { id: 'd06', who: 'mateo', t0: 63.10, t1: 75.278 },
  { id: 'd07', who: 'elena', t0: 76.20, t1: 87.431 },
  { id: 'd08', who: 'mateo', t0: 88.30, t1: 100.387 },
  { id: 'd09', who: 'elena', t0: 101.30, t1: 111.583 },
  { id: 'd10', who: 'mateo', t0: 112.50, t1: 126.560 },
  { id: 'd11', who: 'elena', t0: 127.30, t1: 135.032 },
  { id: 'd12', who: 'mateo', t0: 135.60, t1: 145.515 },
  { id: 'd13', who: 'elena', t0: 146.10, t1: 151.579 },
  { id: 'd14', who: 'mateo', t0: 152.20, t1: 158.952 },
  { id: 'd15', who: 'elena', t0: 159.60, t1: 166.039 },
  { id: 'd16', who: 'mateo', t0: 167.40, t1: 179.357 },
];

// Bloques karaoke <= 21 caracteres cada uno (100% representables en FONT)
const SUBTITLES = [
  { t0: 0.50, t1: 3.10, who: 'elena', text: 'SI OYES ESTA CINTA' },
  { t0: 3.10, t1: 5.90, who: 'elena', text: 'FARO 9 NOS ENCONTRO.' },
  { t0: 5.90, t1: 9.23, who: 'elena', text: 'CUENTA LOS DESTELLOS.' },
  { t0: 10.10, t1: 13.30, who: 'elena', text: 'ANO 1994. 4200 METROS' },
  { t0: 13.30, t1: 17.10, who: 'elena', text: 'BAJO EL PACIFICO.' },
  { t0: 17.10, t1: 21.45, who: 'elena', text: 'CONSORCIO HELIOS.' },
  { t0: 22.30, t1: 26.20, who: 'elena', text: '14 CIENTIFICOS' },
  { t0: 26.20, t1: 30.60, who: 'elena', text: 'DESAPARECIERON AQUI.' },
  { t0: 30.60, t1: 35.48, who: 'elena', text: 'UN ECO IMITA RADIOS.' },
  { t0: 36.30, t1: 40.60, who: 'mateo', text: 'PROTOCOLO ABISMO:' },
  { t0: 40.60, t1: 45.20, who: 'mateo', text: '32 ANOS SELLADOS.' },
  { t0: 45.20, t1: 50.12, who: 'mateo', text: 'HOY DESPERTO SOLO.' },
  { t0: 51.00, t1: 54.60, who: 'elena', text: 'BAJO EN BATISCAFO' },
  { t0: 54.60, t1: 58.30, who: 'elena', text: 'A 420 ATMOSFERAS.' },
  { t0: 58.30, t1: 62.20, who: 'elena', text: 'VEO LA CUPULA ABAJO.' },
  { t0: 63.10, t1: 66.80, who: 'mateo', text: 'ALGO RESPONDE DENTRO' },
  { t0: 66.80, t1: 71.00, who: 'mateo', text: 'ATENTA AL PUENTE,' },
  { t0: 71.00, t1: 75.28, who: 'mateo', text: 'CUENTA LOS DESTELLOS!' },
  { t0: 76.20, t1: 79.80, who: 'elena', text: 'ACOPLE COMPLETO.' },
  { t0: 79.80, t1: 83.60, who: 'elena', text: 'AGUA HASTA TOBILLOS.' },
  { t0: 83.60, t1: 87.43, who: 'elena', text: 'AHI ESTA LA SONDA 94.' },
  { t0: 88.30, t1: 92.20, who: 'mateo', text: 'RECOGE LA CAJA NEGRA.' },
  { t0: 92.20, t1: 96.30, who: 'mateo', text: 'EL RADAR TE PERDIO' },
  { t0: 96.30, t1: 100.39, who: 'mateo', text: 'HAY OTRO ECO DETRAS.' },
  { t0: 101.30, t1: 104.70, who: 'elena', text: 'OIGO LA CINTA DEL 94.' },
  { t0: 104.70, t1: 108.10, who: 'elena', text: 'NO ERA EL CAPITAN.' },
  { t0: 108.10, t1: 111.58, who: 'elena', text: 'APRENDE NUESTRA VOZ.' },
  { t0: 112.50, t1: 116.80, who: 'mateo', text: 'APAGA EL FOCO YA!' },
  { t0: 116.80, t1: 121.60, who: 'mateo', text: 'DOS SENALES TUYAS' },
  { t0: 121.60, t1: 126.56, who: 'mateo', text: 'UNA ESTA EN EL TUNEL.' },
  // d11 (127.30 .. 135.03)
  { t0: 127.30, t1: 129.85, who: 'elena', text: 'LO VEO AL FONDO...' },
  { t0: 129.85, t1: 132.45, who: 'elena', text: 'TIENE UN SENUELO AZUL' },
  { t0: 132.45, t1: 135.03, who: 'elena', text: 'DE LUCES DE RESCATE.' },
  // d12 (135.60 .. 145.52)
  { t0: 135.60, t1: 138.80, who: 'mateo', text: 'CORRE A LA ESCLUSA!' },
  { t0: 138.80, t1: 142.10, who: 'mateo', text: 'ACTIVO EL VOLANTE' },
  { t0: 142.10, t1: 145.52, who: 'mateo', text: 'DESDE EL PUENTE YA.' },
  // d13 (146.10 .. 151.58)
  { t0: 146.10, t1: 147.90, who: 'elena', text: 'VIENE POR EL AGUA!' },
  { t0: 147.90, t1: 149.75, who: 'elena', text: 'SUS GARRAS EN ACERO!' },
  { t0: 149.75, t1: 151.58, who: 'elena', text: 'EL PASILLO SE INUNDA!' },
  // d14 (152.20 .. 158.95)
  { t0: 152.20, t1: 154.45, who: 'mateo', text: 'IMPACTO EN EL CASCO!' },
  { t0: 154.45, t1: 156.70, who: 'mateo', text: 'LA RADIO SE PARTE' },
  { t0: 156.70, t1: 158.95, who: 'mateo', text: 'GOLPEA EL CRISTAL!' },
  // d15 (159.60 .. 166.04)
  { t0: 159.60, t1: 161.75, who: 'elena', text: 'LA VOZ DE MATEO' },
  { t0: 161.75, t1: 163.90, who: 'elena', text: 'ESTA TRAS LA PUERTA!' },
  { t0: 163.90, t1: 166.04, who: 'elena', text: 'PERO EL ESTA ARRIBA.' },
  // d16 (167.40 .. 179.36)
  { t0: 167.40, t1: 171.40, who: 'mateo', text: 'ELIGE YA: A O B?' },
  { t0: 171.40, t1: 175.40, who: 'mateo', text: 'COMENTA TU OPCION' },
  { t0: 175.40, t1: 179.36, who: 'mateo', text: 'Y CUANTOS DESTELLOS!' },
];

const SONAR_FLASH_TIMES = [65.5, 68.5, 71.5, 74.2];

const HERO_CHECKPOINTS = {
  hook_bridge: 'sonar',
  lore_dome: 'dome',
  sub_descent: 'pod',
  reto_sonar: 'sonar',
  corridor_buoy: 'buoy',
  entity_mid: 'entity',
  hatch_wheel: 'hatch',
  climax: 'entity',
};

function makeAssets() {
  const dir = path.join(__dirname, 'assets');
  const dome = loadGLB(path.join(dir, 'abyss_dome.glb'));
  const pod = loadGLB(path.join(dir, 'bathysphere_pod.glb'));
  const corridor = loadGLB(path.join(dir, 'corridor_sub.glb'));
  const sonar = loadGLB(path.join(dir, 'sonar_bridge.glb'));
  const hatch = loadGLB(path.join(dir, 'bulkhead_hatch.glb'));
  const buoy = loadGLB(path.join(dir, 'buoy_beacon.glb'));
  const entity = loadGLB(path.join(dir, 'abyss_entity.glb'));

  const bayOffsets = [0.0, -6.0, -12.0];
  const corridorStatic = concatTris(...bayOffsets.map(tz => transformTris(corridor.allTris, { tz })));

  const waterDeck = Float32Array.from([
    -1.75, 0.08, 3.0, -1.75, 0.08, -15.0, 1.75, 0.08, -15.0, 14, 52, 74,
    -1.75, 0.08, 3.0, 1.75, 0.08, -15.0, 1.75, 0.08, 3.0, 14, 52, 74,
  ]);

  const sonarStatic = concatTris(
    sonar.parts.console.tris,
    sonar.parts.back_hood.tris,
    sonar.parts.sonar_bezel.tris,
    sonar.parts.sonar_disc.tris,
    sonar.parts.depth_scr.tris,
    sonar.parts.radio_unit.tris,
    sonar.parts.mic.tris,
    sonar.parts.lever.tris
  );

  const podStatic = concatTris(
    pod.parts.hull.tris,
    pod.parts.collar.tris,
    pod.parts.viewport_ring.tris,
    pod.parts.viewport_glass.tris,
    pod.parts.skids.tris,
    pod.parts.spot_shells.tris,
    pod.parts.spot_lenses.tris
  );

  const hatchFrame = concatTris(
    hatch.parts.wall_bulkhead.tris,
    hatch.parts.outer_collar.tris,
    hatch.parts.hinges.tris
  );
  const hatchFrameWorld = transformTris(hatchFrame, { tz: -14.6 });

  const domeStatic = concatTris(
    dome.parts.seabed.tris,
    dome.parts.base_ring.tris,
    dome.parts.hull_dome.tris,
    dome.parts.dome_ribs.tris,
    dome.parts.porthole_frames.tris,
    dome.parts.porthole_glow.tris,
    dome.parts.tower.tris,
    dome.parts.dock_collar.tris
  );

  const buoyStatic = concatTris(buoy.parts.probe_body.tris, buoy.parts.fins.tris, buoy.parts.mast.tris);

  const rng = mulberry32(4200);
  const snowPts = [];
  for (let i = 0; i < 110; i++) {
    snowPts.push([(rng() - 0.5) * 14, rng() * 7.5 + 0.2, (rng() - 0.5) * 14, 0.025 + rng() * 0.03]);
  }

  const grain = Array.from({ length: 8 }, (_, k) => {
    const gr = mulberry32(811 + k * 73);
    const a = new Int8Array(W * H);
    for (let i = 0; i < a.length; i++) a[i] = Math.round((gr() - 0.5) * 13);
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

  return {
    dome, domeStatic, pod, podStatic, corridorStatic, waterDeck,
    sonar, sonarStatic, hatch, hatchFrameWorld, buoy, buoyStatic, entity,
    snowPts, grain, vig,
  };
}

function getCut(t) {
  for (const c of CUTS) if (t >= c.t0 && t < c.t1) return c;
  return CUTS[CUTS.length - 1];
}

function isSonarFlashActive(t) {
  for (const ft of SONAR_FLASH_TIMES) {
    if (Math.abs(t - ft) <= 0.42) return 1.0 - Math.abs(t - ft) / 0.42;
  }
  return 0.0;
}

function buildEntityPose(assets, t, opts) {
  const { entity } = assets;
  const x = opts.x || 0, y = opts.y || 0, z = opts.z || -8, yaw = opts.yaw || 0;
  const walk = opts.walkSpeed ? Math.sin(t * opts.walkSpeed) : 0;
  const headTilt = opts.headTilt ?? Math.sin(t * 2.2) * 0.24;
  const armReach = opts.armReach ?? 0.30;
  const lureSwayZ = Math.sin(t * 3.8) * 0.26;
  const lureBobX = Math.sin(t * 2.5) * 0.14;

  const headLocal = transformTris(entity.parts.head.tris, {
    px: 0, py: 2.20, pz: 0.14,
    rx: -0.08 + Math.sin(t * 2.9) * 0.06, rz: headTilt,
  });
  const eyesLocal = transformTris(entity.parts.eyes.tris, {
    px: 0, py: 2.20, pz: 0.14,
    rx: -0.08 + Math.sin(t * 2.9) * 0.06, rz: headTilt,
  });
  const lureLocal = transformTris(entity.parts.lure.tris, {
    px: 0, py: 2.40, pz: 0.14,
    rx: lureBobX, rz: lureSwayZ + headTilt * 0.5,
  });
  // En Y-up (+Z hacia camara), brazo hacia abajo (-Y) requiere rx NEGATIVO para estirarse hacia +Z!
  const armLLocal = transformTris(entity.parts.arm_l.tris, {
    px: -0.24, py: 1.82, pz: 0.06,
    rx: -(armReach + walk * 0.45), rz: -0.14,
  });
  const armRLocal = transformTris(entity.parts.arm_r.tris, {
    px: 0.24, py: 1.82, pz: 0.06,
    rx: -(armReach - walk * 0.45), rz: 0.14,
  });
  const bodyLocal = concatTris(entity.parts.legs.tris, entity.parts.torso.tris, headLocal, armLLocal, armRLocal);
  const glowLocal = concatTris(eyesLocal, lureLocal);
  return {
    body: transformTris(bodyLocal, { tx: x, ty: y, tz: z, ry: yaw, tint: opts.tint || null }),
    glow: transformTris(glowLocal, { tx: x, ty: y, tz: z, ry: yaw }),
  };
}

function applyAtmosphereFX(canvas, mode, t, frameIdx, glowScreens) {
  const d = canvas.d;
  if (mode === 'ir') {
    const rng = mulberry32(frameIdx * 104729 + 19);
    const hasGlitch = rng() < 0.18;
    const gy0 = Math.floor(rng() * (H - 40));
    const shift = Math.round((rng() - 0.5) * 26);
    if (hasGlitch) {
      const src = new Uint8ClampedArray(d);
      for (let y = gy0; y < gy0 + 26 && y < H; y++) {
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
        const boost = Math.min(255, lum * 2.35 * scan);
        d[i] = boost * 0.24;
        d[i + 1] = Math.min(255, boost * 1.15);
        d[i + 2] = boost * 0.55;
      }
    }
    return;
  }

  const cx = W * 0.50 + Math.sin(t * 2.0) * 16;
  const cy = H * 0.48 + Math.cos(t * 1.6) * 12;
  const radMax = W * 0.64;
  const strobe = mode === 'strobe' ? (0.5 + 0.5 * Math.sin(t * 24.0)) : 0.0;

  for (let y = 0; y < H; y++) {
    const dy = y - cy;
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const q = clamp(1 - dist / radMax, 0, 1);
      const spot = mode === 'bridge' ? 1.48 : (mode === 'abyss' ? 1.28 : (0.64 + 1.14 * q * q));
      const i = (y * W + x) * 4;
      let r = d[i] * spot;
      let g = d[i + 1] * spot;
      let b = d[i + 2] * spot;

      if (glowScreens) {
        for (const gs of glowScreens) {
          const gx = x - gs.x, gy = y - gs.y;
          const gd = Math.sqrt(gx * gx + gy * gy);
          if (gd < gs.rad) {
            const w = Math.pow(1 - gd / gs.rad, 2.0) * gs.power;
            r += w * gs.col[0]; g += w * gs.col[1]; b += w * gs.col[2];
          }
        }
      }
      if (strobe > 0) {
        r = r * (1.0 + 0.90 * strobe) + 38 * strobe;
        g *= (1.0 - 0.30 * strobe);
        b *= (1.0 - 0.30 * strobe);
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
  const frac = clamp((t - sub.t0) / Math.max(0.1, sub.t1 - sub.t0), 0, 1);
  const activeWord = Math.min(words.length - 1, Math.floor(frac * words.length));
  const sc = 4;
  const adv = 6 * sc;
  const totalW = txt.length * adv - sc;
  const y = 768;
  const padX = 16, padY = 10;
  canvas.fillRect(Math.round((W - totalW) / 2 - padX), y - padY, totalW + padX * 2, 7 * sc + padY * 2, 6, 12, 18, 0.80);

  let cx = Math.round((W - totalW) / 2);
  const baseCol = sub.who === 'mateo' ? PLAN.colores.mateo : PLAN.colores.elena;
  for (let wi = 0; wi < words.length; wi++) {
    const w = words[wi];
    const col = wi === activeWord ? PLAN.colores.B : baseCol;
    canvas.drawText(w, cx, y, sc, col, 2, [0, 0, 0], null, 'l');
    cx += (w.length + 1) * adv;
  }
}

function drawHUD(canvas, t, cut, flashLevel) {
  const T = PLAN.tiempos;
  canvas.fillRect(0, 0, W, 56, 4, 10, 18, 0.68);
  const isRecBlink = (Math.floor(t * 2) % 2) === 0;
  const isAlert = flashLevel > 0.1 || t >= T.climax;
  const dotCol = isAlert ? [246, 52, 52] : (isRecBlink ? [64, 212, 236] : [18, 70, 92]);
  canvas.fillRect(18, 18, 12, 12, dotCol[0], dotCol[1], dotCol[2], 1.0);
  canvas.drawText(cut.label, 38, 20, 2, [224, 238, 246], 1, [4, 8, 14], null, 'l');

  let depthStr = '-4200M · 420ATM';
  if (t < 50.6) depthStr = 'ARCHIVO 1994';
  else if (t < 74.6) {
    const p = clamp((t - 50.6) / 24.0, 0, 1);
    const m = Math.round(lerp(180, 4200, p));
    const atm = Math.round(m / 10);
    depthStr = `-${m}M · ${atm}ATM`;
  }
  canvas.drawText(depthStr, W - 16 - depthStr.length * 12, 20, 2, [104, 228, 176], 1, [4, 8, 14], null, 'l');

  let activeWho = null;
  for (const d of DIALOGUES) if (t >= d.t0 && t < d.t1) { activeWho = d.who; break; }
  if (activeWho && t < T.cta) {
    const label = activeWho === 'mateo' ? PLAN.textos.badge_mateo : PLAN.textos.badge_elena;
    const bCol = activeWho === 'mateo' ? PLAN.colores.mateo : PLAN.colores.A;
    canvas.fillRect(18, 66, 260, 26, 8, 16, 26, 0.78);
    canvas.fillRect(18, 66, 5, 26, bCol[0], bCol[1], bCol[2], 1.0);
    canvas.drawText(label, 32, 72, 2, bCol, 1, [4, 8, 14], null, 'l');
  }

  if (t < 4.5) {
    const a = t < 3.6 ? 1.0 : clamp((4.5 - t) / 0.9, 0, 1);
    canvas.fillRect(24, 118, W - 48, 86, 6, 12, 20, 0.84 * a);
    canvas.drawText(PLAN.textos.hook_titulo, W / 2, 132, 3, PLAN.colores.B, 1, [4, 8, 14]);
    canvas.drawText(PLAN.textos.hook_sub, W / 2, 168, 2, PLAN.colores.A, 1, [4, 8, 14]);
  }

  if (t >= 8.5 && t < 14.0) {
    canvas.fillRect(28, 112, W - 56, 36, 12, 22, 34, 0.85);
    canvas.fillRect(28, 112, 6, 36, PLAN.colores.A[0], PLAN.colores.A[1], PLAN.colores.A[2], 1.0);
    canvas.drawText(PLAN.textos.lore_banner, W / 2, 123, 2, PLAN.colores.A, 1, [4, 8, 14]);
  }

  if (t >= 63.5 && t < 75.0) {
    const pulseCol = flashLevel > 0.15 ? [255, 72, 72] : PLAN.colores.A;
    canvas.fillRect(32, 112, W - 64, 40, 20, 10, 14, 0.86);
    canvas.drawText(PLAN.textos.reto_banner, W / 2, 124, 2, pulseCol, 1, [4, 8, 14]);
  }

  if (t >= 159.5 && t < 167.0) {
    canvas.fillRect(24, 98, W - 48, 36, 74, 10, 14, 0.88);
    canvas.drawText(PLAN.textos.impacto_banner, W / 2, 109, 2, [255, 240, 232], 1, [20, 4, 6]);
  }

  if (t >= T.freeze && t < T.cta) {
    canvas.fillRect(0, 0, W, H, 6, 12, 20, 0.34);
    canvas.fillRect(24, 210, W - 48, 56, 8, 14, 24, 0.92);
    canvas.drawText(PLAN.textos.freeze_pregunta, W / 2, 227, 3, [255, 255, 255], 2, [4, 8, 14]);

    canvas.fillRect(24, 290, W - 48, 104, 16, 22, 32, 0.94);
    canvas.fillRect(24, 290, 12, 104, PLAN.colores.A[0], PLAN.colores.A[1], PLAN.colores.A[2], 1.0);
    canvas.drawText('OPCION A', 50, 308, 3, PLAN.colores.A, 1, [4, 8, 14], null, 'l');
    canvas.drawText(PLAN.textos.opcion_a, 50, 348, 3, [250, 248, 242], 1, [4, 8, 14], null, 'l');

    canvas.fillRect(24, 412, W - 48, 104, 16, 22, 32, 0.94);
    canvas.fillRect(24, 412, 12, 104, PLAN.colores.B[0], PLAN.colores.B[1], PLAN.colores.B[2], 1.0);
    canvas.drawText('OPCION B', 50, 430, 3, PLAN.colores.B, 1, [4, 8, 14], null, 'l');
    canvas.drawText(PLAN.textos.opcion_b, 50, 470, 3, [250, 248, 242], 1, [4, 8, 14], null, 'l');
  }

  if (t >= T.cta) {
    const k = clamp((t - T.cta) / 0.45, 0, 1);
    canvas.fillRect(0, 0, W, H, 4, 9, 16, 0.72 * k);
    canvas.fillRect(22, 190, W - 44, 386, 12, 20, 30, 0.96 * k);
    canvas.drawText(PLAN.textos.cta_pregunta, W / 2, 220, 3, [255, 255, 255], 2, [4, 8, 14]);

    canvas.fillRect(42, 286, W - 84, 78, 26, 22, 14, 0.96 * k);
    canvas.fillRect(42, 286, 10, 78, PLAN.colores.A[0], PLAN.colores.A[1], PLAN.colores.A[2], k);
    canvas.drawText('A: ' + PLAN.textos.opcion_a, W / 2, 315, 3, PLAN.colores.A, 1, [4, 8, 14]);

    canvas.fillRect(42, 382, W - 84, 78, 12, 24, 32, 0.96 * k);
    canvas.fillRect(42, 382, 10, 78, PLAN.colores.B[0], PLAN.colores.B[1], PLAN.colores.B[2], k);
    canvas.drawText('B: ' + PLAN.textos.opcion_b, W / 2, 411, 3, PLAN.colores.B, 1, [4, 8, 14]);

    canvas.drawText(PLAN.textos.cta_pie, W / 2, 495, 2, [196, 218, 232], 1, [4, 8, 14]);
    canvas.drawText('PROTOCOLO ABISMO · EP. 01', W / 2, 532, 2, PLAN.colores.B, 1, [4, 8, 14]);
  }
}

function renderFrame(f, assets) {
  const T = PLAN.tiempos;
  const rawT = f / FPS;
  const isFreeze = rawT >= T.freeze && rawT < T.cta;
  const sceneT = isFreeze ? (T.freeze - 0.05) : rawT;
  const cut = getCut(rawT);
  const flashLevel = isSonarFlashActive(rawT);

  const canvas = new Canvas(W, H);
  const R = new Render(W, H);

  let eye = [0, 1.5, 2.0], at = [0, 1.5, -4.0], fov = 0.98;
  let fxMode = 'abyss';
  const glowScreens = [];
  const heroBoxes = {};

  const isBridge = cut.cam.startsWith('hook_bridge') || cut.cam.startsWith('lore_sonar') ||
                   cut.cam.startsWith('lore_bridge') || cut.cam.startsWith('bridge_');
  const isDome = cut.cam.includes('dome') || cut.cam === 'sub_approach_dome' || cut.cam === 'sub_docked';
  const isDescent = cut.cam.startsWith('sub_') && cut.cam !== 'sub_docked';

  if (isBridge) {
    fxMode = (cut.cam === 'bridge_split' || cut.cam === 'bridge_echo') ? 'strobe' : 'bridge';
    R.gradBg([8, 14, 24], [14, 22, 34], [20, 28, 42]);
    R.hor = [18, 26, 38]; R.fogNear = 4; R.fogFar = 16; R.fogMax = 0.55;
    R.sun = [0.28, 0.80, 0.52];
    const localT = sceneT - cut.t0;
    if (cut.cam === 'hook_bridge') {
      eye = [-0.28 + localT * 0.14, 1.62, 4.10 - localT * 0.14];
      at = [0.0, 1.02, 0.08]; fov = 0.98;
    } else if (cut.cam === 'lore_sonar_1994') {
      eye = [0.45 - localT * 0.14, 1.56, 3.85];
      at = [0.0, 1.02, 0.08]; fov = 0.96;
    } else if (cut.cam === 'bridge_alert_1' || cut.cam === 'bridge_alert_2' || cut.cam === 'bridge_alert_3') {
      eye = [-0.42 + Math.sin(sceneT * 1.4) * 0.12, 1.50, 3.25];
      at = [-0.32, 1.05, 0.14]; fov = 0.94;
    } else {
      eye = [0.28 * Math.sin(sceneT * 1.1), 1.58, 3.90];
      at = [0.0, 1.02, 0.08]; fov = 0.98;
    }
    R.cam(eye, at, fov);

    const flashCol = flashLevel > 0.05
      ? [Math.round(255 * flashLevel), Math.round(55 * flashLevel), Math.round(55 * flashLevel)]
      : null;
    const beaconMesh = transformTris(assets.sonar.parts.alert_beacon.tris, { addCol: flashCol });
    R.mesh(assets.sonarStatic);
    R.mesh(beaconMesh);
    if (flashLevel > 0.05) {
      const bp = R.proj([-0.96, 1.05, 0.24]);
      if (bp) glowScreens.push({ x: bp[0], y: bp[1], rad: 145, power: 165 * flashLevel, col: [1.0, 0.16, 0.12] });
    }
    // Blips vivos proyectados en pantalla de sonar verde (-0.56, 1.18, 0.08) y monitor cian (0.44, 1.18, 0.08)
    const radarC = R.proj([-0.56, 1.18, 0.09]);
    const depthC = R.proj([0.44, 1.18, 0.09]);
    heroBoxes.sonar = { min: [-0.96, 0.88, 0.04], max: [0.96, 1.48, 0.42] };
    R.blitInto(canvas, 0);
    if (radarC) {
      const ang = sceneT * 2.8;
      const rx = Math.round(radarC[0] + Math.cos(ang) * 26);
      const ry = Math.round(radarC[1] + Math.sin(ang) * 26);
      canvas.fillRect(rx - 3, ry - 3, 6, 6, 190, 255, 210, 0.95);
      if (flashLevel > 0.05 || cut.cam === 'bridge_two_signals' || cut.cam === 'bridge_split') {
        canvas.fillRect(Math.round(radarC[0]) - 10, Math.round(radarC[1]) - 6, 6, 6, 255, 70, 70, 0.95);
        canvas.fillRect(Math.round(radarC[0]) + 8, Math.round(radarC[1]) + 6, 6, 6, 255, 70, 70, 0.95);
      }
    }
    if (depthC) {
      for (let k = -3; k <= 3; k++) {
        const bh = Math.round(8 + 14 * Math.abs(Math.sin(sceneT * 3.5 + k * 0.8)));
        canvas.fillRect(Math.round(depthC[0] + k * 9 - 2), Math.round(depthC[1] + 16 - bh), 5, bh, 210, 250, 255, 0.85);
      }
    }
  } else if (isDome || isDescent) {
    fxMode = 'abyss';
    R.gradBg([3, 8, 16], [5, 14, 24], [8, 20, 32]);
    R.hor = [8, 20, 32]; R.fogNear = 6; R.fogFar = 24; R.fogMax = 0.78;
    R.sun = [0.18, 0.85, 0.48];
    const localT = sceneT - cut.t0;

    if (cut.cam === 'hook_dome_deep') {
      eye = [Math.sin(localT * 0.45) * 4.5, 3.4 - localT * 0.12, 8.8 - localT * 0.25];
      at = [0, 1.65, 0]; fov = 0.96;
    } else if (cut.cam === 'lore_dome_orbit') {
      const ang = 0.45 + localT * 0.32;
      eye = [Math.sin(ang) * 8.6, 3.2, Math.cos(ang) * 8.6];
      at = [0, 1.55, 0]; fov = 0.94;
    } else if (cut.cam === 'lore_dome_collar') {
      eye = [-1.1 + localT * 0.4, 1.45, 5.8 - localT * 0.22];
      at = [0, 1.15, 1.4]; fov = 0.88;
    } else if (cut.cam === 'lore_dome_tower' || cut.cam === 'lore_dome_ping') {
      eye = [2.6 - localT * 0.28, 3.4, 5.2];
      at = [0, 3.1, 0]; fov = 0.86;
    } else if (cut.cam === 'lore_dome_blackout') {
      eye = [-3.8, 2.5, 6.8]; at = [0, 1.7, 0]; fov = 0.92;
    } else if (isDescent) {
      if (cut.cam === 'sub_launch') {
        eye = [2.4, 1.3, 4.5 - localT * 0.3]; at = [0, 0.0, 0]; fov = 0.92;
      } else if (cut.cam === 'sub_descent_wide') {
        eye = [3.6 - localT * 0.25, 0.95, -2.4]; at = [0, -0.05, 0]; fov = 0.92;
      } else {
        eye = [0.6 * Math.sin(localT), 0.35, 3.6 - localT * 0.20]; at = [0, 0.05, 0.6]; fov = 0.88;
      }
    } else {
      eye = [2.6, 2.1, 6.8]; at = [0, 1.25, 2.2]; fov = 0.88;
    }
    R.cam(eye, at, fov);

    if (isDome) {
      const pulse = cut.cam === 'lore_dome_blackout'
        ? (localT > 2.2 ? 1.0 : 0.12)
        : (0.45 + 0.55 * Math.sin(sceneT * 3.4));
      const beaconMesh = transformTris(assets.dome.parts.beacon_top.tris, {
        tint: [0.5 + 0.6 * pulse, 0.7 + 0.5 * pulse, 0.8 + 0.4 * pulse],
      });
      R.mesh(assets.domeStatic);
      R.mesh(beaconMesh);
      const bp = R.proj([0, 3.98, 0]);
      if (bp) glowScreens.push({ x: bp[0], y: bp[1], rad: 95, power: 105 * pulse, col: [0.25, 0.90, 1.0] });
      heroBoxes.dome = { min: [-2.8, 0.0, -2.8], max: [2.8, 4.22, 2.8] };
    }

    if (isDescent || cut.cam === 'sub_approach_dome' || cut.cam === 'sub_docked') {
      let podTx = 0, podTy = 0, podTz = 0, podRy = 0;
      if (cut.cam === 'sub_approach_dome') {
        const p = clamp(localT / 4.0, 0, 1);
        podTx = lerp(1.5, 0.0, p);
        podTy = lerp(2.2, 0.92, p);
        podTz = lerp(7.0, 4.25, p);
        podRy = Math.PI;
      } else if (cut.cam === 'sub_docked') {
        podTx = 0.0; podTy = 0.92; podTz = 3.95; podRy = Math.PI;
      } else {
        podTy = Math.sin(sceneT * 1.8) * 0.14;
      }
      const propSpin = transformTris(assets.pod.parts.propeller.tris, {
        px: 0, py: 0, pz: -1.24, rz: sceneT * 14.0,
      });
      const podAll = transformTris(concatTris(assets.podStatic, propSpin), {
        tx: podTx, ty: podTy, tz: podTz, ry: podRy,
      });
      R.mesh(podAll);
      heroBoxes.pod = { min: [podTx - 0.9, podTy - 1.0, podTz - 1.3], max: [podTx + 0.9, podTy + 1.0, podTz + 1.3] };
    }

    for (const sp of assets.snowPts) {
      const py = ((sp[1] + sceneT * 0.45) % 7.5);
      R.billboard(sp[0], py, sp[2], sp[3], 130, 195, 225);
    }
  } else {
    const localT = sceneT - cut.t0;
    if (cut.cam === 'corridor_sonar_ir' || cut.cam === 'tape_buoy_ir') {
      fxMode = 'ir';
      R.gradBg([6, 16, 12], [10, 24, 18], [14, 32, 24]);
      R.hor = [14, 32, 24]; R.fogNear = 4; R.fogFar = 22; R.fogMax = 0.72;
    } else if (cut.cam === 'hatch_closing' || cut.cam === 'entity_porthole' || cut.cam === 'climax_voice_trap' || rawT >= T.freeze) {
      fxMode = 'strobe';
      R.gradBg([14, 4, 8], [22, 6, 12], [30, 8, 16]);
      R.hor = [28, 8, 14]; R.fogNear = 4; R.fogFar = 20; R.fogMax = 0.78;
    } else {
      fxMode = 'tunnel';
      R.gradBg([4, 9, 16], [7, 15, 24], [10, 22, 34]);
      R.hor = [10, 22, 34]; R.fogNear = 4; R.fogFar = 21; R.fogMax = 0.80;
    }
    R.sun = [0.22, 0.82, 0.48];

    if (cut.cam === 'lore_corridor_empty') {
      eye = [0.20 * Math.sin(localT), 1.48, 2.2 - localT * 0.45];
      at = [0, 1.15, -6.0]; fov = 0.98;
    } else if (cut.cam === 'lore_buoy_close' || cut.cam === 'buoy_pickup' || cut.cam === 'tape_buoy_ir') {
      eye = [0.68 - localT * 0.08, 1.16, -1.95 + localT * 0.06];
      at = [0.18, 0.82, -4.40]; fov = 0.86;
    } else if (cut.cam === 'lore_entity_shadow') {
      eye = [0.0, 1.45, -1.8]; at = [0.1, 1.55, -10.5]; fov = 0.86;
    } else if (cut.cam === 'corridor_entry') {
      eye = [0.08 * Math.sin(localT * 3.5), 1.46 + Math.abs(Math.sin(localT * 5.2)) * 0.05, 2.4 - localT * 0.62];
      at = [0.0, 1.25, -6.5]; fov = 0.98;
    } else if (cut.cam === 'corridor_buoy_find') {
      eye = [-0.35 + localT * 0.08, 1.28, -1.5 - localT * 0.45];
      at = [0.18, 0.62, -4.40]; fov = 0.88;
    } else if (cut.cam === 'corridor_look_back' || cut.cam === 'tape_corridor' || cut.cam === 'corridor_dark' || cut.cam === 'corridor_headlight') {
      eye = [Math.sin(sceneT * 1.4) * 0.25, 1.45, -3.5];
      at = [0.0, 1.35, -12.5]; fov = 0.94;
    } else if (cut.cam === 'corridor_sonar_ir' || cut.cam === 'entity_reveal_far') {
      eye = [0.0, 1.42, -3.2]; at = [0.0, 1.45, -11.0]; fov = 0.88;
    } else if (cut.cam === 'entity_reveal_mid') {
      eye = [0.12 * Math.sin(sceneT * 2), 1.36, -4.2];
      at = [0.0, 1.48, -9.0 + localT * 0.3]; fov = 0.86;
    } else if (cut.cam === 'entity_head_tilt') {
      eye = [-0.22, 1.52, -4.8]; at = [0.0, 1.88, -7.6]; fov = 0.78;
    } else if (cut.cam === 'hatch_intro') {
      eye = [0.0, 1.45, -9.2 - localT * 0.35]; at = [0.0, 1.38, -14.6]; fov = 0.94;
    } else if (cut.cam === 'hatch_wheel_spin') {
      eye = [0.38, 1.26, -11.35 + localT * 0.08]; at = [-0.10, 1.24, -14.45]; fov = 0.90;
    } else if (cut.cam === 'chase_corridor') {
      eye = [Math.sin(sceneT * 8.0) * 0.14, 1.44 + Math.abs(Math.sin(sceneT * 9.5)) * 0.08, -7.8 - localT * 1.25];
      at = [0.0, 1.35, -14.6]; fov = 1.05;
    } else if (cut.cam === 'chase_lookback') {
      eye = [0.18, 1.42, -12.6]; at = [0.0, 1.50, -9.2]; fov = 0.94;
    } else if (cut.cam === 'hatch_closing') {
      eye = [0.42, 1.40, -12.2]; at = [0.0, 1.38, -14.6]; fov = 0.92;
    } else if (cut.cam === 'entity_porthole') {
      eye = [0.44, 1.48, -11.15]; at = [-0.14, 1.54, -13.95]; fov = 0.92;
    } else if (cut.cam === 'climax_voice_trap' || cut.cam === 'freeze_ab' || cut.cam === 'cta_card') {
      eye = [0.38 + 0.10 * Math.sin(sceneT * 2.2), 1.50, -11.05];
      at = [-0.14, 1.52, -14.0]; fov = 0.90;
    }

    R.cam(eye, at, fov);
    R.mesh(assets.corridorStatic);
    R.mesh(assets.waterDeck);

    if (sceneT < 115.0) {
      const bPulse = 0.5 + 0.5 * Math.sin(sceneT * 5.2);
      const buoyWorld = transformTris(assets.buoyStatic, { tx: 0.18, ty: 0.08, tz: -4.40, ry: 0.45 });
      const strobeWorld = transformTris(assets.buoy.parts.strobe_tip.tris, {
        tx: 0.18, ty: 0.08, tz: -4.40, ry: 0.45,
        addCol: [Math.round(80 * bPulse), Math.round(50 * bPulse), 0],
      });
      R.mesh(buoyWorld);
      R.mesh(strobeWorld);
      const sp = R.proj([0.18, 1.52, -4.40]);
      if (sp) glowScreens.push({ x: sp[0], y: sp[1], rad: 64, power: 75 * bPulse, col: [1.0, 0.72, 0.20] });
      heroBoxes.buoy = { min: [-0.25, 0.08, -4.85], max: [0.60, 1.60, -3.95] };
    }

    let wheelAngle = 0.0;
    let doorSwing = 1.05;
    if (sceneT >= 140.4 && sceneT < 152.6) {
      wheelAngle = (sceneT - 140.4) * 5.8;
      doorSwing = lerp(1.05, 0.42, clamp((sceneT - 144.0) / 8.6, 0, 1));
    } else if (sceneT >= 152.6 && sceneT < 155.4) {
      wheelAngle = 70.0 + (sceneT - 152.6) * 7.0;
      doorSwing = lerp(0.42, 0.0, clamp((sceneT - 152.6) / 2.6, 0, 1));
    } else if (sceneT >= 155.4) {
      doorSwing = 0.0;
    }

    const hatchWheelLocal = transformTris(assets.hatch.parts.hatch_wheel.tris, {
      px: 0, py: 1.16, pz: 0.24, rz: wheelAngle,
    });
    const hatchDoorWithWheel = concatTris(assets.hatch.parts.hatch_door.tris, hatchWheelLocal);
    const hatchDoorWorld = transformTris(hatchDoorWithWheel, {
      px: -0.95, py: 1.38, pz: 0.14, ry: -doorSwing, tz: -14.6,
    });
    R.mesh(assets.hatchFrameWorld);
    R.mesh(hatchDoorWorld);
    heroBoxes.hatch = { min: [-0.95, 0.45, -14.78], max: [0.95, 2.30, -14.42] };

    let entOpts = null;
    if (cut.cam === 'lore_entity_shadow') {
      entOpts = { x: 0.15, z: -10.5, yaw: 0.0, walkSpeed: 2.0, armReach: 0.15 };
    } else if (cut.cam === 'corridor_sonar_ir' || cut.cam === 'entity_reveal_far') {
      entOpts = { x: 0.0, z: -11.2, yaw: 0.0, walkSpeed: 2.4, armReach: 0.25 };
    } else if (cut.cam === 'entity_reveal_mid') {
      entOpts = { x: 0.0, z: lerp(-9.4, -7.8, clamp(localT / 4.2, 0, 1)), yaw: 0.0, walkSpeed: 4.5, armReach: 0.45 };
    } else if (cut.cam === 'entity_head_tilt') {
      entOpts = { x: 0.0, z: -7.5, yaw: 0.0, walkSpeed: 1.5, headTilt: Math.sin(sceneT * 3.0) * 0.42, armReach: 0.52 };
    } else if (cut.cam === 'chase_lookback') {
      entOpts = { x: 0.0, z: lerp(-9.8, -8.5, clamp(localT / 4.0, 0, 1)), yaw: Math.PI, walkSpeed: 8.5, armReach: 0.85 };
    } else if (cut.cam === 'entity_porthole' || cut.cam === 'climax_voice_trap' || cut.cam === 'freeze_ab' || cut.cam === 'cta_card') {
      const lunge = cut.cam === 'entity_porthole' ? Math.sin(localT * 6.0) * 0.16 : 0.0;
      entOpts = { x: -0.34, y: -0.05, z: -13.85 + lunge, yaw: 0.14, walkSpeed: 0.0, headTilt: 0.24, armReach: 0.92 };
    }

    if (entOpts) {
      const pose = buildEntityPose(assets, sceneT, entOpts);
      R.mesh(pose.body);
      R.mesh(pose.glow);
      const lp = R.proj([entOpts.x, 2.38, entOpts.z + 0.55]);
      if (lp) glowScreens.push({ x: lp[0], y: lp[1], rad: 78, power: 105, col: [0.25, 0.95, 1.0] });
      heroBoxes.entity = {
        min: [entOpts.x - 0.38, 0.0, entOpts.z - 0.30],
        max: [entOpts.x + 0.38, 2.55, entOpts.z + 0.65],
      };
    }
  }

  if (!isBridge) R.blitInto(canvas, 0);
  applyAtmosphereFX(canvas, fxMode, sceneT, f, glowScreens);
  canvas.applyVignette(assets.vig);
  canvas.applyGrain(assets.grain, f);

  drawHUD(canvas, rawT, cut, flashLevel);
  if (rawT < T.freeze) drawSubtitles(canvas, rawT);

  return { canvas, R, heroBoxes, eye };
}

function runWorker() {
  const assets = makeAssets();
  const { start, end, outDir } = workerData;
  for (let f = start; f < end; f++) {
    const { canvas } = renderFrame(f, assets);
    const fp = path.join(outDir, `f${String(f).padStart(5, '0')}.png`);
    canvas.savePNG(fp);
    if ((f - start) % 120 === 119) parentPort.postMessage({ done: 120 });
  }
  parentPort.postMessage({ done: (end - start) % 120, finished: true });
}

async function runMain() {
  const outDir = process.argv[2] || '/tmp/ep06_abismo/frames';
  fs.mkdirSync(outDir, { recursive: true });
  const nWorkers = Math.max(1, Math.min(2, require('os').cpus().length));
  const chunk = Math.ceil(TOTAL_FRAMES / nWorkers);
  const t0 = Date.now();
  let completed = 0;

  await Promise.all(
    Array.from({ length: nWorkers }, (_, wi) => {
      const start = wi * chunk;
      const end = Math.min(TOTAL_FRAMES, start + chunk);
      if (start >= end) return Promise.resolve();
      return new Promise((resolve, reject) => {
        const w = new Worker(__filename, { workerData: { start, end, outDir } });
        w.on('message', m => {
          if (m.done) completed += m.done;
          if (m.finished) resolve();
        });
        w.on('error', reject);
      });
    })
  );
  const dt = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`Render OK: ${completed}/${TOTAL_FRAMES} frames en ${dt}s -> ${outDir}`);
}

if (require.main === module) {
  if (isMainThread) runMain();
  else runWorker();
}

module.exports = { renderFrame, CUTS, DIALOGUES, SUBTITLES, HERO_CHECKPOINTS, SONAR_FLASH_TIMES, makeAssets };
