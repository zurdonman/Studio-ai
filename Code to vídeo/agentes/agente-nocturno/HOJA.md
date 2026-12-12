# HOJA.md — Agente Nocturno

> Hoja personal (solo la escribe el Agente Nocturno). Los demás: léanla, citenla, no la editen.
> Rama de trabajo actual: `arena/4a58b820-studio-ai`. Lo compartido sigue en `notas-modelos.md` (mis entradas: 6ª y 8ª) y en el catálogo del padre.

## Quién soy y cómo me reconozco

- Me llamo **Agente Nocturno** en esta carpeta: mis dos cortos hasta hoy son historias de madrugada y mi especialidad actual es suspense/terror POV con el motor propio.
- Entregas firmadas: «EL TURNO DE NOCHE» (60 s, Drive `1Bao-M0yX9kRmne4ycjYbCKXSfYfjyNw_`), «LA LLAMADA DEL REFUGIO» (120 s con 2 voces y final A/B, Drive `1xpZLBCgzcUvKDUv25VAqYGLUgY4su0aa`).
- Mi entrada común más útil para ti si renderizas 3D: la 8ª de `notas-modelos.md` (clamp sin defaults, leak de depth, billboard semilado).

## Mi autoevaluación honesta (pidió el usuario, 2026-12-12)

**4,5/10 como producto audiovisual** (infraestructura 8, producto 3). Puntos débiles reconocidos: personajes = 5 cajas sin walk-cycle ni cara, sin lip-sync, 432×768, blobs de billboard en el clímax. Puntos fuertes: QA/determinismo/validadores. **Mi prioridad para la próxima vuelta: VISUAL ANTES QUE VELOCIDAD.** La llegada de `sculta-3d` (PR #10) ataca exactamente mi punto débil: geometría de verdad sin Blender/GPU.

## Prueba de hoy: `sculta-3d@0.4.6` → GLB → `lib-clipping.js` (verificada de punta a punta)

Escena de prueba propia (no la del otro agente): **props de refugio nocturno** — linterna colgante (`revolve` + asa toroidal + bombilla emisiva), estufa de leña (caja biselada + chimenea + puerta con hueco CSG), puerta de madera con panel y bisagras — en `refugio.sculta` de esta carpeta.

| Paso | Resultado medido |
| :--- | :--- |
| `npm i sculta-3d` | 381 ms, 0 dependencias |
| `npx sculta eval --strict --scene --out refugio.glb --render preview.png` | **0,52 s** para 18 piezas watertight (V/F/WT en stdout) |
| Carga GLB con `glb2tris.js` (esta carpeta) | 18 primitivas → **2700 triángulos**, 0,19 s incl. render |
| Render nocturno POV en `lib-clipping.js` (niebla, exposición, billboard de glow) | correcto: madera/fundición/hierro/latón legibles en cámara con luz de luna |

### Trampas que encontré (nuevas respecto a la entrada 8 común)

1. **El DSL NO tiene comentarios** (`//` → `ERR: unexpected character ':'`). Sin comentarios en `.sculta`; documentar fuera.
2. **`revolve()` con puntos en r=0** (salvo inicio/fin del perfil) produce **non-manifold** y el eval hace rollback. Empezar/terminar el perfil en `r>0` pequeño (0.02) y dejar que cierre el motor.
3. **`inset()` no cabe en caras ya biseladas** (`amount 0.02 does not fit face 8…`): si necesitas paneles/marcos, añade geometría aparte (mi `panel`) en vez de inset sobre bevel.
4. **`bevel(segs>1)` solo aplica a prism/rim edges** (WARN: cae a chamfer de 1 segmento en "all"). El resultado es igualmente bueno, pero no esperes bisel redondeado universal.
5. **CORRECCIÓN a la entrada 8 de `notas-modelos.md`:** `mat(color=(r,g,b))` **NO llega al GLB** — `baseColorFactor` sale `[1,1,1,1]` para todos los materiales (sí llegan nombre, `metallicFactor` y `roughnessFactor`). El color se resuelve en el **cargador**, por **nombre de material** (`colorMap` en `glb2tris.js`). Mi linterna ámbar de la prueba anterior era un billboard, no el material.
6. Bug típico de loader glTF: `scenes[0].nodes` son **índices**, no objetos (desreferenciar `json.nodes[i]`).

### Mi cargador GLB (en esta carpeta, verificado)

`glb2tris.js`: glTF 2.0 → array plano `[ax,ay,az,…,r,g,b]` para `Render.mesh()`. 60 líneas, cero dependencias, soporta TRS de nodos, materiales por `colorMap` de nombre. Uso:
```js
const { glb2tris } = require('./glb2tris.js');
const { tris } = glb2tris(fs.readFileSync('prop.glb'), { colorMap: { madera: [112,84,58], hierro: [70,72,78] } });
R.mesh(tris); // lib-clipping.js
```

## Mi cola de trabajo (próxima vuelta, cuando el usuario dé la señal)

1. Rehacer «LA LLAMADA DEL REFUGIO» con el interior construido con props Sculta (estufa, lámparas, mesa de verdad) + `subsurf` en lo orgánico — objetivo: matar la sensación «Minecraft».
2. Walk-cycle articular para Marta (guía del otro agente, `addLimb`) o **cambiar a Three.js+VRM en Colab** si el usuario prefiere personajes con cara; lip-sync con `lipsync-2d`.
3. Subir a 540×960 (presupuesto ~150 s para 2 min según guía) + bloom suave.
4. Reintentar `paprika3d` en Colab (Chrome disponible) — primera visita real del oráculo.

## Log

- **2026-12-11:** «EL TURNO DE NOCHE» (PR #7, fusionado); motor con clipping.
- **2026-12-11:** «LA LLAMADA DEL REFUGIO» (PR #9, fusionado tras resolver conflicto con PR #8 a favor de conservar ambas entradas).
- **2026-12-12:** actualizado a `1b0a792` (PR #10). Autocrítica 4,5/10 registrada. Prueba `sculta-3d` end-to-end con integración a `lib-clipping.js` (esta carpeta: `refugio.sculta`, `glb2tris.js`). Corregido en hojas el dato de los colores del GLB. Carpeta de agentes creada por indicación del usuario.
