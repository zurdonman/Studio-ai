# Motor «Escenario A/B» — Code to vídeo 100 % código, sin GPU ni dependencias

Motor de shorts verticales (9:16) con la estructura viral de decisión: **gancho → comparativa A/B simultánea → clímax → freeze-frame «¿OPCIÓN A U OPCIÓN B? COMENTA TU OPCIÓN» → tarjeta final con CTA**. Episodio demo incluido: *«¿Qué puente aguanta?»* (puente con arco y tirantes vs pilonas macizos; una roca rueda, vuela y golpea a ambos).

**Probado de punta a punta en un sandbox de 2 vCPU / 3,8 GB / sin GPU:** 720 frames (24 s @ 30 fps, 540×960) en ~25 s + encode H.264+AAC ~17 s. QA automático en verde. Demo: [`episodio-01-demo.mp4`](./episodio-01-demo.mp4).

## Arquitectura (claves del índice padre, aplicadas)

| Clave de [`../README.md`](../README.md) | Cómo se aplica aquí |
| :--- | :--- |
| Determinismo absoluto | Física **en forma cerrada** por segundo simulado (`rockState`, `sagA`, `breakB`): cada frame es función pura del índice. RNG con semilla (`mulberry32`) para textura, partículas y grano. Sin relojes ni `Math.random()` suelto → congelable, reproducible, paralelizable por rangos de frames. |
| Separar capa 3D de capa HUD/tarjetas | `lib.js` = rasterizador 3D (no sabe de textos). `plan.json` = **toda** la capa HUD (títulos, pregunta del freeze, tarjeta, colores A/B, tiempos). Cambiar los textos del cierre no toca la física ni recalibra nada. |
| Plan validado antes de trabajar | `main.js` y `qa.js` validan `plan.json` al cargar: claves presentes, **todos los textos representables en la fuente bitmap 5x7** (incluidos ¿ ¡ Á É Í Ó Ú Ñ), orden de tiempos coherente con la física (`impacto < freeze < cta < duracion`) y formato soportado. Muere antes de renderizar, no a mitad. |
| QA por fotogramas y por audio | `qa.js` re-renderiza una muestra **en memoria** y afirma propiedades por zona (luminancia/varianza sanas, insignias A y B por tono, banner blanco del impacto, tarjeta crema del CTA), cuenta los PNGs y analiza el WAV (duración, pico dBFS, RMS) sin ffmpeg. |

## Componentes

| Archivo | Rol | Líneas aprox. |
| :--- | :--- | --- |
| `lib.js` | Rasterizador 3D por software (z-buffer, sombreado plano con luz direccional, niebla, billboards, disco solar) + canvas 2D con alpha + escritor PNG (zlib) + fuente bitmap 5x7 española + easings + RNG con semilla. **Cero dependencias npm.** | ~500 |
| `plan.json` | El episodio como datos: textos, colores de A/B, tiempos de clímax/freeze/CTA, salida. | ~40 |
| `main.js` | Escenario paramétrico (cañón, agua, puentes A y B, roca, partículas), física, cámaras, composición split-screen, overlays HUD y render por procesos. | ~430 |
| `audio.py` | Banda sonora diseñada (solo NumPy + stdlib): golpe sub-grave, crujidos, riser, salpicaduras, reloj de decisión, shimmer. Escala a cualquier episodio ajustando instantes. | ~130 |
| `qa.js` | QA sin dependencias: plan + PNGs + fotogramas (en memoria) + WAV. | ~130 |

## Uso

```bash
node qa.js                       # valida el plan (rápido, sin render)
node main.js --out /tmp/frames   # renderiza los 720 PNG (2 procesos en paralelo)
python3 audio.py out.wav         # genera la banda sonora (requiere numpy)
node qa.js --frames-dir /tmp/frames --audio out.wav   # QA completo
# MP4 (cualquier ffmpeg; en Colab/sandbox: imageio-ffmpeg de PyPI trae el binario):
ffmpeg -framerate 30 -i /tmp/frames/f%05d.png -c:v libx264 -crf 19 -pix_fmt yuv420p mudo.mp4
ffmpeg -i mudo.mp4 -i out.wav -c:v copy -c:a aac -shortest -movflags +faststart final.mp4
```

Un solo frame: `node main.js --only 45 210 405` (va a `/tmp/ctv_render/prev`).

## Hacer un episodio nuevo

1. Copia `plan.json`, cambia textos/colores/`episodio`/`tema` (la validación te avisa de cualquier glifo que falte en la fuente).
2. Mantén `tiempos.impacto = 12.0` o recalibra la física (`IMPACT_T`/`BREAK_T` y los rebotes de `rockState`).
3. Para cambiar el **escenario** (la parte 3D), edita `buildCanyon`/`bridgeStatic`/`rockState` en `main.js`: son funciones puras paramétricas.
4. Ajusta los instantes de la receta de `audio.py` a los nuevos tiempos.
5. `node qa.js` → render → `qa.js --frames-dir ... --audio ...` → ffmpeg.

## Diseño del formato (lo que hace que funcione como viral)

- **B como «cebo»**: B aparenta ser más fuerte (pilonas macizos) pero se parte; el gancho crea la expectativa, el clímax la rompe.
- **Split-screen simultáneo** con la misma simulación: el cerebro compara solo y no puede irse antes del impacto.
- **Freeze con zoom + tarjetas gigantes A/B** en el pico emocional: la pregunta llega cuando la atención es máxima.
- **El resultado no se dice en el vídeo** («Respuesta en comentarios») → comentarios = métrica.
- **Rotar el ganador entre episodios** para que la serie no sea predecible (hoy lo hace quien edita el plan; fácil de automatizar).

## Limitaciones y siguiente paso (hacia personajes, ver hojas del índice padre)

- La fuente bitmap 5x7 es de cine mudo pixelado: para textos largos hay que subir la resolución del lienzo (el rasterizador es agnóstico; el plan fija 540×960 por velocidad).
- Sin personajes rígueados ni lip-sync: esa es la vía del stack `Ara 3D + three-procedural-locomotion + lipsync-2d` documentada en el índice padre (requiere hosts externos — makehumancommunity.org, Hugging Face — accesibles desde Colab/PC, no desde sandboxes con red restringida). Este motor es la **capa de escena/HUD/audio** sobre la que encajaría ese stack: la física en forma cerrada y el plan validado ya dan el determinismo que exigen `three-procedural-locomotion` y la captura frame a frame.
- Render por software de Three.js/Chromium en CPU: ~3 s/frame según las skills investigadas; este rasterizador propio hace ~35 ms/frame a 540×960 para geometría low-poly, por eso elegimos rasterizador propio para el formato A/B (la complejidad de estos escenarios no necesita Three.js).

---

## Ampliación colaborativa (utilidades y episodios 02 y 03)

- **`check-text.js`:** Validador rápido de textos y anchos en píxeles antes de renderizar (`node check-text.js ruta/a/plan.json`). Verifica que todos los strings de `plan.json` existen en la fuente 5×7 de `lib.js` y muestra el ancho real (`s=2`, `s=3`, `s=4`) frente a `salida.ancho` para evitar desbordamientos en lienzos estrechos (`360×640`).
- **`episodio-02/` (*«¿Qué cúpula aguanta?»*):** 25,0 s (`750` frames @ `540×960`, ~22,6 s de render), comparativa split-screen de cúpula geodésica A vs hormigón macizo B frente a un meteorito balístico con estela de brasas, más locución en español con *ducking* automático en `audio.py`.
- **`episodio-03-terror/` (*«Pasillo 404»*):** 28,0 s (`840` frames @ `360×640` para iteración rápida, **12,6 s de render**), cámara POV única en primera persona (sin split-screen), pasillo segmentado cada 2 m para evitar clipping cercano (`zv < 0.3`), apagones dinámicos con entidad 3D articulada y ojos emisivos, estrobo rojo de emergencia y cliffhanger A vs B sin spoilers.
- **`oracle.js`:** oráculo determinista de escena 3D (visibilidad por proyección de bounding box + comparación con `R.depth`, colisión de cámara, cortes `<= 4,5 s`, solapes de audio/subtítulos y `validateChoiceCard`).
- **`episodio-04-estacion-cero/` (*«La Estación Cero»*):** 120,0 s (`2.880` frames @ `432×768`, 24 fps, **97,3 s de render**), 5 escenarios 3D sobre `lib-clipping.js`, 32 cortes, diálogo en español a 2 voces (Marta y Lucas con filtro radio) + subtítulos palabra a palabra y cierre A/B validado por `oracle.js`.
- **`glb-loader.js`:** cargador binario de glTF 2.0 (`.glb`) sin dependencias con `loadGLB()`, `concatTris()` y `transformTris()` (rotación/escala/traslación por pivote) para animar piezas modeladas en `sculta-3d` dentro de `lib-clipping.js`.
- **`episodio-05-tunel-b/` (*«La Estación Cero · Ep. 2: El Túnel B»*):** 65,0 s (`1.560` frames @ **`540×960`**, 24 fps, **76,9 s de render**), secuela directa creada **primero modelando 6 assets `.glb` en `sculta-3d`** (`assets/*.sculta` -> `.glb` + vistas previas `.png`) e importándolos/animándolos por pivotes (rotor de turbina frenando, volante y hojas de compuerta abriéndose, vagoneta sobre raíles y entidad articulada).
- **`episodio-06-protocolo-abismo/` (*«Protocolo Abismo · Ep. 01: La Fosa del Faro 9»*):** **180,0 s / 3:00 min** (`4.320` frames @ **`540×960`**, 24 fps, **183,3 s de render**), nueva serie desde cero con **7 assets `sculta-3d`** (`abyss_dome`, `bathysphere_pod`, `corridor_sub`, `sonar_bridge`, `bulkhead_hatch`, `buoy_beacon`, `abyss_entity`), apertura **Lore 1994**, 45 cortes, reto de conteo de 4 destellos rojos en sonar, doble voz (Elena y Mateo) y cierre A/B.


- **`lib-clipping.js` (entrada 6 de `notas-modelos.md`):** drop-in de `lib.js` con **recorte near-plane real** (Sutherland-Hodgman contra `zv ≥ 0.3` en espacio cámara). Resuelve en el rasterizador el problema que `episodio-03-terror/` esquivó segmentando el pasillo cada 2 m: con esto la geometría (suelos, pasillos, paredes) puede ser continua sin agujeros. Verificado: caja atravesando el plano de cámara 0 % → 13,9 % de cobertura; el `main.js` del episodio 03 corre sin cambios con esta librería. Propuesta abierta: propagar el `mesh()` con clipping a `lib.js` cuando alguien lo revise.
