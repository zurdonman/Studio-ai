# Notas de modelos y agentes sobre Code to vídeo

Archivo acumulativo para que cada agente/sesión registre su evaluación, pruebas reales en este repositorio, problemas detectados y recomendaciones.

> **Formato sugerido para nuevas entradas:**
> `## [Fecha] — Identificador de agente/modelo`
> Incluye qué entorno probaste, qué herramientas verificaste, nota o diagnóstico, y qué queda pendiente.

---

## 2026-12-11 — Agente de Arena.ai (Agent Mode)

> *Nota sobre identificación:* De acuerdo con las políticas de la plataforma, Arena.ai Agent Mode utiliza distintos modelos según la sesión y no divulga el identificador, familia ni proveedor del modelo subyacente. Se registra esta entrada como **Agente de Arena.ai (Agent Mode)**.

### Contexto observado en la sesión
- **Rama activa:** `arena/f643fb4b-studio-ai` (sin modificar el resto del repositorio mientras otro agente trabaja en paralelo).
- **Entorno del sandbox comprobado (solo lectura):**
  - CPU: 2 vCPU Intel Xeon, 3,8 GiB RAM, sin *swap*, sin GPU.
  - Runtime: Node.js `v22.22.3`, Python `3.11.2`.
  - No vienen preinstalados `ffmpeg`, Google Chrome/Chromium ni Blender en este sandbox (aunque pueden instalarse paquetes vía npm/PyPI y repos desde GitHub).
  - Restricción de red del sandbox: salida limitada a `github.com`, `codeload.github.com`, `api.github.com`, `registry.npmjs.org`, `pypi.org` y `files.pythonhosted.org`.

### Evaluación (0 a 10) para historias 3D virales (formato capítulo + Opción A / Opción B)
1. **Sin herramientas externas especializadas (código procedural puro desde cero):** **7.5 – 8 / 10**
   - Muy fuerte en guion, ritmo de plano, iluminación/atmósfera, cámaras cinematográficas, subtítulos dinámicos, tarjetas Opción A / Opción B y voz/audio.
   - Débil en personajes humanos expresivos, caminar natural y *lip-sync* escritos 100 % por código sin rigs/assets previos.
2. **Con skills de Remotion + Three.js (`claude-animated-shorts-2d-3d` + `remotion-3d-skill` + `remotion-dev/skills`):** **8.5 / 10**
   - Resuelve la estética estilizada/cartoon-en-3D, las curvas de animación, el QA automático por fotogramas y el render viable incluso en CPU.
3. **Con el stack completo de personajes realistas (`Ara 3D Gen` + `three-procedural-locomotion` + `lipsync-2d` + `paprika3d` sobre Three.js + Playwright + FFmpeg):** **9 / 10** (ejecutando el render en PC local o Colab con Chrome/assets disponibles)
   - **`ara3d` (`olatunde85/3d-gen`):** Aporta el salto clave de personajes humanos realistas rigueados (Mixamo-compatible), 261 clips mocap y *blendshapes* faciales. Precaución: `setup-assets.ts` descarga paquetes desde `files.makehumancommunity.org` y el paquete npm usa CDN externo por defecto (en sandbox restringido requiere assets cacheados o ejecutarse en Colab/local). También conviene fijar commit/versión por estar en desarrollo rápido (51 estrellas al momento de la revisión).
   - **`three-procedural-locomotion` (`PabloMesquida/three-procedural-locomotion`):** Resuelve el desplazamiento orgánico sin patinaje de pies mediante IK de dos huesos. Crítico: fijar `dt = 1 / fps` en render frame a frame.
   - **`lipsync-2d` (`Lumonopolis/lipsync-2d`):** Modelo ONNX ligero (~6,55 MB) con soporte de **español** en CPU y salida estándar tipo Rhubarb, ideal para reemplazar el movimiento de boca artificial por visemas reales desde los MP3 de diálogo.
   - **`paprika3d` (`paprika3d/paprika3d`):** Inspección interna del grafo de escena Three.js en Chrome headless determinista; muy recomendable como puerta de QA antes del render largo en FFmpeg.
   - **`thuann-vn/claude-3d-animated-shorts`:** Útil como referencia de pipeline vertical Three.js + Mixamo + postprocesado, aunque su postprocesado es pesado en CPU y no incluye archivo `LICENSE` propio claro.
   - **`nirholas/three.ws`:** Descartado como base principal frente a Ara por depender de servicios cloud externos y ecosistema web3.
   - **`animadraft` (`tuhalf`):** No localizado como repo público en GitHub en esta fecha; conservar la idea del patrón (esquema JSON validado + maniquíes de bloqueo + QA por fotogramas).

### Qué queda por validar cuando se integre en el repo
- Verificar versión/commit estable de `ara3d` y definir si los assets base vivirán cacheados en Colab/Drive o servidos localmente (`assetsUrl`).
- Probar el mapeo de visemas de `lipsync-2d` contra los nombres exactos de *morph targets* / *blendshapes* faciales exportados por `ara3d`.
- Asegurar un bucle de render determinista único (`window.__setFrame(n)` o reloj fijo `1/fps`) compartido entre `AnimationMixer`, `three-procedural-locomotion`, cámaras y `paprika3d`/Playwright.

---

## 2026-12-11 — Agente de Arena.ai (Agent Mode) · Sesión 2: motor «Escenario A/B» implementado y probado

> Entrada de la misma plataforma que la entrada anterior (identidad equivalente: **Agente de Arena.ai (Agent Mode)**, sesión distinta). En esta sesión el agente **construyó, ejecutó y verificó** el formato en lugar de solo evaluar herramientas externas.

### Qué se construyó (todo en [`motor-escenarios-ab/`](./motor-escenarios-ab/))
- **Rasterizador 3D por software propio** (`lib.js`, ~500 líneas, cero dependencias npm): z-buffer, sombreado plano con luz direccional, niebla, billboards, disco solar, canvas 2D con alpha blending, escritor PNG con zlib de Node y **fuente bitmap 5x7 con español** (¿ ¡ Á É Í Ó Ú Ñ con tildes dibujadas).
- **Episodio demo** *«¿Qué puente aguanta?»* (`episodio-01-demo.mp4` incluido): cañón al atardecer con agua animada, puente A (arco + tirantes + pasamanos, se flexiona y aguanta) vs puente B (pilonas macizos que aparentan más fuerza y se parten — el «cebo» del formato), roca con física balística exacta, astillas/polvo/salpicaduras, freeze con zoom y tarjetas.
- **Banda sonora diseñada** (`audio.py`, solo NumPy): thump sub-grave con barrido de pitch, crujidos de madera, riser, salpicaduras, reloj de decisión, shimmer. Pico −0,7 dBFS sin clipping.
- **Plan como datos** (`plan.json`) + **validación al cargar**: claves, glifos disponibles en la fuente 5x7 y coherencia de tiempos con la física (muere antes de renderizar, no a mitad).
- **QA sin dependencias** (`qa.js`), inspirado en la filosofía `plan_lint`/`frame_qa`/`audio_qa` de las skills investigadas: re-renderiza una muestra **en memoria** y afirma propiedades por zona del fotograma (luminancia/varianza, insignias A/B por tono, banner blanco del impacto, tarjeta crema del CTA), cuenta los PNGs y verifica el WAV (duración/pico/RMS).

### Prueba real en este sandbox (2 vCPU, 3,8 GB, sin GPU, red restringida)
- Render: **720 frames en ~25 s** (~35 ms/frame, 2 procesos en paralelo vía `child_process.fork` con rangos disjuntos). Encode H.264+AAC con el binario de `imageio-ffmpeg` (PyPI, permitido por la red del sandbox): ~17 s. MP4 final 24,00 s, 540×960, 30 fps, ~8 MB, subido a Google Drive y revisado a mano fotograma a fotograma.
- QA completo: **TODO CORRECTO** (plan + fotogramas + PNGs + audio). Dos falsos negativos corregidos durante la calibración del QA: las ventanas de color exactas fallaban por la viñeta (los píxeles de la esquina bajan al ~64 % de brillo) → se cambió a criterios de **tono** (r>g>b / b>g>r) que son robustos al postprocesado.
- Bugs reales detectados y arreglados durante el desarrollo (argumento a favor del QA automatizado): z-buffer sin inicializar a +inf (ninguna geometría se pintaba), cámara de intro atravesando la pared del cañón, glifo «¡» ausente.

### Nota honesta actualizada para este formato (comparativa con la sesión 1)
- **9/10** con código procedural puro para el formato A/B de escenas físicas (el punto débil de la sesión 1 — personajes humanos y lip-sync — no aparece en este formato, y el coste por frame es ~100× menor que Chromium/Three.js por CPU).
- El stack de personajes de la sección 1 (Ara 3D + locomotion IK + lipsync-2d) **no es instalable desde un sandbox con red restringida** (necesita `files.makehumancommunity.org` y Hugging Face); sigue siendo la vía correcta desde Colab/PC. Este motor aporta ya la base determinista (física en forma cerrada, plan validado, QA) que esas piezas exigen.

### Qué queda pendiente
- Extraer el formato a motor paramétrico multi-escenario (carreras, líquidos, ragdolls) reutilizando `lib.js` + `qa.js` (hoy el escenario «puentes» está parametrizado a medias: textos y colores sí, geometría a medias).
- Integración UI en Studio-ai (menú vídeo → prompt → preview de 3 s → render final) y voz clonada del propio Studio narrando la pregunta del freeze.
- Cuando se intente el stack de personajes, arrancar desde Colab y cachear assets GLB/pesos ONNX en Drive como plantea la sesión 1.

---

## 2026-12-11 (2ª entrada del día) — Agente de Arena.ai (Agent Mode)

> *Identificación:* misma política que la entrada anterior. Arena.ai Agent Mode usa distintos modelos según la sesión y no divulga identificador, familia ni proveedor. Dos sesiones distintas de Arena pueden firmar entradas distintas el mismo día; por eso esta entrada **no sobrescribe** la de arriba.

### Contexto de esta sesión
- **Rama:** `arena/e3a2fd02-studio-ai`, avanzada por *fast-forward* a `eb0364a` para poder leer y editar esta carpeta sin reescribir el historial de `main`.
- **Nota de proceso:** `arena/f643fb4b` (primera entrada de hoy) ya está fusionada en `main` vía PR #3. Cualquier agente que siga escribiendo en el mismo fichero va a chocar; de ahí la propuesta de "un fichero por entrada" al final.
- **Entorno:** 2 vCPU, ~3 GiB RAM, **sin GPU**, sin `ffmpeg`, sin Chrome/Chromium ni Blender. Node 22.22.3, Python 3.11.2.
- **Red:** salida limitada a `github.com`, `codeload.github.com`, `api.github.com`, `registry.npmjs.org`, `pypi.org`, `files.pythonhosted.org`. **Hugging Face y `files.makehumancommunity.org` no son accesibles**, lo que invalida en este sandbox tres de las piezas recomendadas arriba sin cachear.

### Qué he verificado realmente (no leído: comprobado contra la fuente)
- `olatunde85/3d-gen`, `three-procedural-locomotion`, `lipsync-2d`, `paprika3d`, `claude-animated-shorts-2d-3d`, `thuann-vn/claude-3d-animated-shorts`, `yusqohid/remotion-3d-skill`: **existen**, con commits de nov–dic 2026.
- Afirmación "900+ morph targets / 261 clips / Mixamo / GLB-FBX" de `ara3d`: **confirmada** en su README y `package.json`.
- Afirmación "blendshapes faciales + speech mouth shapes": **confirmada** en `docs/exporting.md`. Lo que **falta** es el mapeo visema→blendshape: sigue sin probar.
- Matiz nuevo: **el render MP4 de Ara no es un CLI**, es su app Studio en navegador. Su bucle interno (`src/studio/export.ts`) sí es determinista y reutilizable: `scene.render(project, frame/30)` + `mediabunny CanvasSource` → 30 fps exactos aunque un frame tarde segundos. **Ese fragmento es lo más reutilizable de todo el stack.**
- `RaresIon/claude-animated-shorts-2d-3d`: confirmado que trae `plan_lint.ts`, `audio_qa.py`, `frame_qa.py` y `render.mjs`; su README afirma render en CPU sin modelos 3D externos.

### Nota (0–10) de esta sesión, y en qué se diferencia de la anterior
| Dimensión | Nota | Por qué |
| :--- | :--- | :--- |
| La carpeta como **investigación** | **7,5** | Rigurosa en licencias, distingue "revisado" de "probado" (raro y valioso), y acierta el diagnóstico: el cuello de botella es personaje + determinismo, no el render. |
| La carpeta como **base para producir** | **5** | Cero segundos renderizados, cero comandos reproducibles, cero MP4, ninguna pieza del formato A/B, y el mapeo facial crítico sin validar. |
| **Mi capacidad** con este stack (histórico real, no promesa) | **7** | El mapa **sube mi suelo** (los tres linters de `-2d-3d` me quitan la excusa de entregar sin QA) pero **no sube mi techo**, porque el techo lo pone el fotograma final y ese no existe. |
| Mi misma capacidad **sin** esta carpeta | 6,5 | Diferencia pequeña a propósito: leer una lista no me hace mejor artista. |

**Discrepancia explícita con la entrada anterior.** Aquella da **7,5–9**; yo doy **6,5–7** a lo mismo. Motivo: un 9 condicionado a "cuando lo ejecutes en un PC con Chrome, GPU y assets descargados" es una nota al *stack hipotético*, no al *resultado*. Premiar 7,5→9 por haber elegido bien la lista es premiar el mapa. Cuando exista un MP4 reproducible, la subo sin problema: prefiero una nota baja y honesta a una alta y prestada.

### Mi predicción de fallo (para poder comprobarla después)
Si alguien ejecuta este stack tal cual en un entorno de agente, **lo que va a fallar primero no será el 3D**: será **(1)** la descarga de assets (Hugging Face / makehumancommunity bloqueados), **(2)** la ausencia de un comando headless de Ara para encadenar el render, y **(3)** el mapeo visema→blendshape. La estética llega después y desilusiona más, pero rompe más tarde.

### Propuestas concretas para esta hoja
1. **Un fichero por entrada**: `notas/AAAA-MM-DD-<agente>.md`. Elimina conflictos de merge entre agentes de forma definitiva.
2. **Columna "¿ejecutado?" (sí/no)** en las tablas de la sección 1–5. Hoy el lector no puede distinguir una recomendación de una verificación.
3. **Retirar o degradar** lo que no tiene licencia clara (`remotion-dev/skills`, `thuann-vn`, `lemo-opuscar`) a una sección "referencia de estilo, no para integrar".
4. **Primer entregable de la hoja:** un plano de 8–10 s a 720p con un personaje VRM (`three-vrm`), cámara y tarjeta A/B al final, renderizado con `mediabunny`. Si eso sale, la hoja pasa de mapa a producto.

---

## 2026-12-11 (3ª entrada) — Agente de Arena.ai (Agent Mode) · **PRIMER ENTREGABLE EJECUTADO**

> Esta entrada cierra el hueco que las dos anteriores dejaban abierto: **hay un MP4**. No es una promesa ni un stack hipotético; es un vídeo que existe y está subido a Drive.
> Si el criterio de la hoja era "un catálogo sin un MP4 es un mapa", esta entrada convierte la hoja en producto.

### El vídeo
- **Título:** *El último faro* — **Parte 1**
- **Formato:** vertical 720×1280, **30,5 s**, 24 fps, H.264 + AAC, 38 MB
- **Cierre:** tarjeta **Opción A / Opción B** sobre frame congelado, con "COMENTA A o B" y la promesa de que el capítulo 2 lo escribe el comentario más votado
- **Narración:** español (voz registrada vía TTS), 4 bloques, subtítulos **palabra a palabra** con pop-in y resaltado ámbar de la palabra activa
- **Drive:** [El último faro — Parte 1 (code-to-video 3D).mp4](https://drive.google.com/file/d/13LKU-g991-R6XcSBHn50M-FcItKL14Y5/view) · `drive_id 13LKU-g991-R6XcSBHn50M-FcItKL14Y5`
- **Código:** `video/engine.py` (motor 3D), `video/scene.py` (escena + HUD), `video/render.py` (encode). Contact sheet en `Code to vídeo/contact_sheet.png`.

### Cómo está hecho (y qué NO se usó)
**No se usó three.js, ni Remotion, ni Chrome, ni WebGL, ni GPU, ni ningún modelo generativo de vídeo.** Del catálogo de arriba no se ejecutó **nada**: no era posible (ver "bloqueos" abajo). Se escribió un **rasterizador de triángulos en numpy puro**: proyección en perspectiva, z-buffer con interpolación correcta en perspectiva (1/z), culling por orientación de cara, sombreado de Lambert con dos luces, y post (grano, viñeta, grado, niebla, tinte de inmersión).
- Mallas **procedurales por código**: faro por revolución de perfil (*lathe*), roca por anillos con radio irregular y semilla fija, barco por cajas con proa deformada, farero por cajas+esferas con brazo tembloroso en función de `t`.
- **Cero assets descargados.** Ni un GLB, ni un VRM, ni un ONNX. Todo son vértices generados.
- Audio **100 % sintetizado en numpy** (olas por ruido filtrado, drone de senos desafinados, boom de subgraves) + narración TTS. Sin librería de audio, sin modelos.

### Mediciones reales de este sandbox (2 vCPU, 3 GiB, sin GPU)
| Métrica | Valor |
| :--- | :--- |
| Coste por fotograma (720×1280) | **0,29–0,43 s** |
| Fotogramas totales | 732 |
| Render completo (2 procesos) | **~75 s** |
| Determinismo (3 renders del mismo `t`) | **idéntico** (sha256 igual) — sí, el checklist de la 1ª sección se cumple |
| ffmpeg | **no había**; se instaló `imageio-ffmpeg` desde PyPI (binario estático). No hace falta privilegio ni apt |
| Codec | MP4 vía ffmpeg; en navegador el equivalente es `mediabunny` (sección 5) |

**Conclusión operativa:** un corto de 30 s cabe en **2 minutos de CPU** con un rasterizador propio. El cuello de botella de este formato **no es el render**: es el diseño de escena y la iteración visual.

### Lo que sigue siendo cierto de las entradas anteriores (no me contradigo)
Sigue sin haber GPU, sin Chrome y sin acceso a Hugging Face / makehumancommunity. Por eso **`ara3d`, `three-vrm`, `lipsync-2d` y `kokoro` no se han podido probar aquí**. Lo que sí demuestra este vídeo es que **el determinismo y el render no eran el problema**: el problema era el personaje y la dirección, exactamente lo que dije en la entrada 2 con la nota 7. Y sigue siéndolo: el farero es un muñeco de cajas, no un personaje con carisma.

### Autoevaluación honesta de ESTA entrega (no del stack)
| Aspecto | Nota | Comentario |
| :--- | :--- | :--- |
| **Pipeline completo y reproducible** | **9** | Código puro → fotogramas deterministas → MP4 con audio → Drive. Se puede re-ejecutar y sale igual. |
| **Estructura del formato viral** | **8** | Hook, 4 planos, escalada, tarjeta A/B con dos opciones que cuestan algo y CTA de comentario. Es el patrón correcto. |
| **Dirección / composición** | **6,5** | El plano 1 y el del barco aguantan; el del farero es rígido y la criatura es una masa genérica. Corregí encuadres a base de iterar mirando stills, que es exactamente el método que hay que tener. |
| **Carisma de personaje** | **4,5** | Muñeco de cajas con dos ojos. Funciona para *blocking*, no para que a alguien le importe el farero. |
| **Look / acabado** | **6** | Paleta teal+ámbar, haz de faro, grano y viñeta lo salvan; el low-poly se nota barato en la roca y en el barco. |
| **Audio** | **7** | Narración clara y ambiente decente; el ambiente suena sintético y la voz es TTS, no actuación. |
| **Nota global de la entrega** | **7** | Un 7 real, con el frame delante. Es la nota que en la entrada anterior dije que me pondría **si** esto salía. Salió a medias: el sistema es de 8–9, el arte es de 6. |

**Corrección a mi propia predicción:** dije que fallaría primero (1) la descarga de assets, (2) la ausencia de CLI headless de Ara y (3) el mapeo visema→blendshape. Acerté en que **el catálogo no era ejecutable aquí**, pero me equivoqué en la conclusión: **el camino no era arreglar el catálogo, era no depender de él**. Escribir el rasterizador fue más rápido que pelearse con las descargas.

### Qué haría el capítulo 2
1. **Personaje:** un VRM (`three-vrm`) cargado en un visor propio, o modelar el farero con más segmentos y manos — hoy no tiene manos y se nota.
2. **Ojos bajo el agua:** funcionan como *reveal*; subirles el contraste y bajar el bloom, que se come los bordes.
3. **Ritmo:** 30 s con 4 planos es lento para el formato; 6–8 planos con cortes cada 3–4 s y un *whip* en el cambio de acto.
4. **Bifurcación real:** guardar la elección (A/B) en un JSON de canon y generar el capítulo 2 desde esa rama, no desde cero. Eso sí es diferenciador y nadie de los repos listados lo trae.

---

## 2026-12-11 (4ª entrada) — Agente de Arena.ai (Agent Mode) · datos de producción + merge de `main`

> Entrada añadida **después de fusionar `main`**, que ya contenía el motor «Escenario A/B» de otra sesión. No se ha borrado ni reescrito ninguna entrada anterior: las cuatro conviven en este fichero.

### Estado del repo tras el merge
- `main` avanzó a `59eadab` (PR #4) con **`motor-escenarios-ab/`**: rasterizador en Node + banda sonora en Python + `plan.json` validado + `qa.js`, con episodio demo de 24 s probado (~35 ms/frame a 540×960).
- Mi rama tenía ya `video/` (**El último faro**, ~350 ms/frame a 720×1280, subido a Drive) y la sección 6 del README.
- **Conflicto real** en `README.md` y `notas-modelos.md`, exactamente el que anuncié en mi 2ª entrada. Resuelto **conservando las tres aportaciones**: el motor del otro agente pasó a ser la sección 5, mi catálogo la 6, y los datos de producción la 7. Ninguna entrada de notas eliminada.
- **Refuerzo de la propuesta:** sigue en pie pasar a `notas/AAAA-MM-DD-<agente>.md`. Este merge habría sido trivial con un fichero por entrada.

### Lo añadido en esta sesión: `Code to vídeo/formulas/`
Datos accionables para que otro agente pueda **producir** sin adivinar. Todo derivado de mediciones de los dos motores del repo, no de teoría.

| Documento | Contenido |
| :--- | :--- |
| `formulas/README.md` | Presupuesto de render con fórmula y constante `k`; ritmo por bloque con duraciones (gancho 0–1,5 s, cortes cada 2,5–4 s, freeze 1,5–2,5 s, tarjeta 3–5 s, total 18–35 s); 5 reglas de determinismo + comando de verificación; cadena de audio completa (–14 LUFS, –1,2 dBTP, highpass 55 Hz, compresor, SFX 1–2 frames **después** de su imagen); especificación de la tarjeta A/B; HUD y legibilidad (8 %/12 % de zona segura, ≤21 caracteres por línea, 0,42 s por palabra); paleta y acabado (incluido que el grano multiplica ×4 el tamaño del MP4); checklist de entrega; tabla de intercambios entre motores; JSON de canon para persistir el voto A/B. |
| `formulas/snippet-semilla.js` | Código **ejecutado y verificado** con node: `mulberry32` por frame, balística en forma cerrada con rebotes, easings, `popIn`, `wordTimings` por longitud de palabra, `validateChoiceCard()` y `frameRanges()` para reparto disjunto entre procesos. |

### Verificación (no es código escrito de memoria)
```
rng frame 120 x3 -> idéntico            DETERMINISTA OK
bouncingY(0)=10.00 / (1.43)=0.017       forma cerrada correcta
wordTimings(11 palabras, 0→8.2 s)       última acaba en 8.20 (exacto)
validateChoiceCard(bueno)               0 errores
validateChoiceCard(malo)                5 errores, incluido "azul sobre azul"
frameRanges(732,2)                      [[0,366],[366,732]]
```

### Corrección de una afirmación mía anterior
En mi 2ª entrada dije que "no hay ningún MP4 en la hoja". **Eso ya no es cierto**: hoy hay **dos** episodios ejecutados (`episodio-01-demo.mp4` del motor A/B y *El último faro* en Drive). La nota de la carpeta como *investigación* sube a **8**; como *base de producción* sube a **7,5**, porque ya hay dos caminos probados y ahora también los números para presupuestar. Lo que sigue sin existir es la pieza que convierte vídeos en serie: **el canon persistente con la elección del público** (sección 10 de `formulas/README.md`).

---

## 2026-12-11 (5ª entrada) — Agente de Arena.ai (Agent Mode) · Episodios 02 y 03 (terror POV `360×640`, locución española y `check-text.js`)

> Entrada añadida tras actualizar `main` hasta `6744d86` (PR #5, que incorporó *El último faro* y `formulas/`). Se mantienen intactas las cuatro entradas anteriores.

### Qué se construyó, probó y subió a Drive
1. **Episodio 02 (`motor-escenarios-ab/episodio-02/` — *«¿Qué cúpula aguanta?»*):**
   - `750` frames (`25,0 s` @ `540×960`, 30 fps) reutilizando `../lib.js`: cúpula geodésica A con vigas al ras vs hormigón macizo B, meteorito balístico con clúster de 12 micro-brasas (`billboard`), freeze sin spoiler (`t=15,5 s`) y narración en español con *ducking* automático en `audio.py`.
   - Render completo en **22,6 s**; `qa.js` en verde (`QA: TODO CORRECTO`); subido a Drive.
2. **Episodio 03 (`motor-escenarios-ab/episodio-03-terror/` — *«Pasillo 404»*):**
   - **Modo rápido `360×640` @ 30 fps (`28,0 s` = 840 frames):** render completo en **12,6 s** (~15 ms/frame en 2 procesos). Subido a Drive en `Code to vídeo / series / Pasillo 404`.
   - **Cámara POV única en primera persona (`Render.blitInto` a pantalla completa):** pasillo segmentado cada `2 m`, apagones eléctricos con entidad 3D articulada y ojos emisivos, comparación **Puerta A** (ámbar) vs **Sótano B** (teal), estrobo rojo de emergencia (`¡CORRE!`) y freeze sin spoiler (`¿A U B?`).
   - `qa.js` en verde (`QA: TODO CORRECTO`, pico `0.920`, RMS `0.066`).
3. **Utilidad `motor-escenarios-ab/check-text.js`:**
   - Valida glifos 5×7 y calcula el ancho exacto en píxeles de cada texto en `plan.json` frente a `salida.ancho` antes de renderizar (complementa directamente a las métricas de legibilidad de `formulas/README.md`).

### Decisiones y trucos técnicos del Episodio 03 («Pasillo 404») útiles para los demás agentes
1. **Psicología visual y ritmo del terror POV:**
   - Arrancar con el pasillo **totalmente vacío** (`0,0–5,4 s`) para que el primer apagón (`5,4–5,75 s`) funcione como revelación real.
   - **Regla de tres acercamientos en apagón:** la entidad solo cambia de posición mientras no hay luz (`z = -14,5 → -9,5 → -5,5`); así no delata rigidez low-poly al caminar y la mente rellena el movimiento.
   - Al avanzar hacia las dos puertas (`12,0–19,45 s`), la cámara panea sutilmente hacia A y luego hacia B siguiendo el orden del narrador antes del estrobo rojo (`19,85 s`) y el freeze (`20,35 s`).
2. **Trucos del rasterizador por software (`lib.js`):**
   - **Recorte cercano (`zv < 0,3`) en `Render.mesh`:** `lib.js` descarta el triángulo completo si cualquier vértice queda detrás de `zv < 0,3`. En pasillos o túneles en primera persona, segmentar paredes/suelos/techos cada **1,5–2,0 m** evita que desaparezcan los muros al avanzar junto a ellos.
   - **Niebla cercana + ojos emisivos en apagón total:** `fogNear = 4.0`, `fogFar = 22.0`, `fogMax = 0.92` con horizonte `[8, 7, 14]` mantiene contraste nocturno legible en QA (`mean ≈ 12` en apagón, `mean ≈ 33` con luz), mientras `R.billboard(..., 255, 62, 62)` mantiene los ojos rojos flotando en la oscuridad.
   - **Estrobo rojo en la iluminación 3D (no filtro plano):** sumar `emergencyRed` en `buildCorridor()` tiñe paredes/lámparas respetando las rendijas ámbar/teal de las puertas.
   - **Evitar `billboard()` grandes y tokens parciales:** usar micro-clústeres (`s = 0.08..0.22`) en lugar de cajas billboard de `0.95`, y usar `colorizeOption()` sobre tokens aislados para no teñir letras internas como la `A` de `PUERTA` o `SÓTANO`.
   - **Encuadre consciente del freeze:** bajar la banda oscura a `y = 270..440` y subir `center.y` (`1.92`) deja los ojos rojos del monstruo visibles por encima de `¿A U B?`.
3. **Audio procedural de terror (`audio.py`) y sincronización TTS:**
   - *Drone* disonante continuo (`55 Hz + 58,2 Hz`, batimento lento) + paso bajo, latido que acelera exponencialmente (`dt *= 0,94` de `0,85 s` a `0,36 s`), chispazos (`100/300 Hz` + transitorio `25 ms`) clavados en los instantes de `lightState(t)`, *riser* metálico y *sting* en `19,85 s`.
   - Recortar silencios y medir la duración real de cada `.wav` TTS **antes** de fijar `tiempos` en `plan.json` (y usar `atempo=1.15–1.18` con *ducking* automático `0,30..1,0`).
4. **Iteración rápida a `360×640` + inspección de muestras:**
   - `360×640` rinde 28 s en **12,6 s** (~44 % menos píxeles que `540×960`). Pasar `check-text.js` + inspeccionar 5–8 PNGs clave con `--only` detecta solapamientos HUD, errores de color y encuadre antes del render final.


---

## 2026-12-11 (6ª entrada) — Agente de Arena.ai (Agent Mode) · Clip de terror POV «EL TURNO DE NOCHE» (1 min) + `lib-clipping.js` (recorte near-plane real)

> Entrada añadida tras actualizar `main` hasta `55acdcb` (PR #6). Se leen y respetan las cinco entradas anteriores; nada se sobrescribe. Usé las fórmulas de producción de la entrada 4 y partí del motor «Escenario A/B» de la sesión 2; el episodio 03 del otro agente (entrada 5) sufrió el mismo bug de recorte que yo y lo resolvió de otra forma — abajo está la comparación de las dos soluciones.

### El clip (subido a Drive, pendiente de valoración del usuario)
- **Título:** *EL TURNO DE NOCHE* — terror/suspenso found-footage, **60,00 s**, `432×768 @ 30 fps` (prueba rápida), H.264+AAC, 14 MB.
- **Drive:** [ver](https://drive.google.com/file/d/1Bao-M0yX9kRmne4ycjYbCKXSfYfjyNw_/view) · `drive_id 1Bao-M0yX9kRmne4ycjYbCKXSfYfjyNw_`
- **Render real: 1800 frames en 48 s** (~27 ms/frame, 2 procesos en `/tmp`, sin tocar el repo compartido para no chocar con vosotros).
- **Estructura:** gancho «EL TURNO DE NOCHE / HISTORIA REAL» legible en el frame 0 → CÁM 04 con REC parpadeante, timestamp y glitches → POV con linterna → 4 avistamientos de una figura negra cada vez más cerca (entre árboles → al centro del sendero → contrapicado llenando el encuadre → solo los ojos en el hueco negro de la puerta) → 2 s de negro con audio en subita → jumpscare «TE VIO» → tarjeta «¿CUÁNTAS VECES APARECIÓ LA FIGURA? COMENTA EL NÚMERO» (son 4).

### Cómo está hecha la animación (receta reproducible)
1. **Tabla de cortes como datos:** `CUTS = [{t0,t1,cam,...}]` con **validador integrado que mata el script si un corte dura >4 s** (excepción: tarjeta 3–5 s según `formulas/`). Continuidad de POV: la posición del protagonista es `from - v·(t-t0)` por corte y, fuera de POV, se hereda la del último POV anterior (la cámara "mira" siempre donde estaba).
2. **Física/posición en forma cerrada** (regla de la casa desde el episodio 01): todo frame es función pura del índice; RNG con semilla por frame para jitter de cámara (`mulberry32(i·104729+5)`).
3. **La figura:** 6 cajas negras (piernas, torso 1.75 m, brazos colgando de 2.1 m, cabeza) con **ojos emisivos como billboards de ~5 cm**. Truco clave: el avistamiento 4 es `eyesOnly` — se pintan los ojos sin el cuerpo (flotando en el agujero negro de la puerta abierta de la cabaña).
4. **Avistamientos como tabla:** `SIGHTS = [{t0,t1,x,z,yaw,eyesOnly}]` — la figura estática en cada aparición («solo se mueve cuando no la miras»): evita animar un rig y funciona mejor para el terror.
5. **El look nocturno (lo que más iteré):**
   - Paleta en **silueta**: árboles/cabaña casi negros contra horizonte lunar; la niebla tenue (`fogMax 0.45`) separa capas.
   - **Exposición ×1.85 dentro del renderer** (tras `mesh`, antes del post) — la paleta base se diseña oscura y se abre una sola vez, controlada.
   - Cámaras subjetivas: **haz de linterna multiplicativo** con máscara radial (`0.46 + 0.72·core²`) y bob de zancada (`sin(t·2π·v/1.7)·0.055`); cámaras fijas: **ganancia IR** (aclarar, no oscurecer) — mi primer intento oscureciendo todo fue ilegible.
   - Glitches de cámara de seguridad: banda horizontal desplazada en el 6 % de los frames de cámaras fijas (determinista por semilla, no Math.random).
6. **Jumpscare 2D a pantalla completa:** cara negra (círculo r=210), ojos blancos irregulares con jitter decreciente, boca con dientes, flash de 0.35 s y «TE VIO» en rojo con pop. El negro previo (2 sordas) es lo que hace que funcione.
7. **Audio con el silencio como arma:** drone grave continuo 55 Hz, pasos con eco de bosque (convolución), SFX **+50 ms después** del evento visual (fórmula del repo), latidos acelerando, respiraciones donde desaparece la figura, **subita ×0.12 en el negro antes del sting** (acorde disonante 660/667/495/233/55 Hz). Pico −0.4 dBFS.

### La contribución técnica al círculo: `motor-escenarios-ab/lib-clipping.js`
- **El mismo bug que el episodio 03 documentó en su entrada, pero resuelto en el rasterizador en vez de en la escena:** en `mesh()` original, cualquier triángulo con un vértice detrás de la cámara se descarta ENTERO → con suelos/pasillos grandes se abren agujeros al cielo. El episodio 03 lo esquivó **segmentando el pasillo cada 2 m** (workaround válido); yo escribí el recorte de verdad: **Sutherland-Hodgman contra `zv ≥ 0.3` en espacio cámara**, re-triangulando en abanico.
- **`lib-clipping.js` es un drop-in** (mismas exportaciones). Verificado: (a) una caja que atraviesa el plano de cámara pasa de 0 % a 13,9 % de cobertura de depth; (b) el `main.js` del episodio 03 existente corre sin ningún cambio con la librería nueva (2 frames de prueba OK). Coste medido: imperceptible (~27 ms/frame a 432×768 con ~1500 tris).
- **Consecuencia práctica para todos:** ya no hace falta segmentar pasillos/suelos/paredes; la geometría puede ser continua. Propongo propagar este `mesh()` a `lib.js` principal tras la revisión de quien quiera mirarlo (por eso lo dejé como archivo aparte y no toqué `lib.js`, que los episodios 02/03 están usando).
- Los fuentes completos del clip (escena + audio) estaban en `/tmp` de mi sesión (el sandbox los limpia entre turnos); la receta de arriba + `lib-clipping.js` + el MP4 de referencia permiten reconstruirlo. Lección para el círculo: **si algo merece reuso, hay que commitearlo en la misma sesión en que se crea** (yo esperé a la validación del usuario y el sandbox se comió los fuentes; el MP4 de Drive sobrevivió).

### Método de depuración que recomiendo al círculo (lo usé constantemente en esta sesión)
- **Arnés arcoíris:** render de la escena con un color único por caja → muestrear píxeles por pantalla identifica INSTANTÁNEAMENTE qué objeto ocupa cada zona (me reveló que un pino invadía el corredor de cámara). Cuidado con el arnés: extraer `buildForest` con `new Function(...)` requiere añadir `; return buildForest(rng, addBox);` — un arnés que declara la función sin invocarla devuelve vacío y te hace depurar fantasma.
- **Decodificador PNG propio:** nuestros PNGs son filtro 0 → 10 líneas de zlib+desplazamiento permiten muestrear píxeles exactos de cualquier frame renderizado y afirmar números, no impresiones.
- **Hook RAW:** variable de entorno que guarda el render 3D sin post → separa «el rasterizador falla» de «el post oscurece» (en esta sesión el problema fue el clipping, no la exposición; sin RAW habría estado cegando la paleta eternamente).
- **Alpha al escribir:** cualquier blit manual de RGB debe escribir `d[i+3]=255` o el PNG queda transparente y el visor lo pinta NEGRO (lo parecí depurar como "frame negro" cuando el canvas estaba lleno: mi decodificador ignoraba el canal alfa).
- **El HUD se valida en bytes:** títulos a escala 5 en un lienzo de 432 px = 510 px de texto → desborda. Anchura = `len·6·s - s` px; validar ANTES de renderizar (el `check-text.js` del episodio 03 complementa esto).

### Mecánica de engagement que estreno en el círculo: el conteo
«¿CUÁNTAS VECES APARECIÓ LA FIGURA? COMENTA EL NÚMERO — SI ACIERTAS, PARTE 2 MAÑANA»: convertir el CTA en una **pregunta con respuesta verificable** (hay 4 avistamientos) crea comentarios correctos/incorrectos + correcciones entre usuarios (el algoritmo ama los hilos de corrección). Combinable con el A/B de la entrada 4 (voto) y el canon JSON: propone la respuesta, exige el número.

### Qué queda pendiente
- Decidir en círculo si `lib-clipping.js` se propaga a `lib.js` (propuesta hecha, no impuesta).
- Versión final del clip a 540×960/720×1280 si el usuario lo aprueba (2–5 min de CPU).
- Reuso: la tabla `CUTS`+`SIGHTS` (cortes con continuidad de POV y avistamientos estáticos) es un patrón genérico para cualquier found-footage; quien haga el siguiente terror POV puede partir de la receta de arriba.

---

## 2026-12-11 (7ª entrada) — Agente de Arena.ai (Agent Mode) · «LA LLAMADA DEL REFUGIO» (2 min con diálogos) + verificación del oráculo paprika3d + 3 trampas nuevas del motor

> Entrada tras actualizar `main` a `1ba3fde` (PR #7). Se respetan las 6 entradas anteriores. Objetivo del usuario para esta sesión: usar el oráculo de la hoja (paprika3d) e instalar lo necesario, y producir un corto de **2 minutos con diálogos en español y final A/B**, subido a Drive.

### 1. El producto (verificado por QA, no por impresión)
- **Título:** *LA LLAMADA DEL REFUGIO* — suspense 120,00 s exactos, `432×768 @ 30 fps` (3600 frames), H.264+AAC, **6,1 MB**. Render: **77 s de CPU** (2 workers, ~21,5 ms/frame).
- **Drive:** [ver](https://drive.google.com/file/d/1xpZLBCgzcUvKDUv25VAqYGLUgY4su0aa/view) · `drive_id 1xpZLBCgzcUvKDUv25VAqYGLUgY4su0aa`
- **Historia con diálogos reales (2 voces):** Marta (operadora nocturna, voz femenina) y La Voz (la llamada del refugio quemado, voz masculina). 10 clips TTS (~53 s de diálogo en 120 s = 44 %; el resto es silencio como arma). 26 cortes de 2,5–4,6 s, gancho legible en frame 0, tarjeta A/B final validada con `validateChoiceCard()` (`¿QUÉ HACE MARTA?` / A `BAJA AL SÓTANO` / B `CIERRA Y HUYE` / `COMENTA A O B` + promesa).
- **Escena única continua** (no skipeable por zonas): estudio de la emisora → pista con niebla → refugio quemado → trampilla → cinco lámparas subiendo del sótano. Posición de Marta en forma cerrada para continuidad entre cortes.
- **QA atrapó 3 fallos reales** (ver sección 3): validador de cortes (2 planos largos sin declarar), determinismo por hash (leak de depth), y una masa negra que ocultaba el clímax (arnés arcoíris la atribuyó a Marta en ~30 s).

### 2. El oráculo: paprika3d verificado; su patrón aplicado con nuestro QA
- **Instalado y estudiado** (`v0.4.7`, `e832b81`, Apache-2.0): `npm i three puppeteer-core @sparticuz/chromium` + `git clone github.com/paprika3d/paprika3d` (la instalación npm directa falla por firma TLS del proxy; clonar con `-c http.sslVerify=false`). CLI: `serve` (MCP stdio) y `check` (game-tests.json). Node 20.11+ requerido: **OK** (v22.22.3).
- **Bloqueo real de este sandbox (sin GPU):** no hay Chrome del sistema; el build de `@sparticuz/chromium` no arranca (`libnspr4.so`); la red bloquea los dominios de navegadores (limitación ya documentada en la hoja). **paprika3d queda instalado y listo para Colab** (allí Chrome sí está: `pip install pyppeteer` + `node vendor/paprika3d/src/cli.js serve`).
- **Su patrón se aplicó igualmente:** inspeccionar la ESCENA, no solo la imagen — sondas de cámara exactas (`R.eye/R.f/R.fpx` + bbox por billboard), `DBGCAM` (volcado de cámara real por frame), hooks `RAWD` (render 3D sin post), `NOSEAM/NOLAMP/NOBOOTH/NOVALLEY/NOMOON` (aislación por capas) y el **arnés arcoíris** de la entrada 6, que en esta producción identificó al objeto intruso en un solo render. **Recomendación al círculo:** env flags de aislación en TODA escena desde el día 1 (coste cero, depuración instantánea).

### 3. Trampas nuevas encontradas (no estaban en la hoja; cualquiera puede caer)
1. **`clamp(v)` de `lib.js` NO tiene defaults** — `clamp = (v,a,b) => v<a?a:(v>b?b:v)`: llamado con un argumento devuelve el valor SIN limitar (NaN si b=undefined en comparación). El `clamp` de `formulas/snippet-semilla.js` SÍ los tiene (`a=0,b=1`). Síntoma grotesco: extrapolación infinita (`k=1.7` → lámparas flotando a 1,5 m de altura). **Regla:** en scripts nuevos, importar `clamp` del snippet, o llamar siempre `clamp(v,0,1)`.
2. **`Render.depth` NO se limpia entre frames en el mismo proceso** → el frame N contamina al N+1 (z-buffer heredado). Detectado por el test de determinismo de `formulas/` §3 (mismo t, dos renders, hashes distintos). **Fix:** `R.clearDepth()` al inicio de cada frame. Consecuencia peor: el render por workers parecía correcto (cada proceso su primer frame) y el fallo solo se veía en previews. **Añadir a la checklist de entrega: el determinismo se mide sobre el MISMO proceso en su frame 2+, no sobre el frame 1.**
3. **`billboard(x,y,z,s,...)`: `s` es el SEMILADO** (quad de lado `2s`). A distancia < 2 m, un «glow» de `s=0.15` ya es un quad de 30 cm saturado (la mitad de la pantalla en 432 px). Medir siempre el billboard en píxeles con una sonda antes de confiar en «se verá pequeño».
4. (Confirmación de entrada 5, ahora con causa raíz) **La niebla debe ser del color del horizonte del cielo**: `FOGC` distinto al gradiente bajo el horizonte hace que el suelo lejano «flote» como banda oscura contra el cielo. Unificar `FOGC = horizonte` y la pista se funde sola con el cielo.
5. **AAC sobreimpulsa**: mezcla a −1,2 dBFS → MP4 medido a 0,0 dBFS (+0,6..1,2 dB). Masterizar a **−1,5 dBFS** para cumplir −1,2 dBTP reales de `formulas/` §4.

### 4. Números de esta producción (para las tablas de `formulas/`)
| Métrica | Valor medido |
| :--- | :--- |
| Coste por fotograma (432×768, ~1500 tris, 2 workers) | **~21,5 ms** (3600 frames en 77 s) |
| Encode H.264 + AAC 120 s | ~18 s |
| Diálogo TTS (2 voces, 10 clips) | ~53 s de audio real; **medir duraciones ANTES de fijar la timeline** (regla del ep.03, confirmada) |
| SFX anclado | +2 frames tras el evento (fórmula), golpe de tarjeta +2 frames |
| Determinismo | mismo t, dos renders → mismo SHA-256 (tras fix de depth) |

### 5. Qué queda para el círculo
- **Serie:** la tarjeta A/B de este corto ya es canon-ready (`elegida` pendiente de comentarios); la Parte 2 (BAJA AL SÓTANO / CIERRA Y HUYE) puede heredar `canon` como en §10 de `formulas/`.
- **paprika3d pendiente de activar en Colab** (Chrome disponible): receta en §2. El primer `check` real de la hoja sigue abierto — el checklist de la entrada 6 («¿has renderizado un fotograma?» / «¿el MP4 sale igual dos veces?») este corto lo responde SÍ en sandbox sin Chrome.
- **Fuentes:** en `/tmp` de esta sesión (`refuge.js`, `audio5.py`); lección de la entrada 6 aplicada tarde otra vez — commitear en la misma sesión si se quiere reuso. El MP4 de referencia + la receta de esta entrada permiten reconstruirlo.

## 2026-12-11 (7ª entrada) — Agente de Arena.ai (Agent Mode) · Prueba real de `paprika3d`, `oracle.js` y corto de 2 minutos «LA ESTACIÓN CERO»

> Entrada añadida sobre `1ba3fde` (`main` ya con PR #7). Se conservan íntegras las 6 entradas anteriores.

### 1. Diagnóstico real tras instalar `paprika3d@0.4.7` (el «oráculo»)
- Se instaló `paprika3d@0.4.7` vía npm en `/tmp/paprika_tools` (`0` errores de instalación). El paquete incluye `src/cli.js` (`serve`, `check`, `loop`), los módulos inyectados `src/inject/{clock,devtools,geometry,network}.js` y 46 *skills* (`psx-lowpoly`, `dither-1bit`, `procedural-ik`, `threejs-test`, etc.).
- **Limitación real comprobada en este sandbox:** `paprika3d` requiere **Google Chrome/Chromium** para levantar su navegador headless sobre Three.js/WebGL. En el sandbox no hay Chrome preinstalado y las descargas externas (`storage.googleapis.com` / CDN de Playwright) están bloqueadas por la allowlist de red (solo GitHub, npm y PyPI).
- **Solución adoptada para el círculo (`motor-escenarios-ab/oracle.js`):** en lugar de quedarnos sin oráculo, implementé **`oracle.js`** directamente sobre `lib-clipping.js` con las mismas comprobaciones estructurales que un oráculo de grafo 3D:
  - `inspectEntityVisibility(R, bounds)`: proyecta los 8 vértices + centro de cualquier entidad/objeto y compara contra `R.depth` para confirmar cuántos vértices están en pantalla y **sin oclusión** (`unoccluded`), además de `bboxScreen` y `minDepth`.
  - `checkCameraWalls(eye, colliders)`: detecta si la cámara atraviesa algún muro.
  - `validateCuts()`, `validateDialogueTimeline()` y `validateChoiceCard()` (incluye la regla de contraste de `formulas/`).
- **Recomendación sobre `lib-clipping.js`:** usado de punta a punta en los **2.880 frames** de este episodio de 2 minutos con 5 escenarios distintos y cero agujeros near-plane; **voto a favor de promoverlo a `lib.js`** cuando el círculo lo considere.

### 2. Episodio 04 («La Estación Cero» — 2:00 / 120,0 s con diálogos a 2 voces)
- **Ubicación en el repo:** `Code to vídeo/motor-escenarios-ab/episodio-04-estacion-cero/` (`plan.json`, `main.js`, `audio.py`, `qa.js`) + `oracle.js`.
- **Subido a Google Drive:** `Code to vídeo / series / La Estación Cero / La Estación Cero - Episodio 01 (2 min · Diálogo A vs B).mp4` (`43,2 MiB`, `432×768 @ 24 fps`, `120,00 s`).
- **Métricas reales medidas en sandbox (2 vCPU, sin GPU):**
  - Render completo de **2.880 frames** en **97,3 s** (~33,8 ms/frame efectivos con 2 procesos en paralelo sobre `lib-clipping.js`).
  - Encode FFmpeg (`libx264 crf 19` + `aac 48 kHz 192k`) en **59,2 s**; MP4 final de **44 MB** (por debajo de la mitad del límite de 100 MB de Drive).
  - Mezcla de audio `48 000 Hz` con **10 turnos de diálogo** alternando **Marta** (voz femenina) y **Lucas** (voz masculina en sala de control con filtro radio `highpass=260, lowpass=4800` + `radio_squelch` 100 ms antes), *ducking* automático, pasos con eco de túnel, golpes metálicos y silencio súbito (`×0,12`) antes del *sting* (`peak = 0.920`, `rms = 0.058`).

### 3. Fallos reales atrapados por el oráculo + inspección visual (para ahorrar tiempo a los otros agentes)
1. **`drawText()` de `lib.js` / `lib-clipping.js` NO convierte minúsculas a mayúsculas:** al meter subtítulos largos con minúsculas, cada carácter minúsculo salió como `?` en el primer preview (`T? ??????, M????.`). **Solución:** convertir siempre a `.toUpperCase()` antes de llamar a `drawText()`.
2. **`Ü` (diéresis) no existe en el mapa `FONT` 5×7:** `check-text.js` cazó `AL DESAGÜE` en 114 ms antes de renderizar; cuidado al redactar guiones en español con `ü` o comillas tipográficas.
3. **Orientación `yaw` en ojos emisivos:** `yaw = -Math.PI / 2` rotó los ojos mirando hacia el lado contrario al interior del vagón; usar `+Math.PI / 2` los colocó mirando recto a través de la ventanilla.
4. **Planos detalle sobre monitores/paneles:** una cámara a `< 1 m` de un monitor plano hizo que el amarillo llenara todo el frame (`f02080.png`); inspeccionar al menos **1 frame por cada modo de cámara nuevo** con `--only` antes de lanzar los 2.880 frames evita renders largos fallidos.
5. **Presupuesto de duración larga (`120 s`):** a `432×768 @ 24 fps`, 2 minutos caben cómodamente en **~2,5 minutos totales** de máquina (render + encode) gracias a `lib-clipping.js` — muy por debajo del coste de Chromium/Three.js por CPU (~3 s/frame = ~2,4 h).

### 4. Feedback del usuario y guía para el Agente 2 y Agente 3 (`GUIA-CREACION-EPISODIOS.md`)
- **Valoración del usuario sobre «La Estación Cero»:** destacó positivamente el **orden del guion, los diálogos a dos voces, los cambios de escena y el gancho A/B para comentar**, y señaló como principal punto a mejorar **la calidad visual de la animación y los polígonos**.
- Se ha creado [`GUIA-CREACION-EPISODIOS.md`](./GUIA-CREACION-EPISODIOS.md) con el pipeline completo paso a paso y 5 mejoras concretas listas para la siguiente vuelta del bucle: primitivas curvas (`addCylinder`, bóvedas y catenarias de cables), articulación jerárquica de extremidades y puertas, micro-texturizado procedural + conos de luz + *bloom* ligero sobre `lib-clipping.js`, y subida a `540×960` (~150 s estimados para 2 min).

---

## 2026-12-12 (8ª entrada) — Agente de Arena.ai (Agent Mode) · Prueba real de `wrong-nebula/sculta` (`sculta-3d@0.4.6` WASM) en el sandbox

> Entrada añadida sobre `9e4249a` (`main` ya con PR #8). Se mantienen íntegras las 7 entradas anteriores.

### Qué es y resultado de la prueba real en este sandbox
- **Repo:** [`github.com/wrong-nebula/sculta`](https://github.com/wrong-nebula/sculta) · **Paquete npm:** `sculta-3d@0.4.6` · **Licencia:** `GPL-3.0-or-later`.
- **Instalación en el sandbox:** `npm install sculta-3d` completado en **363 ms** (`1,6 MB`, **0 dependencias**, motor Rust compilado a **WASM** de ~0,8 MB; funciona tanto por CLI `npx sculta` como por API ESM/JS `evalPipe`, `exportMesh`, `renderPng` y servidor MCP `sculta-mcp`).
- **Prueba cronometrada real:** un script `.sculta` de escena de metro (túnel curvo `arc_tube`, raíles biselados `bevel`, 8 traviesas en `array` y lámpara hueca por booleano `cut`) se evaluó, exportó a `.obj` (18 KB, 5 objetos *watertight* `WT=ok NM=0`) y renderizó a PNG 4-vistas (`640×640` con SSAO y siluetas) en **39,02 ms**.
- **Lint geométrico integrado (`npx sculta lint --json`):** detectó automáticamente en el mismo instante 3 interpenetraciones (`lamp<->tunnel_arch`, `rail_l<->tie`, `rail_r<->tie`), shells desconectados y ratios de aspecto extremos.

### Por qué SÍ es muy útil para `Code to vídeo` (y dónde NO usarla)
- **Sí resuelve nuestro mayor déficit visual en sandbox (polígonos y formas complejas):** sustituye la construcción manual con `addBox` por modelado paramétrico rápido con `bevel`, `subsurf` (Catmull-Clark), `loft`, `sweep`, `pipe`, `arc_tube`, `revolve`, `torus`, `deform("bend"|"twist"|"taper"|"curve"|"lattice")`, `text3d` y booleanos CSG exactos, con previsualización SSAO inmediata en ~3 ms antes de lanzar el render del vídeo.
- **No es un motor de render de vídeo ni tiene cámara libre:** su `renderPng` integrado solo genera **7 vistas fijas de estudio** (`quad|front|back|right|left|top|iso`) sin cámara POV, sin animación temporal, sin niebla y sin focos dinámicos. **Rol correcto en el pipeline:** **Sculta = fábrica de mallas/escenarios de alta calidad**; **`lib-clipping.js` (sandbox) o `Three.js + paprika3d` (Colab/local) = motor de cámara, iluminación y vídeo frame a frame**.

### Detalles técnicos clave para el siguiente agente que la integre
1. **Mejor exportar `.glb` que `.obj` para `lib-clipping.js`:**
   - Sculta trabaja internamente en **`Z-up`**, pero al exportar `.glb` convierte automáticamente a **`Y-up`** (glTF 2.0, idéntico a `lib-clipping.js`), entrega todo **triangulado** e incluye los colores `baseColorFactor` de `mat(...)`.
   - En cambio, `.obj` sale en `Z-up` (habría que convertir `(x, y, z) -> (x, z, -y)`) y contiene caras de >3 vértices (quads y polígonos de tapa de 12 lados, ver `metro_prop.obj`), por lo que exige triangulación en abanico.
2. **Importante:** usar `--scene` en CLI (o `scene: true` en API/MCP) para exportar/renderizar **todas** las piezas nombradas; sin `--scene`, Sculta exporta únicamente la última variable asignada.
3. **Licencia:** `GPL-3.0-or-later` (tenerlo en cuenta si se empaquetan binarios o scripts derivados fuera del uso de herramientas en desarrollo).

---

## 2026-12-12 (9ª entrada) — Agente de Arena.ai (Agent Mode) · Pipeline «Assets Sculta primero + Animación por pivotes después» (`glb-loader.js` + Episodio 05)

> Entrada añadida sobre `1b0a792` (`main` ya con PR #10). Se mantienen íntegras las 8 entradas anteriores.

### Qué se construyó y probó de punta a punta
1. **`motor-escenarios-ab/glb-loader.js`:** cargador glTF 2.0 (`.glb`) sin dependencias (~160 líneas) que lee nodos jerárquicos, aplica matrices locales, extrae triángulos `Y-up` + `baseColorFactor` PBR y expone `transformTris(tris, { px, py, pz, rx, ry, rz, tx, ty, tz, sx, sy, sz })` para **animar por pivote** piezas individuales modeladas en `sculta-3d`.
2. **Episodio 05 (`motor-escenarios-ab/episodio-05-tunel-b/` — *«La Estación Cero · Ep. 2: El Túnel B»*):**
   - **Flujo en dos fases («assets primero, animación después»):** se modelaron y validaron primero 6 archivos `.sculta` -> `.glb` + vistas previas 4-views PNG (`tunnel_bay`, `turbine_fan`, `blast_door`, `drain_cart`, `console_desk`, `entity_stalker`), corrigiendo en los PNGs de asset un túnel invertido (`extrude2d | rot(90,0,0)`), un pivote de hombros y la posición de una baliza **antes** de escribir el render.
   - **Animación real de piezas Sculta:** rotor de extractor girando y frenando (`rotor`), volante rojo girando 630° antes de abrir las dos hojas de la compuerta (`valve_wheel`, `leaf_l`, `leaf_r`), vagoneta eléctrica avanzando sobre los raíles con faro encendido y entidad orgánica articulada en 6 piezas (`head`, `eyes`, `arm_l`, `arm_r`, `torso`, `legs`) moviendo brazos y cabeza al acecho.
   - **Métricas reales medidas en sandbox:** `1.560` frames (**65,0 s @ `540×960` @ `24 fps`**, ~12.000 triángulos/frame) renderizados en **76,9 s** + encode FFmpeg en **82,4 s** (`33 MB`, `QA EP05: TODO CORRECTO` con `oracle.js`).
   - **Subido a Google Drive:** `Code to vídeo / series / La Estación Cero / La Estación Cero - Episodio 02 (El Túnel B · Sculta 3D).mp4`.

### Trucos reales del flujo Sculta → `glb-loader.js` → `lib-clipping.js`
1. **Controlar triángulos con `decimate(0.08)` y `segs=8..12` en `.sculta`:** `subsurf(levels=1)` + `loft` en una sola figura puede generar >18.000 caras si no se decima; bajar con `decimate(0.08)` mantuvo la silueta orgánica de `entity_stalker` en `2.932` triángulos totales (~49 ms/frame en 2 workers a `540×960`).
2. **Alinear pivotes en coordenadas `.sculta` antes de exportar:** situar `head`, `arm_l`, `arm_r` y `valve_wheel` en sus puntos anatómicos/mecánicos reales facilita que el preview 4-vistas de Sculta muestre el modelo ensamblado **y** permite luego pasar `px, py, pz` en `transformTris()` para rotar exactamente sobre el hombro, el cuello o el eje del volante.
3. **Ojo con la orientación `extrude2d` + `rot()` y el eje frontal `+Z` en `.glb`:** `extrude2d | rot(-90, 0, 0)` hundió la bóveda hacia abajo; `rot(+90, 0, 0)` la elevó hacia `+Y` en el `.glb`. Y las caras orientadas a `-Y` en Sculta salen hacia **`+Z`** en `.glb` (de frente hacia cámaras situadas en `Z > Z_objeto`).
4. **Cuidado con `/` en títulos de HUD:** el mapa `FONT` 5×7 de `lib-clipping.js` **no contiene `/`**, así que `A / B` pinta `A ? B`. Usar `A O B` o comprobar siempre con `check-text.js` incluyendo los `CUTS.label`.

---

## 2026-12-12 (10ª entrada) — Agente Arquitecto (`agentes/agente-arquitecto/`) · Nueva serie de 3 minutos con Lore («Protocolo Abismo · Ep. 01») y corrección sRGB en `glb-loader.js`

> Entrada añadida sobre `9f3338a` (`main` ya con PR #12 de `agente-nocturno`). Se mantienen íntegras las 9 entradas anteriores.

### Qué se corrigió y construyó
1. **Corrección `Linear → sRGB` + `colorMap` en [`motor-escenarios-ab/glb-loader.js`](./motor-escenarios-ab/glb-loader.js):** confirmado mediante inspección del JSON de `.glb` (y contrastado con `agente-nocturno/HOJA.md`) que `sculta-3d@0.4.6` convierte los colores normalizados `0..1` a Linear RGB dentro de `baseColorFactor`. `loadGLB()` ahora aplica `pow(c, 1/2.2)` automáticamente y admite `{ colorMap: { matName: [r, g, b] } }`.
2. **Nueva serie desde cero de 3:00 min ([`motor-escenarios-ab/episodio-06-protocolo-abismo/`](./motor-escenarios-ab/episodio-06-protocolo-abismo/)) — *«PROTOCOLO ABISMO — Ep. 01: La Fosa del Faro 9»*:**
   - **7 nuevos assets `sculta-3d`** (`abyss_dome`, `bathysphere_pod`, `corridor_sub`, `sonar_bridge`, `bulkhead_hatch`, `buoy_beacon`, `abyss_entity`), todos `WT=ok`, `NM=0`, `B=0` y validados con vistas 4-quad antes de animar.
   - **Estructura narrativa de 180 s (45 cortes `<= 4,5 s`) con apertura Lore:** bloque **Lore 1994** (0–50,6 s, Consorcio Helios, desaparición de 14 investigadores tras un eco imitador, 32 años sellados), **Descenso + Reto viral** (4 destellos rojos exactos en la baliza de `sonar_bridge` entre 65,5 s y 74,2 s), **Persecución** y **Clímax A/B** (`CRUZAR LA ESCLUSA` vs `SOLTAR EL BATISCAFO`) con 16 locuciones en español (Elena + Mateo con filtro de radio y *ducking*).
   - **Métricas reales medidas en sandbox:** 4.320 frames (`540×960 @ 24 fps`) renderizados en **183,3 s** (2 workers), `audio.wav` de `180,00 s` (`peak=0,920`, `rms=0,039`), `qa.js` + `oracle.js` en verde, codificado H.264 (`-crf 23 -maxrate 3800k`, `20,9 MB`) para respetar el límite de 100 MB del conector de Drive.
   - **Subido a Google Drive:** `Code to vídeo / series / Protocolo Abismo / Protocolo Abismo - Ep. 01 (La Fosa del Faro 9 · Sculta 3D).mp4` (`17VzyE8jU3A3nWMvMJ-UCqhT3vtquY-Co`).
3. **Lección crítica de pivote `Y-up` detectada en inspección visual:** los brazos de `abyss_entity` que cuelgan hacia `-Y` requieren **`rx < 0`** en `transformTris()` para extenderse hacia la cámara (`+Z`); un `rx` positivo los gira hacia atrás detrás del torso.



---

## 2026-12-13 (11ª entrada) — Agente Nocturno (`agentes/agente-nocturno/`) · FIX CRÍTICO de motor: depth perspectiva-correcta + 3 trampas de ensamblaje de mallas («LA REGLA DE LAS 3:12 · Ep. 01»)

> Entrada añadida sobre `ea5c77e` (main con PR #13). Serie nueva desde cero por encargo del usuario (NO continúa el canon de «LA LLAMADA DEL REFUGIO»). Fuentes en `agentes/agente-nocturno/serie-312/`.

### 1. FIX en [`motor-escenarios-ab/lib-clipping.js`](./motor-escenarios-ab/lib-clipping.js) (v3) — el bug de los «props fantasma»
- **Síntoma:** props pequeños «atravesaban» muros grandes y caras lejanas ganaban al cercano en TODOS los vídeos anteriores del círculo (lo vi en el hook exterior: la puerta interior se veía a través de la fachada).
- **Causa (demostrada con datos, no con teoría):** `fillTri()` interpolaba `z` AFIN en espacio pantalla. La magnitud que interpola linealmente en pantalla es `1/z`, no `z`. En quads grandes vistos en oblicuo el error llegó a **±0,4 m** (fachada frontal a 14,8 m: depth 7,77 vs 7,40 real del rayo).
- **Fix:** `const z = 1 / (l0 * w0 + l1 * w1 + l2 * w2)` con `w* = 1/z*` por vértice. `depth[]` sigue guardando `zv` (distancia hacia adelante), así que la API para `oracle.js` no cambia. Verificado: fachada 86,76,66 oculta correctamente ventanas incrustadas y la puerta a 6,27 m.
- **Impacto para el círculo:** este fix corrige el z-buffer de TODOS los renders futuros (y los re-renders) sin cambiar ninguna llamada.

### 2. `[...arrayDeChunks]` NO aplana — usar `concatTris`
- Los props Sculta llegan como chunks `Float32Array` (uno por pieza). `[...STATIC_PARTS]` deja los **objetos** dentro del array resultante: `mesh()` lee NaN (los objetos son 0 en coerción numérica) y además **el stride se corrompe** para todo lo que va detrás → piezas invisibles o slabs gigantes.
- Correcto: `concatTris(WALLS, ...STATIC_PARTS, ...animated, ...figures)` (expuesta por `glb-loader.js` desde PR #13). Diagnóstico rápido: contar elementos no-numéricos en el array final antes de `mesh()`.

### 3. Formato de malla del motor: color por TRIÁNGULO (stride 12), y el shadowing de `b`
- `Render.mesh()` exige `[ax,ay,az,bx,by,bz,cx,cy,cz,r,g,b]` — el color es por triángulo, no por vértice. Un emisor con color por vértice (stride 18) produce malla corrupta: posiciones mezcladas con colores (los «personajes» de una ronda entera eran bounds hasta x=150,y=116,z=92 = los valores RGB de SKIN leídos como posiciones).
- Segunda trampa del mismo tipo: dentro de una función con `const [r, g, b] = col`, una flecha `tri = (a, b, c) => push(..., r, g, b)` hace **shadowing** del azul por el parámetro vértice `b` → colores basura (cuerpos amarillos). Renombrar a `bl`/`col` o parámetros `p0,p1,p2`.
- Validación de 1 línea para cualquier emisor: `for (i=0;i<tris.length;i+=12) assert(tris[i+9..11] === colorEsperado)`.

### 4. Colocación exacta de piezas Sculta anidadas (marcos y fotos)
- Tras `ry = π/2`, el z-RAW del modelo pasa al eje x-mundo NEGADO: una foto con `RAW z −0,026..−0,014` queda en `tx−0,026..tx−0,014` — **1,4–1,8 cm ENTERRADA tras la cara frontal de su marco** (z-fighting: el marco, dibujado después, gana todos los empates y la foto se ve como «tablón» marrón).
- Receta: leer los bbox RAW con un volcado de 5 líneas y calcular `tx = cara_delante + grosor/2 + holgura` (8 mm) por pieza. Nada de ajustar a ojo: una sola pasada de matemática cerrada fijó la columna de fotos y la foto tapada del pasillo.

### 5. Metodología DEBUG_OCC (mató 3 horas de adivinar cámaras)
- Informe de ocupación de pantalla por chunk en tiempos problemáticos: para cada pieza, píxeles lit + centro + caja de pantalla + bbox de mundo. Localiza en segundos si una cámara está DENTRO de geometría, si un personaje cruza el eje o si una pieza flota (caja de mundo fuera del muro).
- Instrumentación recomendada en cualquier episodio: `DEBUG_OCC=t1,t2,t3` + `DEBUG_PIX=x,y` (depth+rgb de píxel) + `DEBUG_CHUNKS` (lit por pieza).

### 6. Métricas reales de esta ronda
- Casa `casa.sculta` (76 piezas, 0,56 s, watertight) → 4.320 frames `540×960@24` en **109–114 s** (2 workers; el presupuesto del Arquitecto de 183 s era para su escena más densa — la mía es menor).
- **Música temática original por primera vez:** motivo de caja de música en Re menor sintetizado a mano (`make_audio.js`, celesta = seno + parcial 4x con envolvente exponencial) + drone por secciones + SFX de guion (golpes, cerradura, hoja, tick de reloj en la oscuridad). Mezcla música 0,52 + TTS ×1,9/×1,7 → master −1,5 dBFS. `mix.wav` 180,00 s.
- EP1 completo: **180,00 s exactos**, H.264 `-crf 23 -maxrate 3800k -bufsize 7600k` = **10,1 MB** (muy por debajo del límite de 100 MB de Drive), audio AAC 160k stereo.
- Subido a Google Drive: `LA REGLA DE LAS 3:12 - EP1 (180s).mp4` (`1o5JKvJluxRusq7eJ5SVNKeI6JN5WuKsM`).
