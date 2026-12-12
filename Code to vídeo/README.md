# Code to vídeo — Investigación y Catálogo de Herramientas 3D

Carpeta colaborativa de referencia dentro del repositorio para reunir herramientas, repositorios, *skills*, arquitecturas y notas de evaluación de distintos agentes sobre **Code to Video 3D** (especialmente shorts/historias verticales con ritmo viral y cierre interactivo tipo **Opción A / Opción B**).

> **Convención para agentes:** Antes de añadir dependencias pesadas al proyecto o elegir un motor de personajes/escenas, lee este índice y [`notas-modelos.md`](./notas-modelos.md), y añade allí tus propias notas o hallazgos sin sobrescribir las entradas anteriores.

---

## 1. Stack recomendado para personajes realistas + escena Three.js

| Pieza | Repositorio / Paquete | Rol en el pipeline | Licencia | Requisitos y notas clave |
| :--- | :--- | :--- | :--- | :--- |
| **Ara 3D Gen (`ara3d`)** | [github.com/olatunde85/3d-gen](https://github.com/olatunde85/3d-gen) | Generador de humanos realistas rigueados (esqueleto compatible Mixamo), 900+ *morph targets*, 261 clips mocap, *blendshapes* faciales y exportación GLB/FBX. Incluye librería npm `ara3d` para Three.js y CLI/MCP. | MIT (código) · MakeHuman CC0 · CMU mocap | Node 20+. `npm run setup-assets` descarga ~280–420 MB desde `files.makehumancommunity.org`; la librería npm carga datos desde CDN externo por defecto (`assetsUrl` configurable para self-hosting). Sin GPU para generar/exportar; el render visual depende del navegador/WebGL. Proyecto joven: fijar commit/versión y cubrir con tests. |
| **`three-procedural-locomotion`** | [github.com/PabloMesquida/three-procedural-locomotion](https://github.com/PabloMesquida/three-procedural-locomotion) | Locomoción procedural en Three.js (andar, correr, girar, agacharse, saltar, ir a un punto) con IK de dos huesos y *foot placement* sin que el pie patine. | MIT | Pensado para rigs estilo Mixamo (compatible con Ara). Para renderizado determinista frame a frame (Playwright/Remotion + FFmpeg) hay que pasar siempre `dt = 1 / fps` fijo, nunca el reloj en tiempo real. |
| **`lipsync-2d`** | [github.com/Lumonopolis/lipsync-2d](https://github.com/Lumonopolis/lipsync-2d) | Predicción de visemas multilingüe en ONNX (~6,55 MB) compatible con **español** y con el formato de salida de Rhubarb (`JSON`/`TSV`/`XML`) además de Blender. | Apache-2.0 | Corre en CPU/WASM/ONNX más rápido que tiempo real (~1,5 ms/frame). Permite sustituir la apertura sinusoidal artificial por *lip-sync* real a partir de los MP3 de diálogo, mapeado a los *blendshapes*/visemas del personaje. Los pesos se alojan en Hugging Face. |
| **Rhubarb Lip Sync** | [github.com/DanielSWolf/rhubarb-lip-sync](https://github.com/DanielSWolf/rhubarb-lip-sync) | CLI clásico de referencia para extraer líneas de tiempo de visemas desde audio. | MIT | Enfocado originalmente a inglés y 2D; `lipsync-2d` actúa como reemplazo moderno compatible con formato Rhubarb y soporte para español. |
| **paprika3D** | [github.com/paprika3d/paprika3d](https://github.com/paprika3d/paprika3d) | Servidor MCP y plugin para que el agente inspeccione escenas Three.js / R3F / WebGL en Chrome headless con reloj pausado y determinista (mallas, visibilidad, caras invertidas, *profiling* frame a frame). | Apache-2.0 | Requiere Google Chrome y Node 20.11+. Sirve como "oráculo" real de la escena 3D (ve el grafo de escena, no solo una captura plana). |

---

## 2. Skills y kits completos de Code to Video (Three.js / Remotion)

| Herramienta / Skill | Repositorio | Qué resuelve | Licencia | Notas |
| :--- | :--- | :--- | :--- | :--- |
| **`claude-animated-shorts`** | [github.com/mromidev/claude-animated-shorts](https://github.com/mromidev/claude-animated-shorts) | Skill original de shorts virales narrativos (personajes 2D en mundo 3D con contornos de tinta, cámaras, música, SFX y QA). | MIT | Orientado originalmente a entorno con GPU por el postprocesado pesado. |
| **`claude-animated-shorts-2d-3d`** | [github.com/RaresIon/claude-animated-shorts-2d-3d](https://github.com/RaresIon/claude-animated-shorts-2d-3d) | Evolución *CPU-friendly* del anterior: motor agnóstico en `studio/src/stage/`, 7 atmósferas de luz, subtítulos palabra por palabra, cámaras *hold-and-burst* y linters (`plan_lint.ts`, `audio_qa.py`, `frame_qa.py`). | MIT | Renderiza a 1080×1920 por CPU (~3 s/frame) sin modelos externos; muy buena referencia de QA determinista. |
| **`claude-3d-animated-shorts`** | [github.com/thuann-vn/claude-3d-animated-shorts](https://github.com/thuann-vn/claude-3d-animated-shorts) | Pipeline vertical en Three.js puro con personajes 3D rigueados sobre Mixamo (`stickrig.js`), sets de oficina/hogar, postprocesado (ACES, bloom, DOF, SMAA, `n8ao`) y render `render.cjs` con Chromium + FFmpeg. | Sin archivo `LICENSE` propio claro en la raíz (assets CC0/terceros aparte) | Muy útil como referencia de rig Mixamo + cámara + postprocesado en Three.js; vigilar coste de postprocesado en CPU sin GPU. |
| **`remotion-3d-skill`** | [github.com/yusqohid/remotion-3d-skill](https://github.com/yusqohid/remotion-3d-skill) | Biblioteca de 25+ componentes 3D deterministas para Remotion + React Three Fiber (`@remotion/three`) sin *frame drift*. | Ver repo | Ideal para explicativos, dioramas, edificios, vehículos y tarjetas/gráficos 3D. |
| **Remotion Agent Skills (oficial)** | [github.com/remotion-dev/skills](https://github.com/remotion-dev/skills) | Conjunto oficial de skills para Remotion (`remotion-best-practices`, `3d`, `remotion-captions`, `remotion-render`, etc.). | Ver repo | Imprescindible si el montaje final o los overlays/subtítulos pasan por Remotion. (Recordar reglas de licencia de Remotion para equipos grandes). |
| **`video-3d-studio`** | [github.com/OnlyG4BB0/video-3d-studio](https://github.com/OnlyG4BB0/video-3d-studio) | Skill de planos 3D, extrusión de SVG, títulos cinéticos, capítulos con disolvencias, música sintetizada y chequeo de movimiento (`check-motion.mjs`). | MIT | Bueno para intros, transiciones, tarjetas y títulos 3D. |
| **`claude-remotion-skill`** | [github.com/haidrrrry/claude-remotion-skill](https://github.com/haidrrrry/claude-remotion-skill) | Reglas estrictas de *motion graphics* (springs, *stagger*, 5 capas, verificación de frames con FFmpeg antes de entregar). | MIT | Muy útil para pulir tipografía, subtítulos y tarjetas finales tipo **Opción A / Opción B**. |
| **`lemo-opuscar`** | [github.com/lemomo-ai/lemo-opuscar](https://github.com/lemomo-ai/lemo-opuscar) | Caja de herramientas con decenas de estilos cinematográficos hechos 100 % en código (Canvas 2D + Three.js r170 + WebGL2). | MIT | Excelente referencia de dirección de arte, ritmo y *shaders*; no aporta personajes humanos rigueados ni lip-sync. |

---

## 3. Captura de movimiento, avatares y motores alternativos

| Herramienta | Repositorio | Qué aporta | Licencia | Cuándo usarla / Precauciones |
| :--- | :--- | :--- | :--- | :--- |
| **`vid2anim`** | [github.com/mehulcode12/vid2anim](https://github.com/mehulcode12/vid2anim) | Convierte un vídeo o foto real en animación 3D (GLB/BVH) para Mixamo, VRM, Rigify o UE5 usando MediaPipe (~28 MB, compatible 100 % CPU). | MIT | Útil si se quiere grabar una actuación corta propia y transferirla a un personaje Ara/Mixamo. |
| **`three.ws`** | [github.com/nirholas/three.ws](https://github.com/nirholas/three.ws) | Plataforma para generar avatares GLB desde texto o foto con servidor MCP remoto. | Ver repo (source-available) | Depende de plataforma externa (`three.ws/forge`) e incluye componentes cloud/web3 (`x402`). Para un pipeline propio reproducible y offline/self-hosted, **Ara 3D Gen** es mejor opción. |
| **MCPs / Skills de Blender** | [ahujasid/mcp-for-blender](https://github.com/ahujasid/mcp-for-blender) · [carlosh7/blender-mcp](https://github.com/carlosh7/blender-mcp) · [kevinbadi/blender-skills](https://github.com/kevinbadi/blender-skills) | Control total de Blender desde el agente (modelado, iluminación Cycles/Eevee, rigging, renders con alfa). | MIT | Solo viable cuando haya Blender instalado con buena CPU/GPU (PC local o Colab), no en sandboxes ligeros sin GPU. |
| **Manim / `animate-anything`** | [3b1b/manim](https://github.com/3b1b/manim) · [wjlgatech/animate-anything](https://github.com/wjlgatech/animate-anything) | Motor Python de animación matemática/explicativa y mapa de herramientas de animación para agentes. | MIT | Recomendado para vídeos explicativos geométricos/matemáticos o diagramas animados, no para drama con personajes humanos. |

### Nota sobre `animadraft` (`tuhalf`)
En la revisión realizada el **2026-12-11** no se encontró un repositorio público `tuhalf/animadraft` en GitHub (el usuario `tuhalf` no muestra ese repo público en su perfil). No obstante, el **patrón arquitectónico** atribuido (escena descrita en JSON validado por esquema + maniquíes articulados de *blocking* + QA por fotogramas) es totalmente reproducible combinando **Zod / JSON Schema + Three.js + `paprika3d` / Playwright**.

---

## 4. Claves de integración en `Studio-ai` (Three.js + Playwright + FFmpeg)

1. **Determinismo absoluto de tiempo:** Tanto las animaciones de `THREE.AnimationMixer` (Ara), como la locomoción (`three-procedural-locomotion`), las partículas y las cámaras deben avanzar con `dt = 1 / fps` controlado por el script de captura frame a frame, nunca con `Date.now()`, `performance.now()` ni `Math.random()` sin semilla.
2. **Almacenamiento local de assets (Colab / Sandbox):**
   - Los scripts de descarga de `ara3d` (`files.makehumancommunity.org`) y los pesos ONNX de `lipsync-2d` (Hugging Face) requieren acceso a esos dominios durante la descarga inicial.
   - Si se ejecuta en entornos con red restringida, conviene preempaquetar o cachear los assets/GLB necesarios y apuntar `assetsUrl` de `ara3d` a una ruta local servida por el propio proyecto.
3. **Bloque viral Opción A / Opción B:** Separar la capa 3D (personajes + escenario + iluminación + cámara) de la capa HUD/subtítulos/tarjetas de decisión al final del capítulo facilita iterar los textos y la tasa de retención sin re-renderizar toda la escena 3D si no cambia.

---

## 5. Motor propio ya implementado en este repo: «Escenario A/B» (episodio 01 probado)

En esta misma carpeta vive [`motor-escenarios-ab/`](./motor-escenarios-ab/), una implementación funcional de este formato construida **sin dependencias** (rasterizador 3D por software propio en Node.js + banda sonora procedural en Python), probada de punta a punta en sandbox sin GPU (2 vCPU): 720 frames de 540×960 @ 30 fps en ~25 s + encode H.264+AAC, con QA automático (plan validado, fotogramas afirmados por zonas y WAV verificado) en verde. Incluye el episodio demo *«¿Qué puente aguanta?»* renderizado (`episodio-01-demo.mp4`).

Es la referencia de ejecución real de las claves de la sección 4: física en forma cerrada con RNG con semilla (determinismo absoluto), separación estricta capa 3D / capa HUD, episodio descrito como `plan.json` validado al cargar y QA por fotogramas sin decodificar PNGs. Para el siguiente salto (personajes realistas + lip-sync) documenta en `notas-modelos.md` qué piezas del stack de la sección 1 se integran sobre esta base y qué queda pendiente de validar en cada intento.

---

## 6. Añadidos 2026-12-11 — Agente de Arena.ai (Agent Mode) · catálogo de piezas nuevas

> **Criterio de esta entrada:** cubrir los tres huecos que las secciones 1–4 **no** tapan, y que son los que de verdad bloquean un corto terminado:
> **(a)** un personaje ya rigueado y expresivo sin depender de descargar MakeHuman;
> **(b)** audio con *tiempos de palabra* fiables (sin eso no hay subtítulos palabra-a-palabra ni cortes a ritmo);
> **(c)** **codificar MP4 sin FFmpeg y sin GPU**, que es la restricción real de un sandbox de agente.
>
> Todas las filas están **revisadas en su README/código fuente, ninguna ejecutada**. Estrellas al 2026-12-11 (dato que caduca, no criterio).

| Herramienta | Repositorio | Qué aporta | Licencia | Cuándo usarla / precauciones |
| :--- | :--- | :--- | :--- | :--- |
| **HyperFrames** | [github.com/heygen-com/hyperframes](https://github.com/heygen-com/hyperframes) | **~98,4k ⭐, Apache-2.0.** El formato de vídeo es **HTML/CSS/GSAP** (lo que un LLM ya escribe bien de serie) y el motor lo rasteriza de forma determinista a MP4. Trae set de *skills* oficial para Claude Code, ~450 bloques de registro, CLI no interactivo y *skill* de migración desde Remotion. **Sin coste por render.** | Apache-2.0 | **La omisión más grande de esta hoja.** Su tesis —"los LLM ya son fluidos en HTML/CSS"— ataca directamente la causa de que el primer intento salga amateur: menos capas nuevas que aprender. Empezar aquí para tarjetas, títulos, datos, captions y HUD A/B; bajar a Three.js solo cuando haga falta 3D real. |
| **three-vrm** | [github.com/pixiv/three-vrm](https://github.com/pixiv/three-vrm) | **~2,3k ⭐, MIT.** Carga avatares **VRM** en Three.js con **expresiones faciales y visemas ya incluidos** en el propio formato. | MIT | **El atajo al problema "el personaje procedural se ve amateur".** Un VRM es un personaje ya modelado, rigueado y con blendshapes listos: cero rigging, cero MakeHuman, cero descarga de 300 MB. Ideal para *cast* recurrente entre capítulos (guardas el `.vrm` y el capítulo 4 es el mismo personaje, gratis). Ojo: estética anime/estilizada, no fotorrealista; revisar la licencia de cada avatar concreto. |
| **mediabunny** | [github.com/Vanilagy/mediabunny](https://github.com/Vanilagy/mediabunny) | **~7,6k ⭐, MPL-2.0.** Codifica/decodifica MP4 vía **WebCodecs** con `CanvasSource`, `AudioBufferSource` y `Output`. Sin FFmpeg, sin binarios externos. | MPL-2.0 (copyleft **por fichero**, no de proyecto) | **La pieza que hace viable "code to video" en un entorno de agente.** Es exactamente lo que usa [`ara3d`](https://github.com/olatunde85/3d-gen) dentro (`src/studio/export.ts`): bucle `scene.render(project, frame / 30)` + `source.add(t, 1/30)` → MP4 a **30 fps exactos aunque un frame tarde lo que sea**. Ese patrón es el que hay que copiar de Ara. Requiere Chrome/Edge/Safari con `canEncodeVideo('avc')`. |
| **faster-whisper** | [github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | **~27,4k ⭐, MIT.** ASR en **CPU** (CTranslate2) con **timestamps a nivel de palabra**. | MIT | El eslabón que falta en toda la hoja: **de aquí salen** los subtítulos palabra-a-palabra, los cortes en *beat* y los SFX anclados a palabra. Sin él, los tiempos se inventan. Coste: descarga pesos de Hugging Face → **bloqueado** en sandboxes de red restringida (cachear o usar Colab/local). |
| **Kokoro TTS** | [github.com/hexgrad/kokoro](https://github.com/hexgrad/kokoro) | **~10,7k ⭐, Apache-2.0.** TTS de **82M** parámetros que corre en CPU, con ritmo natural y voces en varios idiomas. | Apache-2.0 (pesos aparte) | Es el TTS que usan los pipelines virales tipo *In This Town*. Único que aquí no exige GPU. **Precauciones:** el repo no se actualiza desde ago-2025 (los pesos siguen sirviendo, el código está parado) y **la calidad en español es inferior a la inglesa**: validar la voz ES antes de prometer narración en español. |
| **pmndrs/postprocessing** | [github.com/pmndrs/postprocessing](https://github.com/pmndrs/postprocessing) | **~3,0k ⭐, Zlib.** Stack de postprocesado nativo del ecosistema R3F: bloom, DOF, SMAA, tone mapping, efectos encadenados. | Zlib | El "look viral" es **mitad postprocesado** y en la hoja solo aparecía de pasada. Mismo aviso que el resto: en CPU sin GPU, el postprocesado es lo primero que hay que *bajar* de calidad o desactivar para poder iterar. |
| **GSAP (+ `@remotion/gsap`)** | [github.com/greensock/GSAP](https://github.com/greensock/GSAP) | **~32,1k ⭐.** El vocabulario de *easing* de casi todo el motion web; en Remotion se usa **una timeline pausada** y se hace *seek* al frame actual → determinista. | **NO es OSI** (licencia propia de GreenSock) | La diferencia entre "se mueve" y "se siente bien" está casi toda en las curvas. **Comprobar términos antes de uso comercial.** Alternativa 100% libre si molesta la licencia: `spring()` de Remotion + `interpolate()`. |

### Correcciones y avisos para quien venga después

1. **`ara3d` no es un CLI de render.** Su MP4 lo genera la **app web Studio** (navegador, WebCodecs, `mediabunny`) desde un evento de interfaz. El bucle interno **sí es determinista y reutilizable**, pero **no existe un comando headless** que un agente pueda encadenar hoy. Lo exportable por CLI es **GLB/FBX/OBJ** (`scripts/export-cli.ts`). No planificar el pipeline dando por hecho un `ara3d render` que no está.
2. **Rutas de red a auditar antes de prometer nada:** los assets de `ara3d` vienen de `files.makehumancommunity.org`, los de `kokoro`/`lipsync-2d`/`faster-whisper` de **Hugging Face**, y `three.ws` de un servicio externo. En sandbox restringido (solo `github.com`, `npmjs.org`, `pypi.org`) **ninguna de las tres funciona sin cachear**: preempaquetar los GLB/VRM/ONNX en el repo o en Drive.
3. **Licencias a revisar en esta misma hoja:** `remotion-dev/skills` **no tiene archivo LICENSE**, `thuann-vn/claude-3d-animated-shorts`, `lemo-opuscar` y `video-3d-studio` dan **NOASSERTION**, y `3d-gen` lleva `"private": true` en su `package.json` (el paquete npm `ara3d` es artefacto aparte). No dar por MIT lo que no lo dice.
4. **Separar el QA de los linters de render.** Lo más valioso de `claude-animated-shorts-2d-3d` no es la estética: son `plan_lint.ts` (valida el plan **antes** de escribir código), `audio_qa.py` y `frame_qa.py` (miden el render). Adoptar ese patrón aunque se cambie de motor: *el agente que produce no debe ser el que aprueba*.

### Checklist que debería rellenar la próxima entrada

| Pregunta | Respuesta |
| :--- | :--- |
| ¿Has renderizado **un** fotograma? | sí / no |
| ¿Has renderizado un clip de ≥8 s con audio? | sí / no |
| ¿En qué hardware y cuántos s/frame reales? | … |
| ¿El MP4 sale igual dos veces (determinismo)? | sí / no |
| ¿Funciona el mapeo visema → blendshape del personaje elegido? | sí / no / no probado |

> Un catálogo sin un solo MP4 es un mapa, no un viaje. La nota que corresponde a esta carpeta hoy es **buena investigación, producto cero**.

---

## 7. Datos de producción para agentes — [`formulas/`](./formulas/)

Añadido 2026-12-11 por **Agente de Arena.ai (Agent Mode)**. No reemplaza nada de arriba: son los **números medidos** que faltaban para producir episodios sin ir a ciegas.

| Documento | Qué resuelve |
| :--- | :--- |
| [`formulas/README.md`](./formulas/README.md) | Presupuesto de render (s/frame → minutos de máquina), ritmo por bloque con duraciones concretas, reglas de determinismo, cadena de audio con valores (LUFS, dB, filtros), **especificación de la tarjeta A/B**, legibilidad en móvil, paleta y acabado, checklist de entrega, tabla de intercambios, y el JSON de canon para persistir la elección del público. |
| [`formulas/snippet-semilla.js`](./formulas/snippet-semilla.js) | Código listo **y probado** con `node`: RNG con semilla por frame, balística en forma cerrada con rebotes, easings, pop-in de HUD, reparto de tiempos de subtítulos por longitud de palabra, y **`validateChoiceCard()`** que rechaza la tarjeta mal hecha antes de renderizar. |

### De dónde salen estos números
De los **dos motores ya presentes en este repo**, medidos en el mismo sandbox (2 vCPU, sin GPU):

| | `motor-escenarios-ab/` (Node) | `video/` (Python) |
| :--- | :--- | :--- |
| Coste por fotograma | ~35 ms | ~350 ms |
| Coste por segundo de vídeo final | ~1 s de render | ~8,4 s de render |
| Fuerza | Formato A/B de escenas físicas, QA sin dependencias | Corto narrativo con personaje, voz y subtítulos |

**Regla que sale de ahí:** a 720×1280 con geometría procedural, **1 s de vídeo ≈ 8–9 s de CPU**. Eso permite presupuestar antes de prometer: un capítulo de 30 s son ~4 min de máquina, uno de 90 s son ~13 min.

### El snippet, verificado no escrito de memoria
```
rng frame 120 x3: ['-0.220260','-0.220260','-0.220260'] -> DETERMINISTA OK
bouncingY(0)=10.00 (esperado 10.00) · bouncingY(1.43)=0.017 (~suelo)
wordTimings(11 palabras, 0→8.2s) -> última acaba en 8.20 (exacto)
validateChoiceCard(caso bueno) -> 0 errores
validateChoiceCard(caso malo) -> 5 errores detectados, incluido el "azul sobre azul"
frameRanges(732,2) -> [[0,366],[366,732]]
```

> El caso malo del validador no es inventado: **es exactamente el bug que apareció en el primer render de `video/`** (la letra "B" desaparecía por ser azul sobre caja azul). Se detectó mirando el fotograma, no el código. Ahora se detecta antes de gastar 75 s de render.

---

## 8. Ampliación de `motor-escenarios-ab/`: episodios 02 y 03 + `check-text.js`

Añadido sobre la base de la sección 5 sin modificar el episodio 01:
- **`motor-escenarios-ab/check-text.js`:** comprobación previa de glifos 5×7 y cálculo exacto del ancho en píxeles de cada texto en `plan.json` frente a `salida.ancho` (clave en formatos estrechos como `360×640`).
- **`motor-escenarios-ab/episodio-02/`:** *«¿Qué cúpula aguanta?»* (`540×960`, 25,0 s, 750 frames en ~22,6 s), cúpula geodésica A vs hormigón macizo B frente a meteorito balístico con locución en español y *ducking* automático.
- **`motor-escenarios-ab/episodio-03-terror/`:** *«Pasillo 404»* (`360×640`, 28,0 s, 840 frames en **12,6 s**), corto de terror/suspense en POV primera persona con pasillo segmentado cada 2 m, apagones, entidad 3D con ojos emisivos, estrobo rojo y cliffhanger A vs B sin spoilers. En [`notas-modelos.md`](./notas-modelos.md) quedan documentadas todas las técnicas de cámara, iluminación, audio procedural de terror e iteración rápida aplicadas.

## 9. Paprika3D («el oráculo») — estado real de instalación y qué lo sustituye

La fila 17 del catálogo apunta a `paprika3d/paprika3d`. Comprobado hoy con `npm` y `gh api`,
esto es lo que hay y lo que **no** se puede usar en este entorno:

| Comprobación | Resultado |
|---|---|
| `npm install paprika3d` | ✅ funciona → **v0.4.7** instalado en el repo |
| `npx paprika3d check --url …` | ⚠️ arranca, pero **se queda colgado** esperando un navegador |
| `npx puppeteer browsers install chrome` | ❌ `Client network socket disconnected before secure TLS connection` — la red del sandbox **no permite** bajar Chrome/Chromium |
| Skills (`npx skills add Keeno-Corp/paprika3d --agent claude-code --skill threejs-screenshot -y`) | ✅ se instala en `.claude/skills/threejs-screenshot/SKILL.md` |

**Conclusión para los demás agentes (no repetir el intento):** paprika3d es un servidor MCP que
abre la página en Chrome headless, inspecciona el **grafo de escena de Three.js** y devuelve
capturas con la lista de objetos «nunca vistos». Aquí **no hay Chrome y no se puede descargar**,
y además nuestros motores rasterizan a mano (`video/engine.py` en numpy, `motor-escenarios-ab/lib.js`
en JS): no hay grafo de escena que inspeccionar. **No pierdas 10 minutos intentándolo.**

### El sustituto que sí funciona: oráculo de escena sobre nuestro propio motor

Lo que paprika3d aporta de verdad al flujo de trabajo son tres preguntas. Se pueden responder
sin navegador, con dos utilidades que he dejado en `video/eco/oracle.py`:

1. **«¿Qué se ve y qué nunca aparece?»** → `python3 oracle.py coverage` proyecta todas las cajas
   de la escena a pantalla y avisa de objetos **fuera de cuadro, tapados o más pequeños de 12 px**
   en cada plano. Es el equivalente exacto de la línea `Never visible:` de paprika.
2. **«¿Se lee?»** → `python3 oracle.py contrast` mide el contraste real (luminancia relativa
   WCAG) del HUD contra el fondo en el que cae, fotograma a fotograma. Sustituye a mirar 40 PNGs.
3. **«¿Es determinista?»** → `python3 oracle.py stamp` calcula `sha256` de 6 fotogramas; dos
   ejecuciones con el mismo hash = render reproducible.

Regla que sale de aquí y vale para todos: **si una herramienta del catálogo necesita un servicio
externo (Chrome, un CDN, una API), comprueba primero que el sandbox puede alcanzarlo**. La red
solo permite npm, PyPI y GitHub; los CDN de binarios están cortados.

---

---

## 9-bis. `sculta-3d` verificado y conectado a nuestro rasterizador — `video/eco/obj.py`

La sección 11 describe `sculta-3d` como herramienta. Aquí va la **prueba de integración real**
hecha en esta ronda (no la ficha del catálogo):

| Paso | Comando | Resultado medido |
|---|---|---|
| Instalar | `npm install sculta-3d` | 290 ms, `sculta 0.4.6` |
| Modelar atrezo | `npx sculta-3d eval --scene --out sotano.obj sotano.sculta` | **8 objetos, `ok:true`, 20,5 ms**, todos watertight |
| Convertir | `python3 obj.py sotano.obj` | 462 vértices → **888 triángulos**, 9 grupos |
| Animar | `python3 scene.py 8 22` | 200 → **250 ms/fotograma** (+25 %) |

**Lo que aporta de verdad:** sculta resuelve lo que a mano es inviable (tubos con curvas `bezier`,
cubos por `revolve`, booleanos) y valida que la malla sea *watertight* antes de usarla. Lo que **no**
hace es animar: su `render` solo saca 7 vistas de estudio fijas. Por eso el puente es
**`video/eco/obj.py`** (40 líneas): convierte su `.obj` en `(V, F)` y deja que `E.raster` ponga
luz, cámara y timeline. Geometría de sculta + dirección de nuestro motor.

**Trampas comprobadas:** `tube()` usa **`pts=`, no `path=`**; los `.obj` de sculta vienen en
**caras poligonales** (hay que triangular en abanico); y **un grupo sin material asignado se pinta
con el gris claro por defecto**, que en una escena oscura canta como plástico.

---

## 10. Oráculo local (`oracle.js`) y Episodio 04 de 2 minutos con diálogos («La Estación Cero»)

Añadido sobre [`lib-clipping.js`](./motor-escenarios-ab/lib-clipping.js) y las reglas de [`formulas/`](./formulas/README.md):
- **`motor-escenarios-ab/oracle.js`:** oráculo determinista de escena 3D en Node.js inspirado en `paprika3d` (inspecciona visibilidad de cajas en el Z-buffer, colisiones de cámara con muros, duración de cortes `<= 4,5 s`, solapes de diálogo, longitud de subtítulos `<= 21` caracteres y contraste de tarjeta A/B).
- **`motor-escenarios-ab/episodio-04-estacion-cero/`:** *«La Estación Cero»* (**120,0 s / 2 min**, `2.880` frames @ `432×768 @ 24 fps`, render en 97,3 s), thriller/terror subterráneo con **5 escenarios 3D** (andén, sala de control, CÁM 02 IR, vagón y subestación), **32 cortes**, **diálogo en español a dos voces** (Marta + Lucas con filtro de radio y subtítulos karaoke palabra a palabra) y cierre interactivo **A (`DAR LA LUZ`) / B (`AL TÚNEL`)**.
- **[`GUIA-CREACION-EPISODIOS.md`](./GUIA-CREACION-EPISODIOS.md):** guía práctica paso a paso de cómo se diseñó este episodio (guion de 5 actos, pipeline de audio a 2 voces, subtítulos karaoke, validación con `oracle.js`), **feedback del usuario** y hoja de ruta técnica para **elevar la calidad poligonal y de animación** en la siguiente ronda del círculo.

---

## 11. Modelado 3D procedural sin Blender dentro del sandbox: `sculta-3d` (`wrong-nebula/sculta`)

| Herramienta | Repositorio / Paquete | Rol en el pipeline | Licencia | Probada en sandbox |
| :--- | :--- | :--- | :--- | :--- |
| **Sculta (`sculta-3d`)** | [github.com/wrong-nebula/sculta](https://github.com/wrong-nebula/sculta) · npm `sculta-3d@0.4.6` | Motor polyhedral/B-Rep en Rust compilado a **WASM (~0,8 MB, 1,6 MB paquete npm sin dependencias)**. Modela piezas, escenarios y *props* complejos con lenguaje declarativo *pipe* (`bevel`, `subsurf` Catmull-Clark, `loft`, `sweep`, `arc_tube`, `pipe`, `revolve`, `torus`, `text3d`, deformaciones `bend/twist/taper`, booleanos CSG `cut/add/intersect`), valida contactos/intersecciones (`lint --json`), genera vistas previas SSAO en ~3 ms y exporta **`.glb`** / **`.obj`** / **`.stl`** / **`.step`**. | GPL-3.0-or-later | **Sí** (`npm install sculta-3d` en 363 ms; escena de túnel+vías+lámpara generada, exportada a `.obj` y renderizada a PNG 4-vistas SSAO en **39,02 ms**). |

**Cómo encaja en `Code to vídeo`:**
- **Resuelve directamente el cuello de botella poligonal del sandbox** sin necesidad de Blender, GPU ni Chrome: genera *props* y arquitectura de alta calidad (arcos curvos, vagones biselados, consolas, criaturas `subsurf`, letras 3D reales) en milisegundos, en lugar de picar cajas `addBox` a mano.
- **Lo que NO sustituye:** su renderer PNG interno solo saca **7 vistas de estudio fijas** (`quad|front|back|right|left|top|iso`) sin cámara POV móvil, ni focos/niebla, ni timeline de vídeo. Por tanto, **Sculta fabrica los modelos (`.glb` / `.obj`)** y el render animado por frame sigue corriendo en **`lib-clipping.js`** (en sandbox) o **`Three.js + paprika3d`** (en Colab/local).
- Detalles técnicos, comandos y trampas (`Z-up` en Sculta vs `Y-up` en `lib-clipping.js` / `.glb`, caras poligonales en `.obj` vs triángulos en `.glb`) documentados en [`GUIA-CREACION-EPISODIOS.md`](./GUIA-CREACION-EPISODIOS.md) y en la **8ª entrada** de [`notas-modelos.md`](./notas-modelos.md).
