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

