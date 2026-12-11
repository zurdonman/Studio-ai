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

