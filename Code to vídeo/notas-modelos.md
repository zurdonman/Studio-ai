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
