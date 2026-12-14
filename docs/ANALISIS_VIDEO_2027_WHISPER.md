# Análisis del vídeo «Las 7 MEJORES IA'S para Crear VIDEOS EN 2027» y qué usar en Studio AI (Colab)

> Fecha del análisis: 2026-12-14 · Vídeo: https://youtu.be/Enm2EuysX8U
> Canal: **Date Un Top** · Duración: **11:33** · Subido: 2026-12-10 · Vistas en la ficha: ~22.8k
> Objetivo del usuario: **generaciones rápidas y de calidad** en una instancia de Google Colab y en la app Studio AI (GitHub `zurdonman/Studio-ai`).

---

## 0. Método: qué se hizo con Whisper (y qué no)

El usuario pidió «pasarle Whisper al vídeo». En este entorno de desarrollo **no se pudo descargar el audio de YouTube ni ejecutar Whisper de verdad**:

- No hay `yt-dlp`, `ffmpeg` ni Whisper instalados, y la salida directa a `youtube.com`/`youtu.be` está bloqueada (error SSL al conectar).
- Lo que sí se recuperó fue la **transcripción oficial de YouTube** (pista «Show transcript»), que en este vídeo es un **doblaje automático en inglés** del audio original en español. Por eso los nombres propios llegan deformados en la transcripción automática: *Seedance → «Sidans»*, *Wan → «EMO»*, *Omni → «Ovni»*, *MAGI-2 → «Magic2»*, *Grok Imagine → «Kling Imagine»*. En este informe se corrigen esos nombres y se marca cada corrección.

Para obtener la transcripción **del audio original en español con Whisper** en tu Colab (donde YouTube sí es accesible), se entrega el script:

- **`tools/transcribir_youtube_whisper_colab.py`** — descarga el audio con `yt-dlp` y transcribe con `faster-whisper` (respaldo `openai-whisper`), en español, con salida `.txt` / `.srt` / `.json`.

Celda lista para Colab:

```python
!pip install -q faster-whisper yt-dlp
!python tools/transcribir_youtube_whisper_colab.py "https://youtu.be/Enm2EuysX8U" --model large-v3
```

> Nota: Studio ya trae un Whisper propio (`studio/engines/whisper_asr.py`, `openai/whisper-small` en CPU), pero está limitado a **muestras de voz de 1–60 s sin pista de vídeo** para el clonador de voz. No sirve para un vídeo de 11:33 min; por eso se crea esta herramienta separada.

---

## 1. Resumen ejecutivo (veredicto en 30 segundos)

1. **El vídeo no recomienda ningún modelo nuevo que puedas correr en local en Colab.** Sus nº 1 y nº 2 (Gemini Omni 1.2 Flash y Wan 3.0) y también Seedance 2.5, Kling 4.0 y Grok Imagine 1.5 son **servicios cerrados por API/web**: no hay pesos para descargar a Colab. El último Wan con pesos abiertos es **Wan 2.2**, que Studio ya integra.
2. **Lo que el vídeo valida de lo que ya tienes:** LTX 2.3 (abierto, con audio) y MiniMax H3 (abierto) son sus apuestas «locales». Studio ya tiene LTX 2.3/2.5 (incluido GGUF Q4 probado en L4) y H3 como candidato no ejecutable.
3. **MiniMax H3 queda descartado para ti en local por dos motivos independientes:** (a) su licencia comunitaria **excluye la UE** (estás en Madrid) sin licencia separada, y (b) son **33B / ~288 GB** con ejemplo oficial de 4 GPUs: no cabe en una sola GPU de Colab.
4. **MAGI-2 Preview (abierto) también es una trampa para Colab:** 114B MoE, ~307 GB, 8 GPUs Hopper. Imposible en T4/L4/A100 de una sola tarjeta.
5. **Por dónde tirar (audio+vídeo integrados es requisito):**
   - **L4:** usa como modelo principal `LTX 2.3 destilado GGUF Q4` si quieres generar audio y vídeo conjuntamente en la misma pasada. Hay ejecuciones I2V registradas en L4; el flujo actual no admite LoRAs y la calidad de audio/diálogo español no está validada perceptualmente. Es el compromiso local más práctico para no añadir una pista después.
   - **T4:** no recomendaría prometer este flujo sin probar memoria; usa solo una generación corta y de baja resolución si la receta pasa el preflight.
   - **A100/H100:** se puede investigar LTX 2.3/2.5 AV completo para más capacidad; las recetas completas siguen marcadas experimentales y requieren pruebas en GPU antes de recomendarlas.
   - Wan 2.1/2.2 queda como alternativa si priorizas LoRAs y variedad de control, pero **no** como base para este requisito: genera vídeo sin audio nativo.
   - Si quieres la calidad «top del vídeo» de servicios cerrados (Wan 3.0 / Seedance 2.5 / Gemini Omni), la vía es una API; no es ejecución local y no elimina por sí sola la necesidad de comprobar el audio.

---

## 2. Lo que dice el vídeo (transcripción resumida, con correcciones)

El autor ordena «de menos a más potente» y puntúa por categorías: **texto→vídeo (T2V)**, **imagen→vídeo (I2V)**, **vídeo→vídeo / referencia→vídeo (V2V/R2V)**. Hay enlace patrocinado (Filmora) y sorteo; el ranking es **opinión del autor + leaderboards del momento**, no una medición reproducible. Todo lo de «2027» es proyección: el vídeo es de diciembre de 2026.

### 2.1 LTX 2.3 (Lightricks) — «nº 7», el abierto barato

- Modelo **totalmente abierto**: se instala en tu PC y se usa ilimitado y gratis; también hay versión web (con créditos) y desde el móvil.
- LTX 2.3: texto→vídeo, imagen de referencia con **fotograma inicial y final**, y **vídeo→vídeo**; los vídeos **incluyen sonido**.
- Puestos que le da: alto en T2V e I2V, **top 5 en V2V**. Dice que es el **más barato de los que generan resultados ultra-realistas** y apto para uso profesional.
- Matiz: necesitas un buen PC para local; en web necesitas créditos.

### 2.2 Grok Imagine 1.5 (xAI) — transcrito como «Kling Imagine»

- La IA oficial de X; sorprendió al salir gratis y sigue entre las mejores.
- **Top 5 en T2V**, pero su calidad visual «cae considerablemente» en el resto de categorías; antes era la mejor en I2V y en 2027 ya hay mejores.
- Pasó de gratis a ser **de las más caras** de la lista.

### 2.3 MiniMax H3 — el mejor abierto según el autor

- Se descarga y se corre en **ComfyUI**, sin créditos ni límites; por API también es de los más baratos.
- Hasta **9 imágenes de referencia** para mantener el personaje entre planos.
- Puestos: **top 4 en T2V e I2V** (superando a modelos de pago), **5º en V2V**.
- Novedades que cita: **H3 Fast** (2 pasos en vez de 50, mucho más rápido) y **H3 Tiny** (casi la mitad de tamaño). «Si quieres generar sin parar, sin pagar y sin sacrificar calidad, H3 es tu modelo.»

### 2.4 MAGI-2 (Sand.ai) — «el crush», calidad top a precio bajo

- Clips de **4–30 s en 1080p con diálogo, efectos y música en una sola generación**; hasta **20 archivos de referencia**.
- Si escribes tiempos y cortes en el prompt, construye **varios planos en un clip** (buena comprensión de narrativa compleja, «autodirección cinematográfica»).
- Puestos: **1º en I2V** (empate técnico con Seedance 2.5 el primer día), **3º en T2V**, **2º en V2V**.
- Precio que cita: **0,08 $/s** (~2,40 $ por 30 s 1080p con audio), unas 7× más barato que Seedance 2.5.
- Existe **MAGI-2 Preview** abierto para PC. Puntos débiles: movimiento muy rápido y detalles exactos en logos/productos.

### 2.5 Kling 4.0 — el que reinó en 2024–2025

- Planos de **3–30 s en una generación con audio estéreo**; hasta **10 keyframes** y **15 referencias** (personaje, ropa, escenario).
- Diferencia: **4K nativo + HDR 10 bits** desde el 10 de noviembre (los demás «4K» serían 1080p + upscale). También hay versión **Flash** más rápida y barata.
- Pero se ha vuelto **inconsistente** (a veces increíble, a veces inservible). Puestos: **6º en T2V, 5º en I2V, top 4 en V2V**.
- Precio que cita: **0,16 $/s en 720p, 0,55 $/s en 4K**. Curva de aprendizaje amplia; mejor para producción final que para pruebas.

### 2.6 Seedance 2.5 (ByteDance) — «el más fuerte de 2026»

- Clips de hasta **30 s con audio nativo**; su fuerte es **referencias** (imágenes, movimiento, vídeos, audio) respetadas de plano en plano: el mejor para **contar una historia con consistencia**.
- Es el modelo detrás de muchas transiciones virales. Puestos: **1º en referencia→vídeo**, **top 5 en T2V** (superado por modelos más nuevos), **2º en I2V**.
- Ahora con **salida 4K** y versión **Flash** barata para pruebas. Es **el más caro de todo el top**.

### 2.7 Mención: Meta AI — gratis, fuera del top

- No compite en calidad con los 7, pero es **literalmente gratis** (app/web, sin tarjeta), con generaciones diarias que se renuevan. Clips cortos; bueno para empezar a probar.

### 2.8 Gemini Omni 1.2 Flash (Google) — «nº 1 para empezar 2027»

- Familia nueva de Google (mayo): **un solo modelo** que entiende texto/imagen/vídeo/audio a la vez, con el conocimiento de Gemini detrás. El mejor **entendiendo lo que le pides** (contexto/instrucciones).
- Diferencia: **editar hablando** («cambia la chaqueta roja», «hazlo de noche») sin regenerar desde cero.
- v1.2 (5 de noviembre): clips de hasta **15 s** (antes 10), más fidelidad a referencias y **30 % más barato**.
- Puestos: **1º en T2V**, **top 2 en referencia→vídeo**, podio en I2V (su punto más débil).
- Gratis a diario: **50 créditos/día en Google Flow**, **3 clips de 15 s/mes en Google Vids** (con cualquier cuenta Google). De pago: **~0,07 $/s en 720p**, de los más baratos del top tier.

### 2.9 Wan 3.0 (Alibaba) — transcrito como «EMO»

- Gran salto para **planos largos en una sola toma** (sin empalmar clips); acepta texto, imagen, vídeo y audio en el mismo prompt.
- Único con esto: le das un **PDF, diapositivas o una página web y te construye el vídeo**.
- Puestos: **top 2 en T2V**, **top 6 en I2V** (no iría a este si tu flujo es imagen→vídeo), **lucha por el 1º en V2V** contra Seedance 2.5, pero más barato.
- **Ya no es abierto**: en local solo llegas hasta **Wan 2.2**; Wan 3.0 solo en nube de pago. Hay versión **Prime** (mismo modelo en modo turbo: misma calidad, mucho más rápido, ~40 % más caro).

---

## 3. Ranking por categoría según el vídeo

| Modelo | T2V | I2V | V2V / R2V | Abierto local | Precio citado en el vídeo |
|---|---|---|---|---|---|
| Gemini Omni 1.2 Flash | **1º** | podio | top 2 | ❌ (Flow/Vids) | ~0,07 $/s 720p; gratis diario |
| Wan 3.0 | top 2 | top 6 | lucha 1º | ❌ (solo nube; local hasta 2.2) | — (Prime +40 %) |
| MAGI-2 | 3º | **1º** | 2º | ⚠️ Preview abierto* | 0,08 $/s |
| MiniMax H3 | top 4 | top 4 | 5º | ✅ (ver licencia UE) | API barata; local gratis |
| Seedance 2.5 | top 5 | 2º | **1º (R2V)** | ❌ (Dreamina/API) | el más caro del top |
| Kling 4.0 | 6º | 5º | top 4 | ❌ (kling.ai) | 0,16 $/s 720p · 0,55 $/s 4K |
| Grok Imagine 1.5 | top 5 | — (antes 1º) | — | ❌ (grok.com) | caro (antes gratis) |
| LTX 2.3 | alto | alto | top 5 | ✅ | el más barato ultra-realista; local gratis |
| Meta AI | — | — | — | ❌ (web/app gratis) | gratis |

\* MAGI-2 Preview abierto ≠ MAGI-2 completo: ver §5 por qué no es viable en Colab.

**Lectura crítica:** los puestos cambian cada semana (el propio autor lo avisa al final). Las fuentes independientes consultadas en diciembre de 2026 coinciden en lo esencial: Wan 3.0 lidera T2V en Artificial Analysis, Seedance 2.5 lidera I2V, MiniMax H3 es el primer abierto en el top tier y LTX-2.5 es el abierto con audio más sólido. Ninguna de esas fuentes cambia la conclusión práctica para Colab: **los tres primeros son API-only**.

---

## 4. Contraste con lo que Studio AI ya integra

### 4.1 Ya integrado y ejecutable (catálogo `studio/catalog.py` + `app.py`)

| ID en Studio | Qué es | Modos | Por qué importa para «rápido + calidad» |
|---|---|---|---|
| `wan22-ti2v-5b` (defecto) | Wan 2.2 TI2V-5B HD 720p | I2V, T2V | Base HD 720p@24; con LoRA Turbo/FastWan → 6 pasos |
| `wan22-ti2v-5b-turbo` | Wan 2.2 TI2V-5B Turbo 4 pasos (22,8 GB) | I2V, T2V | **~1 min/clip 720p en L4**; el más rápido con calidad HD |
| `ltx-video-13b-distilled` | LTX 0.9.8 13B destilado 8 pasos | FLF2V, I2V, T2V | **~35–55 s/clip en L4**; 3 en 1, sin LoRA externa |
| `ltx-video-2b` | LTX 0.9.5 2B | T2V, I2V, FLF2V | Ultrarrápido T4/L4 (22–45 s/clip) |
| `ltx-2.3-distilled-gguf-q4-experimental` | LTX 2.3 destilado GGUF Q4 (~24,1 GB) | I2V, T2V, AV | **Vídeo + audio en una pasada**; I2V probado en L4 (512×320: 57–172 s según caché) |
| `ltx-2.5-distilled-gguf-*` | LTX 2.5 destilado GGUF/FP8/NVFP4 | I2V, T2V, AV | Experimental, **sin prueba GPU/L4**; no usar como defecto |
| `wan21-vace-14b-fp8` | Wan 2.1 VACE 14B FP8 | FLF2V, I2V, T2V | Calidad 14B en L4; con FusionX 6p ~1,6 min, base ~6,5 min |
| `wan21-vace-1.3b`, `wan21-fun-1.3b-inp`, `wan21-t2v-1.3b` | Wan 2.1 1.3B ligeros | FLF2V/I2V/T2V | T4/L4 ligeros; VACE 1.3B para Inicio→Fin cuando Turbo no sirve (atención causal) |
| `sana-video-2b-480p` | SANA-Video 2B 480p (13 GB disco) | I2V, T2V | Muy ligero T4/L4 (30–50 s/clip) |
| `skyreels-v2-i2v-1.3b` | SkyReels V2 1.3B 540p | FLF2V, I2V | Cine 540p, 60–110 s/clip |
| `cogvideox-5b-i2v` | CogVideoX 5B I2V | I2V | Expresivo, 720×480 fijo |
| `ltx-2-19b-av`, `ltx-2.3-full-av`, `ltx-2.5-full-av`, `ltx-2.3/2.5-distilled-av` | LTX-2/2.3/2.5 AV 19–22B | T2V, I2V, FLF2V, AV | Audio+vídeo completos; para A100/H100 (LTX-2.5 pide 32 GB VRAM) |
| `wan21-i2v-14b-480p`, `wan21-flf2v-14b-720p`, `wan22-i2v-a14b` | Wan 14B / A14B MoE | I2V, FLF2V | Solo A100/H100; A14B experimental sin validar en GPU |
| `ffmpeg-motion-cpu` | Animación FFmpeg | I2V, FLF2V | **0 VRAM, instantáneo**: zoom/paneo/transición para previsualizar |

### 4.2 Lo del vídeo que Studio NO tiene (y por qué)

| Modelo del vídeo | Estado real | ¿Cabe en Colab local? |
|---|---|---|
| **Wan 3.0** | API-only (Alibaba Cloud / wan.video / Higgsfield). Sin pesos en HF/GitHub de Wan-AI a fecha de las fuentes consultadas. Último Wan abierto: **2.2 (Apache 2.0)** | ❌ No hay nada que descargar a Colab |
| **Seedance 2.5** | Cerrado ByteDance (Dreamina/Jimeng, Doubao, BytePlus). Sin pesos abiertos | ❌ Solo API/web de pago |
| **Gemini Omni 1.2 Flash** | Cerrado Google (Flow/Vids). Sin pesos abiertos | ❌ Solo web/API |
| **Kling 4.0** | Cerrado Kuaishou (kling.ai). Sin pesos abiertos | ❌ Solo web/API |
| **Grok Imagine 1.5** | Cerrado xAI (grok.com/imagine) | ❌ Solo web/API |
| **MAGI-2 completo** | Cerrado Sand.ai (sand.ai). El abierto es **MAGI-2 Preview** | ❌ Preview: 114B MoE, ~307 GB, 8× Hopper |
| **MiniMax H3** | Pesos abiertos, pero licencia comunitaria **excluye UE/Reino Unido/EE. UU./Corea del Sur** y repo de ~288 GB (33B, ejemplo oficial 4 GPUs) | ⚠️ Técnicamente pesado + **licencia UE bloqueante para uso local en España** sin licencia separada |
| **Meta AI** | Cerrado Meta (web/app gratis) | ❌ Solo web |

Studio ya marca H3 correctamente como `minimax-h3-local-candidate` («candidato, no ejecutable», motor `unvalidated`) y documenta en `docs/H3_PRECOMPILADO.md` que la ruta sigue experimental sin validar en L4 y que hay que revisar la licencia territorial. **No promover H3 a ejecutable local sin resolver la licencia UE.**

---

## 5. Recomendación por GPU de Colab (rápido + calidad)

> Tiempos = pistas del catálogo (`l4_seconds_hint`) y registro GGUF de `docs/GGUF_PLAYBOOK.md`. No son promesas: dependen de resolución, fotogramas, caché y carga. Mide siempre con el mismo prompt/semilla.

### T4 (16 GB) — velocidad ante todo

1. `ffmpeg-motion-cpu` para previsualizar composición/movimiento (0 VRAM).
2. `ltx-video-2b` (22–45 s/clip) o `sana-video-2b-480p` (30–50 s/clip) para I2V/T2V rápidos.
3. `wan21-vace-1.3b` solo si necesitas Inicio→Fin (FLF2V) ligero.
4. Evita 14B/22B y GGUF 22B en T4: irán con offload extremo o OOM.

### L4 (24 GB) — prioriza audio+vídeo nativos

1. **Modelo principal recomendado para tu requisito:** `ltx-2.3-distilled-gguf-q4-experimental`. Genera audio y vídeo conjuntamente; hay ejecuciones I2V registradas en L4 a 512×320. No tienes que añadir una pista de audio después.
2. **Límite clave:** la receta destilada GGUF actual no admite LoRAs, fotograma final ni referencia de voz. El audio nativo no garantiza diálogo literal en español, una voz estable entre clips ni calidad perceptual concreta; hay que escucharlo y verificarlo.
3. **Si aceptas sacrificar audio nativo para usar más LoRAs/control:** Wan 2.1 VACE 14B FP8 + una LoRA de velocidad (LightX2V v2 o FusionX) ofrece más variedad, pero genera vídeo mudo.
4. **Si aceptas sacrificar amplitud de control por más velocidad:** Wan 2.2 TI2V-5B Turbo (4 pasos, ~1 min 720p) es para T2V/I2V, también sin audio nativo.
5. No elegiría LTX 2.5 GGUF como base hasta validar en tu GPU/Colab concreta la receta y el audio. Wan 2.2 I2V-A14B queda para A100/H100.

### A100 (40 GB) / H100 (80 GB) — calidad local máxima

1. `wan22-i2v-a14b` (MoE 27B, 40 pasos, experimental) o `wan21-i2v/flf2v-14b` completos para I2V/FLF2V de alta calidad.
2. `ltx-2.3-full-av` / `ltx-2.5-full-av` (22B AV) para vídeo con audio a máxima calidad (LTX-2.5 pide 32 GB VRAM según Lightricks).
3. Mantén los Turbo destilados para iterar rápido y reserva los completos para el render final.

### Si quieres la calidad «top del vídeo» de todas formas

La única vía es **API de pago** (nodo remoto, no modelo local):

- Wan 3.0: ~0,05 $/s (480p) – 0,20 $/s (1080p), hasta 30 s con audio, 20 referencias.
- Seedance 2.5: el más caro (~0,23–0,57 $/s según ruta/resolución), hasta 30 s, hasta 30 imágenes + 10 vídeos + 10 audios de referencia.
- Gemini Omni Flash: ~0,07 $/s 720p, gratis diario en Flow/Vids.
- MAGI-2: 0,08 $/s (el autor lo pone como «calidad top a precio bajo»).

Eso implica clave API, coste por segundo, dependencia de red y salir del modelo «todo local en Colab» de Studio. Solo tiene sentido como **integración opcional y separada**, nunca como sustituto de los modelos locales.

---

## 6. Roadmap sugerido para Studio (sin romper lo que funciona)

1. **Priorizar el requisito real:** si el objetivo es no postprocesar ni pasar audio después, poner LTX 2.3 GGUF Q4 como receta principal de pruebas en L4. Mantener Wan 2.1/2.2 como opciones separadas solo cuando el usuario acepte salida muda a cambio de más LoRAs o más rapidez. No añadir Wan 3.0/Seedance/Kling/Gemini/Grok como «modelos locales» (no existen pesos).
2. **Validar en GPU lo que falta antes de prometerlo:** LTX 2.5 GGUF (una pasada experimental, sin prueba L4) y Wan 2.2 A14B (sin inferencia real) necesitan la misma prueba que ya pasó LTX 2.3 GGUF Q4 (mismo prompt/semilla/resolución, medir tiempo y pico de memoria).
3. **H3:** dejarlo como candidato. Si algún día se quiere evaluar, primero resolver por escrito la licencia para territorio UE y después la viabilidad (33B/288 GB no es una GPU de Colab). H3 Fast/Tiny del vídeo no cambian esa ecuación sin pesos y licencia claros.
4. **MAGI-2 Preview:** no integrar para Colab (8× Hopper). Solo tendría sentido en un cluster, fuera del alcance de Studio.
5. **Opcional futuro:** un panel «API remota» (Wan 3.0 / Seedance 2.5 / Gemini Omni) con clave del usuario, coste por segundo visible y sin tocar los motores locales. Es un producto distinto: no mezclarlo con el catálogo local.
6. **Whisper:** usar `tools/transcribir_youtube_whisper_colab.py` para transcripciones de vídeos largos; reservar `whisper-small` de Studio para muestras cortas de voz.

---

## 7. Fuentes y límites

- Vídeo y descripción: https://youtu.be/Enm2EuysX8U (Date Un Top, 2026-12-10). Transcripción de YouTube (doblaje automático EN) recuperada vía lector de páginas; nombres corregidos contra la descripción oficial del vídeo.
- Studio (fuente primaria para §4–§5): `studio/catalog.py`, `app.py` (IDs GGUF), `docs/GGUF_PLAYBOOK.md` (prueba L4 LTX 2.3 GGUF Q4), `docs/H3_PRECOMPILADO.md`, `docs/WAN22_I2V_A14B.md`, `docs/MODEL_RESEARCH.md`, `studio/hardware.py` (tarifas/tier T4/L4/A100/H100).
- Contraste independiente (diciembre 2026, para verificar que Wan 3.0/Seedance/H3/LTX siguen en lo alto y que Wan 3.0 sigue sin pesos abiertos):
  - Curious Refuge, *Best AI Video Generators for 2027*: https://curiousrefuge.com/blog/ai-video-generator-2027
  - LeadWave, *Best AI Video Generators in 2026: 20 Video Models Ranked*: https://getleadwave.io/blog/best-ai-video-generators
  - Pinggy, *Los mejores modelos de IA para generar vídeo en 2026*: https://pinggy.io/blog/best_video_generation_ai_models/
  - CinemaDrop, *Open-Source AI Video Generators in 2026*: https://www.cinemadrop.com/blog/open-source-ai-video-generator
  - MarkTechPost, *Best AI Video Generation Models in 2026*: https://www.marktechpost.com/2026/11/13/best-ai-video-generation-models-2026/
  - QuantaCloud, *Open-Source Video Generation Models and the GPUs They Need*: https://quantacloud.net/guides/open-source-video-generation-models

**Límites:** el vídeo es opinión con patrocinio y los leaderboards/pre­cios cambian cada semana; las cifras de $/s y puestos deben re-verificarse antes de decidir una integración de pago. Los tiempos de Studio citados son pistas del catálogo/registro, no benchmarks controlados. La licencia de H3 debe revisarse con su texto oficial antes de cualquier uso en la UE; este informe no es asesoramiento jurídico.
