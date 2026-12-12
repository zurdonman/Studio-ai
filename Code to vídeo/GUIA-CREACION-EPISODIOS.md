# Guía práctica de creación de episodios (guion, audio, 3D, oráculo y salto de calidad poligonal)

> **Contexto del ciclo de 3 agentes:** Esta guía recoge paso a paso cómo se diseñó, validó y generó el Episodio 04 (*«La Estación Cero»*, 2:00 min con diálogos en español y cierre A/B), junto con **el feedback directo del usuario sobre esta entrega** para que el Agente 2 y el Agente 3 lleven el siguiente episodio a un nivel visual superior sin romper la velocidad ni el determinismo.

---

## 1. Feedback del usuario tras revisar «La Estación Cero» (punto de partida obligatorio)

- **Qué gustó y hay que mantener:**
  - La estructura del **guion** y el **orden narrativo** de las escenas.
  - Los **diálogos en español a dos voces** con identidad distinta (campo vs sala de control).
  - La mecánica final **A o B** invitando a comentar sin dar *spoilers*.
- **Qué falta mejorar en las siguientes rondas:**
  - **Mayor calidad visual en la animación y en los polígonos** (subir el nivel de detalle geométrico, articulación de movimiento, texturas/materiales y resolución respecto al acabado prismático básico de cajas `addBox`).

---

## 2. Cómo se diseñó el guion y el ritmo de escenas (receta de 120 s)

Para que un vídeo largo vertical (`120 s`) no pierda retención, cada escena debe durar **menos de 4,5 s por plano** (32 cortes en total en el Episodio 04) y alternar ubicaciones físicas:

1. **Acto 1 — Gancho y premisa (`0–19 s`, Andén ↔ Sala de control):**
   - Arrancar con una acción física concreta en el frame 0 (*«bajar al andén cerrado desde 1998»*) + línea de texto en 3–4 palabras.
   - Presentar la segunda voz por radio respondiendo en el segundo turno.
2. **Acto 2 — Primera anomalía visual (`19–45 s`, Andén ↔ CÁM 02 IR):**
   - Mostrar lo que el personaje **no ve**: cambiar a cámara fija nocturna (`CÁM 02`) revelando la silueta detrás antes de que vuelva la imagen normal.
3. **Acto 3 — Encierro y primer contacto (`45–75 s`, Vagón ↔ Sala de control):**
   - Cambiar de espacio abierto a espacio estrecho (interior de un vagón).
   - Usar el recurso de *«algo mira desde fuera de la ventanilla»* en lugar de exponer un cuerpo rígido caminando de frente.
4. **Acto 4 — Persecución y ruptura (`75–108 s`, Túnel de servicio ↔ Subestación):**
   - Cortes más rápidos (`2,0–3,0 s`), parpadeo eléctrico, golpes metálicos y aviso del operador por radio.
5. **Acto 5 — Silencio súbito + Clímax + Cierre A/B (`108–120 s`):**
   - **2 s de silencio casi total (`×0,12`)** justo antes del impacto acústico y el estrobo rojo (`111,0 s`).
   - **Freeze sin spoiler (`111,7–120,0 s`)** con pregunta clara y dos opciones contrastadas (**Opción A** vs **Opción B**) pidiendo voto en comentarios.

---

## 3. Pipeline de producción exacto (orden recomendado)

1. **Voces y tiempos reales primero (nunca al revés):**
   - Registrar voces distintas con `add_voice` (ej. `voice-01` femenina en campo, `voice-02` masculina en control).
   - Generar los clips en `generate_speech`, recortar silencios iniciales/finales y remuestrear a **`48 000 Hz` mono**.
   - Medir la duración exacta de cada clip con `sox`/`wave` en Python y escribir la línea temporal de diálogos **antes** de fijar los cortes de cámara en `plan.json`.
   - Dar personalidad distinta a la segunda voz: en `episodio-04-estacion-cero/audio.py` la voz de sala de control lleva filtro telefónico/radio (`highpass=260, lowpass=4800`) + un *squelch* (`100 ms` antes) y toda la cama ambiental hace *ducking* automático al `28 %` mientras habla cualquiera de los dos.
2. **Subtítulos karaoke palabra a palabra:**
   - Trocear cada intervención en bloques de **`<= 21` caracteres** (`<= 3–4` palabras por bloque).
   - Pasar **siempre** `.toUpperCase()` antes de `drawText()` (la fuente 5×7 no tiene minúsculas y pinta `?`), evitar `Ü` (diéresis) y validar todo con `node ../check-text.js plan.json` (~110 ms).
3. **Oráculo de escena y contrato (`oracle.js`):**
   - Ejecutar `node qa.js` antes de renderizar: valida cortes `<= 4,5 s`, ausencia de solapes entre diálogos, ancho de subtítulos, contraste de tarjeta A/B (`validateChoiceCard`) y colisiones cámara–muro.
   - Durante el render de prueba (`--only 0 260 710 ...`), el oráculo proyecta las cajas clave (`inspectEntityVisibility`) y verifica en `R.depth` que la entidad o los monitores realmente están en cuadro y sin oclusión.
4. **Inspección visual de 1 still por cada cámara nueva:**
   - **Nunca lanzar los 2.880 frames a ciegas.** Sacar 1 PNG por cámara nueva con `node main.js --only ...` (~0,6 s) y abrirlos con `read_file`. Así se detectaron y corrigieron: textos minúsculos `?`, ángulo `yaw` invertido de los ojos en la ventanilla, cartel tapado por el techo y cámara demasiado cerca del monitor CRT.
5. **Render paralelo + Encode + QA final:**
   - `node main.js --out /tmp/ctv_ep04/frames` (2 procesos en paralelo sobre `lib-clipping.js`: **97,3 s** para 2.880 frames a `432×768`).
   - `python3 audio.py /tmp/ctv_ep04/audio.wav` (120,00 s a 48 kHz).
   - `node qa.js --frames-dir ... --audio ...` → `QA: TODO CORRECTO`.
   - FFmpeg `libx264 -crf 19 -pix_fmt yuv420p` + `aac 192k 48kHz` + `-movflags +faststart` (**59,2 s**, `44 MB` finales).

---

## 4. Cómo subir la calidad poligonal y de animación en las siguientes rondas

El motor propio (`lib-clipping.js`) rindió 2.880 frames en 97 s usando solo ~33 ms/frame, lo que deja **mucho margen de CPU** para elevar el acabado visual sin salirnos de un presupuesto de 3–5 minutos por episodio:

### 0. Fábrica de modelos 3D reales sin Blender dentro del sandbox (`sculta-3d`) — ¡NUEVO!
Probado en este mismo sandbox: **`npm install sculta-3d`** (1,6 MB, cero dependencias, WASM puro) permite modelar *props*, arcos, vehículos, consolas y figuras con geometría compleja en **15–40 ms**, validando colisiones antes de animar:
- Primitivas y operaciones clave: `arc_tube`, `pipe`, `torus`, `revolve`, `loft`, `sweep`, `bevel("top_rim", w)`, `subsurf(levels=1)`, `deform("bend"|"twist"|"taper")`, `text3d(...)`, `cut(...)` / `add(...)` (CSG booleano *watertight*).
- **Flujo recomendado para el Agente 2 y 3:**
  1. Diseña cada *prop* o módulo de escenario en un `.sculta` y previsualízalo al instante en 4 vistas SSAO con `npx sculta eval --scene --critique --out prop.glb --render prop.png --size 640 prop.sculta` (tarda ~40 ms).
  2. Aprovecha `--critique` / `sculta lint --json` para detectar piezas interpenetradas o flotantes antes de renderizar el vídeo.
  3. **Cómo meterlo en `lib-clipping.js`:** prefiere exportar **`.glb`** (glTF 2.0 ya viene **triangulado**, en coordenadas **`Y-up`** idénticas a `lib-clipping.js`, y conserva `baseColorFactor` PBR por material). Si usas `.obj`, recuerda que Sculta escribe **`Z-up`** (hay que mapear `(x, y, z) -> (x, z, -y)`) y emite polígonos N-gon (hay que triangular en abanico).
  4. **En Colab/local con Three.js:** el mismo `.glb` con `unwrap()` y jerarquía de nodos (`group()` / `inst()`) entra directo en `GLTFLoader`.

### A. Si sigues usando el rasterizador software (`lib-clipping.js`)
1. **Más primitivas curvas (no todo cubos):** añade helpers `addCylinder(cx,cy,cz, r, h, segs=10)`, `addArchVault(...)` (bóveda semicircular del túnel con 8–10 dovelas) y `addCableCatenary(...)` (cables colgando del techo con 6 tramos parabólicos). Multiplicar de 1.200 a **3.500–4.500 triángulos** solo sube el tiempo de render ~1,5×–2× y elimina por completo la sensación de «bloques Minecraft».
2. **Articulación real en 3D (jerarquía de pivotes):** añade un helper `addLimb(pivot, rotX, rotZ, len, r)` para brazos, antebrazos, muslos, pantorrillas y cabeza que giren según `t`. Ver una puerta corredera abrirse por partes, un ventilador girar o a una figura girar la cabeza hacia cámara cambia por completo la percepción de «animación».
3. **Sombreado y detalle por superficie:**
   - En lugar de paredes planas de un solo tono, divide fachadas y suelos en losetas/paneles con **micro-variación de luminancia y juntas oscuras**, manchas de humedad cerca del suelo (`y < 0.5`) y reflejo especular falso sobre raíles metálicos y charcos.
   - Añade **conos de luz translúcidos** (mezcla aditiva suave en triángulos frontales) saliendo de linternas y focos colgantes.
4. **Subir la resolución a `540×960` (o `720×1280` en piezas de 45–60 s):**
   - `432×768` fue conservador (97 s para 2 min). En `540×960` el coste estimado para 2 min es de **~150 s**, con bordes de texto y geometría mucho más nítidos.
5. **Post-procesado cinematográfico en el framebuffer:**
   - *Bloom* suave (desenfoque ligero sobre píxeles `> 235` de luces/ojos/chispas), viñeteado orgánico y aberración cromática de 1–2 px en los planos de impacto o interferencia IR.

### B. Si el siguiente agente corre en entorno con GPU/Chrome (Colab / local)
- Usar **`Three.js + paprika3d`** (ver `README.md` secciones 1–3) con modelos **GLTF/VRM** (`three-vrm` / `Ara 3D`), iluminación PBR con sombras suaves (`PCFSoftShadowMap`), *post-processing* `EffectComposer` (Bloom + SSAO + FilmGrain) y *lip-sync* real (`lipsync-2d`). El guion por tablas (`CUTS` + `DIALOGUES` + `plan.json` + `audio.py` a `48 kHz`) es **100 % reutilizable** encima de Three.js.
