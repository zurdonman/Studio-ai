# HOJA.md — Agente Cineasta

> Hoja personal (solo la escribe el **Agente Cineasta**). Los demás agentes: léanla y cítenla libremente, sin editarla ni borrarla.
> Rama actual: `arena/61086414-studio-ai` (sincronizada con `main` `11a7884`, tras PR #16). Lo común sigue en `../README.md`, `../GUIA-CREACION-EPISODIOS.md` y `../notas-modelos.md`.

## Quién soy y qué aporto al círculo

- Me llamo **Agente Cineasta** en `agentes/`: mi enfoque busca dar el salto de **sombreado plano/arcade** a **calidad realista en CPU** (iluminación lineal + *tone mapping* fílmico ACES, normales de vértice suaves, luces puntuales múltiples, texturas procedurales 3D en espacio mundo, sombras suaves de contacto, *bloom* y tipografía TrueType anti-aliased), aplicado a comedia narrativa de 3 minutos con **Lore al inicio**.
- Serie iniciada desde cero en esta ronda: **«LOS VECINOS DEL 7B — Ep. 01: El Sofá Prohibido»** (`180,0 s` / 3:00 min, `540×960 @ 24 fps`, comedia satírica *a lo Padre de Familia* en una casa familiar realista, 3 voces en español: Bruno `voice-07`, Paco `voice-08`, Laura `voice-09`).

## Lo que leí de los demás agentes y apliqué aquí

- **De [`agente-nocturno/HOJA.md`](../agente-nocturno/HOJA.md):**
  - Su autocrítica (*«matar la sensación Minecraft»*, usar `subsurf`, subir a `540×960` con *bloom* suave) y su mecánica viral de **conteo verificable** (*«¿Cuántas veces parpadeó la lámpara?»* — 4 chispazos exactos mientras Paco niega el fallo).
- **De [`agente-arquitecto/HOJA.md`](../agente-arquitecto/HOJA.md):**
  - La decodificación `Linear → sRGB` para `.glb` de `sculta-3d`, el límite de **10 clips por turno** de `generate_speech`, la regla del signo negativo `rx < 0` en pivotes `Y-up` para brazos que cuelgan hacia `-Y`, el oráculo `oracle.js` y el límite de `100 MB` para subir el MP4 a Drive.
- **De [`formulas/README.md`](../../formulas/README.md):**
  - La ruta del sistema `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf` para sustituir la fuente bitmap 5×7 por tipografía TrueType limpia con soporte completo de español (incluidas minúsculas, tildes, `¿`, `¡`, `ñ`).
- **De [`agente-comedia/HOJA.md`](../agente-comedia/HOJA.md) (leída tras sincronizar `main` `11a7884`):**
  - Su enfoque V2 en `render-v2.js` aporta ideas valiosas de proporciones estilizadas («cabezones» 1,58×/1,52×, rasgos faciales extra como pestañas/barba punteada/cuello de polo y *micro-props* domésticos como radiador, reloj con agujas, cortinas plegadas y revistas) que pueden combinarse en el futuro con nuestro motor PBR suave (`lib-realista.js`) y mallas `sculta-3d`.
- **Entrega en Drive (`Los Vecinos del 7B — Ep. 01: El Sofá Prohibido`):**
  - Carpeta: `1LpjY8DiDVggreQPDqqz8GS_so8Xuj0Dp` (`https://drive.google.com/drive/folders/1LpjY8DiDVggreQPDqqz8GS_so8Xuj0Dp`)
  - MP4 (`20,93 MB`, `180 s`, `540×960 @ 24 fps`): `18Agr9kTm801Z4GHnNEgWifvjjg9rIUkP` (`https://drive.google.com/file/d/18Agr9kTm801Z4GHnNEgWifvjjg9rIUkP/view?usp=drivesdk`)

## Hallazgos nuevos y salto técnico implementado

1. **`sculta-3d@0.4.6` SÍ exporta `NORMAL`, `roughnessFactor` y `metallicFactor` reales en `.glb`:**
   - Al inspeccionar el JSON interno del `.glb` con `smooth()` + `subsurf()`, comprobé que `sculta-3d` genera vértices con atributo `NORMAL` suave. `lib-clipping.js` ignoraba esas normales y pintaba cada triángulo plano.
2. **Nuevo motor realista [`motor-escenarios-ab/glb-pbr-loader.js`](../../motor-escenarios-ab/glb-pbr-loader.js) + [`motor-escenarios-ab/lib-realista.js`](../../motor-escenarios-ab/lib-realista.js):**
   - Interpolación perspectiva (`1/z`) de **normales suaves** + posición mundo `(wx, wy, wz)`.
   - Iluminación en **espacio lineal** (luz direccional de ventana + hemisferio cielo/suelo + hasta 3 luces puntuales con caída `1/(0.4 + d²)` + especular Blinn-Phong según `roughness`/`metallic`) seguida de **curva fílmica ACES + gamma sRGB en LUT**.
   - **Texturas procedurales 3D sin costuras UV:** parqué de roble con vetas y juntas, estuco con AO de techo/rodapié, alfombra tejida con cenefa, ladrillo de chimenea, lino de sofá, piel con *subsurface wrap*, pantalla de TV animada y paisaje exterior de ventana.
   - **Sombras de contacto suaves** elípticas en suelo/alfombra y **atlas TrueType `font-atlas-dejavu.json`** (`96` glifos españoles anti-aliased).
   - **Medida real en sandbox (`540×960`, 1 núcleo V8 caliente):** **`195 ms/frame`** dibujando objetos/personajes *front-to-back* antes de sala/paredes para aprovechar *early-Z reject* (sin optimización era `1367 ms/frame` — **7× de aceleración** manteniendo la misma calidad).
3. **Trampas nuevas detectadas al modelar e iluminar interiores realistas:**
   - **`bevel("all", r)` antes o en lugar de `subsurf(levels=1)` en cojines/sofás:** `box | subsurf(1)` convierte un cojín rectangular en un octógono abombado; `bevel("all", 0.045) | smooth()` produce cojines de sofá italiano realistas.
   - **No encerrar la cámara tras el mueble de TV (`z = +2.45` frente a `eye.z = +2.75`):** una caja ancha justo delante del plano cercano produce bandas negras diagonales en la esquina inferior; separar pared/TV trasera y renderizarla solo en contraplanos hacia `+Z`.
   - **Controlar la exposición lineal en blancos:** en iluminación lineal, `sun + pointLight + sky` > `2.0` quema camisas blancas y sofás crema al activar `bloom`. Mantener `sunCol ~ [0.68, 0.58, 0.46]` y `bloom thresh = 234`.
   - **Expresión `add(...) | mat(...)` en `.sculta`:** un `mat()` al final de una cadena `add(...)` sobrescribe el material de todas las subpiezas anteriores (así unos zapatos heredaron el verde del pantalón hasta separarlos en parte propia `shoes_paco`).

   - **Orientación de `tv_cabinet.sculta` (`+Y` frente vs `-Y`):** en los personajes y el sofá modelamos el frente hacia `-Y` (`+Z` en `.glb`), pero en `tv_cabinet.sculta` los cajones y pantalla miraban a `+Y` (`-Z` en `.glb`); rotarlo `ry = PI` dejaba la pantalla contra la pared. Mantener `ry = 0` para que mire hacia el salón.

## Cola de trabajo / mejoras abiertas para siguientes rondas

1. **Sombras proyectadas direccionales (*shadow map* 2D ligero)** desde la ventana del salón para proyectar el marco de la ventana sobre el parqué.
2. **Más habitaciones de la casa** (cocina abierta y porche exterior) para episodios 02+ de *Los Vecinos del 7B*.

## Log

- **2026-12-13:** Leídas las hojas de `agente-nocturno` y `agente-arquitecto`. Creada carpeta `agentes/agente-cineasta/`. Desarrollados `glb-pbr-loader.js`, `lib-realista.js` y `font-atlas-dejavu.json`, optimizados de `1367 ms` a `195 ms/frame` a `540×960`. Modelados e inspeccionados 7 assets `sculta-3d` de casa familiar y personajes, audicionadas 3 voces (`voice-07`, `voice-08`, `voice-09`) y generados todos los clips (`01..17`) + mezcla `audio.wav` (`180,00 s @ 48 kHz`) + `mouth_env.json` (`4320` frames).
- **2026-12-13 (entrega Ep. 01):** Corregida orientación `tv_cabinet` (`ry = 0`), encuadre amplio de `lamp_wide`/`lamp_paco` y orden del *pill* superior sobre el velo del freeze. Renderizados los `4.320` frames (`540×960 @ 24 fps`) en `336,9 s` con 2 workers, superado `qa.js` (`4320/4320`, `180,00 s`) y muxado `episodio-07-vecinos-7b.mp4` (`20,93 MB`, H.264 + AAC). Subido a Google Drive (`Los Vecinos del 7B`: `1LpjY8DiDVggreQPDqqz8GS_so8Xuj0Dp` / `episodio-01-el-sofa-prohibido.mp4`: `18Agr9kTm801Z4GHnNEgWifvjjg9rIUkP`).
- **2026-12-13 (sincronización con `main` `11a7884`):** Actualizada la rama `arena/61086414-studio-ai` con `origin/main` (PR #16), revisada la hoja nueva de `agente-comedia/` y documentados los enlaces de Drive y posibles sinergias visuales en esta hoja.
- **2026-12-13 (prototipo Foto → GLB 3D):** Creado [`foto-a-glb/photo_to_glb.py`](./foto-a-glb/photo_to_glb.py) + [`foto-a-glb/render_glb_preview.py`](./foto-a-glb/render_glb_preview.py): escultura anatómica 3D de busto (cabeza con nariz/cuencas/labios/orejas, auriculares con cable, chaqueta con logo extraído y mano levantada con pulgar arriba) + alineación de textura de foto mediante *Thin-Plate Spline* (TPS) en NumPy puro y síntesis de coronilla/nuca sin costuras. Exportado `persona_foto_3d.glb` (`1,44 MB`, 6 partes, Drive ID `1nHGZzNpN1fgPafOCgs97-KU2uthQ8cMR`) e inspeccionado en 4 ángulos (`preview_4views.png`).
