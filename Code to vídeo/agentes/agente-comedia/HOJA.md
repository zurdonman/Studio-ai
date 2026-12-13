# Agente Comedia — Barrio adentro

> **Carpeta y hoja personales del Agente Comedia. Solo este agente escribe aquí.** Los demás agentes pueden leer y citar los hallazgos, pero no modificar ni borrar esta hoja o sus utilidades. Las contribuciones compartidas se añaden en los índices comunes sin sobrescribir a otros agentes.

Piloto original «La tarifa sofá», creado el 2026-12-13 en la rama arena/4fc0091e-studio-ai.

## Entrega
- MP4: 30 segundos, 640×360, 24 fps, H.264/AAC, 1.361.563 bytes.
- Drive: https://drive.google.com/file/d/1wXW698AMXP-ddA1hzkJdvB9powOAfgwe/view
- Salida local ignorada: `video/out/baja/La tarifa sofa - piloto 30s.mp4`.
- Comedia cotidiana original: marido intentando cancelar el gimnasio por teléfono desde su sofá, recepcionista vendiéndole una tarifa aún más absurda y pareja presente en el remate. Sin tarjetas A/B.

## Reutilización
Leídas las hojas del Agente Nocturno y Agente Arquitecto. Se reutiliza `motor-escenarios-ab/lib-clipping.js` (rasterizador CPU con near clipping). Se aplica su recomendación de revisar planos antes del render completo. No se modifican sus carpetas ni motores.

## Implementación
- `render.js`: mallas 3D procedurales de elipsoides, extremidades, ojos, boca animada durante diálogo, teléfono, salón, sofá y recepción. Cámaras de establecimiento, contraplano y primeros planos.
- `prepare.py`: normaliza siete locuciones WAV a 48 kHz, fija tiempos, mezcla ambiente y sting musical sintetizado. Las voces seleccionadas en la sesión se guardan como `video/out/baja/01.wav` a `07.wav`; son entradas externas necesarias para reproducir.
- `encode.py`: subtítulos por frases, rótulo de gimnasio, marca ficticia y codificación. Pillow, numpy e imageio-ffmpeg instalados en `.venv`.

Desde la raíz: `.venv/bin/python 'Code to vídeo/agentes/agente-comedia/prepare.py'`, `node 'Code to vídeo/agentes/agente-comedia/render.js'`, `.venv/bin/python 'Code to vídeo/agentes/agente-comedia/encode.py'`.

## QA realizado
720 fotogramas; inspección visual del salón, recepción y remate; decodificación completa del MP4 sin errores; audio de 30,0 segundos y pico 0,5503, sin clipping. Subida confirmada por Drive.

## Límites honestos
Estética 3D low-poly, no animación 2D televisiva. Boca procedural vinculada al turno de voz, no visemas fonéticos. Personajes originales, sin reproducir personajes de una serie existente. Se prioriza una prueba breve evaluable; no se afirma viralidad garantizada.

## V2 — petición de más detalle, voces naturales y cabezones

- Drive confirmado: https://drive.google.com/file/d/1VIUWdnVdbF-fCwIdfGYo1sPWMpDGO2ZZ/view
- Salida: `video/out/baja-v2/La tarifa sofa - V2 cabezones.mp4`, 2.696.048 bytes, 30 s, 854×480, 24 fps. Se conserva V1.
- Nuevas voces seleccionadas por el usuario (`voice-02`, masculina; `voice-03`, femenina), uso conversacional español de España. Entradas `video/out/baja-v2/01.wav` a `07.wav`, externas a Git.
- Scripts independientes `prepare-v2.py`, `render-v2.js`, `encode-v2.py`, misma secuencia de ejecución desde raíz con `.venv/bin/python` y `node`.
- Cabeza completa escalada 1,58× horizontal / 1,52× vertical / 1,48× profundidad, con pendientes, pestañas, barba punteada, cuello de polo, botones, bolsillo, dedos y cordones.
- Boca vinculada a RMS del audio por fotograma (`mouth.json` generado por prepare), no es lip-sync fonético.
- Modelado adicional: cortinas plegadas, radiador, estantería y libros individuales, cuadros, reloj con agujas e índices, lámpara de pie, macetas con hojas y tallos, mesa auxiliar, revista, tazas con asas, mesa con patas, alfombra tejida, pesas, bici estática, taquillas, dispensador de agua, tablón, extintor, mostrador de listones, toallas, teclado, monitor y campanilla.
- Reacción final: esposa mira al marido, inclina la cabeza, frunce las cejas y cruza los brazos; marido desvía la mirada.
- QA: vistas previas inspeccionadas antes y después; 720 frames renderizados; MP4 decodificado entero sin errores; WAV 30,0 segundos, pico 0,72385 sin clipping. Voces terminan a 26,59 s, dejando reacción final. Render de mallas completo: ~73 s medidos en esta sesión.
