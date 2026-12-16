# NO ABRAS EL DIRECTO — REC reconstruido

Reconstrucción independiente autorizada por el usuario después de no encontrarse las fuentes de los másteres anteriores en esta nueva rama. No modifica escenarios, motores, documentación ni másteres de otros agentes.

## Alcance

- 72 segundos; 18 unidades de plano/acción de 4 segundos (varias enlazan sin corte); 24 fps; vertical.
- Render 3D CPU de 432×768, entrega escalada a 720×1280. Animatic completo de 216×384, exportado a 360×640 con audio a 24 fps.
- Primera persona: la cámara recorre un pasillo de 18 m conectado a una sala. Puerta con bisagra, pestillo, manos en contactos, mesa de cuatro patas movida hasta la puerta y apartada al abrirse; ruta de huida despejada.
- Entidad Sculta original del repositorio: `motor-escenarios-ab/episodio-05-tunel-b/assets/entity_stalker.glb`. Ojos reducidos y materiales/animación adaptados en memoria. Apariciones breves, no acompañante visible durante toda la escena. En el ataque final hay contactos de pies parametrizados en tiempo real de película.
- Cuatro locuciones españolas nuevas (Adrián/Dani), 49,4 s en total, subtítulos, pasos, teléfono, golpes, respiración y sonidos no verbales sintetizados. Una quinta solicitud TTS no produjo audio y no se reutiliza ni reintenta.
- No usa Blender: las guías curadas de QA/cámaras se aplican como método, no como supuesta instalación del programa.

## Flujo reproducible

Desde la raíz del repositorio, con Node.js, Python y Pillow/numpy/imageio-ffmpeg instalados en un entorno virtual:

1. Restaurar `01.wav`, `02.wav`, `04.wav`, `05.wav` desde el respaldo de producción a `video/out/rec-reconstruido/`.
2. `.venv/bin/python 'Code to vídeo/agentes/agente-comedia/rec-reconstruido/prepare.py'`
3. `node 'Code to vídeo/agentes/agente-comedia/rec-reconstruido/render.js' --preview`
4. Animatic: ejecutar render.js de 0 a 1728 con `REC_W=216` y `REC_OUT=video/out/rec-reconstruido/draft`; ejecutar encode.py con `--draft`.
5. Revisar encuadres al inicio/mitad/final de cada plano y secuencias temporales de cierre, mesa, apertura, huida y ataque. No aprobar por el simple hecho de que un archivo se genere.
6. Render final: `node 'Code to vídeo/agentes/agente-comedia/rec-reconstruido/render.js' 0 1728`
7. `node 'Code to vídeo/agentes/agente-comedia/rec-reconstruido/qa.js'`
8. `.venv/bin/python 'Code to vídeo/agentes/agente-comedia/rec-reconstruido/encode.py'`

`shots.json` se genera al ejecutar el render; `timeline.json`, mezcla, fotogramas, mosaicos y vídeos son salidas ignoradas, no activos a añadir a Git.

## Revisión y límites

- Primera revisión encontró un error de disposición de vértices/normales en la nueva geometría procedural; corregido antes del animatic completo.
- Mosaico de los 18 planos revisado y secuencias temporales de puerta, empuje de mesa, irrupción, carrera y aproximación final inspeccionadas. Ojos de la entidad reducidos después de esa revisión y animatic actualizado.
- Comprobaciones de anclas/trayectorias: cámara dentro de límites laterales, altura válida, mesa apartada y puerta abierta antes de la huida. No es un motor de colisiones ni una prueba exhaustiva de intersección de todas las mallas.
- Los fotogramas temporales no equivalen a visionado audiovisual íntegro; no se afirma haber escuchado o visto de principio a fin el MP4 con una herramienta de reproducción.
- Estética 3D estilizada; no fotorealismo, captura de movimiento, simulación física completa ni lip-sync (no hay rostro humano hablando en pantalla).
- La aparición del cristal es una malla en el espacio de la ventana, no un espejo de trazado de rayos.
- Cada exportación registra tamaño, duración prevista, resolución y SHA256, y se decodifica completamente con FFmpeg antes de entregar.

## Entrega confirmada

Vídeo: https://drive.google.com/file/d/1Y0PDphpK2oeSkpipKYDjPE7eJrPADc6j/view

72 s · 1728 fotogramas · 720×1280 · 24 fps · 5513512 bytes. Decodificación completa sin errores. SHA256 `a7fbe8915467e33f061bd2d3a1a440fbefa5892a037b8e294d04f8e9945d45bf`.

Respaldo de fuentes y WAV confirmado: https://drive.google.com/file/d/1eAgzB3QQ3GEy1fpUkpFmdwd17uaWFr2e/view
