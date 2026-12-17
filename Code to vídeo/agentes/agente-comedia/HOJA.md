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


## REC reconstruido — nueva rama arena/e05d2bb4-studio-ai

- Usuario autorizó reconstruir desde cero al no estar las fuentes anteriores en la rama nueva. Fuente independiente `rec-reconstruido/`, sin modificar motores ni trabajo ajeno.
- 72 s, vertical 720×1280, 24 fps, 1728 fotogramas; primera persona, puerta/pestillo/mesa animados y entidad Sculta del repositorio. Render nativo 432×768, escalado en montaje. Cuatro locuciones españolas nuevas, 49,4 s.
- Animatic completo a 24 fps generado con audio antes del render final. Inspección visual por mosaico de 18 planos y secuencias temporales de acciones. No se afirma visionado audiovisual íntegro ni simulación física completa. Blender no instalado/usado.
- QA de trayectorias y anclas superado; decodificación completa sin errores. 5.513.512 bytes; SHA256 `a7fbe8915467e33f061bd2d3a1a440fbefa5892a037b8e294d04f8e9945d45bf`.
- Vídeo Drive: https://drive.google.com/file/d/1Y0PDphpK2oeSkpipKYDjPE7eJrPADc6j/view
- Respaldo fuentes y WAV: https://drive.google.com/file/d/1eAgzB3QQ3GEy1fpUkpFmdwd17uaWFr2e/view
- Las salidas bajo video/out están ignoradas; usar respaldo para recuperar audios al cambiar de espacio de trabajo.


## REC — NO BAJES: capítulo abierto entregado

- Rama `arena/e05d2bb4-studio-ai`. Petición: más tiempo, compañero visible, entrada y fenómenos paranormales, subida, salida inferior bloqueada y cambio de ruta; NO azotea ni huida resuelta.
- Fuente independiente `rec-capitulo-abierto/`; mantiene `rec-reconstruido/` y motores compartidos sin alterar.
- Entrega: 120 s, 2880 frames, 24 fps, 720×1280 (render CPU 432×768 escalado), 14.654.140 bytes. SHA256 `40d4a9840ed5d98a1adf7c1e5bd977d67d4ec6f40d29877f3a6c00030238132d`. Decodificación completa OK.
- Dani visible, derivado del humano Sculta del repositorio; dos escaleras reales de 14 peldaños, puertas con pivotes, hueco de habitación lateral, barras en la salida y pomo final que se mueve cuando retira la mano. Siete TTS nuevos, 85,2 s de diálogo; subtítulos y sonido.
- Bucle completado: previews, corrección de piernas cruzadas/apoyos/cadencia, variedad de cámaras, animatic completo a 24 fps con audio, revisión temporal de acciones, corrección de puerta y hueco, render final y muestras del MP4 codificado. No se afirma visionado audiovisual integral, fotorealismo, colisión exhaustiva ni visemas. No usa Blender.
- Vídeo: https://drive.google.com/file/d/1EbuDsUGo9QyN7g8bZvWTyaDg-ZmSxwWX/view
- Fuentes y audios: https://drive.google.com/file/d/1_GmwHVUcs3UvoJtmjZA1vT0B70Hav8P3/view
- La historia termina dentro del segundo piso ante una puerta cerrada. Siguiente ampliación debe partir de ahí sin asumir salida al exterior.

## 2026-12-13 — REC: directo calle + actuación (150 s)

Entrega independiente en `rec-directo-calle/`, preservando las fuentes de 72/120 s. 36 s iniciales de fachada/directo, recomendación de seguidores, conversación con el cámara y entrada. Orientación cabeza/cuerpo al hablar/escuchar, gestos con codo, parpadeos, asentimientos; plano final abierto para evitar cara recortada. Final dentro, sin azotea ni escape.

MP4: 150 s, 3600 frames, 24 fps, 720×1280 (render nativo 432×768), 17934945 bytes. SHA256 `b0fe637742429fef7df80832b4893ff3ba25348b0ab78158192b4258c1459360`. Decodificación íntegra OK, animatic y vistas/secuencias temporales muestreadas revisadas; no visionado/escucha audiovisual íntegros. Personaje estilizado, labios por volumen; QA yaw no es QA de pupilas ni colisiones.

Drive vídeo: https://drive.google.com/file/d/1TglxgvaZOBf1v9vmRsIaKnpFWKkJHU1T/view

Sincronizado main `d7495b3` en esta rama conservando cambios propios y ajenos; el primer intento necesitó profundizar el historial superficial antes del fast-forward correcto.
Respaldo fuentes/audios/QA (42 archivos, 24834845 bytes): https://drive.google.com/file/d/10Fki1Q6RE3y0XEXTfO1P3MlWry8sPjDu/view

## 2026-12-13 — REC culto y ventana: entrega real

`rec-culto-ventana/`: nueva versión 4:27, independiente. Recuperados WAV de respaldo de calle desde Drive; nueve tomas nuevas usadas, 210,16 s de diálogo sin solapamientos. Corrección de barrotes interiores soldados, voces de susto/urgencia, salón con altar/seis participantes que giran simultáneamente con ojos rojos, puerta izquierda/escalera, habitación/puerta cerrada/armario que se desplaza, corredor con puertas y parada ante ventana con pregunta hablada y cartel para viewers. Ninguna elección ejecutada.

Render 432×768 → MP4 720×1280, 24 fps, 6408 frames, 267 s, 28007315 bytes. SHA256 `a54ff671d999ba49e033e19717d64ebcab7b982c77b7a6e757d5030e4067b56c`. Decodificación íntegra OK; vistas individuales y secuencias muestreadas revisadas. Se corrigieron pared ocultando escalera, pies bajo planta superior, trayectoria por armario y planos ocultos. Estilizado, TTS, contacto aproximado sin IK dedos; no visionado audiovisual íntegro ni prueba exhaustiva de colisiones.

Vídeo Drive: https://drive.google.com/file/d/1XTDPMdfVPPvDXzwElDACWoSDyBj5FwVf/view
Respaldo completo (61 archivos, 9107854 bytes): https://drive.google.com/file/d/1q54QthXwIxJNhciAR6oREy_qX5Vp5ZZu/view
