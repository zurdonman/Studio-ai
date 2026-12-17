# REC — El culto: decidid vosotros

Versión independiente de 267 s (4:27), vertical 720×1280, 24 fps, render nativo 432×768. Preserva los montajes anteriores.

## Contenido
- Conserva el directo exterior, la entrada, las apariciones y la salida bloqueada.
- Sustituye el diálogo incorrecto del cierre desde fuera: los barrotes están dentro y parecen soldados al marco.
- Nuevas voces de reacción al monstruo, urgencia y huida. Mezcla de 210,16 s de diálogo en 267 s, sin solapamientos entre interlocutores.
- Continúa a los 149 s, sin el antiguo CONTINUARÁ: puerta que abre, altar y seis participantes arrodillados que se giran simultáneamente con ojos rojos.
- Primera puerta izquierda, escalera, habitación superior, cierre de la puerta y armario que se desplaza ante ella; continuación por un pasillo con puertas.
- Se detienen ante una ventana. Pregunta hablada y cartel para viewers: saltar y salir o buscar un arma. No se ejecuta ninguna elección.

## Fuentes
- `continuation.js`: geografía, ruta nueva, apertura/cierre de puertas, asistentes y cámaras.
- `render.js`: composición con el runtime anterior, adaptaciones de actuación y piernas para la nueva ruta. No modifica los archivos anteriores.
- `prepare.py`: mezcla y timeline completos; toma los WAV antiguos de `video/out/rec-directo-calle` y los nuevos de `video/out/rec-culto-ventana`.
- `encode.py`: subtítulos, interfaz del directo y pregunta interactiva; exportación y decodificación de comprobación.
- `qa.js`: muestras de ruta, cota de planta superior, seguimiento del armario y parada final.

Desde la raíz del repositorio, con WAV de los respaldos extraídos y Python con numpy, pillow, imageio-ffmpeg:

```sh
python 'Code to vídeo/agentes/agente-comedia/rec-culto-ventana/prepare.py'
node 'Code to vídeo/agentes/agente-comedia/rec-culto-ventana/qa.js'
node 'Code to vídeo/agentes/agente-comedia/rec-culto-ventana/render.js' 0 6408
python 'Code to vídeo/agentes/agente-comedia/rec-culto-ventana/encode.py'
```

Requiere Node y DejaVuSans. Dependencias read-only: fuentes de `rec-directo-calle`/`rec-capitulo-abierto`/`rec-reconstruido`, bibliotecas y GLB de `motor-escenarios-ab`. No requiere Blender.

## Revisión y límites

Se revisan planos individuales y secuencias muestreadas; se corrigieron pared que tapaba la escalera, cota de pies en la nueva planta, recorte de empuje y trayectoria que pasaba por el armario. El armario sigue una trayectoria continua y Dani lo acompaña con los brazos extendidos. El contacto es aproximado: no simulación física ni IK de dedos. El segundo protagonista permanece como cámara en primera persona.

Es animación 3D estilizada; lipsync por envolvente de volumen. Las voces son tomas TTS y la intensidad de grito puede ser limitada; no se promete interpretación actoral realista. La QA geométrica y la decodificación no equivalen a visionado/escucha audiovisual íntegros ni a validación exhaustiva de colisiones. Los participantes del culto son figuras procedurales arrodilladas, no personajes riggeados completos.

Tres tomas fallidas en un turno anterior no existían en el snapshot. En esta producción se recuperó el respaldo anterior y se generaron nueve tomas nuevas con éxito; una toma adicional de subida fue rechazada y no se usa. Todos los diálogos que figuran en el timeline final tienen WAV real.

## Exportación entregada

Vídeo: https://drive.google.com/file/d/1XTDPMdfVPPvDXzwElDACWoSDyBj5FwVf/view

267 s, 6408 frames, 24 fps, 720×1280, 28007315 bytes. SHA256 `a54ff671d999ba49e033e19717d64ebcab7b982c77b7a6e757d5030e4067b56c`. Decodificación completa OK. Revisados fotogramas finales del culto, empuje y cartel de viewers, además de secuencias muestreadas de la ruta.

Respaldo fuentes/audios: https://drive.google.com/file/d/1q54QthXwIxJNhciAR6oREy_qX5Vp5ZZu/view
