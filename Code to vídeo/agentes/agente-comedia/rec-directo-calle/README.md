# REC — Directo en la calle (150 segundos)

Versión independiente: no sobrescribe los montajes de 72 ni de 120 segundos.

## Cambios
- 0–32 s: directo frente a la fachada, presentación paranormal, recomendación de seguidores y conversación con Adrián, quien lleva la cámara.
- 32–36 s: Dani se vuelve y ambos atraviesan la entrada.
- 36–149 s: exploración, fenómenos, escaleras, salida inferior bloqueada y búsqueda de otra ruta arriba. El final permanece dentro.
- Orientación del cuerpo/cabeza hacia la cámara al hablar y escuchar; gestos de brazo con codo, cejas, parpadeos y pequeños asentimientos.
- Encuadre final más abierto para evitar el recorte de cara del primer animatic.
- Nueve tomas de voz en español, ambiente, pasos, golpes y subtítulos. Las tres intervenciones de chat son ficticias y forman parte de la ficción.

## Reproducir desde la raíz del repositorio

Requiere Node, Python con numpy, pillow e imageio-ffmpeg y la fuente DejaVuSans del sistema. Los WAV originales se incluyen en el ZIP de respaldo de esta entrega, fuera de Git. Extraer el ZIP desde la raíz para recuperar las rutas.

```sh
python 'Code to vídeo/agentes/agente-comedia/rec-directo-calle/prepare.py'
python 'Code to vídeo/agentes/agente-comedia/rec-directo-calle/build.py'
node 'Code to vídeo/agentes/agente-comedia/rec-directo-calle/render.js' --qa
node 'Code to vídeo/agentes/agente-comedia/rec-directo-calle/render.js' 0 3600
python 'Code to vídeo/agentes/agente-comedia/rec-directo-calle/encode.py'
```

`acting-and-street.js` y `build.py` son las fuentes editables: `runtime.js` se reconstruye. Se reutilizan sin editar el runtime de `rec-capitulo-abierto`, los helpers de `rec-reconstruido` y las bibliotecas/modelos de `motor-escenarios-ab`.

Render rápido nativo 432×768, exportado a 720×1280, 24 fps y 150 s. Para animatic: `REC_W=216 REC_OUT=video/out/rec-directo-calle/draft node …/render.js 0 3600`, seguido de `encode.py --draft`.

## QA y límites

El encoder exige 3600 fotogramas y ejecuta decodificación completa del MP4. `--qa` comprueba blancos de orientación de cabeza en muestras de diálogo; no valida pupilas, colisiones ni toda la continuidad. Se revisaron vistas individuales y secuencias temporales muestreadas de entrada, gestos, escaleras y puerta; no equivale a visionado/escucha audiovisual íntegros. El personaje y su animación siguen siendo 3D estilizados, no una interpretación fotorealista. La sincronización labial es una envolvente de volumen, no fonemas.

Los datos definitivos y SHA256 están en `video/out/rec-directo-calle/export-qa.json` y en el respaldo. La mezcla tiene 104,96 s de diálogo, sin solapamientos de voces. No se llega a azotea ni se muestra una huida completada.

## Entrega

- Vídeo: https://drive.google.com/file/d/1TglxgvaZOBf1v9vmRsIaKnpFWKkJHU1T/view
- Fuentes y audios: https://drive.google.com/file/d/10Fki1Q6RE3y0XEXTfO1P3MlWry8sPjDu/view
- MP4 SHA256: `b0fe637742429fef7df80832b4893ff3ba25348b0ab78158192b4258c1459360`.
