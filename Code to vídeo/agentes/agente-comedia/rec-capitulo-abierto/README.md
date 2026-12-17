# REC — NO BAJES (capítulo abierto)

Ampliación independiente solicitada por el usuario. Mantiene intacta la fuente de `rec-reconstruido/` y no modifica motores ni activos compartidos.

## Historia y alcance

120 segundos, 24 fps, vertical. Adrián lleva una cámara y Dani lo acompaña como personaje 3D visible. Entran, suben, encuentran una puerta que se abre sola y una presencia; intentan volver a la salida, ahora bloqueada. Cambian de ruta y suben hacia el segundo piso. El final ocurre ante una puerta cerrada cuyo tirador gira después de que Dani retire la mano. No llegan a la azotea, no salen del edificio y no se resuelve la huida.

Se alternan encuadres laterales, frontales, seguimiento y detalles, en vez de mantener toda la secuencia detrás del compañero. El rótulo de archivo compartido permite el cambio entre puntos de vista.

## Implementación

- `render.js`: carga en modo lectura los helpers de `../rec-reconstruido/render.js` y ejecuta el runtime de este capítulo. No altera el corto anterior.
- `runtime.js`: edificio conectado con dos tramos de 14 escalones de 20 cm de alto y 28 cm de huella, descansillos/pasillos, salida bloqueada, puerta lateral con hueco y espacio interior real, barandillas, carteles, extintores, plano y huellas húmedas.
- Compañero: adaptación del humano Sculta `episodio-07-vecinos-7b/assets/paco_dad.glb`, con ropa oscura, proporciones ajustadas, piernas articuladas, manos en contactos y apertura de boca por envolvente del audio de Dani (no visemas fonéticos).
- Amenaza: `episodio-05-tunel-b/assets/entity_stalker.glb`, apariciones breves. Se reutiliza la adaptación de materiales/ojos del corto anterior.
- Contactos de pies fijados durante apoyo, ajuste a huellas de escalones y cadencia según velocidad. No es captura de movimiento ni simulación física completa.
- `prepare.py`: siete grabaciones nuevas, 85,2 s de diálogo, pasos de ambos personajes, teléfono, golpes, respiraciones, puerta y ambiente sintético. Dos solicitudes adicionales TTS no generaron audio y se excluyeron, sin reintentos de sus textos.
- `encode.py`: subtítulos, REC, montaje y final abierto; render CPU nativo 432×768 escalado a 720×1280. Animatic 216×384 exportado a 360×640, siempre a 24 fps.

## Bucle de revisión aplicado

1. Vistas iniciales: detectados apoyos y piernas cruzadas en cambios de dirección.
2. Ajustados contactos adelantados, cadencia, giro de pies y alcance/altura de pelvis; pies en el centro de los peldaños.
3. Sustituidas formas de pierna excesivamente afiladas; manos añadidas en los puntos de agarre.
4. Variados encuadres. Reencuadrado el detalle final para mostrar el tirador sin quedar oculto por Dani.
5. Animatic completo de 2880 fotogramas con mezcla de audio generado y decodificado.
6. Inspección de secuencias temporales de subida, descenso, salida bloqueada y mano que se aparta del tirador. Revisión de anclas y límites por fotograma.
7. Detectado encuadre demasiado cerrado de la puerta lateral; ampliado. Recortado hueco real en pared y limitado su giro hacia el lado válido. Refrescado el tramo 35–43 s del animatic.
8. Render final separado del animatic, comprobación de muestras codificadas y decodificación completa antes de entregar.

La inspección de secuencias de fotogramas no equivale a visionado audiovisual completo con reproducción y escucha. El QA de anclas no acredita ausencia de todas las intersecciones de mallas. Estética 3D estilizada, no fotorealismo. No se utiliza Blender ni se afirma que las guías instalen un motor.

## Reproducción

Desde la raíz, con Node y entorno Python con Pillow, numpy e imageio-ffmpeg:

1. Restaurar WAV `01`, `02`, `03`, `05`, `06`, `07`, `08` desde el respaldo a `video/out/rec-capitulo-abierto/`.
2. `.venv/bin/python 'Code to vídeo/agentes/agente-comedia/rec-capitulo-abierto/prepare.py'`
3. `node 'Code to vídeo/agentes/agente-comedia/rec-capitulo-abierto/render.js' --preview`
4. `node 'Code to vídeo/agentes/agente-comedia/rec-capitulo-abierto/render.js' --qa`
5. Animatic: render de 0 a 2880 con `REC_W=216 REC_OUT=video/out/rec-capitulo-abierto/draft`, seguido de `encode.py --draft`.
6. Revisar y corregir. Final: `node 'Code to vídeo/agentes/agente-comedia/rec-capitulo-abierto/render.js' 0 2880`, seguido de `encode.py`.

Las salidas y WAV están ignorados bajo `video/out/`, no se añaden a Git. Respaldar fuentes y WAV juntos en Drive para permitir futuras ampliaciones. Los activos del motor compartido se consumen sin alterarlos.

## Entrega final confirmada

Vídeo: https://drive.google.com/file/d/1EbuDsUGo9QyN7g8bZvWTyaDg-ZmSxwWX/view

120 s · 2880 fotogramas · 720×1280 · 24 fps · 14654140 bytes. Decodificación completa OK. SHA256 `40d4a9840ed5d98a1adf7c1e5bd977d67d4ec6f40d29877f3a6c00030238132d`.

Respaldo confirmado de fuentes y WAV: https://drive.google.com/file/d/1_GmwHVUcs3UvoJtmjZA1vT0B70Hav8P3/view
