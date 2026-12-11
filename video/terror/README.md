# La puerta del fondo — terror/suspense, 60 s

Segundo corto del repo y primera prueba de un formato **no-A/B-only**: terror narrativo de
un minuto con cierre interactivo. Construido **aplicando la documentación de
[`Code to vídeo/formulas/README.md`](../../Code%20to%20vídeo/formulas/README.md)**, no improvisando.

**Salida:** `out/final.mp4` · subido a Drive como
`La puerta del fondo — terror 60s (code-to-video 3D).mp4`
([ver](https://drive.google.com/file/d/1qHQetG7oo7dM9wHESyQpqDeTi_Py5Jva/view))
480×854 · 24 fps · **60,00 s exactos** · 55 MB · H.264 + AAC.

## Qué es

Un faro no: una casa. A las 3:33 de la madrugada el ruido de siempre no viene del suelo, viene
del pasillo, y el pasillo lleva a una puerta que el protagonista cerró con llave hace dos años.
Alguien gira la llave **desde el otro lado**. Se abre. Y en el hueco hay una silueta con dos ojos.

6 planos: presentación del pasillo · rendija bajo la puerta · contrapicado de la puerta ·
la llave girando en la cerradura · la hoja abriéndose · la silueta y los ojos.

## Cómo se hizo (y qué no se usó)

Igual que el corto anterior: **sin GPU, sin Chrome, sin three.js, sin Remotion y sin modelos
generativos de vídeo.** Se reutiliza el rasterizador propio de [`../engine.py`](../engine.py)
(z-buffer 1/z, Lambert + luz de contorno, post). Todo lo demás es nuevo:

| Fichero | Qué aporta |
| :--- | :--- |
| `scene.py` | Pasillo en **perspectiva de un punto**: muro del fondo con hueco real de puerta, hoja que gira sobre su quicio, bisagras, pomo, cerradura con bocallave, llave que rota en el ojo. Silueta encapuchada. Luz, humedad y polvo. HUD y tarjeta A/B. |
| `render.py` | Audio diseñado en numpy: drone de 41 Hz, viento de banda estrecha por FFT, crujidos, **latido acelerando**, metal al girar la llave, clack de cerradura, tablón al abrirse, riser y golpe en el reveal. Encode 2 procesos. |

## Decisiones que salieron de la documentación (y se cumplen)

| Regla de `formulas/README.md` | Cómo se aplica aquí |
| :--- | :--- |
| Determinismo: `f(t)` puro | `render_frame(t)` no toca relojes ni RNG sin semilla. **3 renders de `t=24.0` → mismo sha256.** |
| Presupuesto de render | 0,35–0,42 s/fotograma a 480×854 → **~4,5 min** para los 1440 frames, en 2 procesos. |
| Ritmo | 6 planos en 60 s (cortes cada 6–11 s en la parte lenta, acelerando al final). Total 60 s, en el límite alto del formato porque es un capítulo autoconclusivo, no un episodio de serie diaria. |
| Frase del gancho en el frame 0 | El rótulo "LA PUERTA DEL FONDO / 3:33 AM" está en pantalla desde 0 y se va a los 5,6 s. |
| HUD ≤ 2 líneas, ≤ 21 caracteres | Se cumple; resaltado de la palabra activa a 0,42 s. |
| Audio a −14 LUFS / −1,2 dBTP | `loudnorm=I=-14:TP=-1.2:LRA=9` al final de la cadena. |
| SFX 1–2 frames DESPUÉS de su imagen | El clack de la cerradura cae en 36,30 s y el giro de la llave empieza en 34,15 s; el clack **después**, nunca antes. |
| Tarjeta A/B: pregunta ≤ 4 palabras, opciones ≤ 5, contraste texto/caja | "¿QUÉ HACES?" · "ABRES LA PUERTA" · "TE QUEDAS QUIETO". Letra oscura sobre caja de color, no sobre color. |

## Limitaciones reales (para evaluar con honestidad)

- **480×854** es resolución de trabajo. A 720p cuesta ~2,7× más (≈12 min) y el grano sube el bitrate ×3.
- El primer plano de la llave **no lee como "llave"**: es demasiado pequeño y el latón sale casi plano. Es el plano más débil del corto.
- La silueta funciona por **silueta y ojos**, no por diseño de personaje: sigue siendo geometría procedural.
- **No hay lip-sync** (no hay personaje que hable) y la voz es TTS, no actuación.
- El corte 5→6 es duro a propósito; si se quiere transición suave hay que añadir un fundido de 4 frames.
- El bucle de producción **no re-renderiza todo**: los últimos 20 s se rehicieron por separado y se empalmaron con `concat`. Eso obliga a que el estado sea puro por frame — y lo es, pero conviene automatizarlo para no depender de un script manual (`patch_tail.py`).
