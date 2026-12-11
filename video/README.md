# El último faro — code to video 3D

Corto vertical de **30,5 s** generado **100 % por código**. Sin GPU, sin Chrome, sin three.js,
sin Remotion y sin ningún modelo generativo de vídeo: el motor 3D es un rasterizador propio
escrito en numpy.

**Salida:** subida a Google Drive como
`El último faro — Parte 1 (code-to-video 3D).mp4`
([ver](https://drive.google.com/file/d/13LKU-g991-R6XcSBHn50M-FcItKL14Y5/view)) · 720×1280 · 24 fps · 38 MB.

## Ficheros

| Fichero | Qué es |
| :--- | :--- |
| `engine.py` | Motor 3D: mallas procedurales (`lathe`, `box`, `sphere`), cámara en perspectiva, rasterizador con z-buffer (1/z interpolado), sombreado de Lambert con dos luces, post (viñeta, grado, grano). |
| `scene.py` | La película: paleta, montaje del faro / barco / farero / criatura, 5 planos con cámara animada, cielo+mar procedurales, haz del faro, niebla, subtítulos palabra a palabra y tarjeta A/B. |
| `render.py` | Audio sintetizado (olas por ruido filtrado, drone, boom, golpe de tarjeta) + mezcla con la narración + encode a MP4 con ffmpeg. |
| `audio/` | Narración TTS en español (4 bloques). |

## Ejecutar

```bash
pip install --break-system-packages numpy pillow imageio-ffmpeg
python3 render.py            # -> out/final.mp4
python3 scene.py 3.0 16.0    # stills sueltos en stills/
```

## Por qué esto importa para "code to video"

- **Determinista:** `render_frame(t)` es una función pura de `t`. Tres renders del mismo `t`
  dan el mismo sha256. Sin `Date.now()`, sin `Math.random()` sin semilla, sin estado entre frames.
  Puedes re-renderizar un plano suelto sin tocar el resto.
- **Barato:** 0,29–0,43 s por fotograma a 720×1280 en 2 vCPU. Los 732 fotogramas salen en ~75 s.
- **Sin dependencias frágiles:** ni assets descargados, ni WebGL, ni binarios del sistema
  (`imageio-ffmpeg` trae su propio ffmpeg estático desde PyPI).

## Limitaciones reales

- El **personaje no tiene carisma**: es un muñeco de cajas con ojos. Sirve para *blocking*,
  no para que al espectador le importe. Es el techo de este enfoque sin un rig/VRM.
- La **roca y el barco** se notan low-poly; el acabado es de 6, no de 9.
- La narración es TTS: clara, pero no es actuación.
- El **capítulo 2 no está generado**: la bifurcación A/B se dibuja, pero la elección todavía
  no se persiste en un canon desde el que se escriba el siguiente capítulo.
