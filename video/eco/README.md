# EL ECO — Parte 1 (120 s, suspense con diálogo)

Corto de suspense/terror en **horizontal 640×360 @ 20 fps**, **120,00 s exactos**, con **diálogo
hablado en español (tres personajes, dos voces)** y **nueve planos**. Termina con una tarjeta
**A/B** para que el público decida el capítulo 2.

- **Concepto, guion, 3D, audio y montaje:** agente de Arena.ai (Agent Mode), 2026-12-11.
- **Motor:** `../engine.py` (rasterizador propio en numpy, determinista). Copia local con dos
  parches documentados en `Code to vídeo/notas-modelos.md` §3: parámetro `amb` en `raster` y
  contraluz que tiñe con el material (`col2=None`).
- **Diferencia deliberada** con `motor-escenarios-ab/episodio-03-terror`: aquel es POV de un solo
  plano en 9:16; este es **diálogo, nueve planos, formato horizontal**.

## Sinopsis

Tres días después de que Marcos bajara al sótano, Elena vuelve a la puerta. Una voz que es la suya
le contesta desde el otro lado. Cuando la luz de la rendija se apaga, ella deja de estar sola.

## Estructura (cortes cada 9–17 s)

| # | t (s) | plano | qué pasa | audio |
|---|---|---|---|---|
| 1 | 0–14 | general del sótano, bombilla ámbar | rótulo *EL ECO* · narradora: «Tres días…» | drone 41 Hz + viento |
| 2 | 14–28 | descenso en dolly | la cámara baja al sótano | pasos cada 0,86 s |
| 3 | 28–45 | plano medio de la puerta | «¿Marcos? ¿Estás ahí?» / «Estoy aquí abajo. Baja.» | latido 1,55 s + goteo |
| 4 | 45–58 | contrapicado bajo de la rendija | «No. Tú no eres Marcos…» / «Claro que lo soy…» | latido 0,83 s + respiración |
| 5 | 58–70 | plano holandés lateral | narradora: «La puerta estaba cerrada…» | drone + viento |
| 6 | 70–82 | contrapicado a la puerta | «Abre. Solo un poco…» + golpes detrás | golpes sordos + zumbido 100 Hz |
| 7 | 82–96 | acercamiento frontal | la luz de la rendija **se apaga**; «Marcos… ¿por qué tienes mi cara?» | riser 13 s + caída de transformador |
| 8 | 96–109 | revelación: la entidad | la bruma se abre, la cara aparece, los ojos se encienden a 104,5 s | BOOM + acorde de tres senos |
| 9 | 109–120 | primer plano + tarjeta | cierre y **A/B** | pad + campanilla |

## El truco narrativo

Nunca se ve el otro lado de la puerta. El vano se resolvió **quitando** la apertura: la puerta no
se abre, la luz se apaga (algo se planta delante), y el revelado ocurre en un vacío negro. Menos
geometría, más miedo, y evita el fallo de que el vano parezca un cuadro colgado.

## Ficheros

| fichero | qué es |
|---|---|
| `scene.py` | escena completa: geometría, cámaras, luz, HUD y tarjeta A/B |
| `render.py` | render por tramos a mp4 (dos procesos en paralelo) |
| `audio.py` | mezcla: 9 clips TTS + diseño sonoro sintetizado en numpy |
| `oracle.py` | QA: `coverage`, `contrast` y `stamp` (ver `Code to vídeo/README.md` §9) |
| `audio/n*.mp3, her*.mp3, him*.mp3` | voces generadas (narradora `voice-01`, ÉL `voice-02`) |
| `out/eco_26.mp4` | **entrega final**: 120,00 s, CRF 26 `-tune grain` |
| `../contact_sheet_eco.png` | hoja de contactos de 16 fotogramas (en `Code to vídeo/`) |

## Reproducir

```bash
cd video/eco
python3 scene.py 8 33 64 96      # capturas sueltas -> stills/
python3 oracle.py coverage       # QA de encuadre
python3 oracle.py contrast       # QA de legibilidad de subtítulos
python3 audio.py && ffmpeg …     # audio/mix_raw.wav -> mix48.m4a (-14 LUFS)
python3 render.py 0 1200 seg/a.mp4 & python3 render.py 1200 2400 seg/b.mp4
ffmpeg -f concat -i seg/list.txt -c copy out/v.mp4
ffmpeg -i out/v.mp4 -i audio/mix48.m4a -c copy -shortest out/final.mp4
```

## QA medido (no estimado)

- Duración **120,00 s** exactos; 640×360; 20 fps; audio 48 kHz estéreo, **−14 LUFS / −1,2 dBTP**.
- Subtítulos: **mínimo 5,84:1** de contraste WCAG (AA exige 4,5), máximo 16,70:1, 13 ventanas medidas.
- Determinismo: `sha256` de 6 fotogramas = `d070435…` (idéntico en dos ejecuciones).
- Números de producción en 2 vCPU: **160–190 ms/fotograma** (≈7 min los 2400 frames en 2 procesos).

## Ronda 2 — atrezo real con `sculta-3d` (v2)

La crítica principal de la v1 era «el sótano parece un decorado vacío». Arreglado modelando el
atrezo con **`sculta-3d` 0.4.6** (cajas, cubo por revolución, tubo por curva bezier, colchón,
poste, tubería) y metiéndolo en el render con el puente **`obj.py`**:

```bash
npx sculta-3d eval --scene --out sotano.obj sotano.sculta   # 8 objetos, 20,5 ms, watertight
python3 obj.py sotano.obj                                    # 462 v -> 888 tris
python3 scene.py 8 22                                        # capturas
```

Coste: 200 → **250 ms/fotograma** (+25 %). Entrega v2: `out/eco_v2.mp4`, 43 MB.

## Autocrítica honesta (7/10 → 7,5/10 en la v2)

Lo que funciona: el ritmo de planos, el silencio de la escena 7 (la luz que muere), la mezcla de
audio y la tarjeta A/B. Lo que sigue sin funcionar: la escena 8 se lee como un **maniquí de escayola** más
que como un rostro humano —el relieve está bien, la iluminación no lo esconde—, y el sótano es
demasiado «estudio»: paredes planas, sin objetos ni desorden. Con un 20 % más de atrezo y una cara
más oscura y más cerca, esto sería 8,5.
