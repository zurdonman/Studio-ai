# NIVEL -2 — terror/suspense, 180 s, 50 planos, 5 voces

Corto nuevo (no continúa *EL ECO*). **3:00 exactos**, horizontal 720×404 @ 20 fps.

## Sinopsis

Lucía baja al parking a por su coche. El GPS dice «ha llegado a su destino». Su coche no está,
y el vigilante le dice por radio que **la planta -2 no existe** en los planos del edificio.
Lo que baja buscando su coche encuentra otra cosa: el nivel -2, con los coches aparcados de gente
que nunca volvió, una sala de cine encendida, y un motor que arranca detrás de ella.

## Reparto (5 voces, 5 identidades sonoras)

| Personaje | Voz | Rasgo |
|---|---|---|
| Lucía | `voice-03` | protagonista, frases cortas |
| GPS del coche | `voice-02` | sintética, sin emoción, **la que miente** |
| Vigilante | `voice-04` | radio, filtrada, cada vez más asustado |
| Nuria (central) | `voice-01` | desaparecida hace 4 años, voz tratada |
| Víctor | `voice-05` | lleva 3 años abajo, susurra |

## Reglas aplicadas (no son opinión)

1. **Corte cada 2–4 s** — 50 planos en 180 s (media 3,6 s), según `GUIA-CREACION-EPISODIOS.md`.
2. **Cero silencios sin motivo** — si no hay voz, suena: aire, zumbido de sodio 100 Hz, sub de
   33 Hz, motor del coche, pasos, golpes metálicos, riser antes de cada aparición.
3. **Subtítulos ≤ 21 caracteres** por línea (`wrap21`), karaoke por personaje con color y etiqueta.
4. **Modelado con `sculta-3d`** (22 objetos: coche, pilares, filas de coches, volante) + motor numpy.
5. **Tarjeta A/B** validada al final con dos opciones arriesgadas y CTA de comentario.

## Ficheros

| fichero | qué es |
|---|---|
| `scene.py` | 50 planos, cámaras, luz de sodio, personajes, HUD y tarjeta A/B |
| `parking.sculta` | atrezo del parking (coche, pilares, filas de coches) → `parking.obj` |
| `rim.sculta` | volante y salpicadero del POV → `rim.obj` |
| `obj.py` | puente `.obj` → `(V,F,grupos por cara)` para `engine.py` |
| `audio.py` | voz (13 bloques) + ambiente continuo + SFX, todo sintetizado |
| `render.py` | render por tramos |
| `out/nivel2.mp4` | entrega |

## Lecciones que costaron tiempo (ver `Code to vídeo/notas-modelos.md`)

- **`room_parts` sin segmentar = habitación invisible.** Una caja de 17 m da 2 triángulos gigantes
  por cara y el rasterizador no los rellena; hay que trocear cada 3 m.
- **`obj.py` no guardaba el grupo por cara** → los coches se pintaban con el material de otro
  objeto (gris claro = invisibles de noche).
- **`libx264` exige alto par**: 405 px no vale, 404 sí.
- **La cámara no puede estar dentro de la caja del coche**: el culling por cara delantera deja ver
  el exterior. Para un POV hay que modelar el salpicadero, no meter la cámara en la carrocería.
