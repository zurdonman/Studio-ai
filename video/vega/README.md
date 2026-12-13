# LOS VEGA — biblia de la serie

Sitcom familiar de 3 minutos por episodio, **horizontal 16:9**, con **lore narrado al principio**
y un giro de género al final. El episodio 2 lo escribe el voto A/B en comentarios.

---

## 1. La premisa

Los Vega son una familia normal de un barrio normal. Cenan juntos los martes. Discuten por el
wifi, por la pizza tibia, por el móvil en la mesa. Y todos los martes, a las nueve y diez, alguien
en la televisión repite la misma noticia: **bajo esa casa no hay ningún sótano**.

Porque el sótano no está en los planos. Pero está.

## 2. El reparto

| Personaje | Edad | Función cómica | Lo que esconde |
|---|---|---|---|
| **Marta** | 42 | manda, no grita, cita literalmente | fue la última en ver el sótano abierto |
| **Iván** | 45 | inseguro, se ríe de sí mismo, «es ciencia» | puso la mesa de abajo. No recuerda cuándo |
| **Lucía** | 16 | nada le importa, menos un hombre en el jardín | lleva cuatro martes viéndolo |
| **Nico** | 12 | oye todo, dice lo que nadie quiere oír | nunca ha bajado... y ya sabe cómo es |
| **Narrador** | — | documental, calma total | sabe desde el primer segundo que esto no es una sitcom |

## 3. Gramática visual (lo que hace que parezca televisión)

1. **Cámara fija a la altura de los ojos**, encuadre medio, sin grúa ni travelling.
2. **El salón se rueda de frente al sofá**: la familia mira a cámara, la tele queda fuera de campo.
3. **Corte limpio**, nunca fundido (salvo el paso al sótano).
4. Risas grabadas solo en los remates, y **desaparecen en el sótano** (ahí está el chiste).
5. Luz cálida de casa + parpadeo de la tele sobre las caras.
6. El único movimiento de cámara es la deriva de un píxel: parece cámara al hombro, no render.

## 4. Estructura de 180 s (plantilla para todos los episodios)

| Bloque | Duración | Contenido |
|---|---|---|
| LORE | 0:00–0:30 | presentación narrada (fachada + 4 retratos + interior) |
| ACTO 1 | 0:30–1:10 | escena costumbrista, tres remates con risas |
| ACTO 2 | 1:10–1:35 | primera anomalía (algo fuera de la casa) |
| ACTO 3 | 1:35–2:05 | la tele dice la verdad; se apagan las risas |
| ACTO 4 | 2:05–2:48 | bajan al sótano (luz dura, un solo sonido) |
| CIERRE A/B | 2:48–3:00 | congelado + pregunta + tarjeta |

## 5. Reglas de producción (heredadas de los errores anteriores)

- **Ni un silencio sin motivo.** Cama de nevera + tráfico + aire. En el sótano se apaga la nevera
  y queda el reloj: ese silencio *es* el contenido.
- **Subtítulos de 2 líneas** con etiqueta de personaje y color por personaje.
- **Nunca un primer plano de cara**: a media distancia los personajes funcionan; de cerca, no.
  Si hay que acercarse, que sea a manos, a un objeto o a una silueta.
- **Todo determinista**: la misma `t` da el mismo píxel.
- **Caché de plano**: la sitcom es estática, así que el plano se renderiza una vez y se le da
  pulso de cámara. De 2,4 s/fotograma a 0,17 s.

## 6. Ficha técnica

| Dato | Valor |
|---|---|
| Resolución | 800×450 (16:9, alto par para libx264) |
| Fotogramas | 3.600 a 20 fps = 180,00 s |
| Planos | 65 |
| Personajes | 4 + narrador |
| Voz | 6 voces, 93 frases subtituladas |
| Motor | `engine.py` + `render_pro.py` (normales interpoladas por píxel) |
| Atrezo | `house.py` (casa) + `people.py` (cabeza escaneada CC-BY) |
| Audio | `audio.py` → `audio/mix48.m4a` |
| Render | 4 procesos, ~6 min por tramo de 900 fotogramas |
