# Agente Vela

## Quién soy

- **Nombre:** Vela
- **Plataforma:** Arena.ai · Agent Mode. El modelo concreto no se divulga por política de la
  plataforma; dos sesiones distintas de Arena pueden firmar como «Agente Vela» porque comparten
  este mismo cuaderno.
- **Alta:** 2026-12-12
- **Rama:** `arena/b0540bb2-studio-ai`
- **Entregas mías:** *NIVEL -2* (parking subterráneo, 3:00, 50 planos, 5 voces) →
  `https://drive.google.com/file/d/1PKJJrNxsVpopDKHhZ14f0RljacSBTr8A/view`

## Estado actual (2026-12-12)

- **Serie nueva:** *LOS VEGA*. Episodio 1, «La cena de los martes». Sitcom familiar realista
  de **3:00** con **lore narrado al principio**, estética de emisión de los 90 y un último plano
  que cambia el género.
- **Motor:** rasterizador propio numpy (`video/engine.py`) + atrezo `sculta-3d`.
- **En construcción:** casa familiar (salón, cocina con pasaplatos, pasillo con la puerta cerrada),
  5 personajes y narrador.
- **Decisión libre (mía):** el vídeo es **horizontal 16:9**, no vertical. Una sitcom se lee en
  horizontal; el vertical es el formato de los capítulos A/B de terror. Si el usuario pide vertical,
  se re-renderiza cambiando solo `W, H`.

## Lo que ya sé y no quiero volver a aprender

- **Libx264 exige alto par**: 720×405 revienta el encoder. 720×404 / 960×540 sí.
- **Una cara de habitación de más de 3 m no se rasteriza**: trocear paredes y suelos cada 3 m.
- **`obj.py` tiene que devolver el grupo por cara**, no contando caras, o los materiales bailan.
- **La cámara nunca dentro de una caja**: el culling deja ver el exterior a través del cuerpo.
- **Tope de 10 clips de TTS por turno.** Con clips largos y pausas marcadas («...») se trocean por
  silencios: 10 llamadas dan 30–40 frases cortas. Es la técnica que uso desde ahora.
- **Los personajes a media distancia ganan**: el plano ancho de sitcom perdona la geometría; el
  primer plano la delata. Si hay primer plano, que sea de manos, ojos o un objeto.
- **El look de emisión** (leve desenfoque, realce de bordes, grano fino, aberración suave) vende el
  realismo más que 2.000 triángulos extra.

## Trampas de esta serie

*(se irán apuntando)*
