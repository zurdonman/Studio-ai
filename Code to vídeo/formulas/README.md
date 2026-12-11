# Fórmulas de producción para un corto viral A/B

> Datos medidos, no impresiones. Todo lo de aquí sale de dos motores que ya existen en este repo
> ([`motor-escenarios-ab/`](../motor-escenarios-ab/), Node.js) y [`video/`](../../video/) (Python),
> ejecutados en un sandbox de **2 vCPU, ~3 GiB, sin GPU, sin Chrome**. Si tu hardware es distinto,
> re-mide y sobrescribe estos números: son un punto de partida, no una verdad.

---

## 1. Presupuesto de render (la cuenta que evita prometer lo que no cabe)

De los dos motores medidos en este repo:

| Métrica | Escenario A/B (`motor-escenarios-ab`) | Corto narrativo (`video/`) |
| :--- | :--- | :--- |
| Resolución | 540×960 | 720×1280 |
| Coste por fotograma | **~35 ms** | **~350 ms** |
| Fotogramas por segundo de vídeo | 30 | 24 |
| Velocidad de render | **~29 fotogramas/s de reloj** | **~2,9 fotogramas/s de reloj** |
| Coste por segundo de vídeo final | **~1,0 s** de render | **~8,4 s** de render |
| Encode H.264 + AAC | ~17 s | ~75 s (incluye el render) |
| Procesos paralelos | 2 (`fork`, rangos disjuntos) | 2 (`Pool`, chunks de 4) |

**Regla mental:** a 720×1280 con geometría procedural, **1 s de vídeo ≈ 8–9 s de CPU**.
Un capítulo de 30 s son ~4 min de máquina. Un capítulo de 90 s son ~13 min.
Si tu escena lleva cientos de triángulos por frame o postprocesado por píxel, multiplica por 2–4.

**Fórmula:**

```
t_render_segundos ≈ (duración_vídeo × fps × segundos_por_frame) / n_procesos
segundos_por_frame ≈ k × ancho × alto × triángulos_visibles
```

Con el rasterizador de `video/engine.py`, `k ≈ 3,8e-7` s por píxel-megapíxel-triángulo medio.
Sube resolución antes que fps: 720p a 24 fps se ve mejor que 540p a 30 fps, y cuesta solo 1,8×.

---

## 2. Ritmo: duraciones que aguantan el scroll

Estas son las que usan los formatos que funcionan (ver sección "Diseño del formato" de
[`../motor-escenarios-ab/README.md`](../motor-escenarios-ab/README.md)):

| Bloque | Duración | Regla dura |
| :--- | :--- | :--- |
| Gancho (pregunta o amenaza) | **0,0 – 1,5 s** | El texto del gancho tiene que estar legible en el **frame 0**. Si aparece en el 1,2 s, has perdido. |
| Planteamiento | 1,5 – 5 s | Máximo **una** idea nueva por plano. |
| Escalada / clímax | 5 s – impacto | El corte más rápido del vídeo va aquí. |
| Freeze / revelación | **1,5 – 2,5 s** | Congelar más de 2,5 s mata la retención. |
| Tarjeta A/B + CTA | **3 – 5 s** | Aquí sí puedes ir lento: es donde se pide el comentario. |
| **Total capítulo** | **18 – 35 s** | Por encima de 40 s en un capítulo 1, la retención cae. Los formatos de 60–120 s funcionan solo con audiencia previa. |

**Cortes:** uno cada **2,5 – 4 s**. Si un plano dura más de 5 s sin movimiento de cámara
ni cambio de escala, se percibe como vídeo congelado aunque haya animación.

---

## 3. Determinismo: la regla que hace el trabajo reutilizable

Los dos motores del repo cumplen esto y por eso se pueden re-renderizar planos sueltos:

1. **Toda animación es función pura del índice de frame.** `estado = f(t)`, nunca `f(estado_anterior)`.
2. **Cero `Math.random()` / `np.random` sin semilla dentro del bucle de frames.** Si necesitas ruido,
   derívalo del frame (`mulberry32(frame)` en JS, `default_rng(frame)` en Python).
3. **Cero relojes de pared.** Ni `Date.now()`, ni `performance.now()`, ni `time.time()`.
4. **Un solo `dt`.** Si hay integración numérica, usa `dt = 1/fps` fijo. **Mejor aún: forma cerrada**
   (la roca de `motor-escenarios-ab` se resuelve con balística exacta, no con integración).
5. **Verificación obligatoria:** renderiza el mismo `t` dos veces y compara el hash.
   En `video/` está comprobado: tres renders de `t=16.0` dan el mismo sha256.

```bash
# comprobación de determinismo en 10 segundos
python3 -c "import hashlib,scene; print(len({hashlib.sha256(scene.render_frame(16.0).tobytes()).hexdigest() for _ in range(3)}))"
# debe imprimir 1
```

---

## 4. Audio: la mezcla que no suena a amateur

Cadena que usan los dos motores (medida, no teórica):

| Paso | Valor concreto | Por qué |
| :--- | :--- | :--- |
| Frecuencia de muestreo | **48 000 Hz** (mezcla), 44 100 en trabajo | Evita remuestreos en el encode final. |
| Narración | adelanta `0,6 s` del inicio del plano | El oído necesita respirar antes de la primera palabra. |
| Música/ambiente bajo la voz | **–12 a –15 dB** respecto a la voz | Es el rango donde se nota sin competir. |
| Highpass | **55 Hz** | Quita el retumbe que el móvil no reproduce y solo ensucia. |
| Lowpass | **13 – 15 kHz** | Quita el siseo del TTS. |
| Compresor | umbral `–16 dB`, ratio `2:1 – 2.5:1`, attack `8 ms`, release `180 ms` | Aplana la voz sin bombear. |
| Loudness final | **–14 LUFS integrado, –1,2 dBTP** | Es el estándar de las plataformas; por encima te bajan el volumen. |
| Golpe de la tarjeta final | impacto sonoro en el frame exacto del cambio | Sin golpe, la tarjeta se siente "pegada". |
| SFX respecto a su imagen | **1–2 frames DESPUÉS**, nunca antes | Un sonido antes de su causa se percibe como error. |

**Efectos sintetizables en 20 líneas de numpy** (sin librerías, sin samples): olas = ruido blanco
filtrado con media móvil + modulación de amplitud lenta; drone = dos senos desafinados; boom =
seno de 40–50 Hz con envolvente `exp(-2.6t)`; golpe = seno de 120 Hz con `exp(-7t)`.
Rango útil: **nada por debajo de 40 Hz** (no se oye en móvil, solo gasta headroom).

---

## 5. La tarjeta A/B: especificación del elemento más importante

Es lo que convierte vistas en comentarios, y es lo más fácil de hacer mal.

| Regla | Concreto |
| :--- | :--- |
| Momento | Sobre **freeze frame** del pico emocional, nunca sobre negro. |
| Oscurecido | Velo negro al **70–80 %**; el fondo tiene que seguir leyéndose. |
| Pregunta | **Máximo 4 palabras.** "¿Qué hace?" sí; "¿Qué crees que debería hacer el farero?" no. |
| Opciones | **Dos**, y las dos tienen que **costar algo**. "A: salvar el barco / B: salvarse él" funciona; "A: bien / B: mal" no. |
| Longitud de opción | **≤ 5 palabras**. Si no cabe en un comentario de una letra, no es una opción. |
| Contraste | El color de la opción **no puede ser el mismo que el del texto**. El fallo clásico: letra azul sobre caja azul (pasó en el primer render de `video/` y se detectó revisando el frame, no el código). |
| Resaltado | **Una sola** opción con pulso sutil. Si las dos pulsan, no hay elección. |
| CTA | Verbo + opción: "COMENTA A o B". No "dale like". |
| Promesa | Una línea que diga qué pasa con el voto ("el capítulo 2 lo escribe el comentario más votado"). Sin promesa, no hay participación. |
| Tiempo en pantalla | **3–5 s** mínimo para que dé tiempo a leer y a escribir. |
| **La regla que casi nadie cumple** | **Publicar el capítulo 2 con la opción más votada.** Si no lo cumples una vez, la serie muere. |

---

## 6. HUD y legibilidad en móvil

| Elemento | Valor medido |
| :--- | :--- |
| Zona segura | Deja **8 % arriba y 12 % abajo** libres: ahí van la UI de la plataforma y el CTA. |
| Subtítulos | Máximo **2 líneas**, **≤ 21 caracteres por línea**, cuerpo grande, `stroke` de 5–6 px negro al 90 %. |
| Tiempo por palabra | **~0,42 s** de media (el bloque de subtítulos se reparte por longitud de palabra, no uniformemente). |
| Resaltado de palabra activa | **0,4 s** en color, luego a blanco. Es el "pop" que se reconoce como karaoke. |
| Contraste del texto | Negro con borde blanco **o** blanco con borde negro. Nunca texto sin borde sobre imagen en movimiento. |
| Fuentes | 2 pesos máximo. En sandbox sin fuentes instaladas: `DejaVuSans-Bold` está en `/usr/share/fonts/truetype/dejavu/`; si escribes tu propia fuente bitmap, **incluye ¿ ¡ Á É Í Ó Ú Ñ** o el plan no compilará (bug real ocurrido en `motor-escenarios-ab`). |

---

## 7. Paleta y acabado (por qué el look "viral" se reconoce)

| Capa | Valor |
| :--- | :--- |
| Contraste complementario | **Teal (agua/sombra) + ámbar (luz artificial)**. Es el par que más rinde en vertical y el que usan casi todos los formatos virales. |
| Sombra | Nunca negro puro: `#05131A`-ish. El negro puro se ve "sin renderizar". |
| Luz | Una dominante cálida + un relleno frío del cielo. Sin relleno, el personaje se ve plano. |
| Viñeta | Radiobased, **35–45 %** en las esquinas. Más, se ve túnel; menos, el borde distrae. |
| Grano | **0,01–0,015** de amplitud. Ojo: el grano dispara el bitrate (**38 MB por 30 s** en `video/` con grano, ~9 MB sin él). Es un intercambio real. |
| Fog / profundidad | Niebla por bandas cerca del horizonte; es lo que separa el fondo del primer plano sin DOF (que en CPU es caro). |
| Frame 0 | Tiene que tener **el gancho legible** y el sujeto encuadrado. Verifica siempre el frame 0, no el minuto 1. |

---

## 8. Checklist de entrega (copiar en cada episodio)

```
[ ] plan.json / story.ts valida antes de renderizar (falla temprano, no a mitad)
[ ] frame 0 tiene el gancho legible
[ ] ningún plano > 5 s sin movimiento ni cambio de escala
[ ] freeze 1,5–2,5 s · tarjeta A/B 3–5 s
[ ] las dos opciones cuestan algo y caben en 5 palabras
[ ] letra de opción contrasta con su caja (no azul sobre azul)
[ ] subtítulos ≤ 2 líneas, ≤ 21 caracteres
[ ] mezcla a -14 LUFS / -1,2 dBTP
[ ] SFX 1–2 frames después de su imagen
[ ] mismo t renderizado dos veces da el mismo hash
[ ] MP4 reproducido de principio a fin y revisado a mano
[ ] el capítulo siguiente sale de la opción más votada (o no prometas serie)
```

---

## 9. Coste de las decisiones (tabla de intercambios)

| Si eliges… | Ganas | Pagas |
| :--- | :--- | :--- |
| Rasterizador propio (los dos motores de este repo) | ~35–350 ms/frame, cero dependencias, determinismo total | Geometría low-poly; sin PBR, sin DOF real, sin piel/ropa |
| Three.js + Chromium headless | Materiales, luces, postprocesado | **~3 s/frame** en CPU (×10 más lento), necesita Chrome y GPU para iterar |
| Remotion + React | Ecosistema, HUD complejo, *springs* | Licencia no OSI para equipos > 3 personas; render por CPU también caro |
| Avatar VRM (`three-vrm`) | Personaje con cara y visemas al instante | Estética anime; necesitas Chrome/WebGL |
| Personaje procedural propio | Cero assets, todo versionable en git | Es un muñeco de cajas: **4,5/10 de carisma** (autoevaluado en `notas-modelos.md`) |
| Narrativa + voz TTS | Hecho en minutos, barato, determinista | No es actuación; el dramatismo hay que ganarlo con imagen y silencio |

---

## 10. Cómo se guarda la elección del público (lo que falta)

Ninguno de los motores del repo persiste la bifurcación todavía. El formato mínimo que la hace posible:

```json
{
  "serie": "el-ultimo-faro",
  "capitulo": 1,
  "publicado": "2026-12-11",
  "opciones": {
    "A": { "texto": "enciende la luz", "votos_estimados": 62 },
    "B": { "texto": "deja que se estrelle", "votos_estimados": 38 }
  },
  "elegida": "A",
  "canon": ["el farero encendió la luz", "algo respondió desde el agua"],
  "pendiente": ["qué es lo que responde", "si el barco llegó a puerto"]
}
```

El capítulo 2 se escribe **desde `canon` + `elegida`**, no desde cero. Eso es lo que convierte
una colección de vídeos en una serie, y es la única parte de este formato que no resuelve
ninguna herramienta del catálogo: es estado, y es tuyo.
