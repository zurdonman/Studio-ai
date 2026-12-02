# 📝 Registro detallado de la aplicación (app_log)

Desde esta versión, **todo lo que sucede dentro de Studio IA queda registrado de forma
persistente** en un archivo estructurado, para poder diagnosticar cualquier problema
(resoluciones raras, caras recortadas, cuelgues, errores de memoria) pegando ese registro
a una IA o revisándolo a mano.

## Dónde está el registro

```
studio_data/logs/studio_app.log
```

- Formato: **JSONL** (una línea JSON por evento, con `time`, `level`, `scope`, `event` y contexto).
- Rota automáticamente a `.log.1`, `.log.2`, `.log.3` al superar 8 MiB.
- Nunca rompe la aplicación: si el disco falla, el evento se ignora silenciosamente.

## Qué se registra

| Ámbito (`scope`) | Eventos |
|---|---|
| `app` | Arranque con entorno: Python, plataforma, GPU/VRAM, rutas de datos |
| `api` | **Cada petición HTTP** a `/api` y `/mcp`: método, ruta, estado, duración ms |
| `job` | Inicio, **cada línea que imprime la tarea**, resultado, cancelación y error con traza completa |
| `ltx_gguf` | **Parámetros de cada generación LTX**: imagen de origen y sus dimensiones, resolución pedida, resolución final usada, fotogramas, fps, modo de voz, duración del audio, semilla, y al terminar la resolución real del MP4 con aviso `resolution_changed` |

## Cómo obtenerlo y compartirlo

1. **Desde la web:** el botón «📄 Imprimir Log» de la barra superior ahora incluye una
   sección nueva «Registro Detallado Persistente (JSONL)» con los últimos 4000 eventos.
2. **Por API:**
   - `GET /api/logs/tail?lines=800` — últimas líneas en JSON.
   - `GET /api/logs/download` — el archivo completo.
3. **A mano:** copia `studio_data/logs/studio_app.log` directamente.

## Resolución respetando el encuadre de la foto (fallo de cara recortada)

**Causa del fallo:** LTX genera el vídeo exactamente en el tamaño pedido (p. ej. 512×320,
horizontal). Si la foto es vertical o tiene otra proporción, el primer fotograma se
recorta por el centro al inyectarlo y la cara sale cortada; además el vídeo final cambia
de resolución respecto a la foto sin que se explique por qué.

**Solución aplicada:**
- Nueva función `fit_resolution_to_source()` (`studio/engines/ltx_gguf_workflow.py`): elige
  la resolución múltiplo de 32 con área ≤ 768×512 que **respeta la proporción de la foto**.
- En LTX 2.3 GGUF y LTX 2.5, cuando hay imagen, la resolución se ajusta automáticamente
  al encuadre de la foto (casilla «Respetar el encuadre de la foto» en la interfaz,
  activada por defecto; parámetro `fit_to_image` en la API).
- Todo queda en el registro: dimensiones de la foto, resolución pedida y resolución final.

## Tests

- `tests/test_app_log.py` — eventos JSONL, cola de lectura, tolerancia a campos raros.
- `tests/test_resolution_fit.py` — vertical/horizontal/cuadrada, límites de área y validez.
