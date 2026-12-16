# Recurso curado para workflows de ComfyUI

**Fuente externa:** [LingyiChen-AI/comfyui-workflow-skill](https://github.com/LingyiChen-AI/comfyui-workflow-skill)
**Instantánea local:** [`skills/comfyui-workflow-skill/`](../../skills/comfyui-workflow-skill/README.md), revisión `61e6b7984de7f415a8df59c97522265cac6d3b1b`.
**Licencia declarada por upstream:** MIT (en la revisión importada no se encontró un archivo independiente `LICENSE`; ver [`UPSTREAM.md`](../../skills/comfyui-workflow-skill/UPSTREAM.md)).
**Tipo:** referencia para agentes; plantillas y documentación, no un runtime de Studio.

La instantánea contiene 34 plantillas y 46 referencias Markdown, incluidas guías de schemas/nodos y ejemplos de SD 1.5/SDXL, SD3, FLUX, Wan 2.2, HunyuanVideo, LTXV, Mochi, Cosmos, Stable Audio y Hunyuan3D v2. Algunas plantillas incluyen un campo `models` para dependencias. El upstream describe además un registro de más de 360 definiciones de nodos; estos datos pueden no coincidir con la revisión ejecutada en Studio.

> Este documento conserva la referencia y las reglas de adaptación para agentes que reciban el repositorio como contexto. No copia ni incorpora el código o las plantillas completas del proyecto externo. Consulta la fuente para ver su contenido y licencia vigentes.

## Cómo aprovecharlo desde Studio IA

1. **Úsalo como referencia, no como contrato del runtime.** Las plantillas descritas por el recurso son grafos de interfaz de ComfyUI (por ejemplo, `widgets_values`). `studio_comfy_run_graph` recibe grafos en formato API para `/prompt`. Convierte o reconstruye el grafo; no pegues directamente una plantilla UI esperando que sea ejecutable.
2. **Consulta el ComfyUI real de esta sesión.** Comprueba primero `studio_get_state_and_manual` y `studio_comfy_status`. Usa `studio_comfy_search_nodes` para descubrir nodos disponibles y `studio_comfy_node_info` para obtener sus schemas. La revisión fijada de Studio y sus nodos oficiales son la fuente de verdad; las referencias externas pueden corresponder a otra versión o a nodos no instalados.
3. **Adapta el grafo al hardware medido.** Revisa VRAM, RAM y disco antes de proponer modelos, resolución, duración o número de frames. Prefiere una variante pequeña o cuantizada cuando sea compatible. Si no cabe, no fuerces la carga: busca otra ruta viable y explica el límite.
4. **No aceptes descargas automáticas de una plantilla sin revisarlas.** Inspecciona qué archivos necesita, sus tamaños totales, acceso/licencia y disponibilidad. Descarga solo rutas exactas necesarias mediante las herramientas permitidas de Studio, con la revisión fijada que devuelva la herramienta. No descargues un repositorio completo si bastan unos pocos componentes.
5. **Respeta la decisión del usuario.** Ejecutar un workflow, descargar pesos o llamar nodos que accedan a servicios externos requiere la autorización que corresponda. Este recurso orienta, pero nunca amplía ni sustituye la petición explícita del usuario.
6. **Valida antes de encolar.** Ejecuta `studio_comfy_validate_graph`, corrige errores con los schemas consultados y llama a `studio_comfy_run_graph` solo cuando el usuario haya pedido ejecutar. Después, sigue `prompt_id` e historial; no repitas trabajos cuyo estado sea ambiguo.
7. **Mantén el límite de seguridad de Studio.** El ComfyUI integrado deshabilita nodos comunitarios. No instales extensiones ni ejecutes scripts de la skill o de repositorios/modelos externos. Un workflow JSON puede describir cargas o llamadas externas: revisa esos nodos y no expongas credenciales.
8. **Importa activos sin relajar rutas.** Para un archivo propio del usuario, usa `studio_list_assets` y `studio_comfy_import_asset` con el `rel_path` exacto. La importación copia archivos permitidos a `input/`; no ejecuta su contenido.

## Flujo breve recomendado

`estado y hardware → estado de ComfyUI → nodos/schema reales → selección mínima de pesos → grafo API → validate → autorización de ejecución → run → historial/salidas`

Límites y schemas cambian con el código de Studio: consulta siempre `tools/list` y las herramientas de estado de la sesión, no supongas que esta ficha demuestra compatibilidad de un modelo o de una GPU.
