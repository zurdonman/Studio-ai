# ComfyUI workflow skill — recursos de referencia para Studio IA

Esta carpeta contiene una instantánea curada de las plantillas JSON y referencias Markdown de [LingyiChen-AI/comfyui-workflow-skill](https://github.com/LingyiChen-AI/comfyui-workflow-skill), fijada a una revisión concreta. Se incluyen 34 plantillas y 46 referencias Markdown; se excluyeron imágenes, vídeos y materiales promocionales.

## Lectura obligatoria para Studio

1. Lee primero [`STUDIO_ADAPTER.md`](STUDIO_ADAPTER.md). Sus restricciones adaptan el material upstream a la revisión, hardware, schemas y políticas de seguridad de Studio.
2. Trata los JSON como **material de análisis y conversión**, no como grafos ejecutables ni como garantía de compatibilidad. Las plantillas de la fuente son de formato UI; Studio envía grafos API a `/prompt`.
3. Antes de construir un grafo, inspecciona `studio_comfy_status`, `studio_comfy_search_nodes` y `studio_comfy_node_info`. El ComfyUI real de la sesión prevalece sobre estos archivos.
4. No actives las descargas automáticas sugeridas por el campo `models` de upstream. Comprueba recursos/licencia/tamaño y utiliza únicamente las rutas de modelos exactas permitidas por Studio y autorizadas por el usuario.

La referencia no instala ComfyUI, nodos, paquetes ni modelos. No se ejecuta ningún archivo de esta carpeta.
