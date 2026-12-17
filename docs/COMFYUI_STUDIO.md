# ComfyUI integrado en Studio

Studio puede iniciar un ComfyUI oficial fijado a una revisión concreta, con el editor nativo mostrado en la pestaña **ComfyUI**. La instancia es independiente de las tareas Comfy temporales de los motores de vídeo de Studio.

## Seguridad y límites

- La instalación dedicada contiene únicamente el repositorio oficial ComfyUI y sus requisitos oficiales. No se instalan extensiones ni nodos comunitarios; los nodos oficiales integrados, incluidos los nodos de API disponibles en esa revisión, sí forman parte del editor.
- Studio y ComfyUI usan el mismo `DATA_ROOT/models`: ComfyUI mantiene sus carpetas estándar bajo `models/comfyui/`; los artefactos de los modelos descargados por el catálogo de Studio se registran como rutas adicionales de solo lectura, sin duplicar los pesos. Así, las descargas verificadas de Studio aparecen en los selectores de ComfyUI cuando el formato/ruta del artefacto corresponde a un tipo de modelo nativo (incluidos pipelines Diffusers).
- `studio_comfy_download_model` descarga archivos exactos de repositorios Hugging Face a `models/comfyui/<categoría>/<nombre>` en el disco de Colab; fija la descarga al commit de HF y limita extensiones a pesos/configs no ejecutables (`.safetensors`, `.gguf`, `.json` y metadatos de tokenizer), máximo 100 GiB. Para Diffusers se especifican los archivos exactos necesarios; no instala Python, extensiones ni código remoto.
- Un archivo arbitrario compatible con ComfyUI no se convierte automáticamente en una receta ejecutable por los motores especializados de Studio. Para usarlo en esos motores debe existir una receta soportada; ambos runtimes comparten almacenamiento y los artefactos catalogados que tengan una ruta Comfy compatible.
- ComfyUI escucha solo en loopback. Para que el navegador remoto de Colab pueda abrir el editor nativo, Studio crea un proxy WebSocket/HTTP y un túnel Cloudflare efímero separado; **cualquier persona que obtenga ese enlace puede usar la sesión mientras el túnel siga activo**. No lo compartas. Pulsa **Detener** al acabar para cerrar el proceso, el proxy y el túnel.
- El proxy elimina restricciones de framing de ComfyUI para permitir el iframe. No se debe añadir un nodo personalizado ni enlazar una interfaz de terceros a este origen.
- Las herramientas MCP específicas de ComfyUI comparten el backend de la pestaña: buscan nodos, consultan schemas, validan/ejecutan grafos, importan activos, gestionan la cola y consultan/eliminan historial. Los grafos tienen un máximo de 128 nodos y 512 KiB; la importación está limitada a activos permitidos de Studio. Estas herramientas no instalan nodos comunitarios.
- El MCP directo autenticado también publica `studio_run_shell`, que ejecuta Bash arbitrario en la VM completa de Colab y no está aislado. No lo confundas con `studio_comfy_run_graph`: la shell tiene acceso a archivos, procesos, red y variables de entorno; no se ofrece por el buzón GitHub.
- Los nodos API oficiales pueden conectarse a servicios de terceros y causar cargos. El agente no los ejecutará sin autorización explícita del usuario; las credenciales se configuran por los mecanismos propios de ComfyUI y no se pasan por MCP.
- Los grafos pueden cargar recursos que ya existan en el runtime. No se descargan modelos automáticamente por crear o validar un grafo. En CPU la interfaz y la validación pueden funcionar; la inferencia generativa puede requerir GPU.

## Controles

1. Abre **ComfyUI · Nodos** y pulsa **Iniciar ComfyUI**. La primera ejecución clona la revisión oficial fijada e instala sus dependencias; puede tardar.
2. Cuando el estado diga **interfaz lista**, utiliza el editor visual integrado.
3. Para detener la sesión, pulsa **Detener**. También se detiene al cerrar Studio.
4. Desde MCP: `studio_comfy_status`, `studio_comfy_start`, `studio_comfy_search_nodes` (paginado), `studio_comfy_node_info`, `studio_comfy_import_asset`, `studio_comfy_download_model`, `studio_comfy_validate_graph`, `studio_comfy_run_graph`, `studio_comfy_queue`, `studio_comfy_cancel_prompt`, `studio_comfy_interrupt`, `studio_comfy_free_memory`, `studio_comfy_clear_queue`, `studio_comfy_history`, `studio_comfy_list_history` y `studio_comfy_delete_history`.

La validación del grafo por parte de Studio es previa, no garantiza que el grafo sea semánticamente correcto ni que la GPU tenga memoria suficiente. ComfyUI valida de nuevo al encolarlo; consulta historial y error antes de reintentar.

## Referencia comunitaria para agentes (no instalada)

El repo conserva una copia curada y fijada de [`comfyui-workflow-skill`](../skills/comfyui-workflow-skill/README.md), un recurso externo de plantillas y referencias de nodos. Está disponible para consulta, **no** instalado en ComfyUI. Lee primero su [adaptación a Studio](../skills/comfyui-workflow-skill/STUDIO_ADAPTER.md): las plantillas UI no son grafos API `/prompt`, los schemas en vivo mandan, no se instalan nodos comunitarios ni se ejecuta código externo, y no se activan descargas automáticas desde los campos `models`. Mide RAM/VRAM/disco y revisa autorización, acceso/licencia y tamaño antes de descargar archivos exactos. Se ofrece además una [guía breve para agentes](agent-resources/comfyui-workflow-skill.md).
