# Guardado opcional de resultados en Google Drive (Colab)

Studio conserva sus resultados en el disco local (`studio_data/outputs`). La integración de Drive es **opt-in** y hace una copia duradera desde Studio; no cambia la ubicación ni elimina los archivos locales.

## Conectar y elegir destino

1. Ejecuta Studio desde el lanzador del notebook `Studio_IA_Colab.ipynb` o desde la celda Python de arranque del README. La integración necesita que esa celda permanezca activa: el proceso padre del notebook atiende la autorización nativa de Colab.
2. En la interfaz, pulsa **☁ Drive → Conectar Google Drive**. Completa el diálogo de autorización en la salida de la celda de Colab.
3. Explora **Mi unidad**, abre la carpeta deseada o crea una nueva, pulsa **Usar carpeta abierta** y luego **Guardar destino**.
4. Activa **Copiar automáticamente** si quieres que las salidas nuevas se copien tras terminar los trabajos. También puedes dejarlo apagado y pulsar **Copiar resultados existentes** manualmente.

Studio crea subcarpetas `images`, `videos`, `audio`, `montages`, `3d` y `worlds` dentro del destino seleccionado. Al activar la sincronización automática, Studio toma una instantánea de lo que ya existía y copia solo resultados posteriores; pulsa **Copiar resultados existentes** para transferir los anteriores. Solo copia archivos multimedia regulares; excluye archivos JSON de metadatos (pueden contener prompts u otra información privada), archivos temporales, modelos, subidas de entrada y pesos descargados.

## Verificación y recuperación

- El sincronizador espera a que la cola de trabajos de Studio quede inactiva, y después copia cada archivo a un nombre temporal en Drive.
- Antes de publicar la copia compara tamaño y SHA-256; el archivo temporal solo pasa a su nombre final si la verificación coincide. Si ya hay un archivo distinto con ese nombre, Studio lo conserva y guarda la nueva copia con un sufijo hash.
- El original local nunca se borra. Si Drive está desconectado, lleno o falla la verificación, Studio informa del fallo y conserva el original para reintentar. **No cierres/eliminies el runtime de Colab hasta que las copias aparezcan como verificadas**; los archivos locales del runtime son efímeros.
- «Copiar resultados existentes» permite reintentar de forma explícita. La pantalla informa de copias completadas, pendientes y fallidas.

## Autorización y privacidad

La autorización usa `google.colab.drive.mount` desde el kernel de Colab, no una pantalla OAuth implementada por Studio. Studio no recibe contraseñas, refresh tokens ni códigos OAuth y no guarda credenciales de Google en el repositorio, preferencias, logs ni canal MCP. La autorización y montaje los administra Colab; la configuración local de Studio solo conserva la ruta relativa elegida, el interruptor de copia automática y recibos técnicos (tamaño/hash/nombre de los artefactos).

La función requiere Google Colab y el lanzador `launch_colab.py` activo. En una ejecución local normal no habilita OAuth ni copia a Drive. El canal de órdenes es opt-in y solo ejecuta verbos de la allowlist MCP de Studio; no acepta shell, Python arbitrario ni credenciales en argumentos. Mantén privada la carpeta compartida y el enlace efímero de Studio: la interfaz está pensada para uso personal.

## Activar el canal privado de órdenes

1. Guarda como destino la carpeta compartida que contiene directamente `inbox`, `processing` y `results`.
2. En esta sección, verifica que el estado indique **Carpetas listas** y activa el canal. El proceso de Studio sondea la carpeta cada pocos segundos.
3. Para una prueba inocua, crea en `inbox` un archivo JSON con un ID único (8–64 caracteres ASCII alfanuméricos, guion o guion bajo), por ejemplo:

En una celda de Colab, ajusta `inbox` a la ruta real de la subcarpeta y ejecuta este código para generar timestamps vigentes y crear el archivo:

```python
from pathlib import Path
import json, time

inbox = Path("/content/drive/MyDrive/Studio Agent Bridge/inbox")  # ajusta la ruta si hace falta
now = time.time()
order = {
    "schema": 1,
    "id": "acceptance-state-001",
    "verb": "get_state",
    "args": {},
    "created_at": now,
    "expires_at": now + 300,
}
(inbox / f"{order['id']}.json").write_text(json.dumps(order), encoding="utf-8")
```

El ID debe ser único y el nombre del archivo debe coincidir exactamente con él. La orden reclamada pasa a `processing/`; el resultado correlacionado debe aparecer como `results/acceptance-state-001.json`. Comprueba que su `id` coincide y `status` sea `completed`. La repetición de un ID no vuelve a despachar la orden; si el proceso cae en un momento ambiguo, el estado se informa como `unknown` para priorizar no duplicar trabajos.

Desactiva el canal cuando no lo uses. No pongas tokens, contraseñas ni otros secretos en los archivos de órdenes. Esta capa no concede al agente acceso general a Drive; solo procesa archivos del destino explícitamente seleccionado y verbos MCP permitidos.

Las pruebas locales cubren la copia simulada, el hash, los conflictos de nombre, el cambio de destino y la protección de rutas. El canal de órdenes tiene pruebas locales para validación, correlación y no repetición. Ninguna de ellas puede validar el diálogo OAuth real ni el comportamiento del montaje FUSE: la prueba de aceptación anterior requiere Studio actualizado, la sesión de Colab y tu carpeta compartida.
