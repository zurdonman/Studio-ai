# Instrucciones para agentes que trabajen en Studio IA

- Lee primero [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) para el inventario MCP completo, el mapa del repo, el arranque de sesión y los límites de seguridad.
- Para schemas y enums de herramientas en vivo, el origen de verdad es MCP `tools/list`; no infieras argumentos desde ejemplos.
- Comprueba `build.commit`/`build.branch` de la instancia antes de comparar su comportamiento con un checkout del repo.
- Sigue los dispatchers hacia el motor correspondiente y revisa pruebas/documentación existentes antes de proponer o hacer cambios.
- No instales nodos comunitarios en ComfyUI. No uses shell/Python arbitrario mediante MCP. Nunca expongas tokens, secretos, enlaces privados ni credenciales.
- Comprueba el estado de hardware, memoria, almacenamiento y acceso/licencia antes de preparar o ejecutar modelos. No inicies trabajos que impliquen descargas, costes externos o consumo significativo sin autorización explícita.
- MCP opera el backend de ComfyUI; no afirmes control visual del lienzo sin una herramienta de navegador independiente.
