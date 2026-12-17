---
name: agente-local-ollama-dsh
description: Levantar un agente local gratuito en la sesión de Colab (Ollama + mimo-v2.6:9b) que llama herramientas de verdad, y exponer dsh web por túnel. Usar cuando se quiera un agente residente en la máquina sin gastar tokens de API.
---

# Agente local en Colab con Ollama y dsh

Probado el 2026-12-16/17 en una Tesla T4. Objetivo: un agente local que ejecute herramientas (bash, archivos) dentro de la sesión, sin compilar nada y sin descargar repos enteros.

## La lección principal: el modelo manda

- Qwen2.5-Coder-14B vía Ollama no sirve como agente: responde como chat y escribe las llamadas a herramientas como texto JSON sin ejecutarlas. No lo arregla la plantilla, ni OLLAMA_GO_TEMPLATE=0, ni repeat_penalty 1.0, ni un system prompt explícito.
- mimo-v2.6:9b (Xiaomi, librería de Ollama, 6,6 GB) sí devuelve tool_calls nativos. Es el modelo a usar.
- Antes de dar cualquier modelo por bueno, probar por la API que devuelve tool_calls y no texto. El script de arranque ya hace esa prueba.
- Para ventana deslizante real y 128K: gpt-oss:20b (14 GB, justo en T4 de 15 GB con KV cuantizada).

## Arranque

bash arranque-agente-colab.sh

El script instala Ollama si falta, arranca el servidor con flash attention y KV cache cuantizada en q8_0 (K y V), descarga solo el modelo, crea el modelo agente con contexto 128K y verifica la llamada a herramienta. Datos medidos en T4: agente a 128K ocupa 8,4 GB, 100% GPU, 9,1 GB VRAM. Contexto nativo 262K. La ventana deslizante no se puede forzar: es de la arquitectura.

## Conectar dsh web

1. npm install @deepseek-ai/dsh@next (canal rc; la instalación normal falla).
2. Proveedor personalizado compatible con OpenAI: URL base http://127.0.0.1:11434/v1, modelo agente, contextWindow igual al contexto real (131072). Si declara menos, dsh da error 400 de contexto. El prompt de dsh es grande: con 32K/64K se llena enseguida.
3. Espacio de trabajo real (/content) y Modo estándar; sin eso no hay herramientas.

## Exponer dsh por túnel

dsh web escucha en 127.0.0.1:3080 y devuelve 403 por túnel genérico incluso con --trusted-host. Ruta que funciona: proxy intermedio Node con websockets/streaming que reescriba Host y quite Origin/Referer, y tunelizar el proxy. Un proxy básico deja la interfaz en reconectando. El token de dsh es de un solo uso: probar el enlace lo consume; entregar uno fresco sin tocar, o pegar el token solo en la pantalla Connect.

## Límites honestos

Es un 9B: subtareas acotadas, puede inventarse opciones de comandos; verificar lo que ejecute. Sesión efímera: el script lo recrea en minutos sin compilar llama.cpp.
