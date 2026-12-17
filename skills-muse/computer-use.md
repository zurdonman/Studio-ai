# Computer use: cómo trabajar en la máquina sin romper nada

## Verificación antes de entregar

- **Vídeo:** mira fotogramas de contacto (inicio, medio, final y cambios
  de plano) y comprueba deformaciones, picos en la malla, textura y
  encuadre. Compara fotograma a fotograma: los defectos se ven al
  comparar, no en una sola imagen.
- **Audio:** niveles (LUFS y true peak), silencios digitales, solapes,
  sincronía y líneas duplicadas. Transcribe con marcas de tiempo si hay
  voces. Nunca entregues audio sin escuchar/analizar.
- **Archivos:** tamaño, formato y recarga con la herramienta adecuada
  (un GLB se valida recargándolo; un MP4 con ffprobe). Si el usuario no
  puede abrirlo, compara con un archivo que sí le abra y replica su
  estructura.

## Versiones y no sobrescribir

- Guarda lo que funciona; los cambios van como versión nueva
  (`-v2`, `-v3`...). Nunca sobrescribas un clip o modelo bueno.
- No unas clips ni publiques nada sin que Brian diga qué unir con qué.
- Arreglos mínimos y quirúrgicos sobre el alcance exacto que pida Brian;
  el resto no se toca.

## Memoria y hardware

- Juzga si un modelo cabe por la RAM/VRAM **reales** de la sesión, no por
  catálogos ni oráculos calibrados en otra máquina.
- Libera los pesos de VRAM y comprueba RAM antes de generar; la RAM suele
  ser el cuello de botella, no la VRAM.
- Descarga solo los componentes necesarios (transformer, text encoder,
  VAE, LoRA), con preflight de tamaños. Nunca repositorios enteros.
- Monitoriza cada 20-30 s cuando el tiempo es pagado (Colab) y reporta
  progreso concreto, no tranquilidad.

## Procesos y shell

- Mata procesos por puerto o PID concreto, nunca con patrones amplios que
  puedan coincidir con tu propio comando.
- Subidas por trozos en base64 por shell son lentas y poco fiables:
  verifica por hash y tamaño; prefiere la herramienta de subida propia de
  la app cuando exista.
- Si un trabajo tarda, déjalo en segundo plano y sigue con otra cosa en
  paralelo; avisa al usuario de qué está corriendo y dónde.
