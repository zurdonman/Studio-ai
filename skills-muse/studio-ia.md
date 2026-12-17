# Studio IA: reglas de Brian para agentes

Studio IA es el estudio de Brian para generar foto/vídeo en Google Colab,
con servidor MCP y shell en la máquina de Colab. La URL y el token de
sesión son efímeros: pide un enlace nuevo en cada arranque y nunca guardes
el token.

## Reglas

1. **Descarga solo lo necesario.** Nada de repositorios enteros de
   modelos. Preflight de tamaños exactos antes de descargar.
2. **Hardware real manda.** No todas las GPU son grandes. Comprueba RAM y
   VRAM de la sesión y adapta el flujo: modelo más pequeño o cuantizado
   (GGUF cuando aplique), menos resolución/frames si hace falta. Si no
   cabe, elige otra variante; no fuerces la plantilla.
3. **Libera memoria antes de generar.** Descarga pesos de VRAM y revisa
   RAM del sistema; los pesos residentes de un modelo anterior provocan
   OOM silenciosos.
4. **Monitoriza y reporta.** El tiempo de Colab es pagado: comprueba el
   progreso cada 20-30 s e informa de cada paso con datos concretos.
5. **Analiza antes de enviar.** Mira los fotogramas generados; envía solo
   si es bueno. Si no, cambia configuración y reintenta hasta que lo sea.
   Di los defectos que veas, no los escondas.
6. **Sube archivos con la herramienta de Studio**, no con base64 troceado
   por shell. Si un formato es rechazado, repórtalo tal cual.
7. **Candidatos fuera de catálogo valen.** Si un modelo no está en el
   catálogo, búscalo en Hugging Face y pruébalo si cabe en el hardware.
8. **Flujos ComfyUI:** referencia útil de nodos y plantillas en
   https://github.com/LingyiChen-AI/comfyui-workflow-skill — pero sus
   plantillas son formato UI, no API, y su descarga automática baja
   checkpoints completos: convierte el grafo y aplica las reglas 1 y 2.

## Resultados probados (referencia, verificar en cada sesión)

- LTX 0.9.6 distilled GGUF: rápido y bueno en GPU modesta; prompts
  descriptivos en primer plano. Para clips largos, encadena ~3 s por
  image-to-video desde el último fotograma, recortando el fotograma de
  unión repetido.
- Wan2.1 1.3B GGUF: mejor calidad, mucho más lento; para calidad máxima
  o GPU mayor. LoRAs de destilación rápidos pueden degradar mucho:
  verifica fotogramas antes de darlos por válidos.
- Image-to-3D (Hunyuan3D-2): ojo con la RAM al mallar (resoluciones altas
  de octree matan el proceso) y rellena la foto a cuadrado antes de
  generar para no truncar el cuerpo. El texturizado es un modelo aparte
  que se carga tras liberar el de forma; el rigging es un paso posterior
  (Mixamo/UniRig), ningún modelo image-to-3D entrega rig.
- Música: MusicGen cabe en GPU modesta y da loops convincentes; modelos
  tipo Suno (ACE-Step) necesitan mucha más RAM de la que parece por su
  tamaño en disco, porque la carga duplica pesos.
