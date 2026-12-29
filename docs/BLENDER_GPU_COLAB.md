# Blender y GPU en Colab: librerías EGL de NVIDIA (nota para el agente)

Si vas a usar Blender (o cualquier programa OpenGL/EGL) en una sesión de
Google Colab con GPU NVIDIA, instala primero las librerías EGL de NVIDIA.
Sin ellas, Eevee/Workbench caen a render por software (Mesa/llvmpipe) y la
VRAM no se usa aunque la GPU esté asignada.

## Instalación (una vez por sesión, la máquina es efímera)

```bash
apt-get update -qq && apt-get install -y -qq libnvidia-gl-580
```

Ajusta la versión del paquete a la del driver de la sesión si `580` no
existe (`apt-cache search libnvidia-gl`).

## Medido en T4 (15 GB), escena de 2 personajes hablando, 2026-12-28

- Eevee sin librerías EGL NVIDIA (software Mesa): **21,9 s/fotograma**.
- Eevee Next con EGL NVIDIA (GPU real): 354-405 ms/fotograma a 432x768.
- Workbench GPU 270x480: 63 ms/fotograma.
- Cycles OptiX 1 sample sin rebotes 270x480: 68 ms/fotograma.
- **Ganadora calidad/velocidad: Cycles OptiX 270x480, 2 samples, ~6k
  vértices, 1 rebote: 96 ms/fotograma mediana.** Un clip de 10 s pasa de
  ~107 s de render a ~23 s.

## Cuello real

No es la GPU: es la deformación del armature/depsgraph en los 2 CPU de
Colab. Bajar resolución y vértices (diezmar) es lo que más baja los
ms/fotograma; subir samples apenas afecta. Prueba siempre con pocos
fotogramas (12-24) y mide ms/fotograma antes de renderizar un clip entero.

## Notas

- Blender MCP (ahujasid) con Xvfb usa vendor Mesa; el EGL NVIDIA puede
  romper Xvfb. Renderiza con EGL NVIDIA en headless y deja Xvfb/Mesa solo
  para el addon/socket MCP.
- Escribe tu progreso en el log de Studio con líneas `[Muse] ...` para que
  el usuario lo vea en tiempo real en el panel Colab.
