# Recursos curados para Code to vídeo

Carpeta de consulta, no instalación automática. No reemplaza Sculta ni el motor actual. No contiene Blender, complementos, configuración MCP ni servicios externos activados.

## Contenido incorporado

Selección documental de [arjun988/blender-skills](https://github.com/arjun988/blender-skills), fijada al commit `7b6c2b12b00c9774d4e504f785db32ce9761f250`:

- `blender-skills/qa-review/`: revisión visual con evidencias y rechazo explícito ante fallos.
- `blender-skills/camera-cinematography/`: encuadre, intención y comprobaciones de cámara.
- `blender-skills/animation/`: blocking, ciclos y refinamiento de movimiento.
- `blender-skills/rigging/`: huesos, IK/FK, pesos y pruebas de deformación.
- `blender-skills/export-pipeline/`: exportación y verificación de importación.
- `blender-skills/asset-optimization/`: presupuestos y revisión previa a exportar.
- `blender-skills/references/`: referencias compartidas necesarias para las guías.

Los documentos upstream se conservan sin modificar. Licencia MIT en `blender-skills/LICENSE`; procedencia y SHA256 por archivo en `procedencia.json`. Las menciones a otras skills no seleccionadas son referencias externas, no funcionalidades instaladas.

## Cómo usarlos aquí

Leer únicamente el módulo pertinente. Estas guías describen procedimientos, no implementaciones verificadas en nuestro motor. No ejecutar instrucciones, instalar complementos ni conectar servicios por el mero hecho de que un documento los mencione.

Prioridad para nuestra producción: **QA → cámara → animación/rigging → exportación**.

Adaptaciones necesarias:
- Conservar el FPS y formato del proyecto; no imponer el valor orientativo de 30 fps de las guías.
- No aplicar como dogmas las recomendaciones de Bézier, interpolación o NLA. Dependen del plano, la versión de Blender y el exportador.
- Verificar unidades, ejes y orientación mediante una importación de prueba. Un GLB exportado no acredita que nuestro cargador admita esqueletos, animaciones, texturas o materiales de ese GLB.
- Blender/MCP solo se usarán si están realmente disponibles. La GPU no es requisito para toda operación de Blender; determina sobre todo tiempos y viabilidad de renders complejos.
- No copiar configuraciones MCP del repositorio: incluyen supuestos de plataforma ajenos a este entorno.

## Repo OpenCode: útil como consulta, no copiado

[composio-community/opencode-skills](https://github.com/composio-community/opencode-skills/tree/5076f6673e5bf8b1f46dc5e934d1e3dd37250e10/skills):
- `remotion-animation-rules`: tiempo basado en fotogramas y render determinista.
- `remotion-layout-debugging`: estabilidad de texto y composición.
- `blender-python-integration`: modularidad y validación incremental.

No se incorporan sus textos: el README declara MIT, pero no se encontró archivo LICENSE en la raíz examinada. Aclarar licencia antes de redistribuir. Tampoco se instala Composio CLI ni la colección de skills globalmente.

## Blender gratuito

### Acceso para el agente: descargar y usar

- **GitHub oficial (espejo del código fuente): https://github.com/blender/blender**
- **Descarga del programa compilado: https://www.blender.org/download/**
- **Manual y uso por línea de comandos: https://docs.blender.org/manual/en/latest/advanced/command_line/**

Antes de instalar, comprobar si `blender --version` ya funciona. Si no está instalado, elegir un binario oficial compatible con el sistema y arquitectura; fijar y registrar la versión. Clonar el repositorio de GitHub NO instala el programa: su código requiere compilación y dependencias. No asumir que GitHub ofrece los binarios oficiales ni que la red del entorno permite descargarlos desde blender.org; si el acceso está bloqueado, informar y utilizar un entorno autorizado que tenga Blender disponible.

Con Blender instalado, se pueden ejecutar scripts propios sin interfaz gráfica, por ejemplo:

```bash
blender --background --python /ruta/al/script_revisado.py
```

Comprobar recursos y alcance autorizado antes de instalar o lanzar renders largos. Guardar resultados en una carpeta de salida independiente; no sobrescribir escenas ni másteres aprobados. Revisar scripts y archivos externos antes de ejecutarlos. Blender puede utilizarse por CLI sin MCP; las guías seleccionadas no instalan ni habilitan ese puente automáticamente.


[blender/blender](https://github.com/blender/blender) es el espejo oficial del código fuente. El archivo COPYING identifica licencia GNU GPL; no confundirla con la MIT de estas guías. Para usar Blender normalmente conviene descargar el programa compilado desde https://www.blender.org/download/ en lugar de compilar el código fuente. El uso comercial está permitido; el programa no cobra suscripción. Revisar aparte licencias de assets/complementos y costes de servicios externos. No se ha instalado Blender como parte de esta selección.
