# Skills Muse

Referencias de Muse para otros agentes que trabajen en este repo o en
Studio IA. Studio IA ya no es solo un generador: es una herramienta para
usar un agente en un ordenador en la nube, y estas skills le dan a un
agente más modesto los recursos y el criterio para hacerlo bien.

## Contenido de esta carpeta

- `browser-use.md` — cómo operar un navegador real sin romper nada.
- `computer-use.md` — cómo trabajar en una máquina con terminal y
  archivos: verificar antes de entregar, versiones, memoria, descargas.
- `studio-ia.md` — reglas de Brian para Studio IA y Colab.
- `skills-muse-completo.zip` — paquete completo con todas las skills de
  Muse (60 carpetas). Descomprímelo y lee solo la skill que necesites
  para la tarea en curso; no cargues todo el paquete en contexto.
- `INDICE.md` — índice rápido del paquete.

## Regla de oro

Verifica tu trabajo antes de entregarlo. Un agente que entrega sin mirar
fotogramas, sin escuchar el audio y sin comprobar memoria hace perder
tiempo y dinero a Brian. Si algo falla, dilo con evidencia y propón la
alternativa; nunca presentes como bueno algo que no has comprobado.

## Todas las skills del ZIP, una a una

### Generación y medios
- **code-to-video** — producir vídeo 3D solo con código (Three.js,
  captura determinista, montaje con FFmpeg), sin modelos de generación.
- **code-to-video-oracle** — método y control de calidad del corto de
  suspense de Brian: qué verificar antes de renderizar, mezclar y unir.
- **code_to_video_assembly_proof** — probar que un montaje usa las
  versiones aprobadas, sin narración duplicada ni cortada, transcribiendo
  el entregable final.
- **code_to_video_motion_proof** — probar numéricamente movimiento real y
  continuidad en escenas 3D deterministas antes de renderizar.
- **remote_gpu_generation_session** — operar una sesión GPU efímera de
  pago (Studio IA en Colab) por MCP y shell: ajustar modelos al hardware
  real, descargar solo lo necesario, monitorizar y auditar salidas.
- **generate_podcast** — investigar, guionizar y producir un podcast o
  resumen narrado con una o varias voces.
- **spoken-audio** — enviar notas de voz y narrar texto como audio.
- **transcribe-recordings** — transcribir audio/vídeo por trozos y reanudar
  sin empezar de cero.
- **image-search** — buscar imágenes en la web por texto para referencias
  visuales.
- **media-library** — buscar e inspeccionar la biblioteca de fotos del
  usuario.
- **smb-product-shots** — mejorar fotos de producto para vender y
  publicarlas en redes o marketplace.
- **music-discovery** — encontrar la grabación exacta, recomendar música,
  crear playlists y reproducir.

### Investigación y conocimiento
- **wide-research** — investigación web amplia y con fuentes sobre un tema.
- **knowledge-organization** — buscar, añadir y organizar notas y
  documentos en Notion, Drive, Docs y similares.
- **documents** — leer, escribir y revisar documentos, PDF, hojas de
  cálculo y presentaciones con fuente editable.
- **translation** — traducir textos entre idiomas conservando tono y
  formato.
- **self-awareness** — qué es Muse, sus capacidades, límites y cómo
  explicarse a sí mismo.
- **muse_db** — consultar los registros internos de Muse con SQL de solo
  lectura para diagnosticar.

### Trabajo con el usuario
- **goals** — ayudar a crear y cumplir objetivos duraderos del usuario.
- **task-management** — gestionar tareas, listas y seguimiento de trabajo.
- **proactive-work** — trabajo proactivo: anticiparse, preparar opciones
  y no hacer perder tiempo al usuario.
- **share-ideas** — proponer y desarrollar ideas con el usuario.
- **forget** — olvidar información que el usuario pide borrar, con sus
  copias y derivados.
- **remember-products** — recordar productos mostrados y recuperarlos como
  tarjetas sin buscar de nuevo.
- **subscription-status** — responder sobre plan, cuota y uso de Muse.
- **muse-early-access** — programa de acceso anticipado de Muse.
- **muse-feedback** — enviar feedback y peticiones de funciones al equipo
  de Muse.

### Comunicación y productividad
- **email-management** — buscar, clasificar, redactar y enviar correo
  desde el buzón correcto con aprobación.
- **messaging** — mensajear a otras personas desde las cuentas del usuario
  y llevar la conversación delegada hasta su resultado.
- **meeting-follow-up** — convertir notas o grabaciones de reunión en
  decisiones, tareas y resumen.
- **scheduling** — encontrar huecos entre personas y calendarios y crear
  eventos o enlaces de reserva.
- **device-data** — leer contactos y calendario sincronizados del
  dispositivo y borrar la copia local.
- **custom-connector-setup** — conectar un servicio sin conector oficial
  por su API o MCP, con credencial segura y documentación reutilizable.
- **form-design** — diseñar formularios claros y usables.
- **file-hosting** — poner un archivo donde las personas adecuadas puedan
  abrirlo, con enlace seguro.

### Compras, viajes y vida diaria
- **shopping** — buscar, comparar y comprar productos con precios e
  imágenes reales.
- **groceries** — listas de la compra y pedidos de supermercado.
- **food-ordering** — pedir comida a domicilio o para recoger.
- **marketplaces** — comprar, vender o valorar artículos usados en eBay,
  Facebook Marketplace y similares.
- **flight-booking** — buscar y reservar vuelos completos al mejor precio
  total verificado.
- **flight-tracking** — estado en vivo de vuelos y vigilancia de cambios.
- **hotel-booking** — comparar alojamientos por precio total y reservar.
- **trip-planning** — planificar un viaje completo en un itinerario vivo.
- **trip-transport** — moverse en un viaje: coches, trenes, ferris, buses
  y traslados.
- **event-tickets** — buscar eventos y entradas comparando precio total.
- **restaurant-reservations** — encontrar mesa real disponible y reservar.
- **place-discovery** — encontrar y comparar lugares con ubicación,
  horarios y mapa verificados.
- **live-page-checks** — comprobar precio, stock o disponibilidad actual
  en la página real de una tienda.
- **home-search** — buscar vivienda y comparar opciones.
- **home-control** — controlar dispositivos y rutinas del hogar y
  confirmar cada cambio.
- **mortgage-comparison** — comparar hipotecas y coste total real.

### Salud y deporte
- **health-review** — organizar historial y cambios de salud en un resumen
  claro para el médico.
- **fitness-tracking** — revisar actividad, sueño y recuperación frente a
  objetivos.
- **workout-planning** — planificar entrenamientos según nivel y equipo.
- **wearables-comms** — comunicación con wearables y dispositivos
  corporales.

### Negocio y dinero
- **financial-planning** — presupuesto, asequibilidad de compras y plan de
  deuda con datos reconciliados.
- **business-finance** — finanzas de un negocio: ingresos, gastos y
  decisiones.
- **advertising-campaigns** — crear y analizar campañas de publicidad.
- **customer-outreach** — contactar clientes y hacer seguimiento comercial.
- **store-operations** — operar una tienda: productos, pedidos e
  inventario.
- **social-publishing** — publicar y programar contenido en redes
  sociales.
- **social-content-performance** — analizar rendimiento de contenido
  social y qué funciona.
