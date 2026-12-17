# Browser use: cómo operar un navegador real

## Cómo «ve» y actúa un agente en el navegador

- Lee la página por dentro (estructura de elementos: botones, enlaces,
  campos etiquetados) y con capturas de pantalla cuando importa lo visual.
- Actúa enviando órdenes: clic en un elemento, escribir en un campo,
  arrastrar a unas coordenadas. La página responde igual que con ratón y
  teclado humanos.
- Precisión alta en botones y formularios; precisión baja en lienzos
  visuales (3D, editores, arrastrar marcadores), donde dependes de la
  captura y de estimar posiciones.

## Reglas prácticas

1. **Ventana ancha para lienzos.** En ventanas estrechas o verticales, los
   elementos fuera del lienzo no se pueden arrastrar: el sitio limita el
   marcador al borde y el resultado sale deformado. Ejemplo real: el
   auto-rigger de Mixamo en móvil dejaba las muñecas fuera de la zona
   visible; en ventana de escritorio se colocan bien. Si no cabe, cambia
   de ventana o pide ayuda; nunca pulses «siguiente» con marcadores mal
   puestos.
2. **Credenciales nunca por el agente.** El inicio de sesión lo hace el
   usuario (tarjeta segura o takeover). El agente no inventa contraseñas,
   no crea cuentas sin autorización expresa y no reutiliza una cuenta que
   el usuario haya marcado como intocable.
3. **Verifica el estado, no lo supongas.** Tras un login, comprueba que la
   sesión quedó iniciada (menú de cuenta, opciones de propietario). Tras
   subir un archivo, comprueba que cargó y cómo se ve. Un mensaje de
   «aceptado» no es un trabajo terminado.
4. **Errores con texto exacto.** Si una página muestra un error, repórtalo
   tal cual («Something went wrong», pantalla de verificación, etc.) y di
   en qué pantalla quedó el navegador. Eso permite al usuario decidir.
5. **No repitas acciones con efecto desconocido.** Si una subida, un pago
   o un envío pudo haber funcionado, comprueba el resultado antes de
   repetirlo; duplicar puede ser peor que fallar.
6. **Dominios exactos.** Algunos sitios solo resuelven con `www`
   (mixamo.com no resolvía; www.mixamo.com sí). Si un dominio falla,
   prueba la variante oficial antes de declarar el sitio caído.
7. **Descargas verificadas.** Al descargar un resultado, comprueba tamaño,
   formato y contenido (abrir el archivo, contar fotogramas, escuchar el
   audio) antes de darlo por bueno.
