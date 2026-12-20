# Studio IA en Android (Termux)

Modo ligero para el móvil: servidor + MCP + shell, sin GPU ni modelos
pesados. Permite que un agente externo opere el teléfono a través de
Studio IA con túnel Cloudflare.

## Comando único plug and play

Pega esto tal cual en Termux, desde la carpeta principal (no desde
dentro de `~/Studio-ai`). Sirve igual la primera vez y las siguientes:
si el repo ya está clonado lo actualiza, si no lo clona; mata cualquier
servidor anterior que ocupe el puerto, instala lo mínimo y lanza.

```bash
pkg install -y git python cloudflared termux-api python-numpy unzip >/dev/null 2>&1; termux-wake-lock 2>/dev/null; pkill -f launch_android.py 2>/dev/null; pkill -f cloudflared 2>/dev/null; sleep 1; if [ -d ~/Studio-ai/.git ]; then rm -f ~/Studio-ai/android-termux/launch_android.py; git -C ~/Studio-ai pull --ff-only; else rm -rf ~/Studio-ai && git clone --depth 1 --branch main https://github.com/zurdonman/Studio-ai.git ~/Studio-ai; fi && cd ~/Studio-ai && unzip -o android-termux/android-termux.zip -d android-termux >/dev/null && git checkout -- android-termux/launch_android.py && pip install -q -r android-termux/requirements-android.txt && python android-termux/launch_android.py
```

## Seguridad: dos tokens, dos trabajos

Al lanzar, la terminal imprime dos cosas distintas:

- **Token de acceso a la interfaz**: solo para ti. La dirección del
  túnel no es secreta (puede descubrirse), así que quien la abra sin
  este token solo ve la pantalla de acceso. Pégalo en tu navegador
  cuando te lo pida. No lo compartas con nadie, ni con tu agente.
- **URL de la guía/endpoint MCP con su token**: esa sí es para tu
  agente. Es la que le pasas para que pueda trabajar.

Ambos tokens son nuevos en cada arranque: al relanzar, los anteriores
dejan de valer. Cada intento de acceso a la interfaz queda registrado
con su IP en la terminal, y tras 5 fallos seguidos esa IP queda
bloqueada 5 minutos. Con sesión iniciada, `/api/access/status` lista
IPs conectadas, intentos, fallos y bloqueos.

No dejes Studio lanzado cuando no lo uses: sin túnel no hay puerta.
Ctrl+C para parar.

## Notas

- ffmpeg no es obligatorio en modo móvil (en el Xiaomi falló por
  `libjxl.so` no encontrada; si lo quieres, primero `pkg upgrade -y`).
- Instala también la app Termux:API desde F-Droid (misma fuente que
  Termux) para batería/ubicación/notificaciones/linterna.
- Pon Termux con batería sin restricciones y deja el wake-lock activo:
  si Android duerme el proceso, el túnel deja de responder aunque la
  URL exista.
