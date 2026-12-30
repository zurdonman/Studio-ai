#!/usr/bin/env python3
"""Studio IA modo movil en Termux/Android: servidor + MCP + shell, sin GPU.
Uso: python android-termux/launch_android.py  (desde la raiz del repo)
Localiza app.py subiendo carpetas desde este script (vale aunque el
zip se descomprima con carpeta doble), genera token nuevo, arranca
app.py con stub de cv2 y tunel cloudflared."""
import os, re, secrets, subprocess, sys, tempfile, threading, time, urllib.request
from pathlib import Path

def find_root():
    here = Path(__file__).resolve().parent
    candidates = [here, *here.parents, Path.cwd(), Path.home() / "Studio-ai"]
    seen = []
    for c in candidates:
        if c in seen: continue
        seen.append(c)
        if (c / "app.py").exists(): return c, seen
    return None, seen

ROOT, SEARCHED = find_root()
PORT = int(os.environ.get("PORT", "7860"))

def main():
    if ROOT is None:
        print("ERROR: no encuentro app.py. Busque en:")
        for c in SEARCHED: print("  -", c)
        print("Clona el repo y ejecuta: python android-termux/launch_android.py")
        return 1
    token = secrets.token_urlsafe(24)
    # Token de acceso a la interfaz: nuevo en cada arranque (o el fijado por
    # entorno), mostrado SOLO en esta terminal de Termux. La URL del tunel
    # no es secreta; sin este token quien la abra solo ve la pantalla de acceso.
    access_token = os.environ.get("STUDIO_ACCESS_TOKEN", "").strip() or \
        "st_acceso_" + secrets.token_urlsafe(24)
    env = os.environ.copy()
    env.update(PORT=str(PORT), PYTHONUNBUFFERED="1", STUDIO_MCP_TOKEN=token,
               STUDIO_ACCESS_TOKEN=access_token)
    print(f"Token de acceso a la interfaz: {access_token}", flush=True)
    print("Guardalo: la interfaz lo pedira antes de mostrar nada. No lo compartas.", flush=True)
    # Stub de cv2: usa stubs/ junto a este script si existe; si no, temporal.
    script_dir = Path(__file__).resolve().parent
    stubs = script_dir / "stubs"
    if not (stubs / "cv2.py").exists():
        stubs = Path(tempfile.mkdtemp(prefix="studio-stubs-"))
        (stubs / "cv2.py").write_text(
            'class _E(RuntimeError): pass\n'
            'def __getattr__(n):\n'
            '    return 0 if n.isupper() else (lambda *a, **k: (_ for _ in ()).throw(_E("opencv no disponible en modo movil")))\n')
    env["PYTHONPATH"] = str(stubs) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"Raiz del repo: {ROOT}")
    print("Arrancando Studio IA modo movil (sin GPU/modelos)...", flush=True)
    proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "app.py")], cwd=ROOT, env=env)
    ok = False
    for _ in range(180):
        if proc.poll() is not None:
            print(f"El servidor termino con codigo {proc.returncode}; revisa los errores de arriba.")
            return 1
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/status")
            req.add_header("X-Studio-Access-Token", access_token)
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200: ok = True; break
        except Exception: time.sleep(0.5)
    if not ok:
        print("El servidor no respondio en 90 s; revisa los errores de arriba.")
        proc.terminate(); return 1
    url = None; cf = None
    for intento in range(1, 4):
        try:
            cf = subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except FileNotFoundError:
            print("cloudflared no esta instalado: pkg install -y cloudflared", flush=True)
            cf = None; break
        print(f"Abriendo tunel Cloudflare (intento {intento} de 3)...", flush=True)
        estado = {"url": None}
        def read(cf=cf, estado=estado):
            for line in cf.stdout:
                line = line.rstrip()
                if line: print(f"[cloudflared] {line}", flush=True)
                m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                if m and not estado["url"]: estado["url"] = m.group(0)
        threading.Thread(target=read, daemon=True).start()
        for _ in range(90):
            if estado["url"] or cf.poll() is not None: break
            time.sleep(0.5)
        if estado["url"]:
            url = estado["url"]; break
        print(f"cloudflared no dio URL en el intento {intento}"
              + (f" (salio con codigo {cf.returncode})" if cf.poll() is not None else " (45 s sin URL)"),
              flush=True)
        if cf.poll() is None: cf.terminate()
        cf = None
        if intento < 3: time.sleep(3)
    base = url or f"http://127.0.0.1:{PORT}"
    if url:
        print("\nSTUDIO IA MOVIL ACTIVO (con tunel Cloudflare)")
    else:
        print("\nSIN TUNEL: Studio solo en local, Muse NO puede conectarse a tu telefono.")
        print("Revisa los errores [cloudflared] de arriba y relanza; a veces Cloudflare tarda en publicar el tunel.")
    print(f"Interfaz: {base}")
    print(f"Guia para tu agente: {base}/mcp/guia?token={token}")
    print(f"Endpoint MCP: {base}/mcp?token={token}")
    print("Deja Termux despierto (wake-lock / bateria sin restricciones).")
    print("Ctrl+C para parar. Token nuevo en cada arranque.")
    try: proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        if cf: cf.terminate()
    return 0
if __name__ == "__main__": raise SystemExit(main())
