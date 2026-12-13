"""Render por tramos: python3 render.py INI FIN SALIDA.mp4"""
import sys, subprocess, numpy as np, imageio_ffmpeg, scene
from PIL import Image

ini, fin, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = scene.W, scene.H, scene.FPS
cmd = [FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
       "-pix_fmt", "yuv420p", out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
t0 = None
import time
t0 = time.time()
for i in range(ini, fin):
    t = i / FPS
    img = scene.render_frame(t)
    p.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
    if (i - ini) % 100 == 0:
        el = time.time() - t0
        n = i - ini + 1
        print(f"[{ini}-{fin}] {n}/{fin-ini}  {el/n*1000:.0f} ms/f  eta {el/n*(fin-ini-n)/60:.1f} min", flush=True)
p.stdin.close()
p.wait()
print(f"[{ini}-{fin}] listo en {(time.time()-t0)/60:.1f} min", flush=True)
