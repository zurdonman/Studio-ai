"""Renderiza EL ECO en tramos -> segmentos mp4 -> concat -> mux con audio."""
import sys, os, subprocess, time
import numpy as np
import imageio_ffmpeg
import scene as S

FF = imageio_ffmpeg.get_ffmpeg_exe()


def render_range(f0, f1, out):
    cmd = [FF, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S.W}x{S.H}", "-r", str(S.FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
           "-pix_fmt", "yuv420p", "-tune", "film", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(f0, f1):
        t = i / S.FPS
        p.stdin.write(S.render_frame(t).tobytes())
        if (i - f0) % 60 == 0:
            el = time.time() - t0
            done = i - f0 + 1
            print(f"[{f0}-{f1}] {done}/{f1-f0}  {el/max(done,1)*1000:.0f} ms/f  eta {(f1-f0-done)*el/max(done,1)/60:.1f} min",
                  flush=True)
    p.stdin.close()
    p.wait()
    print(f"[{f0}-{f1}] listo en {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    f0, f1, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    render_range(f0, f1, out)
