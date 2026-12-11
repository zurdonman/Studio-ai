import os, subprocess, sys
import imageio_ffmpeg, scene as S
FF = imageio_ffmpeg.get_ffmpeg_exe()
START = 40.5
i0 = int(round(START * S.FPS))
N = int(round(S.DUR * S.FPS)) - i0
cmd = [FF, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S.W}x{S.H}",
       "-r", str(S.FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
       "-crf", "18", "-pix_fmt", "yuv420p", "out/tail.mp4"]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
from multiprocessing import Pool
def fb(i): return S.render_frame((i0 + i) / S.FPS).tobytes()
done = 0
with Pool(2) as pool:
    for b in pool.imap(fb, range(N), chunksize=4):
        p.stdin.write(b); done += 1
        if done % 100 == 0: print(f"  {done}/{N}", flush=True)
p.stdin.close(); p.stderr.read(); p.wait()
print("tail ok", p.returncode, os.path.getsize("out/tail.mp4")//1024, "KB")
