"""
Render final: frames en paralelo -> ffmpeg -> MP4 con audio.
Uso: python3 render.py
"""
import os, sys, subprocess, math
import numpy as np
import imageio_ffmpeg

import scene as S

FF = imageio_ffmpeg.get_ffmpeg_exe()
OUT = "out"
os.makedirs(OUT, exist_ok=True)

DUR = 30.5
N_FRAMES = int(round(DUR * S.FPS))
SR = 44100

# ---------------------------------------------------------------- audio
def ambient_wav(path="out/ambient.wav"):
    """Ambiente sintetico: olas + drone grave + boom + tension. 100% numpy."""
    n = int(DUR * SR)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(11)

    # olas: ruido con espectro inclinado (integrado + suavizado)
    w = rng.normal(0, 1, n).astype(np.float32)
    w = np.convolve(w, np.ones(220, np.float32) / 220, mode="same")
    w = np.convolve(w, np.ones(70, np.float32) / 70, mode="same")
    w /= (np.abs(w).max() + 1e-9)
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * 0.085 * t - 1.1)
    waves = w * swell * 0.42

    # drone grave (dos senos desafinados)
    drone = (0.16 * np.sin(2 * np.pi * 55.0 * t) + 0.10 * np.sin(2 * np.pi * 55.6 * t)
             + 0.07 * np.sin(2 * np.pi * 82.5 * t))
    drone *= 0.55 + 0.45 * np.exp(-((t - 24.0) / 7.0) ** 2)

    # boom cuando se abren los ojos
    boom = np.zeros(n, np.float32)
    i0 = int(22.55 * SR)
    L = int(2.2 * SR)
    tt = np.arange(L, dtype=np.float32) / SR
    boom[i0:i0+L] = (np.exp(-tt * 2.6) * np.sin(2 * np.pi * 44.0 * tt) * 0.85)[:max(0, min(L, n - i0))]

    # golpe seco en el corte final (26.6) para marcar la tarjeta
    hit = np.zeros(n, np.float32)
    j0 = int(26.6 * SR)
    L2 = int(0.9 * SR)
    tt2 = np.arange(L2, dtype=np.float32) / SR
    hit[j0:j0+L2] = (np.exp(-tt2 * 7.0) * np.sin(2 * np.pi * 120.0 * tt2) * 0.30)[:max(0, min(L2, n - j0))]

    mix = waves * 0.9 + drone * 0.55 + boom * 0.55 + hit * 0.6
    mix /= (np.abs(mix).max() + 1e-9) * 1.06
    st = np.stack([mix, mix * 0.96], 1)
    pcm = (np.clip(st, -1, 1) * 32767).astype(np.int16)
    import wave as wv
    with wv.open(path, "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    return path

def build_audio():
    amb = ambient_wav()
    a = "audio"
    narrs = [
        (f"{a}/narrador_1.mp3", 0.60),
        (f"{a}/narrador_2.mp3", 9.40),
        (f"{a}/narrador_3.mp3", 14.40),
        (f"{a}/narrador_4.mp3", 20.00),
    ]
    inputs, filt, labels = ["-i", amb], [], []
    for i, (p, at) in enumerate(narrs, start=1):
        inputs += ["-i", p]
        ms = int(at * 1000)
        filt.append(f"[{i}:a]aresample={SR},adelay={ms}|{ms},volume=1.0[n{i}]")
        labels.append(f"[n{i}]")
    filt.append(
        "[0:a]volume=0.55[amb];"
        + "".join(labels) + f"[amb]amix=inputs={len(narrs)+1}:normalize=0:dropout_transition=0[mix];"
        + "[mix]highpass=f=55,lowpass=f=13500,acompressor=threshold=-16dB:ratio=2.2:attack=8:release=180,"
          "loudnorm=I=-14:TP=-1.2:LRA=9[out]"
    )
    cmd = [FF, "-y", *inputs, "-filter_complex", ";".join(filt),
           "-map", "[out]", "-t", str(DUR), "-ar", str(SR), "-ac", "2",
           f"{OUT}/audio_final.wav"]
    print("  audio:", subprocess.run(cmd, capture_output=True, text=True).returncode)
    return f"{OUT}/audio_final.wav"

# ---------------------------------------------------------------- frames
_t0 = 0.0
def _frame_bytes(i):
    f = S.render_frame(i / S.FPS)
    return f.tobytes()

def render_video(audio_path):
    from multiprocessing import Pool
    W, H = S.W, S.H
    cmd = [FF, "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(S.FPS), "-i", "-",
           "-i", audio_path,
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
           "-shortest", "-movflags", "+faststart",
           f"{OUT}/el_ultimo_faro_p1.mp4"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    done = 0
    with Pool(2) as pool:
        for b in pool.imap(_frame_bytes, range(N_FRAMES), chunksize=4):
            proc.stdin.write(b)
            done += 1
            if done % 40 == 0:
                print(f"  {done}/{N_FRAMES}  ({100*done//N_FRAMES}%)", flush=True)
    proc.stdin.close()
    err = proc.stderr.read().decode()[-1200:]
    proc.wait()
    if proc.returncode != 0:
        print(err); sys.exit(1)
    return f"{OUT}/el_ultimo_faro_p1.mp4"

if __name__ == "__main__":
    print("audio...")
    ap = build_audio()
    print("video...")
    p = render_video(ap)
    print("listo:", p, os.path.getsize(p) // 1024, "KB")
