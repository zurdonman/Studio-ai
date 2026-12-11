"""
Render: 1440 frames (60 s @ 24 fps) -> MP4 con audio.
Audio disenado segun Code to video/formulas/README.md:
  - ambiente en numpy (drone, crujidos, latido, golpes)
  - SFX 1-2 frames DESPUES de su imagen
  - mezcla a -14 LUFS / -1.2 dBTP
"""
import os, sys, subprocess, wave
import numpy as np
import imageio_ffmpeg
import scene as S

FF = imageio_ffmpeg.get_ffmpeg_exe()
OUT = "out"
os.makedirs(OUT, exist_ok=True)
SR = 44100
N = int(S.DUR * S.FPS)


# ---------------------------------------------------------------- audio
def env(n, a, d, curve=6.0):
    """Envolvente ataque+caida."""
    t = np.arange(n, dtype=np.float32) / SR
    e = np.minimum(t / max(a, 1e-4), 1.0) * np.exp(-t * curve)
    return (e / (np.abs(e).max() + 1e-9))[:n]


def band_noise(n, lo, hi, seed):
    """Ruido filtrado por FFT a una banda: barato y suena a viento/madera."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n).astype(np.float32)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    mask = ((f > lo) & (f < hi)).astype(np.float32)
    # pendiente suave en los bordes
    mask *= np.clip((f - lo) / (0.25 * (hi - lo) + 1e-6), 0, 1)
    mask *= np.clip((hi - f) / (0.25 * (hi - lo) + 1e-6), 0, 1)
    y = np.fft.irfft(X * mask, n).astype(np.float32)
    return y / (np.abs(y).max() + 1e-9)


def build_ambient():
    n = int(S.DUR * SR)
    t = np.arange(n, dtype=np.float32) / SR
    out = np.zeros(n, np.float32)

    # 1) drone grave: dos senos desafinados que suben de tension
    drone = (0.30 * np.sin(2 * np.pi * 41.2 * t) + 0.20 * np.sin(2 * np.pi * 41.9 * t)
             + 0.12 * np.sin(2 * np.pi * 61.7 * t))
    tension = np.clip(t / S.DUR, 0, 1) ** 0.7
    out += drone * (0.35 + 0.65 * tension) * 0.42

    # 2) viento lejano: ruido de banda estrecha con modulacion lenta
    wind = band_noise(n, 90, 900, 3)
    wind *= 0.45 + 0.55 * np.abs(np.sin(2 * np.pi * 0.037 * t + 0.9))
    out += wind * 0.20

    # 3) crujidos de madera: impulsos cortos en momentos concretos (SFX tras su imagen)
    rng = np.random.default_rng(21)
    for at in (2.6, 5.1, 7.9, 10.4, 13.2, 16.0, 18.7, 22.3):
        L = int(0.16 * SR)
        i0 = int(at * SR)
        if i0 + L >= n:
            continue
        body = band_noise(L, 220, 2600, int(at * 10))
        out[i0:i0 + L] += body * env(L, 0.004, 0.16, 22.0) * 0.30

    # 4) latido: sub-grave doble, aparece al acercarse el final
    beat_start = 19.0
    beat_period = (60.0 / 52.0) * 2.0          # se acelera hacia el final
    tt = beat_start
    k = 0
    while tt < S.DUR - 1.0:
        L = int(0.34 * SR)
        i0 = int(tt * SR)
        if i0 + L < n:
            tt_arr = np.arange(L, dtype=np.float32) / SR
            thump = (np.sin(2 * np.pi * 52.0 * tt_arr) * np.exp(-tt_arr * 16.0)
                     + 0.4 * np.sin(2 * np.pi * 39.0 * tt_arr) * np.exp(-tt_arr * 26.0))
            gain = 0.30 + 0.55 * float(np.clip((tt - beat_start) / 38.0, 0, 1))
            out[i0:i0 + L] += thump * gain * 0.55
            # segundo golpe (lub-dub)
            i1 = int((tt + 0.17) * SR)
            if i1 + L < n:
                out[i1:i1 + L] += thump * gain * 0.30
        k += 1
        beat_period = max(0.42, beat_period * 0.985)
        tt += beat_period

    # 5) giro de la llave a los 34.2 s (metal raspando)
    L = int(2.1 * SR); i0 = int(34.15 * SR)
    if i0 + L < n:
        grind = band_noise(L, 1200, 3800, 7) * env(L, 0.05, 0.9, 3.4)
        out[i0:i0 + L] += grind * 0.34
    # 6) CLACK de cerradura a los 36.3 s
    L = int(0.55 * SR); i0 = int(36.30 * SR)
    if i0 + L < n:
        tt_arr = np.arange(L, dtype=np.float32) / SR
        clack = (np.sin(2 * np.pi * 96.0 * tt_arr) * np.exp(-tt_arr * 40.0)
                 + 0.7 * band_noise(L, 1800, 5200, 11) * np.exp(-tt_arr * 60.0))
        out[i0:i0 + L] += clack * 0.85
    # 7) tablon chirriando cuando la puerta se abre (41 s)
    L = int(3.2 * SR); i0 = int(41.0 * SR)
    if i0 + L < n:
        creak = band_noise(L, 380, 1500, 13) * env(L, 1.1, 1.6, 1.5)
        creak *= 0.5 + 0.5 * np.sin(np.arange(L) / SR * 30.0)
        out[i0:i0 + L] += creak * 0.30
    # 8) RISER hasta el reveal (51.5 s) y golpe en los ojos (57 s)
    i_rise = int(46.5 * SR); L = int(5.0 * SR)
    if i_rise + L < n:
        x = np.arange(L, dtype=np.float32) / SR
        riser = band_noise(L, 200, 6000, 17) * (x / 5.0) ** 2.2
        out[i_rise:i_rise + L] += riser * 0.30
    L = int(1.6 * SR); i0 = int(57.0 * SR)
    if i0 + L < n:
        tt_arr = np.arange(L, dtype=np.float32) / SR
        boom = (np.sin(2 * np.pi * 38.0 * tt_arr) * np.exp(-tt_arr * 3.0)
                + 0.35 * np.sin(2 * np.pi * 23.0 * tt_arr) * np.exp(-tt_arr * 2.2))
        out[i0:i0 + L] += boom * 0.80
    # 9) impacto de la tarjeta (54.6 s)
    L = int(0.7 * SR); i0 = int(54.62 * SR)
    if i0 + L < n:
        tt_arr = np.arange(L, dtype=np.float32) / SR
        out[i0:i0 + L] += np.sin(2 * np.pi * 118.0 * tt_arr) * np.exp(-tt_arr * 9.0) * 0.42

    out /= (np.abs(out).max() + 1e-9) * 1.05
    st = np.stack([out, out * 0.93], 1)
    pcm = (np.clip(st, -1, 1) * 32767).astype(np.int16)
    path = f"{OUT}/ambient.wav"
    with wave.open(path, "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    return path


def build_audio():
    amb = build_ambient()
    narrs = [(f"audio/n1.mp3", 1.10), (f"audio/n2.mp3", 12.40),
             (f"audio/n3.mp3", 19.40), (f"audio/n4.mp3", 31.00)]
    inputs = ["-i", amb]
    filt, labels = [], []
    for i, (p, at) in enumerate(narrs, start=1):
        inputs += ["-i", p]
        ms = int(at * 1000)
        filt.append(f"[{i}:a]aresample={SR},adelay={ms}|{ms},volume=1.0[n{i}]")
        labels.append(f"[n{i}]")
    chain = ("[0:a]volume=0.62[amb];"
             + "".join(labels) + f"[amb]amix=inputs={len(narrs)+1}:normalize=0:dropout_transition=0[m];"
             + "[m]highpass=f=42,lowpass=f=14000,"
               "acompressor=threshold=-17dB:ratio=2.4:attack=10:release=200,"
               "loudnorm=I=-14:TP=-1.2:LRA=9[out]")
    cmd = [FF, "-y", *inputs, "-filter_complex", chain, "-map", "[out]",
           "-t", str(S.DUR), "-ar", str(SR), "-ac", "2", f"{OUT}/audio.wav"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:]); sys.exit(1)
    return f"{OUT}/audio.wav"


# ---------------------------------------------------------------- video
def _fb(i):
    return S.render_frame(i / S.FPS).tobytes()


def render():
    from multiprocessing import Pool
    cmd = [FF, "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S.W}x{S.H}",
           "-r", str(S.FPS), "-i", "-", "-i", f"{OUT}/audio.wav",
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "medium", "-crf", "21",
           "-pix_fmt", "yuv420p", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
           "-shortest", "-movflags", "+faststart",
           f"{OUT}/la_puerta_del_fondo.mp4"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE)
    done = 0
    with Pool(2) as pool:
        for b in pool.imap(_fb, range(N), chunksize=4):
            p.stdin.write(b); done += 1
            if done % 120 == 0:
                print(f"  {done}/{N} ({100*done//N}%)", flush=True)
    p.stdin.close()
    err = p.stderr.read().decode()[-1200:]
    p.wait()
    if p.returncode != 0:
        print(err); sys.exit(1)


if __name__ == "__main__":
    print("audio...")
    build_audio()
    print("video...")
    render()
    path = f"{OUT}/la_puerta_del_fondo.mp4"
    print("listo:", path, os.path.getsize(path) // 1024, "KB")
