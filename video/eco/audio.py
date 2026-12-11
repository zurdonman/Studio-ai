"""Audio de EL ECO: voces (TTS) + diseno sonoro sintetizado. 120 s, -14 LUFS."""
import numpy as np, os, subprocess, wave, sys
import imageio_ffmpeg

SR = 48000
DUR = 120.0
N = int(SR * DUR)
FF = imageio_ffmpeg.get_ffmpeg_exe()

# --- guion (identico a scene.py para que el audio y la imagen no se desincronicen)
DIAG = [
    (2.00, "n1"), (30.00, "her1"), (34.20, "him1"), (46.00, "her2"),
    (52.00, "him2"), (60.00, "n2"), (72.00, "him3"), (88.00, "her3"), (97.50, "n3"),
]


def load(path):
    """mp3 -> mono float32 a 48k."""
    tmp = "/tmp/_a.wav"
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", path, "-ac", "1",
                    "-ar", str(SR), tmp], check=True)
    with wave.open(tmp) as w:
        d = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    return d


def env_ad(n, a=0.02, d=0.15):
    e = np.ones(n, np.float32)
    na, nd = int(a * SR), int(d * SR)
    if na > 0:
        e[:na] = np.linspace(0, 1, na) ** 1.5
    if nd > 0:
        e[-nd:] *= np.linspace(1, 0, nd) ** 1.5
    return e


def tt(dur):
    return np.arange(int(dur * SR), dtype=np.float32) / SR


def lowpass(x, k):
    """media movil barata = paso bajo"""
    if k <= 1:
        return x
    ker = np.ones(k, np.float32) / k
    return np.convolve(x, ker, mode="same").astype(np.float32)


def sine(f, dur, amp=1.0, detune=0.0):
    t = tt(dur)
    return (amp * np.sin(2 * np.pi * f * t + detune)).astype(np.float32)


def noise(dur, seed, amp=1.0):
    rng = np.random.default_rng(seed)
    return (amp * rng.normal(0, 1, int(dur * SR))).astype(np.float32)


def thump(f0=52, f1=28, dur=0.55, amp=0.9, seed=1):
    """golpe grave con caida de tono (pasos, puñetazos, sub-drop)"""
    t = tt(dur)
    f = f0 * (f1 / f0) ** (t / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 7.0)
    click = lowpass(noise(dur, seed), 8) * np.exp(-t * 60.0) * 0.4
    return ((body + click) * amp).astype(np.float32)


def drip(dur=0.35, f=1500.0, amp=0.25):
    t = tt(dur)
    f = f * (1 - 0.55 * t / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) * np.exp(-t * 26.0) * amp).astype(np.float32)


def creak(dur=1.6, seed=5, amp=0.3):
    n = noise(dur, seed)
    b, a = 0.0, 0.0
    # resonancia simple en 900 Hz con envolvente irregular
    out = np.zeros_like(n)
    w = 2 * np.pi * 900 / SR
    r = 0.995
    for i in range(1, len(n)):
        a = n[i] + 2 * r * np.cos(w) * a - r * r * b
        b = a
        out[i] = a
    t = tt(dur)
    mod = 0.55 + 0.45 * np.sin(2 * np.pi * 7.0 * t)
    return (out * mod * np.exp(-t * 1.2) * amp * 0.02).astype(np.float32)


def add(track, sig, at, gain=1.0, pan=0.0):
    i0 = int(at * SR)
    i1 = min(len(track), i0 + len(sig))
    if i1 <= i0:
        return
    seg = sig[:i1 - i0] * gain
    track[i0:i1, 0] += seg * (1.0 - max(0.0, pan))
    track[i0:i1, 1] += seg * (1.0 + min(0.0, pan))


def main():
    voice = np.zeros((N, 2), np.float32)
    sfx = np.zeros((N, 2), np.float32)

    # ---------------- voces
    for at, name in DIAG:
        d = load(f"audio/{name}.mp3")
        # narrador: pequeno corte de graves y presencia; personajes: sala grande
        if name.startswith("n"):
            g, rever = 1.0, 0.05
        else:
            g, rever = 1.05, 0.16
        add(voice, d * env_ad(len(d), 0.01, 0.08), at, g)
        if rever > 0:
            rev = lowpass(np.pad(d, (int(0.09 * SR), 0))[:len(d)], 64)
            add(voice, rev * rever, at + 0.09, g)

    # ---------------- ambiente: drone 41 Hz + viento (toda la pieza)
    t_all = np.arange(N, dtype=np.float32) / SR
    drone = (np.sin(2 * np.pi * 41.0 * t_all) * 0.5
             + np.sin(2 * np.pi * 61.5 * t_all + 1.1) * 0.22
             + np.sin(2 * np.pi * 82.0 * t_all + 2.3) * 0.12).astype(np.float32)
    lfo = (0.62 + 0.38 * np.sin(2 * np.pi * t_all / 19.0)).astype(np.float32)
    sfx[:, 0] += drone * lfo * 0.10
    sfx[:, 1] += drone * lfo * 0.10

    wind = lowpass(noise(DUR, 11), 220)
    wind = (wind / (np.abs(wind).max() + 1e-9)).astype(np.float32)
    wlfo = (0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * t_all / 13.0)) ** 2).astype(np.float32)
    sfx[:, 0] += wind * wlfo * 0.055
    sfx[:, 1] += wind * wlfo * 0.050

    # ---------------- 14-28 · bajar la escalera: pasos
    for i, ts in enumerate(np.arange(15.0, 27.5, 0.86)):
        add(sfx, thump(58, 30, 0.45, 0.55, seed=100 + i), ts, 1.0, pan=-0.25 + 0.5 * (i % 2))
        add(sfx, lowpass(noise(0.12, 200 + i), 40) * 0.18, ts, 1.0)

    # ---------------- 28-45 · latido lento + goteo
    for i, ts in enumerate(np.arange(29.0, 44.5, 1.55)):
        add(sfx, thump(46, 26, 0.40, 0.42, seed=300 + i), ts)
        add(sfx, thump(44, 25, 0.34, 0.26, seed=400 + i), ts + 0.30)
    for i, ts in enumerate(np.arange(31.0, 44.0, 3.1)):
        add(sfx, drip(0.4, 1400 + 90 * i, 0.16), ts, 1.0, pan=0.35)

    # ---------------- 45-58 · primer plano: latido acelerado + respiracion
    for i, ts in enumerate(np.arange(45.5, 57.8, 0.83)):
        add(sfx, thump(44, 24, 0.36, 0.46, seed=500 + i), ts)
        add(sfx, thump(42, 23, 0.30, 0.30, seed=600 + i), ts + 0.26)
    for i, ts in enumerate(np.arange(46.0, 58.0, 2.6)):
        br = lowpass(noise(0.9, 700 + i), 26)
        add(sfx, br * env_ad(len(br), 0.25, 0.35) * 0.10, ts, 1.0, pan=-0.1)

    # ---------------- 70-82 · golpes sordos al otro lado de la puerta
    for i, ts in enumerate((72.4, 73.1, 76.9)):
        add(sfx, thump(70, 34, 0.70, 0.50, seed=800 + i), ts)
        add(sfx, lowpass(noise(0.5, 850 + i), 90) * 0.16, ts)
    # zumbido del tubo fluorescente (tension)
    hum = (np.sin(2 * np.pi * 100.0 * t_all) * 0.5 + np.sin(2 * np.pi * 200.0 * t_all) * 0.2)
    seg = slice(int(70 * SR), int(82 * SR))
    sfx[seg, 0] += hum[seg] * 0.012
    sfx[seg, 1] += hum[seg] * 0.012

    # ---------------- 82-96 · riser y apagon
    # riser: ruido con paso de banda que sube (aproximado con LP decreciente)
    tt_r = np.arange(int(13.0 * SR), dtype=np.float32) / SR
    rn = noise(13.0, 900)
    rise = np.zeros_like(rn)
    chunk = 2048
    for i in range(0, len(rn) - chunk, chunk):
        prog = i / len(rn)
        k = max(2, int(120 * (1 - prog) + 4))     # cada vez mas agudo
        rise[i:i + chunk] = lowpass(rn[i:i + chunk], k)
    rise = rise / (np.abs(rise).max() + 1e-9) * (tt_r / 13.0) ** 2.2 * 0.16
    add(sfx, rise.astype(np.float32), 82.0)
    # apagon: caida de tono grave (como un transformador muriendo)
    t_down = tt(5.0)
    fdown = (92 * np.exp(-t_down * 0.75) + 22)
    ph = 2 * np.pi * np.cumsum(fdown) / SR
    down = (np.sin(ph) * np.exp(-t_down * 0.55) * 0.30).astype(np.float32)
    add(sfx, down, 86.2)
    # golpe seco al morir la luz
    add(sfx, thump(60, 30, 0.5, 0.55, seed=950), 90.6)

    # ---------------- 96 · BOOM de aparicion
    add(sfx, thump(78, 26, 1.5, 1.05, seed=1000), 95.99)
    boom_tail = lowpass(noise(3.2, 1001), 300)
    add(sfx, boom_tail * env_ad(len(boom_tail), 0.004, 2.8) * 0.20, 96.0)
    # 104.5 · se encienden los ojos
    add(sfx, sine(2093.0, 1.8, 0.10) * env_ad(int(1.8 * SR), 0.02, 1.2), 104.4)
    add(sfx, sine(3136.0, 1.4, 0.055) * env_ad(int(1.4 * SR), 0.02, 1.0), 104.5)
    add(sfx, sine(4186.0, 1.0, 0.03) * env_ad(int(1.0 * SR), 0.02, 0.8), 104.6)

    # ---------------- 109-120 · cierre: pad bajo y remate
    pad_t = tt(11.0)
    pad = (np.sin(2 * np.pi * 55.0 * pad_t) * 0.55 + np.sin(2 * np.pi * 82.5 * pad_t) * 0.3
           + np.sin(2 * np.pi * 110.0 * pad_t) * 0.16)
    pad = pad * np.minimum(1.0, pad_t / 1.2) * np.exp(-pad_t * 0.16)
    add(sfx, pad.astype(np.float32) * 0.22, 109.0)
    add(sfx, thump(48, 22, 1.2, 0.55, seed=1100), 109.0)
    # campanilla de la tarjeta A/B
    for i, ts in enumerate((110.2, 113.4)):
        add(sfx, sine(880.0, 1.2, 0.055) * env_ad(int(1.2 * SR), 0.005, 1.1), ts)

    # ---------------- mezcla
    mix = voice * 0.86 + sfx * 0.80
    # "ducking" ligero de SFX bajo la voz
    vwin = np.abs(voice[:, 0])
    k = int(0.25 * SR)
    env = np.convolve(vwin, np.ones(k, np.float32) / k, mode="same")
    duck = 1.0 - 0.35 * np.clip(env / (env.max() + 1e-9) * 4, 0, 1)
    mix[:, 0] = voice[:, 0] * 0.86 + sfx[:, 0] * 0.80 * duck
    mix[:, 1] = voice[:, 1] * 0.86 + sfx[:, 1] * 0.80 * duck
    mix = np.tanh(mix * 1.05) * 0.92
    peak = np.abs(mix).max()
    if peak > 0:
        mix *= 0.90 / peak

    out = "audio/mix_raw.wav"
    with wave.open(out, "w") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())
    print("escrito", out, f"{DUR}s  pico {peak:.3f}")


if __name__ == "__main__":
    main()
