"""
Audio de NIVEL -2 (180 s). Regla dura: NUNCA un hueco sin sonido.
Capas: voz (5 personajes) + ambiente (sodio 100 Hz + aire) + motor del coche
+ pasos + golpes metálicos + riser + sub-drops. Todo sintetizado en numpy.
"""
import numpy as np, subprocess, wave, os
import imageio_ffmpeg

SR = 48000
DUR = 180.0
N = int(SR * DUR)
FF = imageio_ffmpeg.get_ffmpeg_exe()

# (t, clip, ganancia, pan)  — guion cerrado, 43 s de voz en 180 s
VOZ = [
    (1.2,  "l01", 1.00, -0.10),   # Lucía: "Solo he bajado cinco minutos"
    (5.0,  "g01", 0.85,  0.35),   # GPS: ha llegado a su destino
    (9.4,  "r01", 0.95,  0.25),   # Vigilante radio
    (16.6, "l02", 1.00, -0.10),   # Lucía: mi coche no está
    (24.2, "r02", 0.95,  0.25),   # Vigilante: no existe esa planta
    (31.0, "n01", 0.90, -0.20),   # Nuria: ¿Lucía, me oyes?
    (37.4, "l03", 1.05, -0.10),   # Lucía: Nuria, desapareciste
    (41.4, "n02", 0.85, -0.25),   # Nuria: siempre he estado abajo
    (47.2, "r03", 0.95,  0.30),   # Vigilante: no mire atrás
    (54.0, "l04", 1.00, -0.10),   # Lucía: he girado tres veces
    (62.0, "g01", 0.80,  0.35),   # GPS otra vez: mismo mensaje (inquietante)
    (69.0, "l01", 0.90, -0.10),   # Lucía repite su primera frase
    (78.0, "l03", 0.95, -0.10),   # repetición como eco del pasillo
    (112.0, "n02", 0.80, -0.30),  # "siempre he estado abajo"
    (150.0, "r03", 0.90,  0.25),  # "no mire atrás" (cierre)
]


def load(path):
    tmp = "/tmp/_v.wav"
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", path, "-ac", "1",
                    "-ar", str(SR), tmp], check=True)
    with wave.open(tmp) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def tt(d):
    return np.arange(int(d * SR), dtype=np.float32) / SR


def env_ad(n, a=0.02, d=0.12):
    e = np.ones(n, np.float32)
    na, nd = int(a * SR), int(d * SR)
    if na:
        e[:na] = np.linspace(0, 1, na) ** 1.5
    if nd:
        e[-nd:] *= np.linspace(1, 0, nd) ** 1.5
    return e


def lowpass(x, k):
    if k <= 1:
        return x
    return np.convolve(x, np.ones(k, np.float32) / k, mode="same").astype(np.float32)


def noise(d, seed, amp=1.0):
    return (amp * np.random.default_rng(seed).normal(0, 1, int(d * SR))).astype(np.float32)


def thump(f0=58, f1=28, d=0.5, amp=0.8, seed=1):
    t = tt(d)
    f = f0 * (f1 / f0) ** (t / d)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return ((np.sin(ph) * np.exp(-t * 7) + lowpass(noise(d, seed), 8) * np.exp(-t * 70) * 0.35) * amp).astype(np.float32)


def add(tr, sig, at, g=1.0, pan=0.0):
    i0 = int(at * SR)
    i1 = min(len(tr), i0 + len(sig))
    if i1 <= i0:
        return
    s = sig[:i1 - i0] * g
    tr[i0:i1, 0] += s * (1 - max(0.0, pan))
    tr[i0:i1, 1] += s * (1 + min(0.0, pan))


def main():
    voz = np.zeros((N, 2), np.float32)
    fx = np.zeros((N, 2), np.float32)
    t_all = np.arange(N, dtype=np.float32) / SR

    # ---------- voz
    for at, name, g, pan in VOZ:
        d = load(f"audio/{name}.mp3")
        add(voz, d * env_ad(len(d)), at, g, pan)
        # eco del parking (colas)
        rev = lowpass(np.pad(d, (int(0.11 * SR), 0))[:len(d)], 90)
        add(voz, rev * 0.20, at + 0.11, g, -pan)

    # ---------- cama continua: aire + zumbido de fluorescente (100 Hz)
    air = lowpass(noise(DUR, 21), 260)
    air /= (np.abs(air).max() + 1e-9)
    air *= (0.30 + 0.70 * (0.5 + 0.5 * np.sin(2 * np.pi * t_all / 11.0)) ** 2) * 0.055
    fx[:, 0] += air; fx[:, 1] += air
    hum = (np.sin(2 * np.pi * 100.0 * t_all) * 0.5 + np.sin(2 * np.pi * 200.0 * t_all) * 0.22
           + np.sin(2 * np.pi * 300.0 * t_all) * 0.08)
    fx[:, 0] += hum * 0.013; fx[:, 1] += hum * 0.013
    # sub grave de fondo (tension permanente)
    sub = np.sin(2 * np.pi * 33.0 * t_all) * (0.55 + 0.45 * np.sin(2 * np.pi * t_all / 17.0))
    fx[:, 0] += sub * 0.030; fx[:, 1] += sub * 0.030

    # ---------- motor del coche (planos cockpit): rpm que sube y baja
    def engine(t0, dur, rpm=1.0):
        t = tt(dur)
        f = (46 + 22 * rpm) * (1 + 0.06 * np.sin(2 * np.pi * 0.7 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        body = np.sin(ph) * 0.5 + np.sin(2 * ph) * 0.25 + np.sin(3 * ph) * 0.12
        rum = lowpass(noise(dur, 33), 12) * 0.5
        e = np.minimum(1, t / 0.5) * np.exp(-t * 0.15)
        return ((body + rum) * e * 0.22).astype(np.float32)
    for t0 in (0.0, 17.8, 35.4, 60.6, 89.4, 118.2, 136.2, 161.4):
        add(fx, engine(t0, 3.6, 1.0), t0)
    # arranque del motor al final (el suyo, detras)
    add(fx, engine(168.6, 6.0, 1.5), 168.6)

    # ---------- pasos de Lucía (corre y camina) en planos de pasillo
    for t0, dur, dt in [(3.6, 3.2, 0.44), (31.8, 3.6, 0.40), (57.0, 3.6, 0.38),
                        (100.2, 3.6, 0.36), (129.0, 3.6, 0.34), (157.8, 3.6, 0.33)]:
        i = 0
        t = t0
        while t < t0 + dur:
            add(fx, thump(64, 30, 0.30, 0.32, seed=int(t * 10)), t, 1.0, -0.1 + 0.2 * (i % 2))
            t += dt; i += 1

    # ---------- golpes metalicos (el coche de enfrente)
    for t0 in (44.0, 44.6, 45.4, 96.8, 97.4, 148.0):
        add(fx, thump(120, 50, 0.6, 0.45, seed=int(t0)), t0)
        add(fx, lowpass(noise(0.4, int(t0)), 60) * 0.12, t0)

    # ---------- riser hacia cada aparicion (para que no haya silencio antes)
    def riser(t0, dur=2.6, amp=0.16):
        rn = noise(dur, int(t0))
        out = np.zeros_like(rn)
        chunk = 2048
        for i in range(0, len(rn) - chunk, chunk):
            prog = i / len(rn)
            out[i:i + chunk] = lowpass(rn[i:i + chunk], max(2, int(150 * (1 - prog) + 4)))
        out = out / (np.abs(out).max() + 1e-9) * (tt(dur) / dur) ** 2.2 * amp
        add(fx, out.astype(np.float32), t0)
    for t0 in (11.4, 44.4, 92.0, 140.0, 163.0):
        riser(t0)

    # ---------- sub-drop en cada aparicion de la entidad
    for t0 in (14.0, 46.2, 143.4):
        add(fx, thump(90, 24, 1.6, 0.95, seed=int(t0)), t0)
        tail = lowpass(noise(3.0, int(t0) + 1), 300) * env_ad(int(3 * SR), 0.004, 2.8) * 0.18
        add(fx, tail, t0)

    # ---------- pantalla de cine: zumbido electrico y chispazos
    for t0 in (132.6, 154.2, 172.2):
        seg = slice(int(t0 * SR), int((t0 + 3.6) * SR))
        fx[seg, 0] += np.sin(2 * np.pi * 60.0 * t_all[seg]) * 0.05
        fx[seg, 1] += np.sin(2 * np.pi * 60.0 * t_all[seg]) * 0.05
        for k in range(4):
            add(fx, lowpass(noise(0.08, int(t0 * 10) + k), 30) * 0.20, t0 + 0.6 + k * 0.8)

    # ---------- cierre: pad y campanilla de la tarjeta
    pad_t = tt(6.0)
    pad = (np.sin(2 * np.pi * 49.0 * pad_t) * 0.55 + np.sin(2 * np.pi * 73.5 * pad_t) * 0.3)
    pad *= np.minimum(1, pad_t / 1.2) * np.exp(-pad_t * 0.35)
    add(fx, pad.astype(np.float32) * 0.22, 174.2)
    for t0 in (175.2, 177.4):
        add(fx, (np.sin(2 * np.pi * 880.0 * tt(1.2)) * env_ad(int(1.2 * SR), 0.005, 1.1) * 0.05).astype(np.float32), t0)

    # ---------- mezcla con ducking medido de la voz
    vwin = np.abs(voz[:, 0])
    k = int(0.25 * SR)
    e = np.convolve(vwin, np.ones(k, np.float32) / k, mode="same")
    duck = 1.0 - 0.40 * np.clip(e / (e.max() + 1e-9) * 4, 0, 1)
    mix = np.zeros((N, 2), np.float32)
    mix[:, 0] = voz[:, 0] * 0.90 + fx[:, 0] * 0.85 * duck
    mix[:, 1] = voz[:, 1] * 0.90 + fx[:, 1] * 0.85 * duck
    mix = np.tanh(mix * 1.05) * 0.92
    pico = np.abs(mix).max()
    mix *= 0.90 / max(pico, 1e-9)
    with wave.open("audio/mix_raw.wav", "w") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())
    print(f"escrito audio/mix_raw.wav {DUR}s pico {pico:.3f}")


if __name__ == "__main__":
    main()
