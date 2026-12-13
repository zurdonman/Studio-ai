"""
audio.py — banda sonora de LOS VEGA · ep.1

Regla que no se rompe (feedback del usuario): NUNCA un silencio sin motivo.
  · cama continua: nevera 50 Hz + armonicos, trafico lejano, aire
  · musica de sitcom: bajo caminando + escobillas
  · aplausos grabados tras los remates
  · en el sotano la nevera SE APAGA: solo queda el reloj. Ese silencio es el chiste.
Salida: audio/mix48.m4a (48 kHz, estereo, 180.00 s)
"""
import json
import subprocess
import numpy as np
import imageio_ffmpeg

SR = 48000
DUR = 180.0
FF = imageio_ffmpeg.get_ffmpeg_exe()
N = int(SR * DUR)
rng = np.random.default_rng(2024)

L = np.zeros(N, np.float32)
R = np.zeros(N, np.float32)


def add(sig, t0, gain=1.0, pan=0.0):
    """Suma una senal mono en t0 segundos con paneo -1..1."""
    i0 = int(t0 * SR)
    if i0 >= N:
        return
    n = min(len(sig), N - i0)
    if n <= 0:
        return
    gl = gain * np.sqrt(0.5 * (1.0 - pan))
    gr = gain * np.sqrt(0.5 * (1.0 + pan))
    L[i0:i0 + n] += sig[:n] * gl
    R[i0:i0 + n] += sig[:n] * gr


def env(n, a=0.01, d=0.1, s=0.7, r=0.2):
    """Envolvente ADSR simple."""
    t = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)
    e = np.ones(n, np.float32)
    na, nd, nr = int(a * n), int(d * n), int(r * n)
    if na > 0:
        e[:na] = np.linspace(0, 1, na)
    if nd > 0:
        e[na:na + nd] = np.linspace(1, s, nd)
    e[na + nd:n - nr] = s
    if nr > 0:
        e[n - nr:] = np.linspace(s, 0, nr)
    return e


def lp(x, k=24):
    """Paso bajo de 1 polo (barato y suficiente)."""
    k = int(max(1, k))
    out = np.empty_like(x)
    acc = 0.0
    ker = np.ones(k, np.float32) / k
    return np.convolve(x, ker, mode="same").astype(np.float32)


def hp(x, k=24):
    return (x - lp(x, k)).astype(np.float32)


def bp(x, lo=8, hi=40):
    return hp(lp(x, lo), hi)


# ---------------------------------------------------------------- ambiente
def room_tone(dur=DUR, level=0.035):
    n = int(dur * SR)
    w = rng.normal(0, 1, n).astype(np.float32)
    w = lp(w, 90)
    w /= max(1e-6, np.abs(w).max())
    return w * level


def fridge(dur, level=0.05):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * 50 * t) * 0.6
         + np.sin(2 * np.pi * 100.3 * t) * 0.3
         + np.sin(2 * np.pi * 150.7 * t) * 0.12)
    hum = rng.normal(0, 0.35, n)
    s = s + lp(hum, 200)
    s = s * (0.85 + 0.15 * np.sin(2 * np.pi * 0.13 * t))
    return (s * level).astype(np.float32)


def traffic(dur, level=0.02):
    n = int(dur * SR)
    w = lp(rng.normal(0, 1, n), 400)
    t = np.arange(n) / SR
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t + 1.3) * np.sin(2 * np.pi * 0.023 * t)
    return (w * mod * level).astype(np.float32)


def tick(t0, n=1, level=0.12):
    for i in range(n):
        d = int(0.06 * SR)
        s = rng.normal(0, 1, d).astype(np.float32) * np.exp(-np.linspace(0, 12, d))
        s = bp(s, 3, 40)
        add(s, t0 + i * 1.0, level, pan=0.25)


# ---------------------------------------------------------------- efectos
def applause(t0, dur=2.2, level=0.5):
    """Aplauso sintetico: muchos chasquidos de banda ancha con retardo aleatorio."""
    n = int(dur * SR)
    out = np.zeros(n, np.float32)
    for _ in range(int(dur * 220)):
        st = int(rng.uniform(0, 0.85) * dur * SR)
        d = int(rng.uniform(0.006, 0.020) * SR)
        if st + d >= n:
            continue
        c = rng.normal(0, 1, d).astype(np.float32)
        c = bp(c, 2, int(rng.uniform(6, 16)))
        c *= np.exp(-np.linspace(0, 7, d)) * rng.uniform(0.4, 1.0)
        out[st:st + d] += c
    # colchon de "multitud"
    bed = lp(rng.normal(0, 1, n), 320) * 0.25
    out = out + bed
    out *= np.clip(np.sin(np.linspace(0, np.pi, n)) ** 0.7, 0, 1)
    peak = np.abs(out).max()
    if peak > 0:
        out = out / peak
    add(out, t0, level, pan=0.0)


def riser(t0, dur=2.6, level=0.30):
    n = int(dur * SR)
    t = np.arange(n) / SR
    nz = rng.normal(0, 1, n).astype(np.float32)
    nz = hp(nz, 6)
    sweep = np.sin(2 * np.pi * (120 + 900 * (t / dur) ** 2) * t) * 0.3
    s = (nz * 0.8 + sweep) * (t / dur) ** 2.2
    add(s / max(1e-6, np.abs(s).max()), t0, level)


def boom(t0, level=0.55, f=44.0):
    d = int(1.6 * SR)
    t = np.arange(d) / SR
    s = np.sin(2 * np.pi * f * t * (1 - 0.4 * t / 1.6)) * np.exp(-t * 2.6)
    s += lp(rng.normal(0, 1, d), 120) * np.exp(-t * 9) * 0.5
    add(s * level, t0)


def door_creak(t0, level=0.25):
    d = int(1.1 * SR)
    t = np.arange(d) / SR
    f = 180 + 90 * np.sin(2 * np.pi * 1.3 * t) + 40 * rng.normal(0, 1, d)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    s *= np.exp(-t * 1.2) * (0.5 + 0.5 * np.sin(2 * np.pi * 9 * t))
    add(s.astype(np.float32) * level, t0)


def steps(t0, n=6, level=0.16, dt=0.52):
    for i in range(n):
        d = int(0.12 * SR)
        s = rng.normal(0, 1, d).astype(np.float32) * np.exp(-np.linspace(0, 16, d))
        s = bp(s, 2, 30)
        add(s * (0.8 + 0.4 * rng.random()), t0 + i * dt, level, pan=0.1 * (-1) ** i)


def clink(t0, level=0.10):
    d = int(0.5 * SR)
    t = np.arange(d) / SR
    s = (np.sin(2 * np.pi * 2100 * t) * 0.6 + np.sin(2 * np.pi * 3170 * t) * 0.4)
    s *= np.exp(-t * 12)
    add(s.astype(np.float32) * level, t0, pan=-0.3)


# ---------------------------------------------------------------- musica
def sitcom_bed(t0, dur, level=0.10):
    """Bajo caminando + escobillas. 104 bpm. Alegre, barato y reconocible."""
    bpm = 104.0
    beat = 60.0 / bpm
    n_bars = int(dur / (beat * 4))
    # A - F - C - G
    roots = [110.0, 87.31, 130.81, 98.0]
    for b in range(n_bars):
        base = t0 + b * beat * 4
        r = roots[b % 4]
        for k in range(4):
            f = r * (1.0 if k % 2 == 0 else 1.5)
            d = int(beat * 0.85 * SR)
            t = np.arange(d) / SR
            s = np.sin(2 * np.pi * f * t) * np.exp(-t * 3.2)
            s += np.sin(2 * np.pi * f * 2 * t) * 0.25 * np.exp(-t * 5)
            add(s.astype(np.float32) * 0.5, base + k * beat, level, pan=-0.15)
            # escobilla en cada tiempo
            dd = int(0.10 * SR)
            nz = rng.normal(0, 1, dd).astype(np.float32) * np.exp(-np.linspace(0, 9, dd))
            add(bp(nz, 3, 22) * 0.6, base + k * beat, level * 0.8, pan=0.35)


def drone(t0, dur, level=0.13):
    """Sotano: dos senos desafinados + aire grave."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * 41.0 * t) + 0.8 * np.sin(2 * np.pi * 41.7 * t)
         + 0.4 * np.sin(2 * np.pi * 82.3 * t))
    s += lp(rng.normal(0, 1, n), 700) * 0.35
    s *= np.clip(np.linspace(0, 1, n) * 2.2, 0, 1)
    add((s * level).astype(np.float32), t0)


# ---------------------------------------------------------------- voces
def load_mp3(path, pitch=1.0):
    raw = subprocess.run([FF, "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(SR), "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.float32).copy()
    if pitch != 1.0:
        # remuestreo: sube tono y acorta. Un niño habla rapido: vale.
        idx = np.arange(0, len(a), pitch)
        i0 = np.floor(idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, len(a) - 1)
        fr = (idx - i0).astype(np.float32)
        a = a[i0] * (1 - fr) + a[i1] * fr
    return a


def filt_radio(a, kind="radio"):
    if kind == "radio":            # telefonia / TV
        a = hp(a, 40)
        a = lp(a, 6)
        a = np.convolve(a, np.ones(3, np.float32) / 3, mode="same")
    elif kind == "narrador":       # calidez de documental
        a = lp(a, 3)
        a = hp(a, 90)
    elif kind == "sotano":         # en el sotano todo suena hueco
        a = lp(a, 12)
        a = np.convolve(a, np.ones(6, np.float32) / 6, mode="same")
    return a.astype(np.float32)


def place(path, segs, t0, gain=1.0, pan=0.0, pitch=1.0, kind=None, name=""):
    a = load_mp3(path, pitch)
    total = len(a) / SR
    for (s0, dur) in segs:
        s0p, durp = s0 / pitch, dur / pitch
        i0 = int(s0p * SR)
        n = int(durp * SR)
        chunk = a[i0:i0 + n]
        if len(chunk) < 8:
            continue
        e = np.ones(len(chunk), np.float32)
        na = min(int(0.012 * SR), len(chunk) // 3)
        nr = min(int(0.05 * SR), len(chunk) // 2)
        e[:na] = np.linspace(0, 1, na)
        e[-nr:] = np.linspace(1, 0, nr)
        chunk = chunk * e
        if kind:
            chunk = filt_radio(chunk, kind)
        add(chunk, t0 + s0p, gain, pan)
    return total


def reverb(sig, ms=90, mix=0.22):
    d = int(ms / 1000 * SR)
    ir = rng.normal(0, 1, d).astype(np.float32) * np.exp(-np.linspace(0, 6, d))
    wet = np.convolve(sig, ir / max(1e-6, np.abs(ir).max()), mode="same")
    return (sig * (1 - mix) + wet * mix).astype(np.float32)


# ================================================================= PLAN
SEGS = json.load(open("audio/segs.json"))

# --- cama continua (la nevera se apaga a los 132 s: el sotano es el silencio)
def bed():
    n1 = int(132 * SR)
    rt = room_tone(132, 0.030)
    fr = fridge(132, 0.045)
    tr = traffic(132, 0.016)
    L[:n1] += rt + fr + tr
    R[:n1] += rt * 0.95 + fr * 1.02 + tr * 1.1
    # sotano: aire hueco, sin nevera
    rt2 = room_tone(DUR - 132, 0.020)
    i0 = n1
    L[i0:] += rt2
    R[i0:] += rt2 * 0.9


bed()

# --- musica
sitcom_bed(29.0, 100.0, 0.085)
drone(129.0, 50.0, 0.12)

# --- NARRADOR (0-30 s): documental
place("audio/narrador.mp3", SEGS["narrador"], 0.4, 0.95, kind="narrador")

# --- LORE: ambiente de casa, pasos, llaves
steps(3.0, 5, 0.10, 0.55)
clink(9.0, 0.08)
door_creak(16.5, 0.12)

# --- ACTO 1: cena (30-70)
place("audio/ivan.mp3", SEGS["ivan"], 30.6, 0.95, pan=-0.2, kind="sala")
place("audio/marta.mp3", SEGS["marta"][:5], 40.0, 1.0, pan=0.25, kind="sala")
applause(46.2, 1.9, 0.30)                       # remate del pan
place("audio/marta.mp3", SEGS["marta"][5:9], 50.5, 1.0, pan=0.25, kind="sala")
applause(56.8, 1.7, 0.26)
place("audio/nico.mp3", SEGS["nico"][:2], 60.0, 0.9, pan=-0.35, pitch=1.18, kind="sala")

# --- ACTO 2: Lucía ve al hombre (70-95)
place("audio/lucia.mp3", SEGS["lucia"][:4], 70.5, 1.0, pan=0.3, kind="sala")
applause(78.0, 1.6, 0.22)
place("audio/marta.mp3", SEGS["marta"][9:13], 82.0, 1.0, pan=0.2, kind="sala")
riser(88.0, 2.4, 0.16)
boom(90.6, 0.30, 52.0)

# --- ACTO 3: el telediario (95-125)
place("audio/tv.mp3", SEGS["tv"], 96.0, 1.05, pan=0.0, kind="radio")
applause(103.0, 1.4, 0.14)      # risa nerviosa
place("audio/nico.mp3", SEGS["nico"][2:], 106.0, 1.0, pan=-0.3, pitch=1.18, kind="sala")
riser(112.5, 3.0, 0.26)
boom(115.4, 0.55, 40.0)
place("audio/ivan.mp3", SEGS["ivan"][:2], 117.0, 0.9, pan=-0.15, kind="sala")

# --- ACTO 4: al sotano (125-165)
door_creak(126.5, 0.30)
steps(128.5, 8, 0.15, 0.55)
place("audio/marta.mp3", SEGS["marta"][13:], 138.0, 1.0, pan=0.15, kind="sotano")
for i in range(26):
    tick(132.0 + i, 1, 0.10)                       # el reloj: unico sonido
place("audio/lucia.mp3", SEGS["lucia"][4:], 148.0, 0.95, pan=0.3, kind="sotano")
boom(157.0, 0.45, 36.0)
riser(160.0, 3.4, 0.30)
boom(164.0, 0.60, 33.0)
door_creak(166.0, 0.34)

# --- CIERRE (168-180): solo el drone y el reloj
drone(168.5, 11.0, 0.10)

# ---------------------------------------------------------------- mezcla
mix = np.stack([L, R], 1)
# ducking suave del ambiente bajo la voz ya esta implicito; compresor de picos
peak = np.abs(mix).max()
if peak > 0:
    mix = mix / peak * 0.90
# reverb ligera global para que todo suene en el mismo sitio
mono = mix.mean(1)
wet = reverb(mono, 70, 0.10)
mix = mix * 0.94 + wet[:, None] * 0.06
mix = np.clip(mix, -1, 1)
pcm = (mix * 32767).astype(np.int16)
import wave
with wave.open("audio/mix_raw.wav", "w") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("audio/mix_raw.wav", f"{len(pcm)/SR:.2f}s pico {np.abs(mix).max():.3f}")
