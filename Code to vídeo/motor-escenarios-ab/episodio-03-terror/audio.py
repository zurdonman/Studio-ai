#!/usr/bin/env python3
"""audio.py — atmósfera de terror/suspense + SFX + locución española para Episodio 03 (28.0s)."""
import os
import subprocess
import sys
import wave
import numpy as np

SALIDA = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ctv_ep03/audio.wav'
VOICE_DIR = sys.argv[2] if len(sys.argv) > 2 else '/tmp/ctv_ep03/voice_44k'
SR = 44100
DUR = 28.0
N = int(SR * DUR)
rng = np.random.default_rng(404)

bed = np.zeros(N, dtype=np.float64)
voice = np.zeros(N, dtype=np.float64)


def env_ad(n, att, dec):
    e = np.ones(n)
    a = max(1, min(n, int(att * SR)))
    d = max(1, min(n, int(dec * SR)))
    e[:a] = np.linspace(0, 1, a)
    e[-d:] *= np.linspace(1, 0, d)
    return e


def add(dst, sig, at):
    i0 = int(at * SR)
    i1 = min(i0 + len(sig), N)
    if i0 < N and i1 > i0:
        dst[i0:i1] += sig[:i1 - i0]


def drone(dur=28.0, amp=0.22):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    # acorde disonante grave (55 Hz + 58.5 Hz batimento + 110 Hz)
    s = (np.sin(2 * np.pi * 55.0 * tt) * 0.5
         + np.sin(2 * np.pi * 58.2 * tt) * 0.45
         + np.sin(2 * np.pi * 82.4 * tt) * 0.25)
    # ruido filtrado muy grave
    lp = rng.standard_normal(n)
    for _ in range(6):
        lp = np.convolve(lp, np.ones(80) / 80, mode='same')
    return (s + lp * 0.6) * env_ad(n, 0.5, 1.0) * amp


def footstep(amp=0.32, pitch=120.0):
    n = int(0.18 * SR)
    tt = np.arange(n) / SR
    th = np.sin(2 * np.pi * pitch * np.exp(-tt * 14) * tt) * np.exp(-tt * 28)
    gr = rng.standard_normal(n) * np.exp(-tt * 42) * 0.45
    return (th + gr) * amp


def heartbeat(amp=0.48):
    n = int(0.45 * SR)
    tt = np.arange(n) / SR
    b1 = np.sin(2 * np.pi * 52 * tt) * np.exp(-tt * 22)
    b2 = np.sin(2 * np.pi * 48 * np.maximum(0, tt - 0.16)) * np.exp(-np.maximum(0, tt - 0.16) * 24) * (tt >= 0.16)
    return (b1 + 0.8 * b2) * amp


def buzz_click(dur=0.4, amp=0.36):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    buzz = (np.sin(2 * np.pi * 100 * tt) + 0.5 * np.sin(2 * np.pi * 300 * tt)) * env_ad(n, 0.02, 0.08) * 0.4
    clk = rng.standard_normal(int(0.025 * SR)) * np.exp(-np.arange(int(0.025 * SR)) / SR * 120)
    buzz[:len(clk)] += clk * 1.4
    return buzz * amp


def screech_riser(dur=3.5, amp=0.45):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = 220 * (1650 / 220) ** (tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    metallic = np.sin(ph) * 0.6 + np.sin(ph * 1.414) * 0.35
    hiss = rng.standard_normal(n) * 0.35
    return (metallic + hiss) * (tt / dur) ** 1.8 * amp


def sting(amp=0.95):
    n = int(1.1 * SR)
    tt = np.arange(n) / SR
    sub = np.sin(2 * np.pi * (110 * np.exp(-tt * 3) + 34) * tt) * np.exp(-tt * 4.2)
    dissonance = (np.sin(2 * np.pi * 680 * tt) + np.sin(2 * np.pi * 725 * tt) + np.sin(2 * np.pi * 1020 * tt)) * np.exp(-tt * 2.8) * 0.35
    hit = rng.standard_normal(n) * np.exp(-tt * 24) * 0.6
    return (sub + dissonance + hit) * amp


def tick(amp=0.28):
    n = int(0.05 * SR)
    tt = np.arange(n) / SR
    return np.sin(2 * np.pi * 1120 * tt) * np.exp(-tt * 85) * amp


# --- cama sonora + eventos de terror ---
add(bed, drone(28.0, 0.24), 0.0)
for at in np.arange(0.6, 5.8, 0.82):
    add(bed, footstep(0.28, 115), at)

# apagones y zumbidos
for at in (5.4, 8.2, 8.6, 9.8, 10.2, 14.9, 19.45):
    add(bed, buzz_click(0.35, 0.42), at)

# latido acelerando desde 7s hasta 19.5s
t_hb = 7.0
dt_hb = 0.85
while t_hb < 19.4:
    add(bed, heartbeat(0.42 + 0.22 * (t_hb - 7.0) / 12.4), t_hb)
    t_hb += dt_hb
    dt_hb = max(0.36, dt_hb * 0.94)

# pasos rápidos en el apagón final + susto en 19.85
for at in (19.48, 19.60, 19.72):
    add(bed, footstep(0.55, 145), at)
add(bed, screech_riser(2.8, 0.44), 17.05)
add(bed, sting(0.95), 19.85)

# reloj de supervivencia en freeze + transición CTA
for at in np.arange(20.6, 22.7, 0.35):
    add(bed, tick(0.26), at)
add(bed, sting(0.55), 22.8)

# --- mezcla de locución española ---
clips = [
    ('trim_v1_hook.wav', 0.20, 1.18),
    ('trim_v2_lights.wav', 6.60, 1.15),
    ('trim_v3_doors.wav', 11.95, 1.18),
    ('trim_v4_cliff.wav', 20.00, 1.18),
]

ff_exe = None
try:
    import imageio_ffmpeg
    ff_exe = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass

for fname, start_t, tempo in clips:
    src = os.path.join(VOICE_DIR, fname)
    if not os.path.exists(src):
        continue
    use_path = src
    if ff_exe and abs(tempo - 1.0) > 0.01:
        tmp = os.path.join(VOICE_DIR, f'fast_{fname}')
        subprocess.run([ff_exe, '-y', '-i', src, '-filter:a', f'atempo={tempo}', '-ar', str(SR), '-ac', '1', tmp],
                       check=True, capture_output=True)
        use_path = tmp
    with wave.open(use_path, 'rb') as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    if np.max(np.abs(pcm)) > 0:
        pcm = pcm / np.max(np.abs(pcm)) * 0.86
    add(voice, pcm, start_t)

env_v = np.convolve(np.abs(voice), np.ones(int(0.08 * SR)) / int(0.08 * SR), mode='same')
duck = np.clip(1.0 - 1.65 * env_v, 0.30, 1.0)
mix = bed * duck + voice * 1.05

peak = np.max(np.abs(mix))
if peak > 0.94:
    mix = mix / (peak / 0.92)
fade = int(0.10 * SR)
mix[:fade] *= np.linspace(0, 1, fade)
mix[-fade:] *= np.linspace(1, 0, fade)

os.makedirs(os.path.dirname(os.path.abspath(SALIDA)), exist_ok=True)
pcm_out = (np.clip(mix, -1, 1) * 32767).astype('<i2')
with wave.open(SALIDA, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(pcm_out.tobytes())
print('audio:', SALIDA, N, 'muestras', f'{DUR}s', 'pico', float(np.max(np.abs(mix))))
