#!/usr/bin/env python3
"""audio.py — banda sonora + SFX + mezcla de locución española para Episodio 02 (25.0s, 44100 Hz mono)."""
import os
import subprocess
import sys
import wave
import numpy as np

SALIDA = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ctv_ep02/audio.wav'
VOICE_DIR = sys.argv[2] if len(sys.argv) > 2 else '/tmp/ctv_ep02/voice_44k'
SR = 44100
DUR = 25.0
N = int(SR * DUR)
rng = np.random.default_rng(2026)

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


def thump(amp=0.9, f0=115.0, f1=34.0, dur=0.55):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-tt * 7.0)
    s += 0.45 * rng.standard_normal(n) * np.exp(-tt * 28)
    return s * amp


def rumble(dur=2.0, amp=0.4):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    lp = rng.standard_normal(n)
    for _ in range(5):
        lp = np.convolve(lp, np.ones(96) / 96, mode='same')
    return lp * env_ad(n, 0.2, 0.6) * np.exp(-tt * 1.1) * amp


def riser(dur=2.8, amp=0.45):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = 160 * (1500 / 160) ** (tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    hiss = rng.standard_normal(n)
    hp = hiss - np.concatenate(([0.0], hiss[:-1])) * 0.96
    return (np.sin(ph) * 0.65 + hp * 0.4) * (tt / dur) ** 1.7 * amp


def crack(dur=0.18, amp=0.6):
    n = int(dur * SR)
    s = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 30)
    return (s - 0.45 * np.concatenate(([0.0], s[:-1]))) * amp


def clang(dur=0.8, amp=0.35, freq=420.0):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    s = np.sin(2 * np.pi * freq * tt) * 0.55 + np.sin(2 * np.pi * freq * 1.49 * tt) * 0.3
    return s * np.exp(-tt * 4.5) * amp


def shimmer(dur=1.6, amp=0.22):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    s = np.sin(2 * np.pi * 1318 * tt) * 0.45 + np.sin(2 * np.pi * 1975 * tt) * 0.35 + np.sin(2 * np.pi * 659 * tt) * 0.45
    return s * env_ad(n, 0.15, 1.1) * amp * np.exp(-tt * 1.8)


def tick(amp=0.26):
    n = int(0.05 * SR)
    tt = np.arange(n) / SR
    return np.sin(2 * np.pi * 1180 * tt) * np.exp(-tt * 90) * amp


# --- cama sonora + SFX sincronizados con plan.json (impacto=14.2, freeze=15.7, cta=19.2) ---
add(bed, rumble(3.2, 0.34), 0.05)
add(bed, rumble(4.0, 0.24), 4.0)
add(bed, rumble(4.0, 0.28), 8.2)
add(bed, riser(2.7, 0.48), 11.5)                  # meteorito cae en llamas -> 14.2
add(bed, thump(1.0, 125, 32, 0.8), 14.2)          # IMPACTO
add(bed, rumble(2.0, 0.55), 14.2)
add(bed, clang(0.9, 0.35, 520.0), 14.23)          # rebote metálico en cúpula A
for i in range(6):
    add(bed, crack(0.15, 0.55 - i * 0.06), 14.22 + 0.04 * i)
add(bed, thump(0.65, 85, 35, 0.45), 14.85)        # colapso interior en B
add(bed, thump(0.75, 105, 42, 0.5), 15.7)         # FREEZE
add(bed, shimmer(1.6, 0.22), 15.75)
for at in np.arange(16.2, 19.0, 0.35):
    add(bed, tick(0.24), at)
add(bed, thump(0.85, 130, 44, 0.55), 19.2)        # tarjeta CTA
add(bed, shimmer(2.0, 0.22), 19.25)

# --- mezcla de locución española (time-stretched suavemente si está disponible ffmpeg) ---
clips = [
    ('trim_v1_hook.wav', 0.20, 1.12),
    ('trim_v2_compare.wav', 3.15, 1.12),
    ('trim_v3_impact.wav', 12.90, 1.15),
    ('trim_v4_freeze.wav', 15.80, 1.12),
    ('trim_v5_cta.wav', 19.45, 1.14),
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
        pcm = pcm / np.max(np.abs(pcm)) * 0.85
    add(voice, pcm, start_t)

# ducking automático suave del fondo mientras habla el narrador
env_v = np.convolve(np.abs(voice), np.ones(int(0.08 * SR)) / int(0.08 * SR), mode='same')
duck = np.clip(1.0 - 1.6 * env_v, 0.32, 1.0)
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
