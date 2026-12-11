#!/usr/bin/env python3
"""audio.py — Mezcla 48 kHz de suspense/terror + diálogos Marta/Lucas + SFX + ducking para Episodio 04 (120.0s)."""
import os
import subprocess
import sys
import wave
import numpy as np

SALIDA = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ctv_ep04/audio.wav'
VOICE_DIR = sys.argv[2] if len(sys.argv) > 2 else '/tmp/ctv_ep04/voice_48k'
SR = 48000
DUR = 120.0
N = int(SR * DUR)
rng = np.random.default_rng(4040)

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


def drone(dur=120.0, amp=0.18):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    # drone subterráneo (55 Hz + 57.6 Hz + subarmónico 82.4 Hz)
    s = (np.sin(2 * np.pi * 55.0 * tt) * 0.50
         + np.sin(2 * np.pi * 57.6 * tt) * 0.45
         + np.sin(2 * np.pi * 82.4 * tt) * 0.22)
    lp = rng.standard_normal(n)
    for _ in range(6):
        lp = np.convolve(lp, np.ones(90) / 90, mode='same')
    return (s + lp * 0.55) * env_ad(n, 0.6, 1.5) * amp


def radio_squelch(amp=0.26):
    n = int(0.09 * SR)
    tt = np.arange(n) / SR
    burst = rng.standard_normal(n) * np.exp(-tt * 38) * 0.65
    beep = np.sin(2 * np.pi * 1680 * tt) * env_ad(n, 0.004, 0.03) * 0.35
    return (burst + beep) * amp


def footstep(amp=0.30, pitch=125.0):
    n = int(0.22 * SR)
    tt = np.arange(n) / SR
    th = np.sin(2 * np.pi * pitch * np.exp(-tt * 15) * tt) * np.exp(-tt * 28)
    gr = rng.standard_normal(n) * np.exp(-tt * 45) * 0.45
    sig = th + gr
    # eco corto de túnel (+95ms)
    echo = np.zeros(n)
    off = int(0.095 * SR)
    echo[off:] = sig[:-off] * 0.35
    return (sig + echo) * amp


def metal_bang(amp=0.58):
    n = int(0.65 * SR)
    tt = np.arange(n) / SR
    s = (np.sin(2 * np.pi * 145 * tt) * 0.55
         + np.sin(2 * np.pi * 312 * tt) * 0.35
         + np.sin(2 * np.pi * 518 * tt) * 0.20) * np.exp(-tt * 6.5)
    hit = rng.standard_normal(n) * np.exp(-tt * 32) * 0.55
    return (s + hit) * amp


def radar_ping(amp=0.22):
    n = int(0.25 * SR)
    tt = np.arange(n) / SR
    return np.sin(2 * np.pi * 1140 * tt) * np.exp(-tt * 18) * amp


def heartbeat(amp=0.44):
    n = int(0.45 * SR)
    tt = np.arange(n) / SR
    b1 = np.sin(2 * np.pi * 52 * tt) * np.exp(-tt * 22)
    b2 = np.sin(2 * np.pi * 48 * np.maximum(0, tt - 0.16)) * np.exp(-np.maximum(0, tt - 0.16) * 24) * (tt >= 0.16)
    return (b1 + 0.8 * b2) * amp


def sting(amp=0.92):
    n = int(1.3 * SR)
    tt = np.arange(n) / SR
    sub = np.sin(2 * np.pi * (105 * np.exp(-tt * 3.2) + 42) * tt) * np.exp(-tt * 3.8)
    chord = (np.sin(2 * np.pi * 660 * tt) + np.sin(2 * np.pi * 667 * tt) + np.sin(2 * np.pi * 495 * tt)) * np.exp(-tt * 2.5) * 0.32
    hit = rng.standard_normal(n) * np.exp(-tt * 22) * 0.55
    return (sub + chord + hit) * amp


# --- cama sonora y eventos (SFX +1-2 frames tras imagen según formulas/) ---
add(bed, drone(120.0, 0.20), 0.0)

# pasos iniciales en andén
for at in np.arange(1.2, 8.2, 0.85):
    add(bed, footstep(0.22, 118), at)
for at in np.arange(18.5, 27.6, 0.76):
    add(bed, footstep(0.26, 122), at)

# pings de radar en sala de control
for at in (10.5, 12.0, 13.5, 15.0, 16.5, 32.8, 34.0, 84.0, 85.2):
    add(bed, radar_ping(0.22), at)

# carrera hacia el vagón (39.2..44.5) y en el túnel (68.0..75.0)
for at in np.arange(39.3, 44.5, 0.36):
    add(bed, footstep(0.42, 140), at)
for at in np.arange(68.1, 75.0, 0.34):
    add(bed, footstep(0.44, 145), at)

# golpes metálicos en el vagón (53..57) y reja rompiéndose (95..100)
for at in (53.2, 54.4, 55.6, 56.5):
    add(bed, metal_bang(0.55), at)
for at in (95.4, 96.8, 98.28):
    add(bed, metal_bang(0.70), at)

# latido acelerado en actos finales (86..104.8)
thb = 86.0
dhb = 0.82
while thb < 104.8:
    add(bed, heartbeat(0.42), thb)
    thb += dhb
    dhb = max(0.38, dhb * 0.95)

# silencio súbito en apagón (105.0..106.45) antes del sting en 106.55 (+1-2 frames tras 106.5)
i_blk0, i_blk1 = int(105.0 * SR), int(106.48 * SR)
bed[i_blk0:i_blk1] *= 0.12
add(bed, sting(0.95), 106.55)
add(bed, metal_bang(0.52), 111.54)

# --- mezcla de diálogos Marta (voice-01) & Lucas (voice-02, con leve filtro radio) ---
clips = [
    ('trim_d01_marta.wav', 1.00, 1.08, False),
    ('trim_d02_lucas.wav', 9.20, 1.08, True),
    ('trim_d03_marta.wav', 18.60, 1.08, False),
    ('trim_d04_lucas.wav', 27.80, 1.08, True),
    ('trim_d05_marta.wav', 45.20, 1.08, False),
    ('trim_d06_lucas.wav', 57.20, 1.08, True),
    ('trim_d07_marta.wav', 75.80, 1.08, False),
    ('trim_d08_lucas.wav', 83.80, 1.08, True),
    ('trim_d09_marta.wav', 98.50, 1.08, False),
    ('trim_d10_lucas.wav', 107.60, 1.08, True),
]

ff_exe = None
try:
    import imageio_ffmpeg
    ff_exe = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass

for fname, start_t, tempo, is_radio in clips:
    src = os.path.join(VOICE_DIR, fname)
    if not os.path.exists(src):
        continue
    use_path = src
    if ff_exe:
        tmp = os.path.join(VOICE_DIR, f'proc_{fname}')
        # highpass 55Hz (y banda radio ligera 280-4800Hz para Lucas) + atempo
        flt = f'atempo={tempo},highpass=f=260,lowpass=f=4800' if is_radio else f'atempo={tempo},highpass=f=65,lowpass=f=13500'
        subprocess.run([ff_exe, '-y', '-i', src, '-filter:a', flt, '-ar', str(SR), '-ac', '1', tmp],
                       check=True, capture_output=True)
        use_path = tmp
    with wave.open(use_path, 'rb') as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    if np.max(np.abs(pcm)) > 0:
        pcm = pcm / np.max(np.abs(pcm)) * 0.84
    if is_radio:
        add(bed, radio_squelch(0.24), max(0.0, start_t - 0.10))
    add(voice, pcm, start_t)

env_v = np.convolve(np.abs(voice), np.ones(int(0.08 * SR)) / int(0.08 * SR), mode='same')
duck = np.clip(1.0 - 1.6 * env_v, 0.28, 1.0)
mix = bed * duck + voice * 1.02

peak = np.max(np.abs(mix))
if peak > 0.94:
    mix = mix / (peak / 0.92)
fade = int(0.12 * SR)
mix[:fade] *= np.linspace(0, 1, fade)
mix[-fade:] *= np.linspace(1, 0, fade)

os.makedirs(os.path.dirname(os.path.abspath(SALIDA)), exist_ok=True)
pcm_out = (np.clip(mix, -1, 1) * 32767).astype('<i2')
with wave.open(SALIDA, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(pcm_out.tobytes())
print('audio:', SALIDA, N, 'muestras', f'{DUR}s', 'pico', float(np.max(np.abs(mix))))
