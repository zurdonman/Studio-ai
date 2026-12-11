#!/usr/bin/env python3
'''audio.py - pista de sonido disenada para el episodio A/B (44100 Hz, mono, 16 bits).

La linea de tiempo sigue plan.json del episodio 01 (impacto 12.0, freeze 13.35,
CTA 16.4, duracion 24.0). Para un episodio nuevo, ajusta los instantes de esta
receta o reutiliza la estructura con otros tiempos.

Uso: python3 audio.py [salida.wav]   (por defecto /tmp/ctv_render/audio.wav)
'''
import math
import struct
import sys
import wave

import numpy as np

SALIDA = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ctv_render/audio.wav'
SR = 44100
DUR = 24.0
N = int(SR * DUR)
rng = np.random.default_rng(4242)

t = np.arange(N) / SR
mix = np.zeros(N)

def seg(a, b):
    i0, i1 = int(a * SR), min(int(b * SR), N)
    return i0, i1

def env_ad(n, att, dec):
    e = np.ones(n)
    a = max(1, int(att * SR)); d = max(1, int(dec * SR))
    e[:a] = np.linspace(0, 1, a)
    e[-d:] *= np.linspace(1, 0, d)
    return e

def add(sig, at):
    i0 = int(at * SR)
    i1 = min(i0 + len(sig), N)
    if i0 >= N: return
    mix[i0:i1] += sig[:i1 - i0]

def thump(amp=0.9, f0=110.0, f1=38.0, dur=0.5):
    n = int(dur * SR); tt = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    e = np.exp(-tt * 7.5)
    s = np.sin(ph) * e
    s += 0.4 * rng.standard_normal(n) * np.exp(-tt * 30)          # transitorio
    s += 0.25 * np.sin(2 * np.pi * 62 * tt) * np.exp(-tt * 9)
    return s * amp

def rumble(dur=1.6, amp=0.5):
    n = int(dur * SR); tt = np.arange(n) / SR
    noise = rng.standard_normal(n)
    lp = noise.copy()
    for _ in range(5):
        lp = np.convolve(lp, np.ones(96) / 96, mode='same')
    return lp * np.exp(-tt * 2.2) * amp

def crack(dur=0.14, amp=0.55, hp=0.4):
    n = int(dur * SR)
    s = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 38)
    s = s - hp * np.concatenate(([0.0], s[:-1]))
    return s * amp

def creak(dur=0.5, amp=0.30, f=340.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    wob = f * (1 + 0.06 * np.sin(2 * np.pi * 27 * tt) + 0.05 * np.sin(2 * np.pi * 61 * tt))
    ph = 2 * np.pi * np.cumsum(wob) / SR
    granos = rng.standard_normal(n) * 0.18
    return (np.sin(ph) * 0.5 + granos) * env_ad(n, 0.08, 0.2) * amp

def riser(dur=2.6, amp=0.42):
    n = int(dur * SR); tt = np.arange(n) / SR
    f = 180 * (1400 / 180) ** (tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    hiss = rng.standard_normal(n)
    hp = hiss - np.concatenate(([0.0], hiss[:-1])) * 0.96
    return (np.sin(ph) * 0.7 + hp * 0.35) * (tt / dur) ** 1.6 * amp

def shimmer(dur=1.4, amp=0.22):
    n = int(dur * SR); tt = np.arange(n) / SR
    s = np.sin(2 * np.pi * 1568 * tt) * 0.5 + np.sin(2 * np.pi * 2093 * tt) * 0.35 + np.sin(2 * np.pi * 784 * tt) * 0.4
    return s * env_ad(n, 0.15, 1.0) * amp * np.exp(-tt * 2.2)

def splash(amp=0.5):
    n = int(0.7 * SR); tt = np.arange(n) / SR
    s = rng.standard_normal(n)
    lp = s.copy()
    for _ in range(2):
        lp = np.convolve(lp, np.ones(24) / 24, mode='same')
    return (s * 0.4 + lp * 0.8) * np.exp(-tt * 6) * amp

def tick(amp=0.25):
    n = int(0.05 * SR); tt = np.arange(n) / SR
    return np.sin(2 * np.pi * 1150 * tt) * np.exp(-tt * 90) * amp

# --- linea de tiempo ---
add(rumble(2.4, 0.34), 0.05)                       # ambiente intro
for i, at in enumerate(np.arange(1.2, 11.0, 0.85)):
    add(creak(0.45, 0.20 + 0.02 * (i % 3), 300 + 40 * (i % 5)), at)
add(thump(0.55, 140, 60, 0.35), 11.0)              # la roca despega del labio
add(riser(1.0, 0.30), 11.0)                        # caida
add(thump(1.0, 120, 36, 0.7), 12.0)                # IMPACTO
add(rumble(1.8, 0.6), 12.0)
for i in range(7):
    add(crack(0.12, 0.5 - i * 0.05), 12.0 + 0.03 * i + rng.uniform(0, 0.02))
for i, at in enumerate([12.35, 12.62, 12.9]):      # crujidos post-impacto (A aguanta)
    add(creak(0.4, 0.30 - i * 0.07, 260 + 30 * i), at)
add(thump(0.5, 90, 45, 0.4), 12.59)                # golpe seco del pilon de B
add(splash(0.5), 13.1); add(splash(0.35), 13.45)   # salpicaduras B
add(thump(0.75, 100, 40, 0.5), 13.35)              # FREEZE: golpe + inverso
n = int(0.5 * SR); tt = np.arange(n) / SR
rev = (rng.standard_normal(n) * 0.3 + np.sin(2 * np.pi * 220 * (1 - tt / 0.5) * 0.5) * 0.4) * np.exp(-(0.5 - tt) * 9)
mix[int(13.35 * SR):int(13.35 * SR) + n] += rev[::-1] * 0.5
add(shimmer(1.6, 0.20), 13.5)
for at in np.arange(14.2, 16.2, 0.30):             # reloj de la decision
    add(tick(0.22), at)
add(riser(2.2, 0.30), 14.6)                        # transicion a CTA
add(thump(0.9, 130, 44, 0.6), 16.75)               # aparece la tarjeta
add(shimmer(1.8, 0.22), 16.8)
for at in (18.35, 19.45, 21.15, 21.95):            # golpes suaves de texto
    add(thump(0.35, 200, 90, 0.25), at)
add(shimmer(2.2, 0.16), 21.1)                      # brillo final
add(rumble(2.0, 0.18), 21.8)

# normalizar suave + fade global de 120 ms
mix /= max(1.0, np.max(np.abs(mix)) / 0.92)
fade = int(0.12 * SR)
mix[:fade] *= np.linspace(0, 1, fade)
mix[-fade:] *= np.linspace(1, 0, fade)

pcm = (np.clip(mix, -1, 1) * 32767).astype('<i2')
with wave.open(SALIDA, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print('audio:', SALIDA, N, 'muestras', f'{DUR}s', 'pico', float(np.max(np.abs(mix))))
