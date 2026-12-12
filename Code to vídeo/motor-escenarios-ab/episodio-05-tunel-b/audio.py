#!/usr/bin/env python3
"""Banda sonora + dialogos 2 voces (48 kHz) para Ep. 05: LA ESTACION CERO - EP. 2: EL TUNEL B."""
import os
import sys
import wave
import subprocess
import numpy as np
import imageio_ffmpeg

SR = 48000
DUR = 65.0
N = int(SR * DUR)

# Timeline exacto medido tras recorte 48 kHz + atempo=1.06
DIALOGUES = [
    ("d01_marta.wav", 0.70, "marta", 5.832),
    ("d02_lucas.wav", 7.20, "lucas", 6.074),
    ("d03_marta.wav", 14.00, "marta", 6.365),
    ("d04_lucas.wav", 21.10, "lucas", 6.608),
    ("d05_marta.wav", 28.50, "marta", 6.568),
    ("d06_lucas.wav", 35.80, "lucas", 6.548),
    ("d07_marta.wav", 43.10, "marta", 6.341),
    ("d08_lucas.wav", 52.00, "lucas", 8.175),
]


def load_wav_f32(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR
        assert w.getnchannels() == 1
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float64) / 32768.0


def lowpass(x, alpha):
    y = np.empty_like(x)
    s = 0.0
    for i in range(len(x)):
        s += alpha * (x[i] - s)
        y[i] = s
    return y


def radio_filter(wav_in, wav_out, ffmpeg_exe):
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-i", wav_in, "-ar", str(SR), "-ac", "1",
            "-af", "highpass=f=270,lowpass=f=4600,acompressor=threshold=-16dB:ratio=3:attack=5:release=60",
            wav_out,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )


def add_at(buf, sig, t0, gain=1.0):
    i0 = int(t0 * SR)
    if i0 >= len(buf) or i0 + len(sig) <= 0:
        return
    a = max(0, i0)
    b = min(len(buf), i0 + len(sig))
    buf[a:b] += sig[a - i0 : b - i0] * gain


def squelch(rng):
    dur = 0.09
    t = np.arange(int(SR * dur)) / SR
    return (rng.uniform(-1, 1, len(t)) * 0.25 + np.sin(2 * np.pi * 1720 * t) * 0.14) * np.exp(-t * 36)


def turbine_hum(t):
    # Extractor frenando de 0 a 5.5 s y parando en seco
    freq = np.where(t < 5.2, 68.0 - 46.0 * (t / 5.2) ** 1.3, 0.0)
    phase = np.cumsum(2 * np.pi * freq / SR)
    env = np.where(t < 5.3, np.clip(1.0 - (t - 4.5) / 0.8, 0.0, 1.0), 0.0)
    return (np.sin(phase) * 0.55 + np.sin(2 * phase) * 0.25) * env * 0.22


def footstep(rng):
    t = np.arange(int(SR * 0.18)) / SR
    thud = np.sin(2 * np.pi * 84 * np.exp(-t * 16) * t) * np.exp(-t * 28)
    gravel = lowpass(rng.uniform(-1, 1, len(t)), 0.18) * np.exp(-t * 32)
    return thud * 0.52 + gravel * 0.34


def metal_clank(rng, pitch=185.0):
    t = np.arange(int(SR * 0.55)) / SR
    sig = (
        np.sin(2 * np.pi * pitch * t) * np.exp(-t * 7.5)
        + np.sin(2 * np.pi * (pitch * 1.54) * t) * 0.65 * np.exp(-t * 10)
        + np.sin(2 * np.pi * (pitch * 2.38) * t) * 0.45 * np.exp(-t * 14)
        + rng.uniform(-1, 1, len(t)) * 0.22 * np.exp(-t * 24)
    )
    return sig


def wheel_creak(rng):
    t = np.arange(int(SR * 2.2)) / SR
    f = 240 + 85 * np.sin(2 * np.pi * 1.6 * t)
    ph = np.cumsum(2 * np.pi * f / SR)
    return (np.sin(ph) * 0.4 + np.sin(2.1 * ph) * 0.2) * np.sin(np.pi * t / 2.2) * 0.22


def cart_rumble(rng):
    t = np.arange(int(SR * 7.0)) / SR
    noise = lowpass(rng.uniform(-1, 1, len(t)), 0.08)
    clack = np.zeros_like(t)
    for tc in [1.2, 2.5, 3.8, 5.1]:
        i0 = int(tc * SR)
        if i0 + 800 < len(t):
            clack[i0 : i0 + 800] += np.sin(2 * np.pi * 140 * t[:800]) * np.exp(-t[:800] * 30) * 0.5
    env = np.sin(np.pi * t / 7.0) ** 0.7
    return (noise * 0.45 + np.sin(2 * np.pi * 46 * t) * 0.28 + clack) * env * 0.30


def main(out_wav):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    rng = np.random.default_rng(5050)
    t = np.arange(N) / SR

    bed = np.zeros(N, dtype=np.float64)

    # Drone subterraneo grave (52 Hz + 54.6 Hz batimento)
    drone = (np.sin(2 * np.pi * 52.0 * t) + 0.72 * np.sin(2 * np.pi * 54.6 * t)) * 0.095
    sub_rumble = lowpass(rng.uniform(-1, 1, N), 0.045) * 0.16
    bed += drone + sub_rumble

    # Extractor gigante deteniendose al inicio
    bed += turbine_hum(t)

    # Vagoneta acercandose por las vias (13.0 - 20.0 s)
    add_at(bed, cart_rumble(rng), 13.0, 0.95)

    # Pasos de Marta con eco del tunel (1.0..12.0 y carrera 42.5..49.5)
    for ts in [1.2, 2.1, 3.0, 6.2, 7.0, 27.6, 28.4, 34.9, 35.6]:
        st = footstep(rng)
        add_at(bed, st, ts, 0.25)
        add_at(bed, st, ts + 0.17, 0.08)
    for idx, ts in enumerate(np.arange(42.6, 49.4, 0.40)):
        st = footstep(rng)
        add_at(bed, st, ts, 0.34 if idx % 2 == 0 else 0.26)
        add_at(bed, st, ts + 0.14, 0.10)

    # Chispazos / glitch CAM 02 IR (23.5, 29.5, 33.8)
    for ts in [23.5, 29.5, 33.8]:
        tb = np.arange(int(SR * 0.14)) / SR
        zap = (rng.uniform(-1, 1, len(tb)) * 0.38 + np.sin(2 * np.pi * 190 * tb) * 0.28) * np.exp(-tb * 24)
        add_at(bed, zap, ts, 0.55)

    # Volante rojo girando + hojas metalicas abriendose (36.5..44.0)
    add_at(bed, wheel_creak(rng), 36.2, 0.90)
    add_at(bed, metal_clank(rng, 165.0), 39.2, 0.50)
    add_at(bed, metal_clank(rng, 210.0), 42.2, 0.45)

    # Riser tenso hacia el climax (45.0..49.7)
    mask_riser = (t >= 45.0) & (t < 49.7)
    tr = (t[mask_riser] - 45.0) / 4.7
    f_riser = 90 + 440 * (tr ** 2)
    bed[mask_riser] += np.sin(np.cumsum(2 * np.pi * f_riser / SR)) * (tr ** 1.6) * 0.26

    # Latido acelerando (36.0..49.7)
    hb_t = 36.0
    dt_hb = 0.72
    while hb_t < 49.6:
        tb = np.arange(int(SR * 0.13)) / SR
        beat = np.sin(2 * np.pi * 54 * np.exp(-tb * 9) * tb) * np.exp(-tb * 18) * 0.36
        add_at(bed, beat, hb_t, 1.0)
        add_at(bed, beat, hb_t + 0.14, 0.60)
        hb_t += dt_hb
        dt_hb = max(0.34, dt_hb * 0.93)

    # Silencio subita (49.70..51.50 s)
    sil_mask = (t >= 49.70) & (t < 51.50)
    bed[sil_mask] *= 0.10

    # Golpe + Sting disonante (51.50 s)
    ts = np.arange(int(SR * 1.9)) / SR
    sting = (
        np.sin(2 * np.pi * 55 * ts) * 0.55
        + np.sin(2 * np.pi * 233 * ts) * 0.38
        + np.sin(2 * np.pi * 495 * ts) * 0.30
        + np.sin(2 * np.pi * 660 * ts) * 0.25
        + np.sin(2 * np.pi * 668 * ts) * 0.25
        + lowpass(rng.uniform(-1, 1, len(ts)), 0.24) * 0.55 * np.exp(-ts * 8)
    ) * np.exp(-ts * 1.7)
    add_at(bed, sting, 51.50, 0.92)
    add_at(bed, metal_clank(rng, 130.0), 51.50, 0.70)

    # Pulso A/B en el freeze (56.0..65.0)
    for k in range(18):
        tk = 56.0 + k * 0.50
        if tk >= DUR - 0.15:
            break
        tc = np.arange(int(SR * 0.06)) / SR
        tick = np.sin(2 * np.pi * (920 if k % 2 == 0 else 720) * tc) * np.exp(-tc * 45) * 0.20
        add_at(bed, tick, tk, 1.0)

    # Dialogos + ducking automatico
    voice_track = np.zeros(N, dtype=np.float64)
    duck = np.ones(N, dtype=np.float64)
    os.makedirs("/tmp/ep05/voice_radio", exist_ok=True)
    for fname, t0, who, dur in DIALOGUES:
        raw_p = "/tmp/ep05/voice_48k/trim_" + fname
        if who == "lucas":
            rad_p = "/tmp/ep05/voice_radio/rad_" + fname
            radio_filter(raw_p, rad_p, ffmpeg_exe)
            sig = load_wav_f32(rad_p)
            add_at(voice_track, squelch(rng), max(0.0, t0 - 0.09), 0.72)
            gain = 0.88
        else:
            sig = load_wav_f32(raw_p)
            gain = 0.95
        add_at(voice_track, sig, t0, gain)
        i0 = max(0, int((t0 - 0.12) * SR))
        i1 = min(N, int((t0 + dur + 0.15) * SR))
        duck[i0:i1] = np.minimum(duck[i0:i1], 0.26)

    duck = lowpass(duck, 0.0022)
    mix = bed * duck + voice_track

    # Fade in / out y normalizacion -0.7 dBFS
    fi = int(0.18 * SR)
    fo = int(0.45 * SR)
    mix[:fi] *= np.linspace(0, 1, fi)
    mix[-fo:] *= np.linspace(1, 0, fo)
    pk = np.max(np.abs(mix)) or 1.0
    mix = mix * (0.92 / pk)
    pcm = np.clip(mix * 32767.0, -32767, 32767).astype(np.int16)

    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"audio listo: {out_wav} ({DUR:.2f}s, peak={np.max(np.abs(mix)):.3f}, rms={np.sqrt(np.mean(mix**2)):.3f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ep05/audio.wav")
