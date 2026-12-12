#!/usr/bin/env python3
"""Banda sonora + dialogos 2 voces (48 kHz, 180.0s) para PROTOCOLO ABISMO - EP. 1: LA FOSA DEL FARO 9."""
import os
import sys
import wave
import subprocess
import numpy as np
import imageio_ffmpeg

SR = 48000
DUR = 180.0
N = int(SR * DUR)

# Timeline de 16 clips (10 ya generados + 6 de acto 3/4)
DIALOGUES = [
    ("01_elena_hook.wav", 0.50, "elena", 8.731),
    ("02_elena_lore1.wav", 10.10, "elena", 11.354),
    ("03_elena_lore2.wav", 22.30, "elena", 13.179),
    ("04_mateo_lore3.wav", 36.30, "mateo", 13.823),
    ("05_elena_descenso.wav", 51.00, "elena", 11.200),
    ("06_mateo_sonar.wav", 63.10, "mateo", 12.178),
    ("07_elena_entrada.wav", 76.20, "elena", 11.231),
    ("08_mateo_caja.wav", 88.30, "mateo", 12.087),
    ("09_elena_cinta.wav", 101.30, "elena", 10.283),
    ("10_mateo_alerta.wav", 112.50, "mateo", 14.060),
    ("11_elena_avistamiento.wav", 127.30, "elena", 7.732),
    ("12_mateo_esclusa.wav", 135.60, "mateo", 9.915),
    ("13_elena_persecucion.wav", 146.10, "elena", 5.479),
    ("14_mateo_traicion.wav", 152.20, "mateo", 6.752),
    ("15_elena_climax.wav", 159.60, "elena", 6.439),
    ("16_mateo_cta.wav", 167.40, "mateo", 11.957),
]

SONAR_FLASH_TIMES = [65.5, 68.5, 71.5, 74.2]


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
            "-af", "highpass=f=280,lowpass=f=4400,acompressor=threshold=-16dB:ratio=3:attack=5:release=60",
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
    dur = 0.085
    t = np.arange(int(SR * dur)) / SR
    return (rng.uniform(-1, 1, len(t)) * 0.24 + np.sin(2 * np.pi * 1680 * t) * 0.14) * np.exp(-t * 36)


def sonar_ping(freq=1320.0, dur=0.85):
    t = np.arange(int(SR * dur)) / SR
    return (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 1.5 * t)) * np.exp(-t * 4.8) * 0.24


def hull_creak(rng):
    t = np.arange(int(SR * 1.6)) / SR
    f = 95 + 32 * np.sin(2 * np.pi * 2.1 * t)
    ph = np.cumsum(2 * np.pi * f / SR)
    return (np.sin(ph) * 0.45 + lowpass(rng.uniform(-1, 1, len(t)), 0.06) * 0.35) * np.sin(np.pi * t / 1.6) * 0.22


def water_step(rng):
    t = np.arange(int(SR * 0.22)) / SR
    thud = np.sin(2 * np.pi * 74 * np.exp(-t * 14) * t) * np.exp(-t * 24)
    splash = lowpass(rng.uniform(-1, 1, len(t)), 0.22) * np.exp(-t * 18)
    return thud * 0.42 + splash * 0.38


def metal_bang(rng, pitch=145.0):
    t = np.arange(int(SR * 0.70)) / SR
    return (
        np.sin(2 * np.pi * pitch * t) * np.exp(-t * 6.5)
        + np.sin(2 * np.pi * (pitch * 1.62) * t) * 0.65 * np.exp(-t * 9)
        + lowpass(rng.uniform(-1, 1, len(t)), 0.25) * 0.35 * np.exp(-t * 18)
    )


def wheel_hydraulic(rng):
    t = np.arange(int(SR * 3.0)) / SR
    f = 210 + 75 * np.sin(2 * np.pi * 2.8 * t)
    ph = np.cumsum(2 * np.pi * f / SR)
    return (np.sin(ph) * 0.36 + lowpass(rng.uniform(-1, 1, len(t)), 0.10) * 0.28) * np.sin(np.pi * t / 3.0) * 0.24


def main(out_wav):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    rng = np.random.default_rng(9090)
    t = np.arange(N) / SR

    bed = np.zeros(N, dtype=np.float64)

    # Drone abisal profundo (44 Hz + 46.3 Hz batimento + presion oceano)
    drone = (np.sin(2 * np.pi * 44.0 * t) + 0.75 * np.sin(2 * np.pi * 46.3 * t)) * 0.085
    ocean_rumble = lowpass(rng.uniform(-1, 1, N), 0.035) * 0.16
    bed += drone + ocean_rumble

    # Pings de sonar de Lore y puente (Actos 1 y 2)
    for ts in [2.5, 14.0, 26.5, 39.0, 46.0, 56.0]:
        add_at(bed, sonar_ping(1180.0, 1.1), ts, 0.72)

    # 4 destellos rojos exactos de alerta del reto viral (65.5, 68.5, 71.5, 74.2)
    for ts in SONAR_FLASH_TIMES:
        add_at(bed, sonar_ping(1540.0, 0.55), ts, 0.95)

    # Crujidos del batiscafo bajo 420 atm (48..74s)
    for ts in [49.0, 54.5, 60.0]:
        add_at(bed, hull_creak(rng), ts, 0.85)

    # Pasos en agua dentro del corredor (77..155s)
    for ts in [78.5, 79.4, 80.3, 83.2, 84.1, 91.0, 92.0, 102.5, 117.0]:
        add_at(bed, water_step(rng), ts, 0.32)
    for idx, ts in enumerate(np.arange(144.6, 154.4, 0.38)):
        add_at(bed, water_step(rng), ts, 0.42 if idx % 2 == 0 else 0.32)

    # Glitch IR / interferencia (107.0, 114.5, 121.0, 156.5)
    for ts in [107.0, 114.5, 121.0, 156.5]:
        tb = np.arange(int(SR * 0.18)) / SR
        zap = (rng.uniform(-1, 1, len(tb)) * 0.35 + np.sin(2 * np.pi * 210 * tb) * 0.25) * np.exp(-tb * 20)
        add_at(bed, zap, ts, 0.62)

    # Riser + latido + cierre hidraulico de escotilla (137..159s)
    add_at(bed, wheel_hydraulic(rng), 140.4, 0.90)
    add_at(bed, metal_bang(rng, 160.0), 152.6, 0.55)

    hb_t = 128.0
    dt_hb = 0.78
    while hb_t < 159.2:
        tb = np.arange(int(SR * 0.13)) / SR
        beat = np.sin(2 * np.pi * 52 * np.exp(-tb * 9) * tb) * np.exp(-tb * 18) * 0.35
        add_at(bed, beat, hb_t, 1.0)
        add_at(bed, beat, hb_t + 0.14, 0.58)
        hb_t += dt_hb
        dt_hb = max(0.35, dt_hb * 0.95)

    # Impacto en el ojo de buey + sting abisal (159.4s)
    ts = np.arange(int(SR * 2.2)) / SR
    sting = (
        np.sin(2 * np.pi * 48 * ts) * 0.58
        + np.sin(2 * np.pi * 211 * ts) * 0.36
        + np.sin(2 * np.pi * 462 * ts) * 0.28
        + np.sin(2 * np.pi * 645 * ts) * 0.24
        + lowpass(rng.uniform(-1, 1, len(ts)), 0.24) * 0.55 * np.exp(-ts * 7)
    ) * np.exp(-ts * 1.5)
    add_at(bed, sting, 159.40, 0.95)
    add_at(bed, metal_bang(rng, 118.0), 159.40, 0.85)
    add_at(bed, metal_bang(rng, 126.0), 161.20, 0.60)

    # Ticks de reloj A/B en el freeze/CTA (167.4..180.0)
    for k in range(25):
        tk = 167.4 + k * 0.50
        if tk >= DUR - 0.15:
            break
        tc = np.arange(int(SR * 0.06)) / SR
        tick = np.sin(2 * np.pi * (940 if k % 2 == 0 else 720) * tc) * np.exp(-tc * 45) * 0.22
        add_at(bed, tick, tk, 1.0)

    # Dialogos + radio filtro para Mateo + ducking
    voice_track = np.zeros(N, dtype=np.float64)
    duck = np.ones(N, dtype=np.float64)
    os.makedirs("/tmp/ep06_abismo/voice_radio", exist_ok=True)
    for fname, t0, who, dur in DIALOGUES:
        raw_p = "/tmp/ep06_abismo/voice_48k/trim_" + fname
        if not os.path.exists(raw_p):
            raise FileNotFoundError(f"Falta clip de voz: {raw_p}")
        if who == "mateo":
            rad_p = "/tmp/ep06_abismo/voice_radio/rad_" + fname
            radio_filter(raw_p, rad_p, ffmpeg_exe)
            sig = load_wav_f32(rad_p)
            add_at(voice_track, squelch(rng), max(0.0, t0 - 0.09), 0.72)
            gain = 0.90
        else:
            sig = load_wav_f32(raw_p)
            gain = 0.96
        actual_dur = len(sig) / SR
        add_at(voice_track, sig, t0, gain)
        i0 = max(0, int((t0 - 0.12) * SR))
        i1 = min(N, int((t0 + actual_dur + 0.15) * SR))
        duck[i0:i1] = np.minimum(duck[i0:i1], 0.24)

    duck = lowpass(duck, 0.0022)
    mix = bed * duck + voice_track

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
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ep06_abismo/audio.wav")
