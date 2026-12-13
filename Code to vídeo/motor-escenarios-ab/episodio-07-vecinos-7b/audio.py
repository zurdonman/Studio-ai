#!/usr/bin/env python3
"""audio.py — Banda sonora + 3 voces en español + envolvente lip-sync (48 kHz) para Ep. 07 (Los Vecinos del 7B)."""
import json
import os
import sys
import wave
import numpy as np

SR = 48000
DUR = 180.0
FPS = 24
N = int(SR * DUR)
VOICE_DIR = "/tmp/ep07_casa/voice_48k"
OUT_ENV = "/tmp/ep07_casa/mouth_env.json"

DIALOGUES = [
    ("01_bruno_lore1",    "bruno",  0.60,   9.447),
    ("02_bruno_lore2",    "bruno",  10.20,  21.039),
    ("03_bruno_lore3",    "bruno",  21.80,  33.363),
    ("04_bruno_lore4",    "bruno",  34.20,  43.239),
    ("05_paco_entrada",   "paco",   45.60,  54.648),
    ("06_bruno_aviso",    "bruno",  55.40,  65.361),
    ("07_paco_cutaway",   "paco",   66.20,  74.870),
    ("08_bruno_chispas",  "bruno",  76.20,  84.704),
    ("09_laura_llega",    "laura",  87.50,  94.992),
    ("10_paco_excusa",    "paco",   95.80,  104.884),
    ("11_laura_furia",    "laura",  105.70, 115.185),
    ("12_bruno_coartada", "bruno",  116.40, 124.974),
    ("13_paco_sobrecarga","paco",   126.20, 133.670),
    ("14_laura_alarma",   "laura",  135.20, 142.722),
    ("15_bruno_panico",   "bruno",  144.40, 152.066),
    ("16_paco_decision",  "paco",   155.80, 162.951),
    ("17_bruno_cta",      "bruno",  169.80, 179.160),
]

FLICKERS = [62.4, 66.8, 71.2, 75.8]


def load_wav_48k(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return data


def add_at(buf, sig, t0, gain=1.0):
    i0 = int(round(t0 * SR))
    if i0 >= len(buf) or i0 + len(sig) <= 0:
        return
    s0 = max(0, -i0)
    d0 = max(0, i0)
    ln = min(len(sig) - s0, len(buf) - d0)
    if ln > 0:
        buf[d0:d0 + ln] += sig[s0:s0 + ln] * gain


def main():
    out_wav = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ep07_casa/audio.wav"
    rng = np.random.default_rng(707)
    t = np.arange(N, dtype=np.float32) / SR

    bed = np.zeros(N, dtype=np.float32)

    # 1. Ambiente cálido de salón + reloj de pared en Lore (0..45 s)
    room_noise = rng.normal(0, 1, N).astype(np.float32)
    # Suavizado paso-bajo simple para aire acondicionado / calle lejana
    k = np.ones(24, dtype=np.float32) / 24.0
    room_lp = np.convolve(room_noise, k, mode="same")
    bed += 0.012 * room_lp

    # Tic-tac suave de reloj durante Lore y calma (0..86 s)
    for sec in range(0, 86):
        is_tic = (sec % 2 == 0)
        freq = 1450.0 if is_tic else 1120.0
        tt = np.arange(int(0.045 * SR), dtype=np.float32) / SR
        click = np.sin(2 * np.pi * freq * tt) * np.exp(-tt * 95.0)
        add_at(bed, click, sec + 0.05, gain=0.055 if sec < 45 else 0.032)

    # 2. Música sitcom ligera (bajo + notas cálidas 45..134 s) y tensión ascendente (134..164.4 s)
    sitcom_notes = [130.81, 164.81, 196.0, 164.81, 146.83, 174.61, 220.0, 196.0]
    for step, beat_t in enumerate(np.arange(45.5, 134.0, 0.50)):
        f = sitcom_notes[step % len(sitcom_notes)]
        dur_n = 0.36
        tt = np.arange(int(dur_n * SR), dtype=np.float32) / SR
        pluck = (0.7 * np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * 2 * f * tt)) * np.exp(-tt * 8.5)
        g = 0.055 if beat_t < 90 else 0.070
        add_at(bed, pluck, float(beat_t), gain=g)

    # 3. Zumbido eléctrico de la Turbo-Caldera (46..164.4 s)
    hum_mask = np.clip((t - 46.0) / 2.0, 0.0, 1.0) * (t < 164.4).astype(np.float32)
    escalate = np.clip((t - 105.0) / 58.0, 0.0, 1.0)
    hum_60 = np.sin(2 * np.pi * (60.0 + 35.0 * escalate) * t)
    hum_120 = np.sin(2 * np.pi * (120.0 + 90.0 * escalate) * t)
    whine = np.sin(2 * np.pi * (320.0 + 520.0 * escalate * escalate) * t)
    bed += hum_mask * (0.045 * hum_60 + 0.028 * hum_120 + (0.015 + 0.075 * escalate) * whine)

    # 4. 4 chispazos exactos de la lámpara (reto viral)
    for ft in FLICKERS:
        tt = np.arange(int(0.28 * SR), dtype=np.float32) / SR
        zap_n = rng.normal(0, 1, len(tt)).astype(np.float32)
        buzz = np.sin(2 * np.pi * 180.0 * tt) + 0.6 * np.sin(2 * np.pi * 540.0 * tt)
        zap = (0.55 * zap_n + 0.45 * buzz) * np.exp(-tt * 16.0)
        add_at(bed, zap, ft, gain=0.44)

    # 5. Puerta de entrada + llaves cuando llega Laura (85.8 s)
    tt_door = np.arange(int(0.32 * SR), dtype=np.float32) / SR
    slam = np.sin(2 * np.pi * 78.0 * tt_door * np.exp(-tt_door * 3.0)) * np.exp(-tt_door * 14.0)
    slam += 0.35 * rng.normal(0, 1, len(tt_door)).astype(np.float32) * np.exp(-tt_door * 24.0)
    add_at(bed, slam, 85.80, gain=0.55)
    for kj in [86.25, 86.38, 86.52]:
        tt_k = np.arange(int(0.08 * SR), dtype=np.float32) / SR
        keys = (np.sin(2 * np.pi * 3400.0 * tt_k) + np.sin(2 * np.pi * 4900.0 * tt_k)) * np.exp(-tt_k * 45.0)
        add_at(bed, keys, kj, gain=0.14)

    # 6. Alarma de sobrecarga eléctrica (135..164.4 s)
    for bt in np.arange(135.0, 164.2, 0.72):
        tt_a = np.arange(int(0.16 * SR), dtype=np.float32) / SR
        beep = np.sin(2 * np.pi * 920.0 * tt_a) * np.exp(-tt_a * 12.0)
        add_at(bed, beep, float(bt), gain=0.12)

    # 7. Silencio tenso (164.4..166.2 s) -> Pitido agudo mínimo
    tt_sil = np.arange(int(1.8 * SR), dtype=np.float32) / SR
    bed[int(164.4 * SR):int(166.2 * SR)] *= 0.10
    add_at(bed, np.sin(2 * np.pi * 1650.0 * tt_sil) * 0.025, 164.4, gain=1.0)

    # 8. CLÍMAX 166.20 s (cortocircuito + boom) y FREEZE 167.50 s + reloj A/B
    tt_c = np.arange(int(1.4 * SR), dtype=np.float32) / SR
    boom = np.sin(2 * np.pi * 54.0 * tt_c) * np.exp(-tt_c * 3.2) + 0.55 * rng.normal(0, 1, len(tt_c)).astype(np.float32) * np.exp(-tt_c * 6.5)
    add_at(bed, boom, 166.20, gain=0.68)

    tt_f = np.arange(int(0.65 * SR), dtype=np.float32) / SR
    sting = (np.sin(2 * np.pi * 220.0 * tt_f) + 0.6 * np.sin(2 * np.pi * 330.0 * tt_f) + 0.4 * np.sin(2 * np.pi * 440.0 * tt_f)) * np.exp(-tt_f * 5.2)
    add_at(bed, sting, 167.50, gain=0.32)

    for ct in np.arange(171.2, 179.6, 0.50):
        tt_tk = np.arange(int(0.04 * SR), dtype=np.float32) / SR
        tk = np.sin(2 * np.pi * (1600.0 if int(ct * 2) % 2 == 0 else 1200.0) * tt_tk) * np.exp(-tt_tk * 90.0)
        add_at(bed, tk, float(ct), gain=0.09)

    # 9. Mezclar voces + generar ducking y envolvente lip-sync por frame
    voice_mix = np.zeros(N, dtype=np.float32)
    duck = np.ones(N, dtype=np.float32)
    n_frames = int(round(DUR * FPS))
    env = {"paco": [0.0] * n_frames, "laura": [0.0] * n_frames, "bruno": [0.0] * n_frames}
    spf = SR // FPS

    for cid, spk, t0, t1 in DIALOGUES:
        wpath = os.path.join(VOICE_DIR, f"trim_{cid}.wav")
        w = load_wav_48k(wpath)
        add_at(voice_mix, w, t0, gain=0.92)

        i0 = max(0, int(round((t0 - 0.10) * SR)))
        i1 = min(N, int(round((t0 + len(w) / SR + 0.12) * SR)))
        duck[i0:i1] = 0.25

        # Envolvente RMS a 24 fps para abrir/cerrar boca del hablante
        f0 = max(0, int(np.floor(t0 * FPS)))
        f1 = min(n_frames, int(np.ceil((t0 + len(w) / SR) * FPS)))
        for fi in range(f0, f1):
            ft = fi / FPS
            s_a = int(round((ft - t0) * SR))
            s_b = s_a + spf
            seg_a = max(0, s_a)
            seg_b = min(len(w), s_b)
            if seg_b > seg_a:
                rms_f = float(np.sqrt(np.mean(w[seg_a:seg_b] ** 2)))
                env[spk][fi] = round(min(1.0, rms_f * 5.2), 3)

    # Suavizado ligero del ducking
    dk_win = int(0.06 * SR)
    duck_sm = np.convolve(duck, np.ones(dk_win, dtype=np.float32) / dk_win, mode="same")
    mix = bed * duck_sm + voice_mix

    # Limitador suave para evitar clipping
    mix = np.tanh(mix * 1.05) * 0.92
    peak = float(np.max(np.abs(mix)))
    rms = float(np.sqrt(np.mean(mix ** 2)))

    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    pcm = np.clip(mix * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    with open(OUT_ENV, "w", encoding="utf-8") as f:
        json.dump(env, f, separators=(",", ":"))

    print(f"Audio written: {out_wav} ({DUR:.2f}s @ {SR}Hz), peak={peak:.3f}, rms={rms:.3f}, env frames={n_frames}")


if __name__ == "__main__":
    main()
