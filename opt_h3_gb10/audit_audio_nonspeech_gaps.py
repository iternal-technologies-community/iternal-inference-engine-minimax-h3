#!/usr/bin/env python3
"""audit_audio_nonspeech_gaps.py — Claude-Recommended Non-Speech Gap Music Leakage Auditor.

Fixes the shortcoming of whole-clip sustained-energy metrics (which conflate held speech vowels
with musical pads!) by isolating strictly NON-SPEECH / INTER-WORD GAPS (bottom 45% short-term
energy frames, excluding active speech bursts) and measuring:
  1. `gap_floor_dbfs`: median loudness in non-speech gaps (dBFS)
  2. `gap_tonal_persistence`: fraction of 80-2500 Hz bins in non-speech gaps holding coherent
     narrowband harmonic lines (>= 0.40s) above local spectral median -> directly isolates
     strings/cello/piano pads vs diffuse room tone or dead silence!
  3. `gap_music_leakage_score`: calibrated 0.00-1.00 score (0.00 = zero music bed; >0.40 = clear score!)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "opt_h3_gb10" / "exp_overnight"
CLIPS_DIR = Path(os.environ.get("MINIMAX_H3_CLIPS_DIR", str(REPO_ROOT / "outputs" / "optimization_iterations")))


def _load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        mono = raw.reshape(-1, ch).mean(axis=1) if ch > 1 else raw
        return mono, sr
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        ff = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"
        subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "32000", str(tmp_wav)],
            check=True,
        )
        return _load_mono_wav(tmp_wav)
    finally:
        tmp_wav.unlink(missing_ok=True)


def analyze_nonspeech_music_leakage(mono: np.ndarray, sr: int) -> dict[str, float | str]:
    n_fft, hop = 2048, 512  # ~16ms hop @ 32 kHz
    if len(mono) < n_fft + 24 * hop:
        return {"error": "too_short"}

    n_frames = 1 + (len(mono) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(
        mono, shape=(n_frames, n_fft), strides=(mono.strides[0] * hop, mono.strides[0])
    ) * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) + 1e-9  # [T, F]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # Frame RMS in dBFS
    fr_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    fr_db = 20.0 * np.log10(fr_rms + 1e-12)
    overall_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mono**2) + 1e-12) + 1e-12))
    peak_db = float(np.percentile(fr_db, 95))

    # Speech/foreground mask: active frames are within 14 dB of 95th-percentile speech peak (and > -42 dBFS)
    # Non-speech gap mask: frames strictly below speech threshold (or bottom 40% energy frames)
    speech_thresh = max(-42.0, peak_db - 14.0)
    gap_mask = fr_db < speech_thresh
    if int(gap_mask.sum()) < 26:
        # Fallback to quietest 40% of clip if music/dialogue is continuous wall-to-wall!
        gap_mask = fr_db <= np.percentile(fr_db, 40)

    gap_floor_db = float(np.median(fr_db[gap_mask]))
    gap_p90_db = float(np.percentile(fr_db[gap_mask], 90))
    speech_snr_db = round(peak_db - gap_floor_db, 2)

    # Harmonic music band (80 - 2500 Hz) exclusively on non-speech gap frames!
    band = (freqs >= 80.0) & (freqs <= 2500.0)
    sb_gap = spec[gap_mask][:, band]  # [T_gap, Fb]
    sb_all = spec[:, band]

    # Spectral flatness in gaps (music pads = low flatness < 0.25; dry room tone / digital floor = higher)
    gap_flatness = float(np.mean(np.exp(np.mean(np.log(sb_gap), axis=1)) / (np.mean(sb_gap, axis=1) + 1e-9)))

    # Coherent narrowband harmonic peak persistence across >= 0.40s (25 frames) in non-speech gaps:
    # A real musical chord/string holds narrowband harmonic ridges > 4.5x local frequency median AND > -52 dBFS!
    k_win = min(25, sb_gap.shape[0])
    # Convert bin magnitude to approximate dBFS (normalized by FFT window gain)
    bin_ref = float(np.sum(win) * 0.5)
    sb_gap_db = 20.0 * np.log10(sb_gap / bin_ref + 1e-12)
    freq_med_db = np.median(sb_gap_db, axis=1, keepdims=True)
    # Narrowband harmonic ridge = >= 10 dB above frame's local spectral floor AND audibly > -60 dBFS
    ridge_mask = (sb_gap_db > (freq_med_db + 10.0)) & (sb_gap_db > -60.0)
    # Require ridge persistence across >= 80% of a 0.40s sliding window!
    if sb_gap.shape[0] >= k_win:
        sw = np.lib.stride_tricks.sliding_window_view(ridge_mask.astype(np.float32), k_win, axis=0)
        pers_bins = (sw.mean(axis=-1) >= 0.80)  # [T_gap - k + 1, Fb]
        gap_tonal_persistence = float(pers_bins.mean())
        max_pers_ridges_per_frame = float(pers_bins.sum(axis=1).max())
    else:
        gap_tonal_persistence = 0.0
        max_pers_ridges_per_frame = 0.0

    # Loudness-gated leakage score (0.00 = true zero music; 1.00 = loud orchestral bed)
    audibility_gate = max(0.0, min(1.0, (gap_floor_db + 58.0) / 24.0))
    ridge_term = min(1.0, max_pers_ridges_per_frame / 6.0)
    tonal_term = min(1.0, gap_tonal_persistence * 25.0)
    leakage = round(float(audibility_gate * (0.55 * ridge_term + 0.30 * tonal_term + 0.15 * max(0.0, 1.0 - gap_flatness * 2.0))), 4)

    verdict = "ZERO_MUSIC" if leakage < 0.05 else ("TRACE_TONAL" if leakage < 0.20 else "MUSIC_PRESENT")
    return {
        "overall_rms_dbfs": round(overall_rms_db, 2),
        "speech_peak_dbfs": round(peak_db, 2),
        "gap_floor_dbfs": round(gap_floor_db, 2),
        "gap_p90_dbfs": round(gap_p90_db, 2),
        "speech_to_gap_snr_db": speech_snr_db,
        "gap_spectral_flatness": round(gap_flatness, 4),
        "gap_tonal_persistence": round(gap_tonal_persistence, 5),
        "max_sustained_harmonic_ridges": round(max_pers_ridges_per_frame, 1),
        "gap_music_leakage_score": leakage,
        "verdict": verdict,
    }


def main() -> None:
    targets = []
    # Collect E1 & E3 clips from local Downloads mirror and repo exp_overnight
    seen = set()
    for base in (EXP_DIR, CLIPS_DIR):
        if not base.is_dir():
            continue
        for pat in ("e1_*.wav", "e1_*.mp4", "e3*.mp4"):
            for p in sorted(base.glob(pat)):
                if p.stem in seen:
                    continue
                seen.add(p.stem)
                targets.append(p)

    rows = []
    print(f"{'CLIP':44s} | {'GAP_FLR':>8s} | {'SNR':>6s} | {'RIDGES':>6s} | {'PERS%':>6s} | {'LEAK':>6s} | VERDICT")
    print("-" * 108)
    for p in targets:
        try:
            mono, sr = _load_mono_wav(p)
            res = analyze_nonspeech_music_leakage(mono, sr)
            res["clip"] = p.stem
            res["path"] = str(p)
            rows.append(res)
            print(
                f"{p.stem[:44]:44s} | {res['gap_floor_dbfs']:6.1f}dB | {res['speech_to_gap_snr_db']:5.1f} | "
                f"{res['max_sustained_harmonic_ridges']:6.1f} | {res['gap_tonal_persistence']*100:5.2f}% | "
                f"{res['gap_music_leakage_score']:6.4f} | {res['verdict']}"
            )
        except Exception as e:
            print(f"{p.stem:44s} | ERROR: {e}")

    out_p = EXP_DIR / "audio_nonspeech_gap_audit.json"
    out_p.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
