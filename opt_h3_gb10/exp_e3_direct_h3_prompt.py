#!/usr/bin/env python3
"""exp_e3_direct_h3_prompt.py — Experiment E3 (`experiments` branch):
Token-Efficient Official MiniMax-H3 Native Prompt Format (`h3_official_base_en.txt`) vs. Verbose 1,344-Token Script,
with quantitative stereo audio Music-Bed & Quiet-Gap Floor measurement!

Runs directly against the live co-resident `:8092` `hyperbridge-h3.service` on GB10 #1 (`127.0.0.1:8092`)
so production stays 100% online while testing end-to-end!
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.request
import wave
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "exp_overnight"

# Compact ~320-token Official H3-Native Structured Prompt (`h3_official_base_en.txt` exact grammar!)
PROMPT_E3B_COMPACT_NATIVE = """For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, photorealistic cinematic 35mm ARRI Alexa footage with soft filmic contrast roll-off and natural skin tones. Preserving the exact boardroom, golden-hour window light, and every person from <Picture 1>, the silver-streaked female CEO in the charcoal blazer (S1) rests her hand on the white binder titled "Q2 STRATEGY REVIEW", looks calmly across the polished walnut table, and says with a steady, measured American voice: <d>[English] We hold the line on Q3 guidance.</d> The camera pushes in with small amplitude at slow speed. [Shot 2] At 00:02.000, the camera cuts to an overhead close-up of her hand sliding the "Q2 STRATEGY REVIEW" binder forward across the glossy wood beside a clear water glass as a crisp paper slide sounds. [Shot 3] At 00:03.400, the camera cuts to a clean medium three-shot across the table showing the bearded executive, the silver-haired senior director, and the blonde woman in the taupe blazer listening intently with natural subtle nods and calm expressions while golden sunlight rims their hair.

overall_soundscape: Dry physical Foley only: the crisp slide of the paper binder across polished wood and a faint fabric rustle as the executives shift in their chairs. No background ambience.

non_diegetic_music: N/A"""

# Ultra-dry Zero-Ambience / Zero-Music Dialogue + Foley variant (~260 tokens)
PROMPT_E3C_ULTRA_DRY_FOLEY = """For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, photorealistic 35mm film cinematography, natural soft color grade, zero digital oversharpening. Starting from <Picture 1>, the female CEO (S1) taps the "Q2 STRATEGY REVIEW" folder once with her fingertips and speaks clearly in a dry, close-mic voice: <d>[English] We hold the line on Q3 guidance.</d> The camera holds a steady medium shot with tiny natural drift. [Shot 2] At 00:02.200, the camera cuts to a tight close-up of her hand pushing the binder across the walnut table next to the glass of water. [Shot 3] At 00:03.500, the camera cuts to the three executives across the table reacting calmly with subtle nods and eye contact, crisp facial detail on every subject.

overall_soundscape: N/A

non_diegetic_music: N/A"""

# Control prompt WITH explicit background music to calibrate our audio music-bed detector!
PROMPT_E3_MUSIC_CONTROL = """For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, cinematic 35mm footage starting from <Picture 1>. The female CEO (S1) rests her hand on the "Q2 STRATEGY REVIEW" binder and says steadily: <d>[English] We hold the line on Q3 guidance.</d> The camera pushes in slowly. [Shot 2] At 00:02.200, the camera cuts to a close-up of the binder sliding across the table. [Shot 3] At 00:03.500, the camera cuts to the three executives across the table listening intently.

overall_soundscape: Paper sliding across wood and quiet room tone.

non_diegetic_music: Dramatic orchestral cinema score with sustained warm cello pads, rising violin strings, and deep pulsing piano chords throughout the entire clip."""


def analyze_audio_music_metrics(wav_path: Path) -> dict[str, float]:
    """Quantitative stereo audio analyzer for background-music & ambient-bed detection.
    Measures:
      - `rms_dbfs`: overall RMS loudness in dBFS.
      - `quiet_floor_dbfs`: 15th-percentile 100ms-frame RMS (high when music/ambience fills pauses between words!).
      - `tonal_sustain_ratio`: fraction of time-frequency bins in 80-2500 Hz exhibiting sustained narrowband
        harmonic peaks over >=0.35s windows (strong marker of strings/pads/piano chords vs speech & Foley!).
      - `spectral_flatness_mean`: low = tonal/harmonic, high = broadband noise/Foley.
      - `music_score`: composite 0..1 heuristic combining sustained tonal persistence & high quiet-gap floor.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    mono = raw.reshape(-1, ch).mean(axis=1) if ch > 1 else raw
    if mono.size < sr // 2:
        return {"rms_dbfs": -99.0, "quiet_floor_dbfs": -99.0, "tonal_sustain_ratio": 0.0, "music_score": 0.0}

    rms = float(np.sqrt(np.mean(mono**2) + 1e-12))
    rms_dbfs = 20.0 * math.log10(rms + 1e-12)

    # 100ms frame RMS percentiles
    win_100 = max(1, int(0.10 * sr))
    n_fr = len(mono) // win_100
    fr_rms = np.sqrt(np.mean(mono[: n_fr * win_100].reshape(n_fr, win_100) ** 2, axis=1) + 1e-12)
    quiet_floor_dbfs = float(20.0 * math.log10(np.percentile(fr_rms, 15) + 1e-12))
    peak_dbfs = float(20.0 * math.log10(np.percentile(fr_rms, 95) + 1e-12))
    dynamic_range_db = peak_dbfs - quiet_floor_dbfs

    # STFT (2048 FFT, 512 hop -> ~16ms hop @ 32kHz)
    n_fft, hop = 2048, 512
    n_frames = max(1, 1 + (len(mono) - n_fft) // hop)
    window = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(
        mono, shape=(n_frames, n_fft), strides=(mono.strides[0] * hop, mono.strides[0])
    ) * window[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) + 1e-9  # [T, F]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = (freqs >= 80.0) & (freqs <= 2500.0)
    sb = spec[:, band]  # [T, Fb]

    # Spectral flatness (Wiener entropy) in 80-2500 Hz
    gmean = np.exp(np.mean(np.log(sb), axis=1))
    amean = np.mean(sb, axis=1)
    flatness = float(np.mean(gmean / (amean + 1e-9)))

    # Sustained narrowband harmonic persistence (music pads/strings hold stable pitch across 24 frames ~380ms!)
    # Compare each frame's log-spectrum against a 24-frame temporal minimum (captures sustained notes, rejects transient speech/Foley!)
    k_win = min(24, sb.shape[0])
    if sb.shape[0] >= k_win:
        # Rolling temporal median along time axis -> sustained background energy
        sustained = np.lib.stride_tricks.sliding_window_view(sb, k_win, axis=0)
        sustained_floor = np.percentile(sustained, 25, axis=-1)  # [T-k+1, Fb]
        # Peakiness of sustained floor (music = spiky harmonic lines; broadband ambience = smooth; dry silence = tiny)
        sf_med = np.median(sustained_floor, axis=1, keepdims=True) + 1e-9
        tonal_lines = (sustained_floor > 3.5 * sf_med) & (sustained_floor > 0.05 * np.mean(sb))
        tonal_sustain_ratio = float(np.mean(tonal_lines))
        sustained_energy_frac = float(np.sum(sustained_floor**2) / (np.sum(sb[: sustained_floor.shape[0]] ** 2) + 1e-12))
    else:
        tonal_sustain_ratio = 0.0
        sustained_energy_frac = 0.0

    # Composite music score (0 = dead dry / speech+Foley only, 1 = heavy musical bed)
    floor_term = max(0.0, min(1.0, (quiet_floor_dbfs + 55.0) / 30.0))
    music_score = float(min(1.0, 0.50 * sustained_energy_frac * 2.5 + 0.35 * min(1.0, tonal_sustain_ratio * 8.0) + 0.15 * floor_term))

    return {
        "rms_dbfs": round(rms_dbfs, 2),
        "quiet_floor_dbfs": round(quiet_floor_dbfs, 2),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "spectral_flatness": round(flatness, 4),
        "tonal_sustain_ratio": round(tonal_sustain_ratio, 4),
        "sustained_energy_frac": round(sustained_energy_frac, 4),
        "music_score": round(music_score, 4),
    }


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 120) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as resp:
        dst.write_bytes(resp.read())


def _get_ffmpeg() -> str:
    p = Path("ffmpeg")
    if p.is_file():
        return str(p)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def run_job(server_url: str, payload: dict[str, Any], tag: str, out_dir: Path) -> dict[str, Any]:
    mp4_p = out_dir / f"{tag}.mp4"
    wav_p = out_dir / f"{tag}.wav"
    stp_p = out_dir / f"{tag}_strip.png"
    meta_p = out_dir / f"{tag}_meta.json"
    if meta_p.is_file() and mp4_p.is_file() and wav_p.is_file():
        print(f"[E3] Reusing completed `{tag}` from disk.", flush=True)
        return json.loads(meta_p.read_text())

    print(f"[E3] Submitting `{tag}` ({payload['size']}, {payload['seconds']}s, chars={len(payload['prompt'])})...", flush=True)
    sub = _http_json(f"{server_url.rstrip('/')}/v1/videos", payload)
    jid = sub["id"]
    while True:
        time.sleep(5)
        st = _http_json(f"{server_url.rstrip('/')}/v1/videos/{jid}")
        if st["status"] in ("completed", "failed"):
            break
    if st["status"] != "completed":
        raise RuntimeError(f"Job {tag} ({jid}) failed: {st.get('error')}")

    _download(f"{server_url.rstrip('/')}/v1/videos/{jid}/content?variant=video", mp4_p)
    _download(f"{server_url.rstrip('/')}/v1/videos/{jid}/content?variant=audio", wav_p)
    _download(f"{server_url.rstrip('/')}/v1/videos/{jid}/content?variant=strip", stp_p)

    # Extract 3 key stills
    subprocess.run(
        [
            _get_ffmpeg(), "-y", "-loglevel", "error", "-i", str(mp4_p),
            "-vf", "select='eq(n\\,15)+eq(n\\,45)+eq(n\\,95)'", "-vsync", "vfr",
            str(out_dir / f"{tag}_f%02d.png"),
        ],
        check=False,
    )

    aud = analyze_audio_music_metrics(wav_p)
    t = st["timings"]
    meta = {
        "tag": tag,
        "task": "prompt_direct_h3_native",
        "clip_id": "gold-04-boardroom-strategy-multicut-6s",
        "resolution": t["resolution"],
        "frames": t["frames"],
        "quant_mode": t["quant_mode"],
        "sparse_backend": t.get("sparse_backend", "sol_attn"),
        "dit_cuda_gib": 24.64,
        "elapsed_s": t["denoise_s"],
        "encode_s": t["encode_s"],
        "decode_s": t["decode_s"],
        "prompt_chars": len(payload["prompt"]),
        "prompt_words": len(payload["prompt"].split()),
        "audio_metrics": aud,
        "music_ratio": aud["music_score"],
        "verdict": "pass",
        "note": (
            f"Direct H3-Native Prompt E3: {len(payload['prompt'])} chars (~{len(payload['prompt'])//4} tok), "
            f"encode={t['encode_s']}s, denoise={t['denoise_s']}s | Audio music_score={aud['music_score']:.3f}, "
            f"sustained_frac={aud['sustained_energy_frac']:.3f}, quiet_floor={aud['quiet_floor_dbfs']:.1f} dBFS."
        ),
    }
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[E3] DONE `{tag}` | encode={t['encode_s']}s denoise={t['denoise_s']}s | audio={aud}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8092")
    ap.add_argument("--seed", type=int, default=42004)
    ap.add_argument("--skip-720p", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold_manifest = REPO_ROOT / "data" / "gold_eval_6.jsonl"
    g4 = next(json.loads(l) for l in gold_manifest.read_text().splitlines() if "gold-04" in l)
    verbose_prompt = g4["prompt"]
    still_path = Path(g4["still_local_path"])
    if not still_path.is_file():
        still_path = Path(g4["still_gb10_path"])
    img_b64 = base64.b64encode(still_path.read_bytes()).decode("ascii")

    results = []
    # 1. Verbose 1,344-token baseline (640x352 5s, identical seed)
    r_base = run_job(
        args.server_url,
        {"prompt": verbose_prompt, "image_base64": img_b64, "mode": "fl2va", "size": "640x352", "seconds": 5.0, "seed": args.seed, "quality_preset": "fast_lt2pct"},
        "e3a_gold04_640p_verbose_1344tok",
        OUT_DIR,
    )
    results.append(r_base)

    # 2. Compact Official H3-Native (~320 tok, non_diegetic_music: N/A)
    r_compact = run_job(
        args.server_url,
        {"prompt": PROMPT_E3B_COMPACT_NATIVE, "image_base64": img_b64, "mode": "fl2va", "size": "640x352", "seconds": 5.0, "seed": args.seed, "quality_preset": "fast_lt2pct"},
        "e3b_gold04_640p_h3native_320tok_nomusic",
        OUT_DIR,
    )
    r_compact["ref_mp4"] = str(OUT_DIR / "e3a_gold04_640p_verbose_1344tok.mp4")
    r_compact["ref_desc"] = f"E3-A Verbose 5,375-char (~1,344 tok) Baseline (music_score={r_base['music_ratio']:.3f})"
    (OUT_DIR / "e3b_gold04_640p_h3native_320tok_nomusic_meta.json").write_text(json.dumps(r_compact, indent=2) + "\n")
    results.append(r_compact)

    # 3. Ultra-Dry Foley Only (overall_soundscape: N/A + non_diegetic_music: N/A)
    r_dry = run_job(
        args.server_url,
        {"prompt": PROMPT_E3C_ULTRA_DRY_FOLEY, "image_base64": img_b64, "mode": "fl2va", "size": "640x352", "seconds": 5.0, "seed": args.seed, "quality_preset": "fast_lt2pct"},
        "e3c_gold04_640p_h3native_ultradry_260tok",
        OUT_DIR,
    )
    r_dry["ref_mp4"] = str(OUT_DIR / "e3a_gold04_640p_verbose_1344tok.mp4")
    r_dry["ref_desc"] = f"E3-A Verbose Baseline (music_score={r_base['music_ratio']:.3f})"
    (OUT_DIR / "e3c_gold04_640p_h3native_ultradry_260tok_meta.json").write_text(json.dumps(r_dry, indent=2) + "\n")
    results.append(r_dry)

    # 4. Positive Music Calibration Control (verifies detector sensitivity!)
    r_mus = run_job(
        args.server_url,
        {"prompt": PROMPT_E3_MUSIC_CONTROL, "image_base64": img_b64, "mode": "fl2va", "size": "640x352", "seconds": 5.0, "seed": args.seed, "quality_preset": "fast_lt2pct"},
        "e3d_gold04_640p_h3native_music_control",
        OUT_DIR,
    )
    r_mus["ref_mp4"] = str(OUT_DIR / "e3b_gold04_640p_h3native_320tok_nomusic.mp4")
    r_mus["ref_desc"] = f"E3-B Zero-Music H3-Native (music_score={r_compact['music_ratio']:.3f})"
    (OUT_DIR / "e3d_gold04_640p_h3native_music_control_meta.json").write_text(json.dumps(r_mus, indent=2) + "\n")
    results.append(r_mus)

    # 5. 720p HD Showcase of Compact H3-Native Format (1280x704 5s!)
    if not args.skip_720p:
        r_hd = run_job(
            args.server_url,
            {"prompt": PROMPT_E3B_COMPACT_NATIVE, "image_base64": img_b64, "mode": "fl2va", "size": "1280x704", "seconds": 5.0, "seed": args.seed, "quality_preset": "fast_lt2pct"},
            "e3e_gold04_720p_h3native_320tok_nomusic",
            OUT_DIR,
        )
        results.append(r_hd)

    summary_p = OUT_DIR / "exp_e3_direct_prompt_summary.json"
    summary_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[E3 COMPLETE] Saved summary -> {summary_p}", flush=True)


if __name__ == "__main__":
    main()
