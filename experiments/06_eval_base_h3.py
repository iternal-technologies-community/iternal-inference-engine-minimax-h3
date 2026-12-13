#!/usr/bin/env python3
"""06_eval_base_h3.py — Phase-Batched Full-Precision BF16 Base MiniMax-H3 Renderer & Eval Suite.

Strictly obeys the Full-Precision Base `MiniMaxAI/MiniMax-H3` inference contract:
  - Precision: Full-precision BF16 Base H3 DiT (61.73 GiB, 50 blocks, FP32 I/O & time_embedder)
  - Steps: 50 default (`--steps 50`, configurable for 20/30-step ablation sweeps)
  - CFG: `guidance_scale = 1.0`, `batch_cfg = False` (strictly 1 conditional pass/step)
  - Attention: Dense `TORCH_SDPA`, `FASTVIDEO_FA4=0`
  - Schedulers: Video `MiniMaxH3Scheduler(shift=12.0)`, Audio `MiniMaxH3Scheduler(shift=3.0)`
  - Canvas: Width & Height strictly divisible by 32 (default `832x480`), `num_frames = 17n + 5` (default `124`)
  - Decoders: ALWAYS full H3 Video VAE (`AutoencoderKLMiniMaxH3`) + Audio VAE (`MiniMaxH3AudioVAE`) — NEVER TAEH3!

3-Phase Memory-Optimal GB10 Execution (Zero Per-Clip Weight Reloads!):
  - Phase A: Load Base H3 DiT ONCE -> generate video+audio latents for ALL prompts x ALL arms
             with deterministic per-prompt initial noise + single-step velocity cosine/MSE vs
             native `Qwen3-VL-32B` -> unload DiT completely!
  - Phase B: Load full H3 Video VAE + Audio VAE ONCE -> decode ALL latents to RGB frames (24 fps),
             32 kHz stereo WAV (stdlib `wave`), muxed MP4 (`av`/PyAV or `ffmpeg`), and keyframe strips!
  - Phase C: Automated Evaluation Metrics + Self-Contained Side-by-Side HTML Comparison Board:
             * Visual stats: luminance, contrast, saturation, Laplacian sharpness, temporal PSNR
             * Optical-flow motion smoothness (`cv2.calcOpticalFlowFarneback` magnitude & accel jitter)
             * Audio diagnostics: stereo RMS dBFS, peak/clipping rate, SNR estimate, speech-band
               (300-3400 Hz) energy ratio, audio-visual onset cross-correlation sync
             * Multilingual `<d>...</d>` Whisper WER (automatically uses `faster_whisper` or
               `whisper` if installed; cleanly records `wer: null` if absent)
             * Latent-space velocity cosine & MSE vs native `Qwen3-VL-32B`
             * Self-contained `comparison_board.html` with embedded base64 keyframe & waveform PNGs!

Supports `--synthetic-eval-only` (<300 MiB RAM) to smoke-test Phases B/C, MP4+WAV export,
all automated metrics, and HTML board generation without loading the 61.73 GiB DiT!
"""

from __future__ import annotations

import argparse
import base64
import gc
import html
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.h3_frontend import (
    H3_DEFAULT_MODEL_DIR,
    _normalize_h3_key,
    build_minimal_t2va_layout,
    build_t2va_row_timesteps,
)

AUDIO_SAMPLE_RATE = 32000
VIDEO_FPS = 24


def validate_h3_geometry(width: int, height: int, num_frames: int) -> tuple[int, int, int, int]:
    """Enforce exact MiniMax-H3 canvas (divisible by 32) and frame (`17n + 5`) invariants."""
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"MiniMax-H3 canvas must be divisible by 32, got {width}x{height}.")
    if num_frames < 22 or (num_frames % 17) != 5:
        raise ValueError(f"MiniMax-H3 num_frames must satisfy 17*n + 5 (e.g. 124), got {num_frames}.")
    num_vid_lat = (num_frames - 5) // 17 * 5 + 2
    lat_h = height // 16
    lat_w = width // 16
    num_aud_lat = int(round(num_frames / float(VIDEO_FPS) * 40.0))
    return num_vid_lat, lat_h, lat_w, num_aud_lat


def save_wav_stereo(wav_path: Path, audio_t2: np.ndarray, sample_rate: int = AUDIO_SAMPLE_RATE) -> None:
    """Save float32 `[-1, 1]` stereo waveform `[T, 2]` to 16-bit PCM WAV using stdlib `wave`."""
    arr = np.asarray(audio_t2, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def save_mp4_with_audio(
    mp4_path: Path,
    frames_thwc: np.ndarray,
    wav_path: Path | None = None,
    fps: int = VIDEO_FPS,
) -> bool:
    """Write uint8 RGB `[T, H, W, 3]` video (+ optional stereo WAV mux) using PyAV or OpenCV+ffmpeg."""
    frames = np.asarray(frames_thwc, dtype=np.uint8)
    T, H, W, _ = frames.shape
    raw_mp4 = mp4_path.with_suffix(".video_only.mp4") if wav_path is not None else mp4_path

    wrote = False
    try:
        import av

        container = av.open(str(raw_mp4), mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width = W
        stream.height = H
        stream.pix_fmt = "yuv420p"
        for i in range(T):
            frame = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        wrote = True
    except Exception:
        # OpenCV VideoWriter fallback
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(raw_mp4), fourcc, float(fps), (W, H))
        for i in range(T):
            vw.write(cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))
        vw.release()
        wrote = raw_mp4.is_file()

    if wrote and wav_path is not None and wav_path.is_file():
        try:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_mp4), "-i", str(wav_path),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(mp4_path),
            ]
            subprocess.run(cmd, check=True, timeout=60)
            raw_mp4.unlink(missing_ok=True)
        except Exception:
            raw_mp4.replace(mp4_path)
    return mp4_path.is_file()


def compute_visual_and_flow_metrics(frames_thwc: np.ndarray) -> dict[str, float]:
    """Compute visual statistics & dense Farneback optical-flow motion smoothness."""
    frames = np.asarray(frames_thwc, dtype=np.uint8)
    T = frames.shape[0]
    lumas, contrasts, sats, sharpnesses = [], [], [], []
    grays = []
    for i in range(T):
        rgb = frames[i]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        grays.append(gray)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lumas.append(float(gray.mean()))
        contrasts.append(float(gray.std()))
        sats.append(float(hsv[:, :, 1].mean()))
        sharpnesses.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    # Temporal consistency & Farneback optical-flow smoothness (subsample to <= 240p for speed)
    flow_mags = []
    frame_psnrs = []
    prev_small = None
    prev_flow = None
    flow_jitters = []
    motion_energy = []

    for i in range(T):
        small = cv2.resize(grays[i], (256, 144), interpolation=cv2.INTER_AREA)
        if i > 0:
            diff = frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)
            mse = float(np.mean(diff * diff))
            frame_psnrs.append(50.0 if mse < 1e-6 else float(10.0 * math.log10((255.0**2) / mse)))
            motion_energy.append(float(np.mean(np.abs(diff))))
            flow = cv2.calcOpticalFlowFarneback(
                prev_small, small, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            flow_mags.append(float(mag.mean()))
            if prev_flow is not None:
                accel = np.sqrt((flow[..., 0] - prev_flow[..., 0]) ** 2 + (flow[..., 1] - prev_flow[..., 1]) ** 2)
                flow_jitters.append(float(accel.mean()))
            prev_flow = flow
        prev_small = small

    mean_flow = float(np.mean(flow_mags)) if flow_mags else 0.0
    mean_jitter = float(np.mean(flow_jitters)) if flow_jitters else 0.0
    # Smoothness score in (0, 1]: higher means smoother optical flow trajectories
    smoothness = float(1.0 / (1.0 + mean_jitter / max(mean_flow, 1e-3)))

    return {
        "luma_mean": float(np.mean(lumas)),
        "contrast_std": float(np.mean(contrasts)),
        "saturation_mean": float(np.mean(sats)),
        "sharpness_laplacian": float(np.mean(sharpnesses)),
        "temporal_psnr_db": float(np.mean(frame_psnrs)) if frame_psnrs else 0.0,
        "optical_flow_mag": mean_flow,
        "optical_flow_jitter": mean_jitter,
        "motion_smoothness": smoothness,
        "_motion_energy_curve": motion_energy,
    }


def compute_audio_and_avsync_metrics(
    audio_t2: np.ndarray,
    motion_energy_curve: list[float],
    sample_rate: int = AUDIO_SAMPLE_RATE,
    fps: int = VIDEO_FPS,
) -> dict[str, float]:
    """Compute stereo RMS dBFS, clipping rate, active-vs-quiet SNR, speech-band energy & AV onset sync."""
    arr = np.asarray(audio_t2, dtype=np.float32)
    if arr.ndim == 1:
        mono = arr
    else:
        mono = arr.mean(axis=-1) if arr.shape[-1] == 2 else arr.mean(axis=0)

    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    rms_db = float(20.0 * math.log10(max(rms, 1e-7)))
    peak = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
    clip_rate = float(np.mean(np.abs(mono) >= 0.995)) if mono.size > 0 else 0.0

    # Frame-level RMS aligned to video frames for SNR & AV-sync correlation
    hop = max(1, int(round(sample_rate / float(fps))))
    n_blocks = max(1, len(mono) // hop)
    block_rms = np.array(
        [float(np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2) + 1e-12)) for i in range(n_blocks)],
        dtype=np.float64,
    )
    if n_blocks >= 5:
        q80 = float(np.percentile(block_rms, 80))
        q20 = float(np.percentile(block_rms, 20))
        snr_est_db = float(20.0 * math.log10(max(q80, 1e-7) / max(q20, 1e-7)))
    else:
        snr_est_db = 0.0

    # Speech-band (300..3400 Hz) spectral energy fraction
    if mono.size >= 256:
        spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
        freqs = np.fft.rfftfreq(mono.size, d=1.0 / sample_rate)
        speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        speech_ratio = float(spec[speech_mask].sum() / max(spec.sum(), 1e-12))
    else:
        speech_ratio = 0.0

    # Audio-Visual Onset Cross-Correlation Sync (visual motion energy vs audio RMS envelope)
    av_corr = 0.0
    if motion_energy_curve and len(block_rms) >= 3:
        m_len = min(len(motion_energy_curve), len(block_rms))
        v_env = np.asarray(motion_energy_curve[:m_len], dtype=np.float64)
        a_env = block_rms[:m_len]
        if v_env.std() > 1e-8 and a_env.std() > 1e-8:
            av_corr = float(np.corrcoef(v_env, a_env)[0, 1])

    return {
        "audio_rms_dbfs": rms_db,
        "audio_peak": peak,
        "audio_clip_rate": clip_rate,
        "audio_snr_est_db": snr_est_db,
        "speech_band_ratio": speech_ratio,
        "av_onset_sync_corr": av_corr,
    }


def _extract_dialogue_reference(prompt: str) -> str:
    """Extract reference spoken dialogue inside `<d>...</d>` tags."""
    matches = re.findall(r"<d>(.*?)</d>", prompt, flags=re.DOTALL)
    return " ".join(m.strip() for m in matches if m.strip())


def _word_error_rate(ref: str, hyp: str) -> float:
    r = re.findall(r"[^\W_]+", ref.lower(), flags=re.UNICODE)
    h = re.findall(r"[^\W_]+", hyp.lower(), flags=re.UNICODE)
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return float(dp[len(r)][len(h)] / len(r))


class OptionalWhisperEvaluator:
    """Graceful multilingual Whisper evaluator (uses `faster_whisper` or `whisper` if installed)."""

    def __init__(self, model_size: str = "small", device: str = "cpu") -> None:
        self.backend = "unavailable"
        self.model: Any = None
        try:
            from faster_whisper import WhisperModel

            self.model = WhisperModel(model_size, device=device, compute_type="int8")
            self.backend = "faster_whisper"
        except Exception:
            try:
                import whisper

                self.model = whisper.load_model(model_size, device=device)
                self.backend = "openai_whisper"
            except Exception:
                self.backend = "unavailable"

    def evaluate_wav(self, wav_path: Path, prompt: str) -> dict[str, Any]:
        ref = _extract_dialogue_reference(prompt)
        if not ref:
            return {"dialogue_ref": "", "whisper_hyp": None, "whisper_wer": None, "whisper_backend": self.backend}
        if self.model is None:
            return {"dialogue_ref": ref, "whisper_hyp": None, "whisper_wer": None, "whisper_backend": self.backend}
        try:
            if self.backend == "faster_whisper":
                segs, _ = self.model.transcribe(str(wav_path))
                hyp = " ".join(s.text.strip() for s in segs).strip()
            else:
                res = self.model.transcribe(str(wav_path))
                hyp = str(res.get("text", "")).strip()
            return {
                "dialogue_ref": ref,
                "whisper_hyp": hyp,
                "whisper_wer": _word_error_rate(ref, hyp),
                "whisper_backend": self.backend,
            }
        except Exception as exc:
            return {
                "dialogue_ref": ref,
                "whisper_hyp": None,
                "whisper_wer": None,
                "whisper_backend": f"error:{exc}",
            }


def _make_keyframe_strip_base64(frames_thwc: np.ndarray, num_thumbs: int = 5, thumb_h: int = 120) -> str:
    """Build a crisp horizontal 5-frame keyframe contact strip as an embedded base64 PNG."""
    T, H, W, _ = frames_thwc.shape
    indices = np.linspace(0, max(0, T - 1), num=min(num_thumbs, max(1, T))).round().astype(int)
    thumb_w = max(16, int(round(W * thumb_h / max(1, H))))
    strip = Image.new("RGB", (thumb_w * len(indices), thumb_h), (16, 18, 22))
    for k, idx in enumerate(indices):
        im = Image.fromarray(frames_thwc[int(idx)]).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        strip.paste(im, (k * thumb_w, 0))
    buf = io.BytesIO()
    strip.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_waveform_base64(audio_t2: np.ndarray, width: int = 420, height: int = 56) -> str:
    """Render stereo audio amplitude envelope thumbnail as embedded base64 PNG."""
    arr = np.asarray(audio_t2, dtype=np.float32)
    mono = arr.mean(axis=-1) if arr.ndim == 2 else arr
    img = Image.new("RGB", (width, height), (18, 21, 28))
    draw = ImageDraw.Draw(img)
    mid = height // 2
    draw.line([(0, mid), (width, mid)], fill=(45, 55, 70), width=1)
    if mono.size > 0:
        stride = max(1, mono.size // width)
        for x in range(width):
            seg = mono[x * stride : min(mono.size, (x + 1) * stride)]
            if seg.size == 0:
                continue
            amp = min(1.0, float(np.max(np.abs(seg))))
            dh = int(amp * (mid - 4))
            draw.line([(x, mid - dh), (x, mid + dh)], fill=(45, 212, 191), width=1)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_comparison_html(
    out_path: Path,
    arm_names: list[str],
    prompt_records: list[dict[str, Any]],
    per_item_metrics: dict[str, dict[str, dict[str, Any]]],
    arm_summary: dict[str, dict[str, float]],
    run_meta: dict[str, Any],
) -> None:
    """Generate a self-contained side-by-side HTML comparison board (dense hairline report styling)."""
    summary_rows = []
    for arm in arm_names:
        s = arm_summary.get(arm, {})
        summary_rows.append(
            f"<tr><td><code>{html.escape(arm)}</code></td>"
            f"<td>{s.get('vel_vid_cos', 0.0):.4f}</td>"
            f"<td>{s.get('vel_aud_cos', 0.0):.4f}</td>"
            f"<td>{s.get('vel_vid_mse', 0.0):.5f}</td>"
            f"<td>{s.get('sharpness_laplacian', 0.0):.1f}</td>"
            f"<td>{s.get('motion_smoothness', 0.0):.3f}</td>"
            f"<td>{s.get('audio_rms_dbfs', 0.0):.1f} dB</td>"
            f"<td>{s.get('av_onset_sync_corr', 0.0):.3f}</td>"
            f"<td>{('%.3f' % s['whisper_wer']) if s.get('whisper_wer') is not None else 'n/a'}</td></tr>"
        )

    prompt_cards = []
    for rec in prompt_records:
        pid = rec["id"]
        arm_cells = []
        for arm in arm_names:
            m = per_item_metrics.get(pid, {}).get(arm, {})
            strip_b64 = m.get("keyframe_strip_b64", "")
            wave_b64 = m.get("waveform_b64", "")
            mp4_rel = m.get("mp4_rel", "")
            wav_rel = m.get("wav_rel", "")
            wer_str = f"{m['whisper_wer']:.3f}" if m.get("whisper_wer") is not None else "n/a"
            arm_cells.append(
                f"""<div class="arm-card">
                  <div class="arm-head"><code>{html.escape(arm)}</code>
                    <span class="pill">vCos={m.get('vel_vid_cos', 0.0):.3f}</span>
                    <span class="pill">aCos={m.get('vel_aud_cos', 0.0):.3f}</span>
                    <span class="pill">smooth={m.get('motion_smoothness', 0.0):.2f}</span>
                    <span class="pill">WER={wer_str}</span>
                  </div>
                  <img class="strip" src="data:image/png;base64,{strip_b64}" alt="{html.escape(pid)} {html.escape(arm)}"/>
                  <img class="wave" src="data:image/png;base64,{wave_b64}" alt="waveform"/>
                  <div class="meta">RMS {m.get('audio_rms_dbfs', 0.0):.1f} dBFS · SNR {m.get('audio_snr_est_db', 0.0):.1f} dB · AV-Sync {m.get('av_onset_sync_corr', 0.0):.2f} · Sharp {m.get('sharpness_laplacian', 0.0):.0f}
                    {f' · <a href="{html.escape(mp4_rel)}">MP4</a>' if mp4_rel else ''}
                    {f' · <a href="{html.escape(wav_rel)}">WAV</a>' if wav_rel else ''}
                  </div>
                </div>"""
            )
        prompt_cards.append(
            f"""<section class="prompt-block">
              <h3>{html.escape(pid)} <span class="cat">[{html.escape(rec.get('category', 'eval'))}]</span></h3>
              <p class="prompt-text">{html.escape(rec.get('prompt_raw', ''))}</p>
              <div class="arm-grid">{''.join(arm_cells)}</div>
            </section>"""
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>HyperBridge-AV — Full-Precision BF16 Base MiniMax-H3 Evaluation Board</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #0f1116; color: #e5e7eb; }}
  h1, h2, h3 {{ margin: 0 0 10px 0; font-weight: 600; }}
  .sub {{ color: #9ca3af; font-size: 13px; margin-bottom: 18px; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border: 1px solid #262b36; padding: 7px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #171b24; color: #cbd5e1; }}
  .prompt-block {{ border: 1px solid #262b36; border-radius: 8px; padding: 14px; margin-bottom: 18px; background: #141820; }}
  .prompt-text {{ font-size: 13px; color: #cbd5e1; margin: 6px 0 12px 0; }}
  .cat {{ font-size: 12px; color: #38bdf8; font-weight: 400; }}
  .arm-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }}
  .arm-card {{ border: 1px solid #262b36; border-radius: 6px; padding: 10px; background: #0f131a; }}
  .arm-head {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; font-size: 12px; }}
  .pill {{ background: #1e293b; color: #93c5fd; padding: 2px 6px; border-radius: 4px; font-family: ui-monospace, monospace; }}
  .strip {{ width: 100%; border-radius: 4px; display: block; margin-bottom: 6px; }}
  .wave {{ width: 100%; height: 42px; object-fit: fill; border-radius: 4px; display: block; margin-bottom: 6px; }}
  .meta {{ font-size: 11.5px; color: #94a3b8; }}
  a {{ color: #38bdf8; text-decoration: none; }}
</style></head><body>
<h1>HyperBridge-AV — Full-Precision BF16 Base MiniMax-H3 Comparison Board</h1>
<div class="sub">Steps={run_meta['steps']} · Resolution={run_meta['width']}x{run_meta['height']} · Frames={run_meta['num_frames']} · Dense TORCH_SDPA · guidance_scale=1.0 · Full H3 Video+Audio VAEs (never TAEH3)</div>
<h2>Arm-Level Summary</h2>
<table><thead><tr><th>Arm</th><th>Vel Vid Cos</th><th>Vel Aud Cos</th><th>Vel Vid MSE</th><th>Sharpness</th><th>Motion Smooth</th><th>Audio RMS</th><th>AV-Sync</th><th>Whisper WER</th></tr></thead>
<tbody>{''.join(summary_rows)}</tbody></table>
<h2>Per-Prompt Side-by-Side Keyframes &amp; Audio</h2>
{''.join(prompt_cards)}
</body></html>
"""
    out_path.write_text(doc, encoding="utf-8")


def _denoise_one_arm_base_h3(
    dit: Any,
    prompt_embeds: torch.Tensor,
    init_v_rows: torch.Tensor,
    init_a_rows: torch.Tensor,
    num_vid_lat: int,
    lat_h: int,
    lat_w: int,
    num_aud_lat: int,
    steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Run exact 50-step Base H3 denoising (`guidance_scale=1.0`, video shift 12.0, audio shift 3.0)."""
    from fastvideo.forward_context import set_forward_context
    from fastvideo.models.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    v_sched = MiniMaxH3Scheduler(shift=12.0)
    a_sched = MiniMaxH3Scheduler(shift=3.0)
    v_sched.set_timesteps(steps, device=device)
    a_sched.set_timesteps(steps, device=device)

    L_txt = int(prompt_embeds.shape[1])
    patch_size = tuple(dit.patch_size)
    layout = build_minimal_t2va_layout(L_txt, num_vid_lat, lat_h, lat_w, num_aud_lat, patch_size=patch_size)
    seq_len = int(layout["sequence_length"].item())
    pos_ids = layout["position_ids"].to(device)
    tok_tags = layout["token_tags"].to(device)
    v_idx = layout["video_indices"].to(device)
    a_idx = layout["audio_indices"].to(device)
    t_idx = layout["text_indices"].to(device)

    lat_v = init_v_rows.clone().to(device=device, dtype=torch.float32)
    lat_a = init_a_rows.clone().to(device=device, dtype=torch.float32)
    enc = prompt_embeds.to(device=device, dtype=torch.bfloat16)

    probe_steps = {0, steps // 2, max(0, steps - 2)}
    probe_vels: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    with torch.no_grad():
        for idx, (tv, ta) in enumerate(zip(v_sched.timesteps, a_sched.timesteps, strict=True)):
            ut, it = build_t2va_row_timesteps(seq_len, layout["audio_indices"], float(tv.item()), float(ta.item()))
            with set_forward_context(current_timestep=idx, attn_metadata=None):
                v_vel, a_vel = dit(
                    hidden_states=lat_v[None],
                    audio_hidden_states=lat_a[None],
                    encoder_hidden_states=enc,
                    timestep=ut.to(device),
                    timestep_indices=it.to(device),
                    token_tags=tok_tags,
                    position_ids=pos_ids,
                    video_indices=v_idx,
                    audio_indices=a_idx,
                    text_indices=t_idx,
                )
            if idx in probe_steps:
                probe_vels[f"step_{idx}"] = (v_vel[0].detach().float().cpu(), a_vel[0].detach().float().cpu())
            lat_v = v_sched.step(v_vel[0].float(), tv, lat_v, return_dict=False)[0]
            lat_a = a_sched.step(a_vel[0].float(), ta, lat_a, return_dict=False)[0]

    return lat_v.cpu(), lat_a.cpu(), probe_vels


def _decode_all_with_full_h3_vaes(
    model_dir: Path,
    latent_jobs: list[dict[str, Any]],
    num_vid_lat: int,
    lat_h: int,
    lat_w: int,
    num_aud_lat: int,
    device: torch.device,
) -> None:
    """Phase B: Load FULL H3 Video VAE (`9.7 GiB`) + Audio VAE (`0.56 GiB`) ONCE (NEVER TAEH3!)."""
    from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.models.loader.component_loader import PipelineComponentLoader
    from fastvideo.pipelines.basic.minimax_h3.packing import unpack_audio_tokens, unpatchify_video_tokens
    from fastvideo.utils import verify_model_config_and_directory

    model_index = verify_model_config_and_directory(str(model_dir))
    fv_args = FastVideoArgs(
        model_path=str(model_dir),
        pipeline_config=MiniMaxH3PipelineConfig(),
        num_gpus=1,
        tp_size=1,
        sp_size=1,
        hsdp_shard_dim=1,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        vae_cpu_offload=False,
        pin_cpu_memory=False,
    )
    vae = PipelineComponentLoader.load_module(
        module_name="vae",
        component_model_path=str(model_dir / "vae"),
        transformers_or_diffusers=model_index["vae"][0],
        fastvideo_args=fv_args,
    ).to(device)
    audio_vae = PipelineComponentLoader.load_module(
        module_name="audio_vae",
        component_model_path=str(model_dir / "audio_vae"),
        transformers_or_diffusers=model_index["audio_vae"][0],
        fastvideo_args=fv_args,
    ).to(device)

    with torch.no_grad():
        for job in latent_jobs:
            with safe_open(str(job["latent_path"]), framework="pt", device="cpu") as f:
                lat_v_rows = f.get_tensor("lat_v_rows")
                lat_a_rows = f.get_tensor("lat_a_rows")

            v_lat = unpatchify_video_tokens(lat_v_rows, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2))
            v_lat = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
            out_pix = torch.empty(vae.decoded_pixel_shape(v_lat.shape), device="cpu", dtype=torch.float32)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                vae.decode_to_pixels(v_lat, out_pix)
            # AutoencoderKLMiniMaxH3.decode_to_pixels writes [0, 1] FP32 pixels directly!
            frames = (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()

            a_lat = unpack_audio_tokens(lat_a_rows, num_aud_lat)
            a_lat = audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))
            decoded_a = audio_vae.decode(a_lat).sample.float()  # [2, 1, T_wav]
            audio_t2 = decoded_a[:, 0].transpose(0, 1).contiguous().cpu().numpy()

            save_wav_stereo(job["wav_path"], audio_t2, sample_rate=int(audio_vae.sampling_rate))
            save_mp4_with_audio(job["mp4_path"], frames, wav_path=job["wav_path"], fps=VIDEO_FPS)
            job["frames"] = frames
            job["audio_t2"] = audio_t2

    del vae, audio_vae
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        for sub in ("vae", "audio_vae"):
            for sf in sorted((model_dir / sub).glob("*.safetensors")):
                try:
                    fd = os.open(str(sf.resolve()), os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_synthetic_eval_smoke(args: argparse.Namespace) -> None:
    """Smoke-test Phase B/C media export, optical-flow, audio/AV-sync, Whisper hook, and HTML board."""
    out_dir = args.output_dir
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    arms = ["teacher_qwen3vl_raw", "hyperbridge_stage1", "hyperbridge_stage3_subtext"]
    prompts = [
        {
            "id": "eval_0001",
            "category": "dialogue_en",
            "prompt_raw": "<d>Watch the crystal glass drop onto the cobblestone street!</d> Cinematic 480p tracking shot.",
        },
        {
            "id": "eval_0002",
            "category": "subtext_physics",
            "prompt_raw": "A cherry tree in winter as a heavy icicle snaps off a branch and hits the frozen pond below.",
        },
    ]

    whisper_eval = OptionalWhisperEvaluator()
    per_item: dict[str, dict[str, dict[str, Any]]] = {}
    rng = np.random.default_rng(42)

    T, H, W = 16, 128, 224
    T_wav = int(T / VIDEO_FPS * AUDIO_SAMPLE_RATE)
    t_axis = np.linspace(0.0, T / VIDEO_FPS, T_wav, dtype=np.float32)

    for p_idx, rec in enumerate(prompts):
        pid = rec["id"]
        per_item[pid] = {}
        ref_v_vel = torch.randn(32, 96)
        ref_a_vel = torch.randn(16, 32)
        for a_idx, arm in enumerate(arms):
            # Smoothly translating textured scene + synchronized speech-band tone burst
            frames = np.zeros((T, H, W, 3), dtype=np.uint8)
            for f in range(T):
                x0 = int(20 + f * 6 + a_idx * 4) % (W - 40)
                y0 = int(30 + (f * 2 + p_idx * 10) % (H - 40))
                frames[f, :, :, 0] = np.linspace(25, 110, W, dtype=np.uint8)[None, :]
                frames[f, :, :, 1] = np.linspace(35, 130, H, dtype=np.uint8)[:, None]
                frames[f, :, :, 2] = 75 + 20 * a_idx
                frames[f, y0 : y0 + 28, x0 : x0 + 36, :] = [235, 190, 90]
            env = 0.35 + 0.25 * np.sin(2.0 * np.pi * 2.5 * t_axis)
            sig = env * (0.6 * np.sin(2.0 * np.pi * 650.0 * t_axis) + 0.3 * np.sin(2.0 * np.pi * 1300.0 * t_axis))
            sig += 0.01 * rng.standard_normal(T_wav).astype(np.float32)
            audio_t2 = np.stack([sig, sig * 0.96], axis=-1)

            wav_path = media_dir / f"{pid}__{arm}.wav"
            mp4_path = media_dir / f"{pid}__{arm}.mp4"
            save_wav_stereo(wav_path, audio_t2)
            save_mp4_with_audio(mp4_path, frames, wav_path=wav_path)

            noise_scale = 0.0 if a_idx == 0 else (0.14 if a_idx == 1 else 0.08)
            v_vel = ref_v_vel + noise_scale * torch.randn_like(ref_v_vel)
            a_vel = ref_a_vel + noise_scale * torch.randn_like(ref_a_vel)
            vel_v_cos = float(F.cosine_similarity(v_vel, ref_v_vel, dim=-1).mean().item())
            vel_a_cos = float(F.cosine_similarity(a_vel, ref_a_vel, dim=-1).mean().item())
            vel_v_mse = float(F.mse_loss(v_vel, ref_v_vel).item())

            vis = compute_visual_and_flow_metrics(frames)
            motion_curve = vis.pop("_motion_energy_curve")
            aud = compute_audio_and_avsync_metrics(audio_t2, motion_curve)
            wsp = whisper_eval.evaluate_wav(wav_path, rec["prompt_raw"])

            per_item[pid][arm] = {
                "vel_vid_cos": vel_v_cos,
                "vel_aud_cos": vel_a_cos,
                "vel_vid_mse": vel_v_mse,
                **vis,
                **aud,
                **wsp,
                "mp4_rel": f"media/{mp4_path.name}",
                "wav_rel": f"media/{wav_path.name}",
                "keyframe_strip_b64": _make_keyframe_strip_base64(frames),
                "waveform_b64": _make_waveform_base64(audio_t2),
            }

    arm_summary: dict[str, dict[str, float | None]] = {}
    for arm in arms:
        items = [per_item[r["id"]][arm] for r in prompts]
        wers = [it["whisper_wer"] for it in items if it.get("whisper_wer") is not None]
        arm_summary[arm] = {
            k: float(np.mean([it[k] for it in items]))
            for k in ("vel_vid_cos", "vel_aud_cos", "vel_vid_mse", "sharpness_laplacian", "motion_smoothness", "audio_rms_dbfs", "av_onset_sync_corr")
        }
        arm_summary[arm]["whisper_wer"] = float(np.mean(wers)) if wers else None

    # Save stripped JSON (omit giant base64 strings from metrics JSON)
    clean_items = {
        pid: {arm: {k: v for k, v in d.items() if not k.endswith("_b64")} for arm, d in arms_d.items()}
        for pid, arms_d in per_item.items()
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps({"arm_summary": arm_summary, "per_prompt": clean_items}, indent=2))
    write_comparison_html(
        out_dir / "comparison_board.html",
        arms,
        prompts,
        per_item,
        arm_summary,  # type: ignore[arg-type]
        {"steps": args.steps, "width": W, "height": H, "num_frames": T},
    )
    print(f"[06_eval_base_h3] Synthetic eval smoke completed -> {out_dir / 'comparison_board.html'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("./data/eval_120.jsonl"))
    parser.add_argument("--arms-config", type=Path, default=None, help="JSON mapping arm_name -> {embeds_dir, refiner_ckpt(optional)}.")
    parser.add_argument("--model-dir", type=Path, default=Path("./models/base_h3_fl2va"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/eval_base_h3"))
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--steps", type=int, default=50, help="Base MiniMax-H3 denoising steps (50 default; 20/30 optional for sweeps).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompts", type=int, default=30)
    parser.add_argument("--reference-arm", type=str, default="teacher_qwen3vl_raw")
    parser.add_argument("--synthetic-eval-only", action="store_true", help="Smoke-test media export, metrics & HTML board without loading DiT.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["FASTVIDEO_FA4"] = "0"
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_eval_only:
        _run_synthetic_eval_smoke(args)
        return

    t0 = time.time()
    num_vid_lat, lat_h, lat_w, num_aud_lat = validate_h3_geometry(args.width, args.height, args.num_frames)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prompts = [json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_prompts is not None:
        prompts = prompts[: args.max_prompts]
    for i, r in enumerate(prompts):
        r.setdefault("id", f"eval_{i:04d}")
        r.setdefault("prompt_raw", r.get("prompt") or r.get("text") or "")

    if args.arms_config is None or not args.arms_config.is_file():
        raise FileNotFoundError(
            "Provide --arms-config JSON mapping arm names to precomputed conditioning directories "
            "(each containing `{id}.safetensors` with tensor `encoder_hidden_states`), or pass --synthetic-eval-only."
        )
    arms_spec: dict[str, dict[str, Any]] = json.loads(args.arms_config.read_text(encoding="utf-8"))
    arm_names = list(arms_spec.keys())

    # ---------------- PHASE A: Load Base H3 DiT ONCE -> Generate ALL latents ----------------
    import importlib.util

    spec = importlib.util.spec_from_file_location("stage2_loader", SCRIPT_DIR / "04_train_stage2_dit.py")
    assert spec is not None and spec.loader is not None
    s2 = importlib.util.module_from_spec(spec)
    sys.modules["stage2_loader"] = s2
    spec.loader.exec_module(s2)

    print(f"[06_eval_base_h3] Phase A: Loading Full-Precision BF16 Base H3 DiT ONCE ({len(prompts)} prompts x {len(arm_names)} arms, {args.steps} steps)...")
    dit = s2._load_full_base_h3_dit(args.model_dir, device=device)
    dit.eval()
    base_refiner_state = {
        k: v.detach().cpu().clone()
        for k, v in dit.state_dict().items()
        if k.startswith(("token_refiner.", "context_embedder."))
    }

    latents_dir = args.output_dir / "latents"
    media_dir = args.output_dir / "media"
    latents_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)

    num_v_rows = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_rows = num_aud_lat * 2
    latent_jobs: list[dict[str, Any]] = []
    vel_probes: dict[str, dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}

    for arm in arm_names:
        cfg_arm = arms_spec[arm]
        # Restore stock refiner, then optionally apply arm-specific unfrozen TokenRefiner checkpoint
        dit.load_state_dict(base_refiner_state, strict=False)
        if cfg_arm.get("refiner_ckpt"):
            ref_override: dict[str, torch.Tensor] = {}
            with safe_open(str(cfg_arm["refiner_ckpt"]), framework="pt", device="cpu") as f:
                for k in f.keys():
                    ref_override[_normalize_h3_key(k)] = f.get_tensor(k)
            dit.load_state_dict(ref_override, strict=False)

        emb_dir = Path(cfg_arm["embeds_dir"])
        for p_idx, rec in enumerate(prompts):
            pid = rec["id"]
            g = torch.Generator(device="cpu").manual_seed(args.seed + p_idx)
            init_v = torch.randn((num_v_rows, 24 * 1 * 2 * 2), generator=g, dtype=torch.float32)
            init_a = torch.randn((num_a_rows, 32), generator=g, dtype=torch.float32)

            with safe_open(str(emb_dir / f"{pid}.safetensors"), framework="pt", device="cpu") as f:
                enc = f.get_tensor("encoder_hidden_states")
            if enc.ndim == 2:
                enc = enc.unsqueeze(0)

            lat_v, lat_a, probes = _denoise_one_arm_base_h3(
                dit, enc, init_v, init_a, num_vid_lat, lat_h, lat_w, num_aud_lat, args.steps, device
            )
            lat_path = latents_dir / f"{pid}__{arm}.safetensors"
            save_file({"lat_v_rows": lat_v, "lat_a_rows": lat_a}, str(lat_path))
            vel_probes.setdefault(pid, {})[arm] = probes
            latent_jobs.append(
                {
                    "id": pid,
                    "arm": arm,
                    "prompt_raw": rec["prompt_raw"],
                    "latent_path": lat_path,
                    "mp4_path": media_dir / f"{pid}__{arm}.mp4",
                    "wav_path": media_dir / f"{pid}__{arm}.wav",
                }
            )
            print(f"  [Phase A] denoised {pid} / {arm} ({time.time() - t0:.1f}s)")

    # Unload 61.73 GiB Base H3 DiT completely before loading VAEs!
    del dit, base_refiner_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- PHASE B: Load Full H3 Video + Audio VAE ONCE ----------------
    print("[06_eval_base_h3] Phase B: Decoding all latents with FULL H3 Video+Audio VAEs (never TAEH3)...")
    _decode_all_with_full_h3_vaes(args.model_dir, latent_jobs, num_vid_lat, lat_h, lat_w, num_aud_lat, device)

    # ---------------- PHASE C: Automated Metrics & Comparison Board ----------------
    print("[06_eval_base_h3] Phase C: Computing visual, optical-flow, audio/AV-sync, velocity & Whisper metrics...")
    whisper_eval = OptionalWhisperEvaluator()
    per_item: dict[str, dict[str, dict[str, Any]]] = {}
    ref_arm = args.reference_arm if args.reference_arm in arm_names else arm_names[0]

    for job in latent_jobs:
        pid, arm = job["id"], job["arm"]
        frames = job["frames"]
        audio_t2 = job["audio_t2"]

        vis = compute_visual_and_flow_metrics(frames)
        motion_curve = vis.pop("_motion_energy_curve")
        aud = compute_audio_and_avsync_metrics(audio_t2, motion_curve)
        wsp = whisper_eval.evaluate_wav(job["wav_path"], job["prompt_raw"])

        # Latent-space velocity cosine/MSE vs native Qwen3-VL reference arm
        v_cos_l, a_cos_l, v_mse_l = [], [], []
        ref_p = vel_probes.get(pid, {}).get(ref_arm, {})
        cur_p = vel_probes.get(pid, {}).get(arm, {})
        for step_k, (vv, aa) in cur_p.items():
            if step_k in ref_p:
                rv, ra = ref_p[step_k]
                v_cos_l.append(float(F.cosine_similarity(vv, rv, dim=-1).mean().item()))
                a_cos_l.append(float(F.cosine_similarity(aa, ra, dim=-1).mean().item()))
                v_mse_l.append(float(F.mse_loss(vv, rv).item()))

        per_item.setdefault(pid, {})[arm] = {
            "vel_vid_cos": float(np.mean(v_cos_l)) if v_cos_l else 1.0,
            "vel_aud_cos": float(np.mean(a_cos_l)) if a_cos_l else 1.0,
            "vel_vid_mse": float(np.mean(v_mse_l)) if v_mse_l else 0.0,
            **vis,
            **aud,
            **wsp,
            "mp4_rel": f"media/{job['mp4_path'].name}",
            "wav_rel": f"media/{job['wav_path'].name}",
            "keyframe_strip_b64": _make_keyframe_strip_base64(frames),
            "waveform_b64": _make_waveform_base64(audio_t2),
        }

    arm_summary: dict[str, dict[str, Any]] = {}
    for arm in arm_names:
        items = [per_item[r["id"]][arm] for r in prompts if r["id"] in per_item and arm in per_item[r["id"]]]
        wers = [it["whisper_wer"] for it in items if it.get("whisper_wer") is not None]
        arm_summary[arm] = {
            k: float(np.mean([it[k] for it in items]))
            for k in ("vel_vid_cos", "vel_aud_cos", "vel_vid_mse", "sharpness_laplacian", "motion_smoothness", "audio_rms_dbfs", "av_onset_sync_corr")
        }
        arm_summary[arm]["whisper_wer"] = float(np.mean(wers)) if wers else None

    clean_items = {
        pid: {arm: {k: v for k, v in d.items() if not k.endswith("_b64")} for arm, d in arms_d.items()}
        for pid, arms_d in per_item.items()
    }
    (args.output_dir / "eval_metrics.json").write_text(json.dumps({"arm_summary": arm_summary, "per_prompt": clean_items}, indent=2))
    write_comparison_html(
        args.output_dir / "comparison_board.html",
        arm_names,
        prompts,
        per_item,
        arm_summary,  # type: ignore[arg-type]
        {"steps": args.steps, "width": args.width, "height": args.height, "num_frames": args.num_frames},
    )
    print(f"[06_eval_base_h3] Finished full evaluation in {time.time() - t0:.1f}s -> {args.output_dir / 'comparison_board.html'}")


if __name__ == "__main__":
    main()
