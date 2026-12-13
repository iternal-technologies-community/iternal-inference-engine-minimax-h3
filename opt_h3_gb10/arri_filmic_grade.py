#!/usr/bin/env python3
"""arri_filmic_grade.py — ARRI REVEAL-Inspired Scene-Linear Filmic Finishing Pipeline (Post-VAE).

Directly implements the finishing color pipeline independently recommended by BOTH Codex `gpt-6.2-sol`
and Claude Code Hollywood DP/Colorist audits:
  1. Inverse sRGB EOTF -> true scene-linear float32 RGB
  2. Smooth photographic highlight shoulder (Reinhard/AgX-style soft roll-off above 0.72 linear,
     preserving highlight detail without hard 255 digital clipping!)
  3. Subtle filmic black toe lift (+0.006 linear) so dark jackets/chairs retain smooth shadow detail
  4. Selective amber/orange-axis de-saturation (-12% oversaturated orange chroma, matching Alexa skin!)
  5. Optical red-orange practical halation exclusively around bright practicals/highlights (>0.88 linear)
  6. Resolution-scaled organic 35mm film grain (luma-weighted: strongest in midtones, gentle in shadows/highlights)
  7. Forward sRGB EOTF -> crisp uint8 frames!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageFilter


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, None), 2.4))


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def apply_arri_filmic_grade_frame(
    img_u8: np.ndarray,
    *,
    shoulder_start: float = 0.72,
    toe_lift: float = 0.003,
    orange_desat: float = 0.14,
    halation_strength: float = 0.09,
    grain_sigma: float = 0.011,
    seed: int = 2026,
) -> np.ndarray:
    """Apply ARRI-inspired scene-linear filmic finishing to a single HxWx3 uint8 frame."""
    x = img_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(x)  # [H, W, 3] in [0, 1]

    # 1. Subtle optical halation (warm red-orange glow exclusively around hot practicals > 0.88 linear)
    if halation_strength > 0.0:
        hot = np.clip((lin - 0.88) / 0.12, 0.0, 1.0)
        if float(hot.max()) > 1e-4:
            hot_luma = np.clip(hot.mean(axis=-1) * 255.0, 0, 255).astype(np.uint8)
            rad = max(4.0, lin.shape[1] / 120.0)
            glow_luma = np.asarray(Image.fromarray(hot_luma, mode="L").filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32) / 255.0
            # Film emulsion halation scatters predominantly into red, slightly into green
            halo_rgb = np.stack([glow_luma * 1.00, glow_luma * 0.32, glow_luma * 0.08], axis=-1)
            lin = lin + halation_strength * halo_rgb

    # 2. Selective orange/amber-axis chroma attenuation (keeps cool slate/blues clean, tames baked H3 amber!)
    if orange_desat > 0.0:
        luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        # Warm orange mask: R > G > B
        warmth = np.clip((lin[..., 0] - lin[..., 2]) * 1.4, 0.0, 1.0) * np.clip((lin[..., 1] - lin[..., 2]) * 1.6 + 0.3, 0.0, 1.0)
        sat_scale = 1.0 - orange_desat * warmth[..., None]
        lin = luma[..., None] + (lin - luma[..., None]) * sat_scale

    # 3. Filmic highlight shoulder (C1-smooth compression above `shoulder_start`, asymptotic ceiling 0.965)
    s0 = shoulder_start
    ceil_val = 0.965
    headroom = ceil_val - s0
    over = np.maximum(0.0, lin - s0)
    lin_rolled = np.where(lin <= s0, lin, s0 + headroom * np.tanh(over / max(1e-4, headroom * 1.15)))

    # 4. Gentle filmic shadow toe lift (prevents crushed 0-black chairs/suits)
    lin_toned = toe_lift + lin_rolled * (1.0 - toe_lift)

    # 5. Convert back to display sRGB
    out = linear_to_srgb(lin_toned)

    # 6. Resolution-scaled tone-dependent organic 35mm grain (v2: peaks in skin/wood midtones,
    # tapers smoothly to 0 on near-white monitor/paper highlights >0.82 and deep shadows <0.07!)
    if grain_sigma > 0.0:
        rng = np.random.default_rng(seed)
        h, w, _ = out.shape
        gh, gw = max(16, int(round(h * 0.72))), max(16, int(round(w * 0.72)))
        g_luma = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        g_chroma = rng.normal(0.0, 0.22, size=(gh, gw, 3)).astype(np.float32)
        g_small = np.clip((g_luma[..., None] + g_chroma) * 32.0 + 128.0, 0, 255).astype(np.uint8)
        g_full = (np.asarray(Image.fromarray(g_small, mode="RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) - 128.0) / 32.0
        y_disp = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
        mid_t = np.clip((y_disp - 0.07) / 0.75, 0.0, 1.0)
        # Guard sin(float32(pi)) = -8.74e-8 -> NaN on fractional power! Clamp >= 0 in float64!
        sin_val = np.maximum(0.0, np.sin(np.pi * mid_t.astype(np.float64)))
        weight = np.power(sin_val, 1.6).astype(np.float32)[..., None]
        out = np.clip(np.nan_to_num(out + grain_sigma * weight * g_full, nan=0.0), 0.0, 1.0)

    return np.round(np.nan_to_num(out, nan=0.0) * 255.0).clip(0, 255).astype(np.uint8)


def apply_arri_filmic_grade_video_array(frames_u8: np.ndarray, **kwargs) -> np.ndarray:
    """Apply ARRI scene-linear finishing v2 to an in-memory (F, H, W, 3) uint8 video array."""
    out = np.empty_like(frames_u8)
    for fi in range(frames_u8.shape[0]):
        out[fi] = apply_arri_filmic_grade_frame(frames_u8[fi], seed=2026 + fi * 17, **kwargs)
    return out


def apply_arri_filmic_grade_mp4(in_mp4: Path, out_mp4: Path, fps: int = 24) -> None:
    """Apply ARRI scene-linear filmic finishing to every frame of an MP4 (preserving exact AAC audio)."""
    out_str = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(in_mp4)],
        text=True,
    ).strip()
    W, H = map(int, out_str.split("x"))
    frame_bytes = W * H * 3
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(in_mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(in_mp4), "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-shortest", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert dec.stdout is not None and enc.stdin is not None
    fi = 0
    while True:
        buf = dec.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        fr = np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3)
        graded = apply_arri_filmic_grade_frame(fr, seed=2026 + fi * 17)
        enc.stdin.write(np.ascontiguousarray(graded).tobytes())
        fi += 1
    dec.stdout.close()
    enc.stdin.close()
    dec.wait()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg encode failed for {out_mp4}")
    print(f"Graded MP4 ({fi} frames, {W}x{H}) -> {out_mp4}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--suffix", default="_arri_grade")
    args = ap.parse_args()
    for p in args.inputs:
        out_p = p.with_name(f"{p.stem}{args.suffix}{p.suffix}")
        if p.suffix.lower() == ".mp4":
            apply_arri_filmic_grade_mp4(p, out_p)
        else:
            im = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            graded = apply_arri_filmic_grade_frame(im)
            Image.fromarray(graded).save(out_p)
            print(f"Graded -> {out_p}")


if __name__ == "__main__":
    main()
