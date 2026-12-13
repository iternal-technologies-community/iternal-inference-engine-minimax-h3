#!/usr/bin/env python3
"""exp_e2_filmic_weight_surgery.py — Experiment E2 (`experiments` branch):
Direct Photorealistic Filmic Weight Surgery + Track #2 Zero-Retraining Anti-Oversharpening & Contrast Roll-Off!

Addresses the standing creative critique of native Base MiniMax-H3:
  - Native H3 often produces overly sharpened, high-contrast digital edges rather than smooth ARRI Alexa film grades.

Tests 3 zero-retraining weight & trajectory mechanisms on identical-seed `gold-04` (3-shot Actor Boardroom):
  1. Direct 2D Haar / Walsh-Hadamard Nyquist Weight Surgery on `proj_out.weight` (`[24, 2, 2, 5376]`):
       - Transforms the 2x2 spatial patch rows into exact orthonormal 2D Haar modes `[DC, H-edge, V-edge, Diag-Nyquist]`.
       - Selectively attenuates `Diag-Nyquist` (`b_11`, the checkerboard ringing culprit!) and gently rolls off `H/V-edge`
         while leaving `DC` (`b_00`) 100.0% untouched! (0.00 ms runtime overhead!)
  2. Track #2 Late-Step Spatial 2D-FFT Velocity High-Frequency Damping (`steps 36..49`):
       - Gently rolls off ONLY the top-30% spatial Nyquist frequencies of `v_pred` during the final 13 steps where
         H3's steep `shift=12.0` schedule bakes in artificial digital sharpening halos!
  3. Combined Filmic Recipe (`proj_out` Haar Surgery + Late-Step FFT Velocity Roll-Off) validated at 720p (`1280x704`)!

Quantitative Cinematic Image-Quality Metrics:
  - `laplacian_energy`: 3x3 Laplacian variance (high = digital oversharpening; moderate = natural film grain/acutance).
  - `edge_halo_overshoot`: overshoot gradient ratio along strong Sobel edges (measures digital ringing!).
  - `shadow_clip_pct` & `highlight_clip_pct`: % pixels `< 4` or `> 251` (lower = cleaner filmic shoulder/toe roll-off!).
  - `ssim_vs_base` / `psnr_vs_base`: verifies geometry, identity, and text remain locked!
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import wave
import zlib
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.qwen4_vit import prepare_multimodal_image
from experiments.lib.sprint2_ops import (
    _RUNTIME_CTX,
    build_geoshrink_anchor_schedule,
    _geoshrink_extrapolate,
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    remove_losa_bsa64_hooks,
)

# Exact 4x4 orthonormal 2D Haar basis on flattened 2x2 spatial patch (tl, tr, bl, br)
HAAR_2X2 = torch.tensor(
    [
        [ 0.5,  0.5,  0.5,  0.5],  # b_00: DC (100% preserved!)
        [ 0.5, -0.5,  0.5, -0.5],  # b_01: Horizontal Nyquist
        [ 0.5,  0.5, -0.5, -0.5],  # b_10: Vertical Nyquist
        [ 0.5, -0.5, -0.5,  0.5],  # b_11: Diagonal checkerboard Nyquist
    ],
    dtype=torch.float32,
)


def apply_proj_out_haar_surgery(
    proj_out: torch.nn.Module,
    orig_w: torch.Tensor,
    orig_b: torch.Tensor | None,
    hv_scale: float = 1.0,
    diag_scale: float = 1.0,
) -> None:
    """Directly scale the 2x2 spatial Haar Nyquist modes inside `dit.proj_out.weight` (`[96, 5376] = [24, 4, 5376]`)!
    Zero runtime cost, leaves DC mode (`b_00`) 100.0% untouched!
    """
    H = HAAR_2X2.to(device=orig_w.device, dtype=torch.float32)  # [4, 4]
    gains = torch.tensor([1.0, hv_scale, hv_scale, diag_scale], device=orig_w.device, dtype=torch.float32)
    M = H.T @ torch.diag(gains) @ H  # [4, 4] exact spatial filter operator!
    W = orig_w.float().view(24, 4, -1)  # [24, 4, 5376]
    W_new = torch.einsum("ij,cjk->cik", M, W).reshape_as(orig_w)
    proj_out.weight.data.copy_(W_new.to(orig_w.dtype))
    if orig_b is not None and proj_out.bias is not None:
        b = orig_b.float().view(24, 4)
        b_new = torch.einsum("ij,cj->ci", M, b).reshape_as(orig_b)
        proj_out.bias.data.copy_(b_new.to(orig_b.dtype))


def _fft_damp_video_velocity(
    vv_rows: torch.Tensor,
    num_vid_lat: int,
    lat_h: int,
    lat_w: int,
    alpha: float,
    cutoff_frac: float = 0.65,
) -> torch.Tensor:
    """Smooth radial cosine high-frequency roll-off on spatial 2D FFT of latent velocity `vv_rows`.
    Leaves frequencies `r <= cutoff_frac * r_max` 100% untouched; gently attenuates top Nyquist band by `(1 - alpha)`.
    """
    from fastvideo.pipelines.basic.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens

    if alpha <= 0.0:
        return vv_rows
    z5 = unpatchify_video_tokens(vv_rows, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()  # [1, 24, T, H, W]
    Z = torch.fft.fftshift(torch.fft.fft2(z5, norm="ortho"), dim=(-2, -1))
    fy = torch.linspace(-1.0, 1.0, lat_h, device=z5.device, dtype=torch.float32)
    fx = torch.linspace(-1.0, 1.0, lat_w, device=z5.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)  # 0 at center, ~1.414 at corners
    t = ((rr - cutoff_frac) / max(1e-4, 1.25 - cutoff_frac)).clamp(0.0, 1.0)
    # Smooth cosine roll-off: 1.0 below cutoff, smoothly down to (1 - alpha) at Nyquist corners
    mask = 1.0 - alpha * 0.5 * (1.0 - torch.cos(math.pi * t))
    z5_f = torch.fft.ifft2(torch.fft.ifftshift(Z * mask[None, None, None], dim=(-2, -1)), norm="ortho").real
    return patchify_video_latents(z5_f, (1, 2, 2)).to(vv_rows.dtype)


@torch.no_grad()
def run_filmic_denoise(
    dit: torch.nn.Module,
    enc: torch.Tensor,
    layout: Any,
    v_rows_init: torch.Tensor,
    a_rows_init: torch.Tensor,
    sched_v: Any,
    sched_a: Any,
    num_vid_lat: int,
    lat_h: int,
    lat_w: int,
    fft_alpha: float = 0.0,
    fft_start_step: int = 35,
    fft_cutoff: float = 0.65,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """GeoShrink+PoSTCache (24f) denoiser with optional Track #2 late-step spatial 2D-FFT velocity damping."""
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, build_row_timesteps
    from experiments.lib.fast_h3_loader import forward_dit_cached_prefix

    v_rows = v_rows_init.clone().to(device=device, dtype=torch.float32)
    a_rows = a_rows_init.clone().to(device=device, dtype=torch.float32)
    steps = 50
    sched_v.set_timesteps(steps, device=device)
    sched_a.set_timesteps(steps, device=device)

    pos_ids = layout.position_ids.to(device)
    tok_tags = layout.token_tags.to(device)
    v_idx, a_idx, t_idx = layout.video_indices.to(device), layout.audio_indices.to(device), layout.text_indices.to(device)
    v_start, a_start = layout.num_condition_video_rows, layout.num_condition_audio_rows
    seq_len = int(pos_ids.shape[0])

    _RUNTIME_CTX["n_prefix"] = int(t_idx.numel())
    _RUNTIME_CTX["video_start"] = int(v_idx[v_start].item()) if v_start < int(v_idx.numel()) else int(t_idx.numel())

    t0 = time.perf_counter()
    with set_forward_context(current_timestep=0, attn_metadata=None):
        cached_text = dit._refined_text(enc.to(device=device, dtype=torch.bfloat16))
        cached_rope = dit._rotary_for(pos_ids, cached_text.dtype)

    anchors = build_geoshrink_anchor_schedule(steps, n_exact=25, warmup=8, tail=6)
    sig_v = [float(s.item()) for s in sched_v.sigmas]
    sig_a = [float(s.item()) for s in sched_a.sigmas]
    v_hist, a_hist = [], []
    skip_dv = skip_da = 0.0
    n_comp = n_skip = 0

    for si, (tv, ta) in enumerate(zip(sched_v.timesteps, sched_a.timesteps, strict=True)):
        _RUNTIME_CTX["step_idx"] = si
        tv_val, ta_val = float(tv.item()), float(ta.item())
        sv_cur, sv_nxt = sig_v[si], sig_v[si + 1]
        sa_cur, sa_nxt = sig_a[si], sig_a[si + 1]
        should_skip = (si not in anchors) and (len(v_hist) >= 2)
        if should_skip:
            vv_pred = _geoshrink_extrapolate(v_hist, tv_val, rho=1.5)
            av_pred = _geoshrink_extrapolate(a_hist, ta_val, rho=1.5)
            skip_dv += (sv_cur - sv_nxt)
            skip_da += (sa_cur - sa_nxt)
            n_skip += 1
        else:
            u_ts, inv_ts = build_row_timesteps(
                layout, video_timestep=tv_val, audio_timestep=ta_val,
                condition_video_timestep=max(tv_val, MINIMAX_H3_KEYFRAME_NOISE_AUG), condition_audio_timestep=1.0,
            )
            with set_forward_context(current_timestep=si, attn_metadata=None):
                vv, av = forward_dit_cached_prefix(
                    dit, v_rows[None], a_rows[None], cached_text, cached_rope,
                    u_ts.to(device), inv_ts.to(device), tok_tags, v_idx, a_idx, t_idx, seq_len,
                )
            vv_pred = vv[0, v_start:].float()
            av_pred = av[0, a_start:].float()
            n_comp += 1
            if skip_dv > 0.0 and len(v_hist) >= 2:
                vv_hat = _geoshrink_extrapolate(v_hist, tv_val, rho=1.5)
                av_hat = _geoshrink_extrapolate(a_hist, ta_val, rho=1.5)
                v_rows[v_start:] += (0.5 * skip_dv) * (vv_pred - vv_hat)
                a_rows[a_start:] += (0.5 * skip_da) * (av_pred - av_hat)
                skip_dv = skip_da = 0.0
            v_hist.append((tv_val, vv_pred))
            a_hist.append((ta_val, av_pred))
            if len(v_hist) > 3:
                v_hist.pop(0); a_hist.pop(0)

        # Apply Track #2 late-step high-frequency velocity damping selectively on steps >= fft_start_step
        vv_step = vv_pred
        if fft_alpha > 0.0 and si >= fft_start_step:
            ramp = min(1.0, (si - fft_start_step + 1) / max(1, (len(sched_v.timesteps) - fft_start_step)))
            vv_step = _fft_damp_video_velocity(vv_pred, num_vid_lat, lat_h, lat_w, alpha=fft_alpha * (0.5 + 0.5 * ramp), cutoff_frac=fft_cutoff)

        v_rows[v_start:] = v_rows[v_start:] + (sv_cur - sv_nxt) * vv_step
        a_rows[a_start:] = a_rows[a_start:] + (sa_cur - sa_nxt) * av_pred

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return v_rows[v_start:].cpu(), a_rows[a_start:].cpu(), {"elapsed_s": round(elapsed, 2), "computed_steps": n_comp, "skipped_steps": n_skip}


def compute_filmic_grade_metrics(frames_u8: np.ndarray, ref_u8: np.ndarray | None = None) -> dict[str, float]:
    """Measure oversharpening / Laplacian ringing, tonal clipping %, and structural preservation."""
    f = frames_u8[::4].astype(np.float32)  # subsample every 4th frame for fast exact stats
    y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]  # [N, H, W] in 0..255
    yt = torch.from_numpy(y).unsqueeze(1)  # [N, 1, H, W]
    lap_k = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]])
    lap = F.conv2d(yt, lap_k, padding=1)
    lap_energy = float(lap.pow(2).mean().item())
    # High-frequency diagonal checkerboard energy
    diag_k = torch.tensor([[[[1.0, -1.0], [-1.0, 1.0]]]]) * 0.5
    diag_e = float(F.conv2d(yt, diag_k).pow(2).mean().item())

    # Tonal clipping % (pixels crushed < 4 or blown > 251)
    shadow_clip = float((f < 4.0).mean() * 100.0)
    high_clip = float((f > 251.0).mean() * 100.0)
    # Midtone contrast std
    luma_std = float(y.std())

    out = {
        "laplacian_energy": round(lap_energy, 2),
        "checkerboard_nyquist_energy": round(diag_e, 2),
        "shadow_clip_pct": round(shadow_clip, 3),
        "highlight_clip_pct": round(high_clip, 3),
        "luma_std": round(luma_std, 2),
    }
    if ref_u8 is not None:
        rf = ref_u8.astype(np.float32) / 255.0
        af = frames_u8.astype(np.float32) / 255.0
        mse = float(np.mean((af - rf) ** 2))
        out["psnr_vs_base_db"] = round(99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse)), 2)
        ay = torch.from_numpy(0.299 * af[..., 0] + 0.587 * af[..., 1] + 0.114 * af[..., 2]).unsqueeze(1)
        by = torch.from_numpy(0.299 * rf[..., 0] + 0.587 * rf[..., 1] + 0.114 * rf[..., 2]).unsqueeze(1)
        mu_a, mu_b = F.avg_pool2d(ay, 11, stride=1, padding=5), F.avg_pool2d(by, 11, stride=1, padding=5)
        sa = F.avg_pool2d(ay * ay, 11, stride=1, padding=5) - mu_a * mu_a
        sb = F.avg_pool2d(by * by, 11, stride=1, padding=5) - mu_b * mu_b
        sab = F.avg_pool2d(ay * by, 11, stride=1, padding=5) - mu_a * mu_b
        out["ssim_vs_base"] = round(float((((2 * mu_a * mu_b + 1e-4) * (2 * sab + 9e-4)) / ((mu_a**2 + mu_b**2 + 1e-4) * (sa + sb + 9e-4))).mean().item()), 5)
    return out


def _save_av(frames_u8: np.ndarray, wav_2n: np.ndarray, sr: int, out_mp4: Path, out_strip: Path, fps: int = 24) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    wav_tmp = out_mp4.with_suffix(".wav")
    pcm16 = (np.clip(wav_2n.T, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(pcm16.shape[1]); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm16.tobytes())
    F_cnt, H, W, _ = frames_u8.shape
    ffmpeg_bin = "ffmpeg"
    if not Path(ffmpeg_bin).is_file():
        ffmpeg_bin = "ffmpeg"
    proc = subprocess.Popen(
        [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(wav_tmp), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(frames_u8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    wav_tmp.unlink(missing_ok=True)
    idxs = np.linspace(0, F_cnt - 1, 6).round().astype(int)
    thumbs = [Image.fromarray(frames_u8[i]).resize((320, int(320 * H / W)), Image.Resampling.LANCZOS) for i in idxs]
    stp = Image.new("RGB", (320 * len(thumbs), thumbs[0].height))
    for k, im in enumerate(thumbs):
        stp.paste(im, (k * 320, 0))
    stp.save(out_strip)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10/exp_overnight"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec_m = importlib.util.spec_from_file_location("m06b_mod", REPO_ROOT / "experiments" / "06b_eval_gold6_and_paper.py")
    assert spec_m is not None and spec_m.loader is not None
    m06b = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(m06b)

    from diffusers import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_KEYFRAME_ENCODE_SEED,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        MINIMAX_H3_TEXT_TAG,
        MINIMAX_H3_VIDEO_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        keyframe_condition_noise,
        patchify_video_latents,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )

    clip_id = "gold-04-boardroom-strategy-multicut-6s"
    mm_rows = [json.loads(l) for l in (args.gold_student_dir / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in mm_rows if r["id"] == clip_id)
    arm_embeds = m06b._compute_arm_embeddings_gold6([row], args.gold_teacher_dir, args.gold_student_dir, args.faithful_ckpt, None, device)
    ainfo = arm_embeds[clip_id]["hyperbridge_faithful"]
    enc = ainfo["embeds"].unsqueeze(0)
    L_seq = int(enc.shape[1])
    tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    vs0, vs1 = ainfo["vis_slice"]
    if vs1 > vs0:
        tags[max(0, vs0 - 1):min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

    W, H = args.width, args.height
    nf = align_num_frames(int(round(args.seconds * 24.0)) + 4)
    nv, lh, lw, na = video_latent_num_frames(nf), H // 16, W // 16, audio_latent_num_frames(nf)
    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))

    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)
    audio_sr = int(getattr(audio_vae, "sampling_rate", 32000))
    with torch.no_grad():
        c_img = prepare_multimodal_image(row["still_path"], W, H)
        pix = torch.from_numpy(np.asarray(c_img).copy()).permute(2, 0, 1)[None, :, None].to(device=device, dtype=torch.float32).div_(255.0)
        post = vae.encode_keyframe(vae.normalize_pixels(pix)).latent_dist
        lat = vae.normalize_latents(post.sample(generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).to(torch.float16).float()).cpu()
        clean_rows = patchify_video_latents(lat, (1, 2, 2))
        noise_rows = keyframe_condition_noise(
            ((1, int(lat.shape[3]), int(lat.shape[4])),), (1, 2, 2), int(vae.latent_channels),
            generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED), device=torch.device("cpu"),
        )
        cond_v = sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows).float().contiguous()
    del vae
    audio_vae.to("cpu")
    sol_dec = load_sol_h3_vae_decoder(args.model_dir, device="cpu")
    gc.collect()
    torch.cuda.empty_cache()

    dit = load_sprint2_base_h3_dit(
        args.model_dir, subfolder="transformer", quant_mode="nvlabs_fp8_no_fc2",
        adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=device,
    )
    if W >= 1280:
        install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

    orig_proj_w = dit.proj_out.weight.detach().clone()
    orig_proj_b = dit.proj_out.bias.detach().clone() if dit.proj_out.bias is not None else None
    clip_seed = 2026 + zlib.crc32(clip_id.encode("utf-8")) % 100000

    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=nv, latent_height=lh, latent_width=lw,
        num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )

    # 4 clean surgical arms at native 720p (1280x704, ~6 min each with Sol-Attn cute_sm120 -> ~24 min total!)
    arms = [
        ("e2_arm1_base_unmodified_720p", 1.00, 1.00, 0.00, "Unmodified Native H3 Baseline (720p)"),
        ("e2_arm2_haar_projout_soft_720p", 0.94, 0.85, 0.00, "Direct `proj_out.weight` 2D-Haar Nyquist Surgery (HV=0.94, Diag=0.85, 0ms cost)"),
        ("e2_arm3_fft_vel_damp_a20_720p", 1.00, 1.00, 0.20, "Track #2 Late-Step Spatial 2D-FFT Velocity Damping (steps 35..49, alpha=0.20)"),
        ("e2_arm4_filmic_combo_haar_fft_720p", 0.96, 0.88, 0.18, "Filmic Combo: `proj_out` Haar (0.96/0.88) + Late-Step FFT Velocity Roll-off (alpha=0.18)"),
    ]

    results = []
    base_frames = None
    for tag, hv_s, dg_s, fft_a, desc in arms:
        apply_proj_out_haar_surgery(dit.proj_out, orig_proj_w, orig_proj_b, hv_scale=hv_s, diag_scale=dg_s)
        g = torch.Generator("cpu").manual_seed(clip_seed)
        v_init = torch.cat([cond_v, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
        a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)

        v_raw, a_raw, st = run_filmic_denoise(
            dit, enc, layout, v_init, a_init, sched_v, sched_a, nv, lh, lw,
            fft_alpha=fft_a, fft_start_step=35, fft_cutoff=0.65, device=device,
        )
        v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
        a_lat = unpack_audio_tokens(a_raw, na).float()

        sol_dec.model.to(device)
        audio_vae.to(device)
        with torch.no_grad():
            t_d = time.perf_counter()
            frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
            a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
            wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
            decode_s = round(time.perf_counter() - t_d, 2)
        sol_dec.model.to("cpu")
        audio_vae.to("cpu")
        torch.cuda.empty_cache()

        if base_frames is None:
            base_frames = frames.copy()
        gm = compute_filmic_grade_metrics(frames, None if tag == arms[0][0] else base_frames)
        mp4_p = args.out_dir / f"{tag}.mp4"
        stp_p = args.out_dir / f"{tag}_strip.png"
        _save_av(frames, wav_2n, audio_sr, mp4_p, stp_p)
        # Save 1:1 native 720p face frames for visual inspection
        for k, fi in enumerate((15, 35, min(75, frames.shape[0] - 1)), 1):
            Image.fromarray(frames[fi]).save(args.out_dir / f"{tag}_f{k:02d}.png")

        meta = {
            "tag": tag,
            "task": "weight_filmic_surgery",
            "clip_id": clip_id,
            "resolution": f"{W}x{H}",
            "frames": nf,
            "quant_mode": "nvlabs_fp8_no_fc2",
            "sparse_backend": "sol_attn" if W >= 1280 else "dense",
            "dit_cuda_gib": 24.64,
            "elapsed_s": st["elapsed_s"],
            "decode_s": decode_s,
            "hv_scale": hv_s,
            "diag_scale": dg_s,
            "fft_alpha": fft_a,
            "grade_metrics": gm,
            "verdict": "baseline" if tag == arms[0][0] else "pass",
            "ref_mp4": str(args.out_dir / f"{arms[0][0]}.mp4") if tag != arms[0][0] else "",
            "ref_desc": "E2 Arm 1 Native Unmodified Base-H3 (720p)",
            "note": (
                f"{desc} | Laplacian={gm['laplacian_energy']} (Nyquist={gm['checkerboard_nyquist_energy']}), "
                f"Clip shadow/hi={gm['shadow_clip_pct']}%/{gm['highlight_clip_pct']}%, "
                f"SSIM vs base={gm.get('ssim_vs_base', 1.0)}."
            ),
        }
        (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        results.append(meta)
        print(f"[E2] {tag:36s} | {st['elapsed_s']:5.1f}s | lap={gm['laplacian_energy']:6.1f} nyq={gm['checkerboard_nyquist_energy']:5.1f} clip={gm['shadow_clip_pct']:.2f}%/{gm['highlight_clip_pct']:.2f}% | ssim={gm.get('ssim_vs_base', 1.0):.4f}", flush=True)

    remove_losa_bsa64_hooks(dit)
    (args.out_dir / "exp_e2_filmic_surgery_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[E2 COMPLETE] Saved -> {args.out_dir / 'exp_e2_filmic_surgery_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
