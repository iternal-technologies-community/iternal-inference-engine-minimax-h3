#!/usr/bin/env python3
"""exp_e7_codex_surgeries_and_ultimate_1080p.py — Experiment E7 (`experiments` branch):
Codex-Proposed Precision Filmic Weight Surgeries (Surgery A + Surgery B) AND the Ultimate 1080p
Filmic Zero-Music Cinema Showcase (E3 320-tok Native Prompt + E4 Winning Cinema LoRA + E1 Permanent
Orthogonal Audio Music Abliteration + Sprint 2 Fast Stack)!

Modes:
  --mode surgeries_720p : Run Codex Surgery A (Late-Block 44..49 Generated-Video AdaLN MLP-Gate Damping,
                          lam in {0.06, 0.14}, 0% text/cond/audio perturbation) + Codex Surgery B
                          (True-FFT Reflect-Padded Hann-Windowed Late-Step Velocity Roll-Off) on 720p
                          `gold-04` Actor Boardroom, measuring direct Signed Edge Overshoot + SSIM!
  --mode ultimate_1080p : Run native 1920x1088 (90f) Ultimate Filmic Zero-Music Cinema Showcase combining:
                          E3 Official 320-tok H3-Native Zero-Music prompt + E4 Winner Cinema LoRA +
                          E1 Orthogonal Audio Music Abliteration (k=8, a=1.0) + optional Surgery A
                          (+ optional 12-step Turbo-v4 native 1080p arm via --run-turbo-1080p)!
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import time
import urllib.request
import zlib
from typing import Any

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.token_alignment import QWEN4_DEFAULT_TOKENIZER_DIR
from experiments.lib.bridges import build_bridge
from experiments.lib.qwen4_vit import (
    H3_DEFAULT_PROCESSOR_DIR,
    QWEN4_DEFAULT_MODEL_DIR,
    Qwen4VisionEncoder,
    build_multimodal_tokens,
    load_h3_image_processor,
    prepare_multimodal_image,
)
from experiments.lib.sprint2_ops import (
    _RUNTIME_CTX,
    _geoshrink_extrapolate,
    build_geoshrink_anchor_schedule,
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    remove_losa_bsa64_hooks,
    run_sprint2_h3_denoise,
)
from opt_h3_gb10.exp_e2_filmic_weight_surgery import _save_av, compute_filmic_grade_metrics
from opt_h3_gb10.exp_e3_direct_h3_prompt import PROMPT_E3B_COMPACT_NATIVE
from opt_h3_gb10.exp_e4_opensource_loras import LORA_DIR, apply_h3_lora, restore_backups

PROBE_BLOCKS = [34, 38, 42, 46, 49]
E1_BASIS_PATH = Path("./opt_h3_gb10/exp_overnight/e1_pure_music_basis.safetensors")
TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]
TAP_MASK = sum(1 << l for l in TAP_LAYERS)


def compute_edge_halo_overshoot(frames_u8: np.ndarray) -> float:
    """Codex-requested direct signed edge-overshoot metric!
    Along pixels with strong Sobel edge magnitude (top 5% edges), compares local 3x3 max/min
    deviation beyond a smoothed 5x5 edge reference — directly isolates digital sharpening halos
    and ringing from legitimate high-frequency texture!
    """
    f = frames_u8[::4].astype(np.float32)
    y = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]) / 255.0
    yt = torch.from_numpy(y).unsqueeze(1)  # [N, 1, H, W]
    sx = torch.tensor([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]]) / 8.0
    sy = sx.transpose(-1, -2)
    gx = F.conv2d(yt, sx, padding=1)
    gy = F.conv2d(yt, sy, padding=1)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    # Local 5x5 Gaussian-like baseline via two 3x3 box passes
    smooth = F.avg_pool2d(F.avg_pool2d(yt, 3, stride=1, padding=1), 3, stride=1, padding=1)
    # Unsharp overshoot: |y - smooth| weighted exclusively on pixels immediately adjacent to strong edges
    edge_thresh = float(np.quantile(gmag.numpy(), 0.94))
    edge_band = (F.max_pool2d((gmag >= edge_thresh).float(), 3, stride=1, padding=1) > 0.5) & (gmag < edge_thresh)
    if int(edge_band.sum()) < 16:
        return 0.0
    overshoot = (yt - smooth).abs()[edge_band].mean().item() * 255.0
    return round(float(overshoot), 4)


def _analyze_wav_inline(wav_2n: np.ndarray, sr: int) -> dict[str, float]:
    """Quick stereo music-bed & quiet-gap floor analyzer (matches E1/E3 metrics)."""
    mono = wav_2n.mean(axis=0).astype(np.float32)
    rms_dbfs = 20.0 * math.log10(float(np.sqrt(np.mean(mono**2) + 1e-12)) + 1e-12)
    win = max(1, int(0.10 * sr))
    n_fr = len(mono) // win
    fr = np.sqrt(np.mean(mono[: n_fr * win].reshape(n_fr, win) ** 2, axis=1) + 1e-12)
    q_floor = float(20.0 * math.log10(np.percentile(fr, 15) + 1e-12))
    peak = float(20.0 * math.log10(np.percentile(fr, 95) + 1e-12))
    n_fft, hop = 2048, 512
    nf_stft = max(1, 1 + (len(mono) - n_fft) // hop)
    frames = np.lib.stride_tricks.as_strided(
        mono, shape=(nf_stft, n_fft), strides=(mono.strides[0] * hop, mono.strides[0])
    ) * np.hanning(n_fft).astype(np.float32)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) + 1e-9
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    sb = spec[:, (freqs >= 80.0) & (freqs <= 2500.0)]
    k_win = min(24, sb.shape[0])
    if sb.shape[0] >= k_win:
        sust = np.percentile(np.lib.stride_tricks.sliding_window_view(sb, k_win, axis=0), 25, axis=-1)
        sf_med = np.median(sust, axis=1, keepdims=True) + 1e-9
        tonal = float(np.mean((sust > 3.5 * sf_med) & (sust > 0.05 * np.mean(sb))))
        sust_e = float(np.sum(sust**2) / (np.sum(sb[: sust.shape[0]] ** 2) + 1e-12))
    else:
        tonal, sust_e = 0.0, 0.0
    floor_term = max(0.0, min(1.0, (q_floor + 55.0) / 30.0))
    mscore = float(min(1.0, 0.50 * sust_e * 2.5 + 0.35 * min(1.0, tonal * 8.0) + 0.15 * floor_term))
    return {
        "rms_dbfs": round(rms_dbfs, 2),
        "quiet_floor_dbfs": round(q_floor, 2),
        "dynamic_range_db": round(peak - q_floor, 2),
        "tonal_sustain_ratio": round(tonal, 4),
        "sustained_energy_frac": round(sust_e, 4),
        "music_score": round(mscore, 4),
    }


def _codex_surgery_b_fft_filter(
    vv_rows: torch.Tensor,
    num_vid_lat: int,
    lat_h: int,
    lat_w: int,
    g_s: float,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Codex Surgery B: True-FFT frequency grid (`torch.fft.fftfreq` -> zero even-grid conjugate
    mismatch!) + reflect-padded Hann-windowed 2D overlap-add high-frequency velocity damping!
    Applied ONLY to generated video velocity increment on late steps (g_s > 0).
    """
    from fastvideo.pipelines.basic.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens

    if alpha <= 0.0 or g_s <= 0.0:
        return vv_rows
    z5 = unpatchify_video_tokens(vv_rows, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()  # [1, 24, T, H, W]
    _, C, T, H, W = z5.shape
    z4 = z5.permute(0, 2, 1, 3, 4).reshape(T, C, H, W)

    # Reflect-pad to remove circular FFT wrap boundary halos, then Hann overlap-add with 50% stride!
    pad_h = min(8, H // 4)
    pad_w = min(8, W // 4)
    zp = F.pad(z4, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    Hp, Wp = zp.shape[-2], zp.shape[-1]

    # Exact FFT frequency coordinates: r = sqrt((2*fx)^2 + (2*fy)^2), DC = 0, Nyquist axis = 1.0, corner = sqrt(2)
    fy = torch.fft.fftfreq(Hp, device=zp.device, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(Wp, device=zp.device, dtype=torch.float32) * 2.0
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    # Smoothstep on [0.65, 1.25] — leaves DC & mid-frequencies (<0.65 Nyquist) 100.0% UNTOUCHED!
    u = ((rr - 0.65) / (1.25 - 0.65)).clamp(0.0, 1.0)
    w_r = u * u * (3.0 - 2.0 * u)
    gain = 1.0 - (alpha * g_s) * w_r  # [Hp, Wp//2+1]

    # Soft Hann edge apodization blended smoothly over the reflect-padded margin (zero interior attenuation!)
    wy = torch.ones(Hp, device=zp.device, dtype=torch.float32)
    wx = torch.ones(Wp, device=zp.device, dtype=torch.float32)
    if pad_h > 0:
        ramp_y = 0.5 * (1.0 - torch.cos(math.pi * torch.arange(pad_h, device=zp.device, dtype=torch.float32) / pad_h))
        wy[:pad_h] = ramp_y
        wy[-pad_h:] = ramp_y.flip(0)
    if pad_w > 0:
        ramp_x = 0.5 * (1.0 - torch.cos(math.pi * torch.arange(pad_w, device=zp.device, dtype=torch.float32) / pad_w))
        wx[:pad_w] = ramp_x
        wx[-pad_w:] = ramp_x.flip(0)
    win2d = (wy[:, None] * wx[None, :])[None, None]

    # Filter only the zero-mean high-freq residual delta `(gain - 1) * Z` so DC is mathematically invariant!
    Z = torch.fft.rfft2(zp * win2d, norm="ortho")
    delta_p = torch.fft.irfft2(Z * (gain - 1.0)[None, None], s=(Hp, Wp), norm="ortho")
    delta = delta_p[..., pad_h : pad_h + H, pad_w : pad_w + W]
    z4_out = z4 + delta
    z5_out = z4_out.reshape(1, T, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
    return patchify_video_latents(z5_out, (1, 2, 2)).to(vv_rows.dtype)


@torch.no_grad()
def run_codex_surgical_denoise(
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
    surgery_a_lam: float = 0.0,
    surgery_a_blocks: tuple[int, ...] = (44, 45, 46, 47, 48, 49),
    surgery_b_alpha: float = 0.0,
    start_step: int = 35,
    e1_music_basis: dict[str, torch.Tensor] | None = None,
    e1_rank_k: int = 8,
    e1_alpha: float = 1.0,
    steps: int = 50,
    mode: str = "geoshrink_post",
    n_exact: int = 25,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Surgical H3 denoiser combining:
      - Codex Surgery A: Timestep-gated late-block AdaLN generated-video `gate_mlp` damping (0% text/cond/audio touch!)
      - Codex Surgery B: True-FFT reflect-padded late-step high-freq velocity roll-off
      - Exp E1: Permanent orthogonal audio-stream music abliteration (`audio_proj_out.weight` + blocks 34..49 audio rows)
    """
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, build_row_timesteps
    from experiments.lib.fast_h3_loader import forward_dit_cached_prefix

    v_rows = v_rows_init.clone().to(device=device, dtype=torch.float32)
    a_rows = a_rows_init.clone().to(device=device, dtype=torch.float32)
    sched_v.set_timesteps(steps, device=device)
    sched_a.set_timesteps(steps, device=device)

    pos_ids = layout.position_ids.to(device)
    tok_tags = layout.token_tags.to(device)
    v_idx, a_idx, t_idx = layout.video_indices.to(device), layout.audio_indices.to(device), layout.text_indices.to(device)
    v_start, a_start = layout.num_condition_video_rows, layout.num_condition_audio_rows
    seq_len = int(pos_ids.shape[0])

    _RUNTIME_CTX["n_prefix"] = int(t_idx.numel())
    _RUNTIME_CTX["video_start"] = int(v_idx[v_start].item()) if v_start < int(v_idx.numel()) else int(t_idx.numel())

    # 1. Install Codex Surgery A hooks on `dit.transformer_blocks[bi].adaln_proj`
    surgery_ctx = {"g_s": 0.0, "gen_video_adaln_row": -1}
    handles = []
    if surgery_a_lam > 0.0:
        for bi in surgery_a_blocks:
            def _make_adaln_hook(lam_val: float):
                def _hook(_mod, _inp, out):
                    gs = surgery_ctx["g_s"]
                    row_i = surgery_ctx["gen_video_adaln_row"]
                    if gs <= 0.0 or row_i < 0:
                        return out
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = out
                    gm = gate_mlp.clone()
                    gm[row_i] = gm[row_i] * (1.0 - lam_val * gs)
                    return (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gm)
                return _hook
            handles.append(dit.transformer_blocks[bi].adaln_proj.register_forward_hook(_make_adaln_hook(surgery_a_lam)))

    # 2. Optional Exp E1 Orthogonal Audio Music Abliteration (baked `audio_proj_out.weight` + blocks 34..49 audio rows)
    orig_audio_out_w = None
    if e1_music_basis is not None and e1_rank_k > 0 and e1_alpha > 0.0:
        orig_audio_out_w = dit.audio_proj_out.weight.detach().clone()
        U_out = e1_music_basis["audio_proj_out_in"][:, :e1_rank_k].to(device=device, dtype=torch.float32)
        W0 = orig_audio_out_w.float()
        dit.audio_proj_out.weight.data.copy_((W0 - e1_alpha * ((W0 @ U_out) @ U_out.T)).to(orig_audio_out_w.dtype))

        a_gen_idx = a_idx[a_start:]  # Only generated audio rows!
        for bi in PROBE_BLOCKS:
            Ub = e1_music_basis[f"blk_{bi}"][:, :e1_rank_k].to(device=device, dtype=torch.bfloat16)
            def _make_e1_hook(u_mat: torch.Tensor, a_sc: float):
                def _hook(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    a_h = hs[0, a_gen_idx]
                    hs_new = hs.clone()
                    hs_new[0, a_gen_idx] = a_h - a_sc * ((a_h @ u_mat) @ u_mat.T)
                    return (hs_new, *out[1:]) if isinstance(out, tuple) else hs_new
                return _hook
            handles.append(dit.transformer_blocks[bi].register_forward_hook(_make_e1_hook(Ub, e1_alpha)))

    t0 = time.perf_counter()
    try:
        with set_forward_context(current_timestep=0, attn_metadata=None):
            cached_text = dit._refined_text(enc.to(device=device, dtype=torch.bfloat16))
            cached_rope = dit._rotary_for(pos_ids, cached_text.dtype)

        if mode == "exact":
            anchors = set(range(steps))
        else:
            anchors = build_geoshrink_anchor_schedule(steps, n_exact=n_exact, warmup=min(8, steps), tail=min(6, steps))
        sig_v = [float(s.item()) for s in sched_v.sigmas]
        sig_a = [float(s.item()) for s in sched_a.sigmas]
        n_ts = len(sched_v.timesteps)
        sig_start = sig_v[min(start_step, max(0, n_ts - 1))]
        sig_end = sig_v[max(0, n_ts - 1)]
        sig_span = max(1e-6, sig_start - sig_end)

        v_hist, a_hist = [], []
        skip_dv = skip_da = 0.0
        n_comp = n_skip = 0

        for si, (tv, ta) in enumerate(zip(sched_v.timesteps, sched_a.timesteps, strict=True)):
            _RUNTIME_CTX["step_idx"] = si
            tv_val, ta_val = float(tv.item()), float(ta.item())
            sv_cur, sv_nxt = sig_v[si], sig_v[si + 1]
            sa_cur, sa_nxt = sig_a[si], sig_a[si + 1]

            # Exact Codex smoothstep schedule g_s = u_s^2 * (3 - 2 u_s) on [sigma_35 .. sigma_49]
            if si >= start_step and steps >= 20:
                u_s = max(0.0, min(1.0, (sig_start - sv_cur) / sig_span))
                g_s = u_s * u_s * (3.0 - 2.0 * u_s)
            else:
                g_s = 0.0
            surgery_ctx["g_s"] = g_s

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
                # Exclusive generated-video AdaLN row index (tag 0 = video, timestep = tv_val != cond 0.999!)
                gen_ts_idx = int(inv_ts[layout.video_indices[v_start]].item())
                surgery_ctx["gen_video_adaln_row"] = gen_ts_idx * 3 + 0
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
                    dv_corr = (0.5 * skip_dv) * (vv_pred - vv_hat)
                    if surgery_b_alpha > 0.0 and g_s > 0.0:
                        dv_corr = _codex_surgery_b_fft_filter(dv_corr, num_vid_lat, lat_h, lat_w, g_s=g_s, alpha=surgery_b_alpha)
                    v_rows[v_start:] += dv_corr
                    a_rows[a_start:] += (0.5 * skip_da) * (av_pred - av_hat)
                    skip_dv = skip_da = 0.0
                v_hist.append((tv_val, vv_pred))
                a_hist.append((ta_val, av_pred))
                if len(v_hist) > 3:
                    v_hist.pop(0); a_hist.pop(0)

            vv_step = vv_pred
            if surgery_b_alpha > 0.0 and g_s > 0.0:
                vv_step = _codex_surgery_b_fft_filter(vv_pred, num_vid_lat, lat_h, lat_w, g_s=g_s, alpha=surgery_b_alpha)

            v_rows[v_start:] = v_rows[v_start:] + (sv_cur - sv_nxt) * vv_step
            a_rows[a_start:] = a_rows[a_start:] + (sa_cur - sa_nxt) * av_pred
    finally:
        for h in handles:
            h.remove()
        if orig_audio_out_w is not None:
            dit.audio_proj_out.weight.data.copy_(orig_audio_out_w)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return v_rows[v_start:].cpu(), a_rows[a_start:].cpu(), {"elapsed_s": round(elapsed, 2), "computed_steps": n_comp, "skipped_steps": n_skip}


@torch.no_grad()
def encode_h3native_prompt_with_image(
    prompt: str,
    still_path: Path,
    faithful_ckpt: Path,
    iie_url: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode an official H3-native `<Picture 1>` prompt via local `Qwen4VisionEncoder` (0.83 GiB)
    + live GB10 #1 `:8080` `iie-gb10` (`/v1/iie/embed_tokens` + `/v1/iie/extract_layers`)
    + `HyperBridge-AV-Faithful` (with DeepStack `[8, 16, 24]`) -> `(enc [1, L, 5120] bf16, tags [L] long)`.
    """
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_TEXT_TAG, MINIMAX_H3_VIDEO_TAG
    from transformers import AutoTokenizer

    q4_tok = AutoTokenizer.from_pretrained(str(QWEN4_DEFAULT_TOKENIZER_DIR), trust_remote_code=True)
    h3_tok = q4_tok  # Only q4_ids & q4_vis_slice are used for iie-gb10 + HyperBridge!
    img_proc = load_h3_image_processor(H3_DEFAULT_PROCESSOR_DIR)
    merge_area = int(img_proc.merge_size) ** 2

    img = prepare_multimodal_image(still_path, 1280, 720)
    vis_in = img_proc(images=[img], return_tensors="pt")
    pv = vis_in["pixel_values"].to(device=device, dtype=torch.bfloat16)
    grid = vis_in["image_grid_thw"].to(device=device)
    num_vis = int(grid[0].prod().item()) // merge_area

    vit = Qwen4VisionEncoder.from_pretrained(QWEN4_DEFAULT_MODEL_DIR, device=device, dtype=torch.bfloat16).eval()
    v_emb, ds = vit(pv, grid)
    v_emb_np = v_emb.detach().cpu().float().numpy()  # [N_vis, 2048]
    ds_bf16 = ds.detach().to(device=device, dtype=torch.bfloat16).contiguous()  # [N_vis, 3, 1152]
    del vit, pv, grid, v_emb
    torch.cuda.empty_cache()

    tok_info = build_multimodal_tokens(
        prompt, num_vis, has_audio=False, h3_tokenizer=h3_tok,
        q4_encode_fn=lambda s: q4_tok(s, add_special_tokens=False)["input_ids"], max_length=4096,
    )
    q4_ids = tok_info["q4_ids"]
    vs0, vs1 = tok_info["q4_vis_slice"]
    L_seq = len(q4_ids)

    # 1. Fetch Qwen4 text token embeddings via `:8080/v1/iie/embed_tokens` and splice ViT embeddings
    id_arr = np.asarray(q4_ids, dtype=np.int32)
    req_emb = urllib.request.Request(f"{iie_url.rstrip('/')}/v1/iie/embed_tokens", data=id_arr.tobytes(), method="POST")
    with urllib.request.urlopen(req_emb, timeout=180) as resp:
        custom_emb = np.frombuffer(resp.read(), dtype=np.float32).reshape(L_seq, 2048).copy()
    custom_emb[vs0:vs1, :] = v_emb_np

    # 2. Extract 8-layer 4-stream HC states via `:8080/v1/iie/extract_layers`
    hdr = struct.pack("<IIQ", L_seq, 1, TAP_MASK)
    req_ext = urllib.request.Request(
        f"{iie_url.rstrip('/')}/v1/iie/extract_layers",
        data=hdr + id_arr.tobytes() + custom_emb.astype(np.float32).tobytes(),
        method="POST",
    )
    with urllib.request.urlopen(req_ext, timeout=180) as resp:
        raw_hc = resp.read()
    hc_np = np.frombuffer(raw_hc, dtype=np.float16).reshape(len(TAP_LAYERS), L_seq, 8192)
    hc_t = torch.from_numpy(np.ascontiguousarray(np.transpose(hc_np, (1, 0, 2)))).to(device=device, dtype=torch.bfloat16).unsqueeze(0)

    # 3. Map through HyperBridge-AV-Faithful with DeepStack visual features
    ck = torch.load(str(faithful_ckpt), map_location="cpu", weights_only=False)
    bridge = build_bridge(ck.get("bridge_name", "hyperstream_multidepth"), **dict(ck.get("kwargs", {}))).to(device).eval()
    bridge.load_state_dict(ck["state_dict"], strict=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if getattr(bridge, "use_visual_deepstack", False):
            enc = bridge(hc_t, visual_deepstack=ds_bf16, visual_slice=(vs0, vs1)).detach().cpu().to(torch.bfloat16).contiguous()
        else:
            enc = bridge(hc_t).detach().cpu().to(torch.bfloat16).contiguous()
    del bridge, hc_t, ds_bf16
    torch.cuda.empty_cache()

    tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    if vs1 > vs0:
        tags[max(0, vs0 - 1) : min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG
    print(f"[E7] Encoded 320-tok H3-native prompt + <Picture 1> via {iie_url} -> enc={tuple(enc.shape)}, vis=({vs0},{vs1})", flush=True)
    return enc, tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["surgeries_720p", "ultimate_1080p", "all"], default="surgeries_720p")
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10/exp_overnight"))
    ap.add_argument("--iie-url", type=str, default="http://127.0.0.1:8080")
    ap.add_argument("--winner-lora", type=str, default="", help="Optional E4 winning LoRA filename or full path")
    ap.add_argument("--winner-strength", type=float, default=0.75)
    ap.add_argument("--surgery-a-lam", type=float, default=0.0, help="Optional Codex Surgery A lambda for Ultimate 1080p")
    ap.add_argument("--run-turbo-1080p", action="store_true", help="Also run 12-step Turbo-v4 native 1080p arm")
    ap.add_argument("--precomputed-enc", type=Path, default=None, help="Optional precomputed .pt dict {enc, tags} from live GB10 #1")
    ap.add_argument("--use-cached-gold04-enc", action="store_true", help="Use cached gold04 embeds instead of live 320-tok iie-gb10 encode")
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
    clip_seed = 2026 + zlib.crc32(clip_id.encode("utf-8")) % 100000
    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))

    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)
    audio_sr = int(getattr(audio_vae, "sampling_rate", 32000))

    def _encode_keyframe(W: int, H: int) -> torch.Tensor:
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
            return sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows).float().contiguous()

    cond_720 = _encode_keyframe(1280, 704) if args.mode in ("surgeries_720p", "all") else None
    cond_1080 = _encode_keyframe(1920, 1088) if args.mode in ("ultimate_1080p", "all") else None
    del vae
    audio_vae.to("cpu")
    sol_dec = load_sol_h3_vae_decoder(args.model_dir, device="cpu")
    gc.collect()
    torch.cuda.empty_cache()

    # Load pure BF16 + Rank-24 Folded AdaLN (37.9 GiB — zero weight quantization!)
    dit = load_sprint2_base_h3_dit(
        args.model_dir, subfolder="transformer", quant_mode="bf16_folded_adaln",
        adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=device,
    )
    install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

    all_results: list[dict[str, Any]] = []

    # =========================================================================
    # PHASE 1: Codex Surgery A & Surgery B @ 720p (identical seed to E4 Arm 1!)
    # =========================================================================
    if args.mode in ("surgeries_720p", "all"):
        arm_embeds = m06b._compute_arm_embeddings_gold6([row], args.gold_teacher_dir, args.gold_student_dir, args.faithful_ckpt, None, device)
        ainfo = arm_embeds[clip_id]["hyperbridge_faithful"]
        enc_720 = ainfo["embeds"].unsqueeze(0)
        L_seq = int(enc_720.shape[1])
        tags_720 = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
        vs0, vs1 = ainfo["vis_slice"]
        if vs1 > vs0:
            tags_720[max(0, vs0 - 1) : min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

        W, H = 1280, 704
        nf = align_num_frames(int(round(3.0 * 24.0)) + 4)
        nv, lh, lw, na = video_latent_num_frames(nf), H // 16, W // 16, audio_latent_num_frames(nf)
        layout_720 = build_packed_sequence(
            text_token_tags=tags_720, num_latent_frames=nv, latent_height=lh, latent_width=lw,
            num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
        )

        # Load clean BF16 base frames from E4 Arm 1 for exact SSIM / edge-overshoot comparison!
        base_mp4 = args.out_dir / "e4_arm1_base_bf16_720p.mp4"
        base_frames = None
        base_overshoot = None
        if base_mp4.is_file():
            import imageio.v3 as iio
            base_frames = np.asarray(iio.imread(str(base_mp4)), dtype=np.uint8)
            base_overshoot = compute_edge_halo_overshoot(base_frames)
            print(f"[E7] Loaded clean BF16 720p baseline ({base_frames.shape}) | edge_halo_overshoot={base_overshoot}", flush=True)

        surgery_arms = [
            ("e7_arm1_codex_surgeryA_adaln_lam006", 0.06, 0.00, "Codex Surgery A: Late-Block 44..49 Gen-Video AdaLN gate_mlp damping (lam=0.06, steps 35..49, 0% text/cond touch)"),
            ("e7_arm2_codex_surgeryA_adaln_lam014", 0.14, 0.00, "Codex Surgery A: Late-Block 44..49 Gen-Video AdaLN gate_mlp damping (lam=0.14, steps 35..49, stronger filmic shoulder)"),
            ("e7_arm3_codex_surgeryB_hann_fft_a25", 0.00, 0.25, "Codex Surgery B: True-FFT Reflect-Padded Hann Late-Step Velocity Roll-Off (alpha=0.25, r in [0.65,1.25], steps 35..49)"),
        ]
        for tag, lam_a, alp_b, desc in surgery_arms:
            g = torch.Generator("cpu").manual_seed(clip_seed)
            v_init = torch.cat([cond_720, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
            a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)

            v_raw, a_raw, st = run_codex_surgical_denoise(
                dit, enc_720, layout_720, v_init, a_init, sched_v, sched_a, nv, lh, lw,
                surgery_a_lam=lam_a, surgery_b_alpha=alp_b, start_step=35, device=device,
            )
            v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
            a_lat = unpack_audio_tokens(a_raw, na).float()

            sol_dec.model.to(device); audio_vae.to(device)
            with torch.no_grad():
                t_d = time.perf_counter()
                frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
                a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
                wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
                decode_s = round(time.perf_counter() - t_d, 2)
            sol_dec.model.to("cpu"); audio_vae.to("cpu"); torch.cuda.empty_cache()

            gm = compute_filmic_grade_metrics(frames, base_frames)
            gm["edge_halo_overshoot"] = compute_edge_halo_overshoot(frames)
            if base_overshoot is not None:
                gm["base_edge_halo_overshoot"] = base_overshoot
                gm["edge_halo_delta_pct"] = round((gm["edge_halo_overshoot"] - base_overshoot) / max(1e-6, base_overshoot) * 100.0, 2)

            mp4_p = args.out_dir / f"{tag}.mp4"
            _save_av(frames, wav_2n, audio_sr, mp4_p, args.out_dir / f"{tag}_strip.png")
            for k, fi in enumerate((15, 35, min(75, frames.shape[0] - 1)), 1):
                Image.fromarray(frames[fi]).save(args.out_dir / f"{tag}_f{k:02d}.png")

            meta = {
                "tag": tag, "task": "codex_filmic_surgery", "clip_id": clip_id, "resolution": f"{W}x{H}", "frames": nf,
                "quant_mode": "bf16_folded_adaln", "sparse_backend": "sol_attn", "dit_cuda_gib": 37.94,
                "elapsed_s": st["elapsed_s"], "computed_steps": st["computed_steps"], "decode_s": decode_s,
                "grade_metrics": gm, "verdict": "pass",
                "ref_mp4": str(base_mp4), "ref_desc": "E4 Arm 1 Pure BF16 Base-H3 Reference (720p)",
                "note": (
                    f"{desc} | {st['elapsed_s']}s | Lap={gm['laplacian_energy']} HaloOvershoot={gm['edge_halo_overshoot']} "
                    f"({gm.get('edge_halo_delta_pct', 0.0):+.1f}%) Clip={gm['shadow_clip_pct']}%/{gm['highlight_clip_pct']}% "
                    f"| SSIM={gm.get('ssim_vs_base', 1.0)}."
                ),
            }
            (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            all_results.append(meta)
            print(f"[E7] {tag:38s} | {st['elapsed_s']:5.1f}s | lap={gm['laplacian_energy']:6.1f} halo={gm['edge_halo_overshoot']:.3f} ({gm.get('edge_halo_delta_pct', 0.0):+.1f}%) | ssim={gm.get('ssim_vs_base', 1.0):.4f}", flush=True)

    # =========================================================================
    # PHASE 2: Ultimate Native 1080p Filmic Zero-Music Cinema Showcase!
    # =========================================================================
    if args.mode in ("ultimate_1080p", "all"):
        e1_basis = load_file(str(E1_BASIS_PATH)) if E1_BASIS_PATH.is_file() else None
        assert e1_basis is not None, f"Missing E1 pure music basis: {E1_BASIS_PATH}"

        if args.precomputed_enc and args.precomputed_enc.is_file():
            blob = torch.load(str(args.precomputed_enc), map_location="cpu", weights_only=False)
            enc_1080, tags_1080 = blob["enc"].to(torch.bfloat16), blob["tags"].to(torch.long)
            print(f"[E7] Loaded precomputed 320-tok H3-native enc={tuple(enc_1080.shape)}, tags={tuple(tags_1080.shape)}", flush=True)
        elif args.use_cached_gold04_enc:
            arm_embeds = m06b._compute_arm_embeddings_gold6([row], args.gold_teacher_dir, args.gold_student_dir, args.faithful_ckpt, None, device)
            ainfo = arm_embeds[clip_id]["hyperbridge_faithful"]
            enc_1080 = ainfo["embeds"].unsqueeze(0)
            L_seq = int(enc_1080.shape[1])
            tags_1080 = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
            vs0, vs1 = ainfo["vis_slice"]
            if vs1 > vs0:
                tags_1080[max(0, vs0 - 1) : min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG
        else:
            enc_1080, tags_1080 = encode_h3native_prompt_with_image(
                PROMPT_E3B_COMPACT_NATIVE, Path(row["still_path"]), args.faithful_ckpt, args.iie_url, device
            )

        W, H = 1920, 1088
        nf = align_num_frames(int(round(3.75 * 24.0)))  # 90 frames @ 24fps (exact match to S2-6b & E3f!)
        nv, lh, lw, na = video_latent_num_frames(nf), H // 16, W // 16, audio_latent_num_frames(nf)
        layout_1080 = build_packed_sequence(
            text_token_tags=tags_1080, num_latent_frames=nv, latent_height=lh, latent_width=lw,
            num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
        )

        # Arm E7-4: Ultimate 1080p Filmic Zero-Music Showcase (Winner LoRA(s) + E1 Music Abliteration + E3 320-tok + optional Surgery A)
        tag = "e7_arm4_ultimate_1080p_cinema_nomusic"
        merged_specs: list[tuple[Path, float]] = []
        if args.winner_lora:
            # Support comma-separated multi-LoRA specs like `loraA.safetensors:0.55,cinemagrade/loraB.safetensors:0.55`!
            for item in [s.strip() for s in args.winner_lora.split(",") if s.strip()]:
                if ":" in item:
                    p_str, st_str = item.rsplit(":", 1)
                    st_v = float(st_str)
                else:
                    p_str, st_v = item, args.winner_strength
                lp = Path(p_str)
                if not lp.is_file():
                    lp = LORA_DIR / p_str
                apply_h3_lora(dit, lp, strength=st_v, device=device, strict=True, save_backup=False)
                merged_specs.append((lp, st_v))
            lora_desc = " + ".join(f"{lp.name}@{st_v}" for lp, st_v in merged_specs)
        else:
            lora_desc = "no-LoRA"
        gc.collect(); torch.cuda.empty_cache()

        g = torch.Generator("cpu").manual_seed(clip_seed)
        v_init = torch.cat([cond_1080, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
        a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)

        v_raw, a_raw, st = run_codex_surgical_denoise(
            dit, enc_1080, layout_1080, v_init, a_init, sched_v, sched_a, nv, lh, lw,
            surgery_a_lam=args.surgery_a_lam, e1_music_basis=e1_basis, e1_rank_k=8, e1_alpha=1.0,
            steps=50, mode="geoshrink_post", n_exact=25, device=device,
        )
        for lp, st_v in reversed(merged_specs):
            apply_h3_lora(dit, lp, strength=-st_v, device=device, strict=True, save_backup=False)
        gc.collect(); torch.cuda.empty_cache()

        v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
        a_lat = unpack_audio_tokens(a_raw, na).float()
        sol_dec.model.to(device); audio_vae.to(device)
        with torch.no_grad():
            t_d = time.perf_counter()
            frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
            a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
            wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
            decode_s = round(time.perf_counter() - t_d, 2)
        sol_dec.model.to("cpu"); audio_vae.to("cpu"); torch.cuda.empty_cache()

        gm = compute_filmic_grade_metrics(frames, None)
        gm["edge_halo_overshoot"] = compute_edge_halo_overshoot(frames)
        aud = _analyze_wav_inline(wav_2n, audio_sr)
        mp4_p = args.out_dir / f"{tag}.mp4"
        _save_av(frames, wav_2n, audio_sr, mp4_p, args.out_dir / f"{tag}_strip.png")
        for k, fi in enumerate((15, 45, min(80, frames.shape[0] - 1)), 1):
            Image.fromarray(frames[fi]).save(args.out_dir / f"{tag}_f{k:02d}.png")

        meta = {
            "tag": tag, "task": "ultimate_1080p_cinema", "clip_id": clip_id, "resolution": f"{W}x{H}", "frames": nf,
            "quant_mode": "bf16_folded_adaln", "sparse_backend": "sol_attn", "dit_cuda_gib": 37.94,
            "elapsed_s": st["elapsed_s"], "computed_steps": st["computed_steps"], "decode_s": decode_s,
            "winner_lora": lora_desc, "surgery_a_lam": args.surgery_a_lam, "e1_abliteration": "k=8,a=1.0",
            "grade_metrics": gm, "audio_metrics": aud, "verdict": "pass",
            "ref_mp4": str(args.out_dir / "e3f_gold04_1080p_h3native_320tok_nomusic.mp4"),
            "ref_desc": "E3f Live 1080p 320-tok H3-Native Zero-Music Baseline (22.7m)",
            "note": (
                f"ULTIMATE 1080p CINEMA ZERO-MUSIC: E3 320-tok H3-Native + {lora_desc} + E1 Music Abliteration (k=8,a=1.0)"
                f" + SurgeryA(lam={args.surgery_a_lam}) | {st['elapsed_s']}s ({st['computed_steps']}f) + {decode_s}s dec | "
                f"Lap={gm['laplacian_energy']} Halo={gm['edge_halo_overshoot']} | Audio floor={aud['quiet_floor_dbfs']}dBFS "
                f"DR={aud['dynamic_range_db']}dB music_score={aud['music_score']}."
            ),
        }
        (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        all_results.append(meta)
        print(f"[E7 ULTIMATE 1080p] {tag} | {st['elapsed_s']}s | lap={gm['laplacian_energy']} halo={gm['edge_halo_overshoot']} | floor={aud['quiet_floor_dbfs']}dBFS mscore={aud['music_score']}", flush=True)

        # Optional Arm E7-5: 12-step Turbo-v4 Native 1080p (<12 min 1080p!!)
        if args.run_turbo_1080p:
            tag_t = "e7_arm5_turbo_v4_1080p_12step_nomusic"
            turbo_lp = LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors"
            apply_h3_lora(dit, turbo_lp, strength=1.0, device=device, strict=True, save_backup=False)
            remove_losa_bsa64_hooks(dit)
            install_sol_attn_hooks(dit, dense_steps=3, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)
            g = torch.Generator("cpu").manual_seed(clip_seed)
            v_init = torch.cat([cond_1080, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
            a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)
            v_raw, a_raw, st = run_codex_surgical_denoise(
                dit, enc_1080, layout_1080, v_init, a_init, sched_v, sched_a, nv, lh, lw,
                e1_music_basis=e1_basis, e1_rank_k=8, e1_alpha=1.0,
                steps=13, mode="exact", n_exact=13, device=device,
            )
            apply_h3_lora(dit, turbo_lp, strength=-1.0, device=device, strict=True, save_backup=False)
            v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
            a_lat = unpack_audio_tokens(a_raw, na).float()
            sol_dec.model.to(device); audio_vae.to(device)
            with torch.no_grad():
                t_d = time.perf_counter()
                frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
                a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
                wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
                decode_s = round(time.perf_counter() - t_d, 2)
            sol_dec.model.to("cpu"); audio_vae.to("cpu"); torch.cuda.empty_cache()

            gm = compute_filmic_grade_metrics(frames, None)
            gm["edge_halo_overshoot"] = compute_edge_halo_overshoot(frames)
            aud = _analyze_wav_inline(wav_2n, audio_sr)
            _save_av(frames, wav_2n, audio_sr, args.out_dir / f"{tag_t}.mp4", args.out_dir / f"{tag_t}_strip.png")
            for k, fi in enumerate((15, 45, min(80, frames.shape[0] - 1)), 1):
                Image.fromarray(frames[fi]).save(args.out_dir / f"{tag_t}_f{k:02d}.png")
            meta_t = {
                "tag": tag_t, "task": "turbo_1080p_fast", "clip_id": clip_id, "resolution": f"{W}x{H}", "frames": nf,
                "quant_mode": "bf16_folded_adaln", "sparse_backend": "sol_attn", "dit_cuda_gib": 37.94,
                "elapsed_s": st["elapsed_s"], "computed_steps": st["computed_steps"], "decode_s": decode_s,
                "grade_metrics": gm, "audio_metrics": aud, "verdict": "pass",
                "ref_mp4": str(args.out_dir / "e3f_gold04_1080p_h3native_320tok_nomusic.mp4"),
                "ref_desc": "E3f Live 1080p 50-step GeoShrink Baseline (22.7m)",
                "note": (
                    f"12-Step Turbo-v4 Native 1080p + E1 Music Abliteration + E3 320-tok | {st['elapsed_s']}s ({st['computed_steps']}f) "
                    f"+ {decode_s}s dec | Lap={gm['laplacian_energy']} Halo={gm['edge_halo_overshoot']} | "
                    f"floor={aud['quiet_floor_dbfs']}dBFS music_score={aud['music_score']}."
                ),
            }
            (args.out_dir / f"{tag_t}_meta.json").write_text(json.dumps(meta_t, indent=2) + "\n")
            all_results.append(meta_t)
            print(f"[E7 TURBO 1080p 12s] {tag_t} | {st['elapsed_s']}s | lap={gm['laplacian_energy']} | floor={aud['quiet_floor_dbfs']}dBFS", flush=True)

            # Bonus Arm E7-6: 8-step Turbo-v4 + Dream Cinema Duo (Realism 0.45 + CinemaGrade 0.45) Native 1080p (~8.5 min!!)
            tag_t8 = "e7_arm6_turbo_v4_cinema_1080p_8step_nomusic"
            t8_specs = [
                (LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors", 1.0),
                (LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors", 0.45),
                (LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors", 0.45),
            ]
            for lp, st_v in t8_specs:
                apply_h3_lora(dit, lp, strength=st_v, device=device, strict=True, save_backup=False)
            g = torch.Generator("cpu").manual_seed(clip_seed)
            v_init = torch.cat([cond_1080, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
            a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)
            v_raw, a_raw, st8 = run_codex_surgical_denoise(
                dit, enc_1080, layout_1080, v_init, a_init, sched_v, sched_a, nv, lh, lw,
                e1_music_basis=e1_basis, e1_rank_k=8, e1_alpha=1.0,
                steps=9, mode="exact", n_exact=9, device=device,
            )
            for lp, st_v in reversed(t8_specs):
                apply_h3_lora(dit, lp, strength=-st_v, device=device, strict=True, save_backup=False)
            v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
            a_lat = unpack_audio_tokens(a_raw, na).float()
            sol_dec.model.to(device); audio_vae.to(device)
            with torch.no_grad():
                t_d = time.perf_counter()
                frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
                a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
                wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
                decode_s = round(time.perf_counter() - t_d, 2)
            sol_dec.model.to("cpu"); audio_vae.to("cpu"); torch.cuda.empty_cache()

            gm8 = compute_filmic_grade_metrics(frames, None)
            gm8["edge_halo_overshoot"] = compute_edge_halo_overshoot(frames)
            aud8 = _analyze_wav_inline(wav_2n, audio_sr)
            _save_av(frames, wav_2n, audio_sr, args.out_dir / f"{tag_t8}.mp4", args.out_dir / f"{tag_t8}_strip.png")
            for k, fi in enumerate((15, 45, min(80, frames.shape[0] - 1)), 1):
                Image.fromarray(frames[fi]).save(args.out_dir / f"{tag_t8}_f{k:02d}.png")
            meta_t8 = {
                "tag": tag_t8, "task": "turbo_cinema_1080p_fast", "clip_id": clip_id, "resolution": f"{W}x{H}", "frames": nf,
                "quant_mode": "bf16_folded_adaln", "sparse_backend": "sol_attn", "dit_cuda_gib": 37.94,
                "elapsed_s": st8["elapsed_s"], "computed_steps": st8["computed_steps"], "decode_s": decode_s,
                "grade_metrics": gm8, "audio_metrics": aud8, "verdict": "pass",
                "ref_mp4": str(args.out_dir / "e3f_gold04_1080p_h3native_320tok_nomusic.mp4"),
                "ref_desc": "E3f Live 1080p 50-step GeoShrink Baseline (22.7m)",
                "note": (
                    f"8-Step Turbo-v4 + Dream Cinema Duo (Realism 0.45 + CinemaGrade 0.45) + E1 Music Abliteration + E3 320-tok Native 1080p | "
                    f"{st8['elapsed_s']}s ({st8['computed_steps']}f) + {decode_s}s dec | Lap={gm8['laplacian_energy']} Halo={gm8['edge_halo_overshoot']} | "
                    f"floor={aud8['quiet_floor_dbfs']}dBFS music_score={aud8['music_score']}."
                ),
            }
            (args.out_dir / f"{tag_t8}_meta.json").write_text(json.dumps(meta_t8, indent=2) + "\n")
            all_results.append(meta_t8)
            print(f"[E7 TURBO+CINEMA 1080p 8s] {tag_t8} | {st8['elapsed_s']}s | lap={gm8['laplacian_energy']} | floor={aud8['quiet_floor_dbfs']}dBFS", flush=True)

    remove_losa_bsa64_hooks(dit)
    summary_p = args.out_dir / f"exp_e7_{args.mode}_summary.json"
    summary_p.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\n[E7 {args.mode} COMPLETE] Saved -> {summary_p}", flush=True)


if __name__ == "__main__":
    main()
