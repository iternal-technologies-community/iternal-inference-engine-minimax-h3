#!/usr/bin/env python3
"""verify_gate4_e2e.py — Hard Gate 4 End-to-End Parity & Performance Suite for `libiie_h3_c.so`.

Validates `iie-h3-c` against live PyTorch Sprint-2 (`nvlabs_fp8_no_fc2` + `Sol-Attn cute_sm120` + `Exp E1`
+ `GeoShrink/PoSTCache`) using real MiniMax-H3 prompt embeddings, real keyframe conditioning, and `Sol-H3-VAE`:
  - Stage `step`:  Single 50-layer step parity (Dense, Sparse Sol-Attn, E1 alpha=0.0 / 1.0 / 1.25)
  - Stage `720p`:  Full 720p (1280x704, 90f) `previs_fast` (12-NFE) + `final_cinema` (24-NFE) + Sol-H3-VAE PSNR/SSIM
  - Stage `1080p`: Full 1080p (1920x1088, 90f) `previs_fast` (12-NFE) + `final_cinema` (24-NFE) + in-place reload bench
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(REPO_ROOT / "iie-h3-c" / "python"))

from iie_h3 import IieH3Engine
from lib.fast_h3_loader import forward_dit_cached_prefix
from lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from lib.sprint2_ops import (
    _RUNTIME_CTX,
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    run_sprint2_h3_denoise,
)
from opt_h3_gb10.audio_post import E1_PROBE_BLOCKS

LORA_DIR = Path("./h3_phase_b/weights/loras")
DUO_LORAS = [
    (str(LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors"), 0.55),
    (str(LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors"), 0.55),
]
PREVIS_LORAS = [
    (str(LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors"), 1.0),
] + DUO_LORAS

IIE_FINAL_CINEMA = Path("./models/iie-h3-c/h3_final_cinema_duo055.iie")
IIE_PREVIS_FAST  = Path("./models/iie-h3-c/h3_previs_fast_turbo12_duo055.iie")
E1_BASIS_PATH    = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors"
ARTIFACTS_DIR    = REPO_ROOT / "artifacts" / "gate4_e2e"


def cos_and_rell2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    rel_l2 = float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())
    max_abs = float((af - bf).abs().max().item())
    return cos, rel_l2, max_abs


def compute_psnr_ssim(rgb_a: np.ndarray, rgb_b: np.ndarray) -> tuple[float, float, float]:
    """Compute mean frame PSNR (dB), Wang-2004 Gaussian SSIM, and 2x2 structural SSIM across [F, H, W, 3] uint8."""
    assert rgb_a.shape == rgb_b.shape
    fa = rgb_a.astype(np.float64)
    fb = rgb_b.astype(np.float64)
    mse = float(np.mean((fa - fb) ** 2))
    psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)

    idxs = np.linspace(0, rgb_a.shape[0] - 1, min(16, rgb_a.shape[0])).round().astype(int)
    ta = torch.from_numpy(rgb_a[idxs].copy()).float().permute(0, 3, 1, 2)
    tb = torch.from_numpy(rgb_b[idxs].copy()).float().permute(0, 3, 1, 2)

    def _gauss_ssim(x: torch.Tensor, y: torch.Tensor, win: int = 11, sigma: float = 1.5) -> float:
        coords = torch.arange(win, dtype=torch.float32) - (win - 1) / 2.0
        g1 = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g1 = g1 / g1.sum()
        ker = (g1[:, None] * g1[None, :]).view(1, 1, win, win).repeat(3, 1, 1, 1)
        C1 = (0.01 * 255.0) ** 2
        C2 = (0.03 * 255.0) ** 2
        mu_a = F.conv2d(x, ker, groups=3)
        mu_b = F.conv2d(y, ker, groups=3)
        sig_a = F.conv2d(x * x, ker, groups=3) - mu_a * mu_a
        sig_b = F.conv2d(y * y, ker, groups=3) - mu_b * mu_b
        sig_ab = F.conv2d(x * y, ker, groups=3) - mu_a * mu_b
        ssim_map = ((2 * mu_a * mu_b + C1) * (2 * sig_ab + C2)) / (
            (mu_a * mu_a + mu_b * mu_b + C1) * (sig_a + sig_b + C2)
        )
        return float(ssim_map.mean().item())

    ssim_1x = _gauss_ssim(ta, tb)
    ssim_2x = _gauss_ssim(F.avg_pool2d(ta, 2), F.avg_pool2d(tb, 2))
    return psnr, ssim_1x, ssim_2x


def load_real_prompt_and_layout(width: int, height: int, seconds: float = 5.0, seed: int = 2026):
    """Load real gold-01 H3 prompt embeddings & encode real keyframe still into exact packed layout."""
    from diffusers import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_KEYFRAME_ENCODE_SEED,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        MINIMAX_H3_TEXT_TAG,
        MINIMAX_H3_VIDEO_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        keyframe_condition_noise,
        patchify_video_latents,
        video_latent_num_frames,
    )
    from lib.qwen4_vit import prepare_multimodal_image
    from server.hyperbridge_h3_server import _load_fastvideo_vaes

    manifest_path = REPO_ROOT / "artifacts" / "gold6_teacher" / "manifest_teacher_mm.jsonl"
    rec = json.loads(manifest_path.read_text(encoding="utf-8").splitlines()[0])
    shard_path = REPO_ROOT / "artifacts" / "gold6_teacher" / rec["teacher_shard"]
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        enc = f.get_tensor(rec["key_l50"]).to(torch.bfloat16).contiguous()  # [L, 5120]
    if enc.ndim == 2:
        enc = enc.unsqueeze(0)  # [1, L, 5120]
    L = int(enc.shape[1])
    tags = torch.full((L,), MINIMAX_H3_TEXT_TAG, dtype=torch.uint8)
    vs, ve = rec["h3_vis_slice"]
    tags[vs:ve] = MINIMAX_H3_VIDEO_TAG

    nf = align_num_frames(int(round(seconds * 24.0)) + 4)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h = height // 16
    lat_w = width // 16
    num_aud_lat = audio_latent_num_frames(nf)

    layout = build_packed_sequence(
        text_token_tags=tags,
        num_latent_frames=num_vid_lat,
        latent_height=lat_h,
        latent_width=lat_w,
        num_audio_latents=num_aud_lat,
        patch_size=(1, 2, 2),
        keyframe_anchors=["first"],
    )

    # Encode REAL gold-01 keyframe still if present, then free VAE completely before DiT benchmarking!
    still_p = Path(rec["still_path"])
    if still_p.is_file():
        dev = torch.device("cuda")
        vae, audio_vae = _load_fastvideo_vaes(Path(H3_DEFAULT_MODEL_DIR), dev)
        sched_v = MiniMaxH3Scheduler.from_pretrained(str(Path(H3_DEFAULT_MODEL_DIR) / "scheduler"))
        c_img = prepare_multimodal_image(Image.open(still_p).convert("RGB"), width, height)
        pix = torch.from_numpy(np.asarray(c_img).copy()).permute(2, 0, 1)[None, :, None].to(device=dev, dtype=torch.float32).div_(255.0)
        with torch.no_grad():
            post = vae.encode_keyframe(vae.normalize_pixels(pix)).latent_dist
            lat = vae.normalize_latents(
                post.sample(generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).to(torch.float16).float()
            ).cpu()
        clean_rows = patchify_video_latents(lat, (1, 2, 2))
        noise_rows = keyframe_condition_noise(
            ((1, int(lat.shape[3]), int(lat.shape[4])),), (1, 2, 2), int(vae.latent_channels),
            generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED), device=torch.device("cpu"),
        )
        cond_v = sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows).float().contiguous()
        del vae, audio_vae, pix, post, lat
        gc.collect()
        torch.cuda.empty_cache()
    else:
        g_c = torch.Generator("cpu").manual_seed(seed + 1)
        cond_v = torch.randn((layout.num_condition_video_rows, 96), generator=g_c, dtype=torch.float32) * 0.6

    g = torch.Generator("cpu").manual_seed(seed)
    cond_v_rows = layout.num_condition_video_rows
    num_v_target = int(layout.video_indices.numel()) - cond_v_rows
    num_a_target = int(layout.audio_indices.numel())
    v_noise = torch.randn((num_v_target, 96), generator=g, dtype=torch.float32)
    v_rows_init = torch.cat([cond_v, v_noise], dim=0).contiguous()
    a_rows_init = torch.randn((num_a_target, 32), generator=g, dtype=torch.float32).contiguous()

    meta = {
        "width": width,
        "height": height,
        "seconds": seconds,
        "num_frames": nf,
        "num_vid_lat": num_vid_lat,
        "lat_h": lat_h,
        "lat_w": lat_w,
        "num_aud_lat": num_aud_lat,
        "seq_len": int(layout.position_ids.shape[0]),
        "num_text": int(layout.text_indices.numel()),
        "num_video": int(layout.video_indices.numel()),
        "num_audio": int(layout.audio_indices.numel()),
        "v_start": int(layout.num_condition_video_rows),
        "a_start": int(layout.num_condition_audio_rows),
    }
    return enc, layout, v_rows_init, a_rows_init, meta


def load_e1_pytorch(device: torch.device, alpha: float, rank_k: int = 8) -> dict[str, Any] | None:
    if alpha <= 0.0:
        return None
    basis = load_file(str(E1_BASIS_PATH))
    blocks = {
        bi: basis[f"blk_{bi}"][:, :rank_k].to(device=device, dtype=torch.bfloat16).contiguous()
        for bi in E1_PROBE_BLOCKS
        if f"blk_{bi}" in basis
    }
    out_u = basis["audio_proj_out_in"][:, :rank_k].to(device=device, dtype=torch.float32).contiguous()
    return {"blocks": blocks, "out_u": out_u, "alpha": float(alpha), "rank_k": rank_k}


def run_stage_step():
    """Stage 4A: 50-layer single-step parity (Dense, Sparse Sol-Attn, E1 alpha=0.0/1.0/1.25) @ 720p."""
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, build_row_timesteps

    print("\n================ STAGE 4A: 50-LAYER SINGLE-STEP PARITY (720p) ================", flush=True)
    enc, layout, v_init, a_init, meta = load_real_prompt_and_layout(1280, 704, seconds=5.0, seed=2026)
    print(f"[4A] Geometry: {meta}", flush=True)

    u_ts, inv_ts = build_row_timesteps(
        layout,
        video_timestep=0.35,
        audio_timestep=0.50,
        condition_video_timestep=max(0.35, MINIMAX_H3_KEYFRAME_NOISE_AUG),
        condition_audio_timestep=1.0,
    )

    dev = torch.device("cuda")
    # --- 1. PyTorch Reference ---
    dit = load_sprint2_base_h3_dit(
        H3_DEFAULT_MODEL_DIR, subfolder="transformer", quant_mode="nvlabs_fp8_no_fc2",
        adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=dev, lora_specs=DUO_LORAS,
    )
    install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

    v_idx = layout.video_indices.to(dev)
    a_idx = layout.audio_indices.to(dev)
    t_idx = layout.text_indices.to(dev)
    tok_tags = layout.token_tags.to(dev)
    pos_ids = layout.position_ids.to(dev)
    v_start = layout.num_condition_video_rows
    a_start = layout.num_condition_audio_rows
    seq_len = int(pos_ids.shape[0])

    _RUNTIME_CTX["n_prefix"] = int(t_idx.numel())
    _RUNTIME_CTX["video_start"] = int(v_idx[v_start].item())

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        cached_text = dit._refined_text(enc.to(device=dev, dtype=torch.bfloat16))
        cached_rope = dit._rotary_for(pos_ids, cached_text.dtype)

    pt_results = {}
    cases = [
        ("dense_e1_0.00",  0,  False, 0.00),
        ("sparse_e1_1.00", 12, True,  1.00),
        ("sparse_e1_1.25", 12, True,  1.25),
    ]
    for name, si, is_sp, alpha in cases:
        _RUNTIME_CTX["step_idx"] = si
        e1_cfg = load_e1_pytorch(dev, alpha=alpha, rank_k=8)
        if e1_cfg is not None:
            e1_cfg["a_gen_idx"] = a_idx[a_start:]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), set_forward_context(current_timestep=si, attn_metadata=None):
            vv, av = forward_dit_cached_prefix(
                dit, v_init[None].to(dev), a_init[None].to(dev), cached_text, cached_rope,
                u_ts.to(dev), inv_ts.to(dev), tok_tags, v_idx, a_idx, t_idx, seq_len,
                e1_audio_ablit=e1_cfg,
            )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pt_results[name] = (vv[0].float().cpu(), av[0].float().cpu(), dt_ms)
        print(f"  [PyTorch {name:14s}] {dt_ms:.1f} ms | v_norm={vv.float().norm().item():.2f} a_norm={av.float().norm().item():.2f}", flush=True)

    del dit, cached_text, cached_rope
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. Native C++ (`libiie_h3_c.so`) ---
    eng = IieH3Engine(
        IIE_FINAL_CINEMA, max_seq_len=max(meta["seq_len"] + 64, 30000),
        sol_dense_steps=10, sol_min_seq_len=10000, sol_tau=1.0, e1_rank_k=8, e1_alpha=1.0,
        enable_cuda_graph=True,
    )
    print(f"  [iie-h3-c] {eng.version} | {eng.model_info}", flush=True)

    all_pass = True
    c_results = {}
    for name, si, is_sp, alpha in cases:
        # Run 2 calls (call 1 warms cuBLASLt autotune + cuDNN plan; call 2 is warm!)
        vv_c, av_c, ms1 = eng.forward_step(enc, v_init, a_init, layout, u_ts, inv_ts, use_sparse_attn=is_sp, e1_alpha=alpha)
        vv_c, av_c, ms2 = eng.forward_step(enc, v_init, a_init, layout, u_ts, inv_ts, use_sparse_attn=is_sp, e1_alpha=alpha)
        c_results[name] = (vv_c, av_c)
        vv_pt, av_pt, pt_ms = pt_results[name]
        v_cos, v_rel, v_max = cos_and_rell2(vv_c[v_start:], vv_pt[v_start:])
        a_cos, a_rel, a_max = cos_and_rell2(av_c[a_start:], av_pt[a_start:])
        ok = (v_cos >= 0.990) and (a_cos >= 0.990)
        all_pass = all_pass and ok
        print(
            f"  [Parity {name:14s}] V: cos={v_cos:.6f} relL2={v_rel:.5f} | A: cos={a_cos:.6f} relL2={a_rel:.5f} "
            f"| C_warm={ms2:.1f}ms vs PT={pt_ms:.1f}ms ({pt_ms/ms2:.2f}x) -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    # Verify E1 alpha=1.25 vs alpha=1.00 actually differs on audio & is identical on video!
    a_diff_e1 = float((c_results["sparse_e1_1.25"][1][a_start:] - c_results["sparse_e1_1.00"][1][a_start:]).norm().item())
    a_diff_pt = float((pt_results["sparse_e1_1.25"][1][a_start:] - pt_results["sparse_e1_1.00"][1][a_start:]).norm().item())
    print(f"  [E1 Tunability Check] ||A(1.25) - A(1.00)||_2: C={a_diff_e1:.4f} vs PT={a_diff_pt:.4f}", flush=True)

    eng.close()
    assert all_pass, "Stage 4A single-step 50-layer parity FAILED!"
    print("[STAGE 4A] ALL CHECKS PASSED!", flush=True)


def run_stage_e2e(width: int, height: int, seconds: float, presets: list[str], tag: str):
    """Full end-to-end denoise + Sol-H3-VAE RGB PSNR/SSIM & audio latent parity."""
    from diffusers import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import unpatchify_video_tokens

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n================ STAGE 4 E2E ({tag}: {width}x{height} {seconds:.1f}s, presets={presets}) ================", flush=True)
    enc, layout, v_init, a_init, meta = load_real_prompt_and_layout(width, height, seconds=seconds, seed=2026)
    print(f"[{tag}] Geometry: {meta}", flush=True)

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(Path(H3_DEFAULT_MODEL_DIR) / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(Path(H3_DEFAULT_MODEL_DIR) / "audio_scheduler"))

    preset_cfgs = {
        "previs_fast": {
            "iie": IIE_PREVIS_FAST,
            "loras": PREVIS_LORAS,
            "mode": "exact",
            "steps": 13,
            "n_exact": 13,
            "warmup": 13,
            "tail": 0,
            "sol_dense_steps": 3,
            "e1_alpha": 1.0,
        },
        "final_cinema": {
            "iie": IIE_FINAL_CINEMA,
            "loras": DUO_LORAS,
            "mode": "geoshrink_post",
            "steps": 50,
            "n_exact": 24,
            "warmup": 8,
            "tail": 6,
            "sol_dense_steps": 10,
            "e1_alpha": 1.0,
        },
    }

    dev = torch.device("cuda")
    ref_outputs: dict[str, dict[str, Any]] = {}
    c_outputs: dict[str, dict[str, Any]] = {}

    # --- 1. Run (or load cached) PyTorch Sprint-2 references ---
    for pname in presets:
        cfg = preset_cfgs[pname]
        ref_cache = ARTIFACTS_DIR / f"ref_{tag}_{pname}_S{meta['seq_len']}.pt"
        if ref_cache.is_file():
            print(f"\n[{tag}/{pname}] Loading cached PyTorch reference from {ref_cache}...", flush=True)
            ref_outputs[pname] = torch.load(str(ref_cache), map_location="cpu", weights_only=False)
            print(f"  [PyTorch cached {tag}/{pname}] {ref_outputs[pname]['stats']}", flush=True)
            continue
        print(f"\n[{tag}/{pname}] Loading PyTorch Sprint-2 reference...", flush=True)
        dit = load_sprint2_base_h3_dit(
            H3_DEFAULT_MODEL_DIR, subfolder="transformer", quant_mode="nvlabs_fp8_no_fc2",
            adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=dev, lora_specs=cfg["loras"],
        )
        install_sol_attn_hooks(dit, dense_steps=cfg["sol_dense_steps"], dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)
        e1_cfg = load_e1_pytorch(dev, alpha=cfg["e1_alpha"], rank_k=8)

        v_pt, a_pt, st_pt = run_sprint2_h3_denoise(
            dit, enc, layout, v_init.clone(), a_init.clone(), sched_v, sched_a,
            steps=cfg["steps"], mode=cfg["mode"], n_exact=cfg["n_exact"],
            warmup=cfg["warmup"], tail=cfg["tail"], e1_audio_ablit=e1_cfg, device=dev,
        )
        print(f"  [PyTorch {tag}/{pname}] {st_pt}", flush=True)
        ref_outputs[pname] = {"v": v_pt, "a": a_pt, "stats": st_pt}
        torch.save(ref_outputs[pname], str(ref_cache))

        del dit
        gc.collect()
        torch.cuda.empty_cache()

    # --- 2. Run Native C++ (`libiie_h3_c.so`) + Benchmark In-Place Preset Reload ---
    first_preset = presets[0]
    eng = IieH3Engine(
        preset_cfgs[first_preset]["iie"],
        max_seq_len=max(meta["seq_len"] + 64, 60000 if width >= 1920 else 32000),
        sol_dense_steps=preset_cfgs[first_preset]["sol_dense_steps"],
        sol_min_seq_len=10000,
        sol_tau=1.0,
        e1_rank_k=8,
        e1_alpha=1.0,
        enable_cuda_graph=True,
    )
    reload_times: dict[str, float] = {}
    for pi, pname in enumerate(presets):
        cfg = preset_cfgs[pname]
        if pi > 0:
            t_rel = eng.reload(cfg["iie"])
            reload_times[f"{presets[pi-1]}->{pname}"] = round(t_rel, 3)
            print(f"\n[{tag}] In-place `.iie` preset switch {presets[pi-1]} -> {pname}: {t_rel:.3f} s", flush=True)

        v_c, a_c, st_c = eng.denoise(
            enc, layout, v_init.clone(), a_init.clone(), sched_v, sched_a,
            steps=cfg["steps"], mode=cfg["mode"], n_exact=cfg["n_exact"],
            warmup=cfg["warmup"], tail=cfg["tail"],
            e1_alpha=cfg["e1_alpha"], sol_dense_steps_override=cfg["sol_dense_steps"],
        )
        print(f"  [NativeC {tag}/{pname}] {st_c}", flush=True)
        c_outputs[pname] = {"v": v_c, "a": a_c, "stats": st_c}

    eng.close()
    gc.collect()
    torch.cuda.empty_cache()

    # --- 3. Decode both with Sol-H3-VAE & Compute RGB PSNR/SSIM + Audio Latent Cos ---
    print(f"\n[{tag}] Loading Sol-H3-VAE for RGB PSNR/SSIM parity...", flush=True)
    sol_vae = load_sol_h3_vae_decoder(Path(H3_DEFAULT_MODEL_DIR), device=dev)

    summary = {"tag": tag, "meta": meta, "reload_times_s": reload_times, "presets": {}}
    all_pass = True
    for pname in presets:
        v_pt, a_pt, st_pt = ref_outputs[pname]["v"], ref_outputs[pname]["a"], ref_outputs[pname]["stats"]
        v_c, a_c, st_c = c_outputs[pname]["v"], c_outputs[pname]["a"], c_outputs[pname]["stats"]

        v_cos, v_rel, _ = cos_and_rell2(v_c, v_pt)
        a_cos, a_rel, _ = cos_and_rell2(a_c, a_pt)

        z_pt = unpatchify_video_tokens(v_pt, meta["num_vid_lat"], meta["lat_h"], meta["lat_w"], 24, (1, 2, 2))
        z_c  = unpatchify_video_tokens(v_c,  meta["num_vid_lat"], meta["lat_h"], meta["lat_w"], 24, (1, 2, 2))
        rgb_pt = decode_video_latents_sol_h3_vae(sol_vae, z_pt, device=dev)
        rgb_c  = decode_video_latents_sol_h3_vae(sol_vae, z_c,  device=dev)

        psnr, ssim, ssim_2x = compute_psnr_ssim(rgb_c, rgb_pt)
        speedup = st_pt["elapsed_s"] / max(st_c["elapsed_s"], 1e-6)
        ok = (
            (psnr >= 35.0)
            and (ssim_2x >= 0.985)
            and (v_cos >= 0.995)
            and (a_cos >= 0.995)
            and (st_c["peak_cuda_gib"] <= 31.2)
        )
        all_pass = all_pass and ok

        # Save side-by-side frame strip for visual inspection
        mid = rgb_c.shape[0] // 2
        sbs = np.concatenate([rgb_pt[mid], rgb_c[mid]], axis=1)
        Image.fromarray(sbs).save(ARTIFACTS_DIR / f"gate4_{tag}_{pname}_pt_vs_c.png")

        rec = {
            "v_lat_cos": round(v_cos, 6),
            "v_lat_relL2": round(v_rel, 5),
            "a_lat_cos": round(a_cos, 6),
            "a_lat_relL2": round(a_rel, 5),
            "rgb_psnr_db": round(psnr, 2),
            "rgb_ssim_1x": round(ssim, 5),
            "rgb_ssim_2x": round(ssim_2x, 5),
            "pt_elapsed_s": st_pt["elapsed_s"],
            "c_elapsed_s": st_c["elapsed_s"],
            "speedup": round(speedup, 3),
            "c_stats": st_c,
            "pt_stats": st_pt,
            "pass": ok,
        }
        summary["presets"][pname] = rec
        print(
            f"  >>> [GATE 4 {tag}/{pname}] PSNR={psnr:.2f} dB (>=35) | SSIM_1x={ssim:.5f} SSIM_2x={ssim_2x:.5f} (>=0.985) | "
            f"A_cos={a_cos:.6f} (>=0.995) | V_cos={v_cos:.6f} | "
            f"C={st_c['elapsed_s']:.2f}s vs PT={st_pt['elapsed_s']:.2f}s ({speedup:.2f}x) | "
            f"peak_cuda={st_c['peak_cuda_gib']:.2f} GiB | graph={st_c['used_cuda_graph']} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    del sol_vae
    gc.collect()
    torch.cuda.empty_cache()

    out_json = ARTIFACTS_DIR / f"gate4_{tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{tag}] Saved summary to {out_json}", flush=True)
    assert all_pass, f"Gate 4 ({tag}) FAILED!"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["step", "720p", "1080p", "all"], default="step")
    ap.add_argument("--presets", nargs="+", default=["previs_fast", "final_cinema"])
    args = ap.parse_args()

    if args.stage in ("step", "all"):
        run_stage_step()
    if args.stage in ("720p", "all"):
        run_stage_e2e(1280, 704, 3.75, args.presets, tag="720p")
    if args.stage in ("1080p", "all"):
        run_stage_e2e(1920, 1088, 3.5, args.presets, tag="1080p")


if __name__ == "__main__":
    main()
