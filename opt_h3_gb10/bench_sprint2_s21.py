#!/usr/bin/env python3
"""bench_sprint2_s21.py — Sprint 2 Experiment S2-1 on NVIDIA GB10 (co-resident with live :8080 iie-gb10).

Tests (against exact 50-step BF16 Ground Truth on `gold-04` 640x352 5s, identical crc32 seed):
  1. A1b: Bit-lossless Batched 36L ViT Video VAE Decode (`B=1` vs `tile_batch=12`) at 640x352 & 1920x1088 (1080p)
  2. A1a: Exact Rank-24 Folded AdaLN (`26.01 GB -> 232 MB`, `bf16_folded_adaln` ~36.8 GiB) 50-step parity & speed
  3. A2a: GeoShrink (arXiv:2609.33723) + PoSTCache (arXiv:2610.25664) at 28f, 25f, 22f, 20f NFEs
  4. A2b: Exact Zero-Cache Dual-Clock 2nd-Order ODE Solvers: `res_2m` (28f, 24f) & `cab2` (26f)
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import zlib
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.qwen4_vit import prepare_multimodal_image
from experiments.lib.sprint2_ops import (
    load_sprint2_base_h3_dit,
    patch_h3_vae_batched_decode,
    run_sprint2_h3_denoise,
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _frame_ssim_psnr(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float]:
    af = a_u8.astype(np.float32) / 255.0
    bf = b_u8.astype(np.float32) / 255.0
    mse = float(np.mean((af - bf) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
    ay = torch.from_numpy(0.299 * af[..., 0] + 0.587 * af[..., 1] + 0.114 * af[..., 2]).unsqueeze(1)
    by = torch.from_numpy(0.299 * bf[..., 0] + 0.587 * bf[..., 1] + 0.114 * bf[..., 2]).unsqueeze(1)
    mu_a = F.avg_pool2d(ay, 11, stride=1, padding=5)
    mu_b = F.avg_pool2d(by, 11, stride=1, padding=5)
    sig_a = F.avg_pool2d(ay * ay, 11, stride=1, padding=5) - mu_a * mu_a
    sig_b = F.avg_pool2d(by * by, 11, stride=1, padding=5) - mu_b * mu_b
    sig_ab = F.avg_pool2d(ay * by, 11, stride=1, padding=5) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (sig_a + sig_b + c2))
    return float(ssim_map.mean().item()), psnr


def _decode_frames(vae: Any, v_lat: torch.Tensor, device: torch.device) -> tuple[np.ndarray, float]:
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        v_dn = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
        out_pix = torch.empty(vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            vae.decode_to_pixels(v_dn, out_pix)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy(), dt


def _save_strip(frames: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, frames.shape[0] - 1, 6).round().astype(int)
    thumbs = [Image.fromarray(frames[i]).resize((320, int(320 * frames.shape[1] / frames.shape[2])), Image.Resampling.LANCZOS) for i in idxs]
    stp = Image.new("RGB", (320 * len(thumbs), thumbs[0].height))
    for k, im in enumerate(thumbs):
        stp.paste(im, (k * 320, 0))
    stp.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", default="gold-04-boardroom-strategy-multicut-6s")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--seconds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gt-latent", type=Path, default=Path("./outputs/final_gold_and_paper/gold6_latents/gold-04-boardroom-strategy-multicut-6s__hyperbridge_faithful.safetensors"))
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10"))
    args = ap.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    m06b = _load_mod("m06b_mod", REPO_ROOT / "experiments" / "06b_eval_gold6_and_paper.py")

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

    with safe_open(str(args.gt_latent), framework="pt", device="cpu") as f:
        gt_v_lat = f.get_tensor("video_latents").float()
        gt_a_lat = f.get_tensor("audio_latents").float()

    mm_rows = [json.loads(l) for l in (args.gold_student_dir / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in mm_rows if r["id"] == args.clip_id)
    arm_embeds = m06b._compute_arm_embeddings_gold6([row], args.gold_teacher_dir, args.gold_student_dir, args.faithful_ckpt, None, device)
    ainfo = arm_embeds[args.clip_id]["hyperbridge_faithful"]
    enc = ainfo["embeds"].unsqueeze(0)
    L_seq = int(enc.shape[1])
    tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    vs0, vs1 = ainfo["vis_slice"]
    if vs1 > vs0:
        tags[max(0, vs0 - 1):min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))
    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)
    del audio_vae

    # =========================================================================
    # A1b: Benchmark Unbatched (B=1) vs Batched (tile_batch=12) Video VAE Decode!
    # =========================================================================
    print("\n=== S2-1 / A1b: Video VAE Tile-Batching Benchmark (640x352 & 1920x1088) ===", flush=True)
    gt_frames, dt_vae_640_b1 = _decode_frames(vae, gt_v_lat, device)
    # Test 1080p 1-chunk (6 latent frames = 24 pixels frames) B=1 vs B=12 for fast exact parity check!
    lat_1080_1c = F.interpolate(gt_v_lat[:, :, :6].float(), size=(6, 68, 120), mode="trilinear", align_corners=False)
    f1080_b1, dt_vae_1080_b1 = _decode_frames(vae, lat_1080_1c, device)

    patch_h3_vae_batched_decode(vae, tile_batch=12)
    gt_frames_b12, dt_vae_640_b12 = _decode_frames(vae, gt_v_lat, device)
    f1080_b12, dt_vae_1080_b12 = _decode_frames(vae, lat_1080_1c, device)
    ssim_v640, psnr_v640 = _frame_ssim_psnr(gt_frames_b12, gt_frames)
    ssim_v1080, psnr_v1080 = _frame_ssim_psnr(f1080_b12, f1080_b1)
    vae_bench = {
        "640x352_b1_s": round(dt_vae_640_b1, 2),
        "640x352_b12_s": round(dt_vae_640_b12, 2),
        "640x352_speedup": round(dt_vae_640_b1 / max(1e-3, dt_vae_640_b12), 2),
        "640x352_psnr_db": round(psnr_v640, 2),
        "1080p_1chunk_b1_s": round(dt_vae_1080_b1, 2),
        "1080p_1chunk_b12_s": round(dt_vae_1080_b12, 2),
        "1080p_speedup": round(dt_vae_1080_b1 / max(1e-3, dt_vae_1080_b12), 2),
        "1080p_psnr_db": round(psnr_v1080, 2),
        "1080p_ssim": round(ssim_v1080, 6),
    }
    print(f"[VAE-A1b] {json.dumps(vae_bench)}", flush=True)
    del lat_1080_1c, f1080_b1, f1080_b12, gt_frames_b12

    # Encode keyframe
    with torch.no_grad():
        img = prepare_multimodal_image(row["still_path"], args.width, args.height)
        pix = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None, :, None].to(device=device, dtype=torch.float32).div_(255.0)
        post = vae.encode_keyframe(vae.normalize_pixels(pix)).latent_dist
        lat = vae.normalize_latents(post.sample(generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).to(torch.float16).float()).cpu()
        clean_rows = patchify_video_latents(lat, (1, 2, 2))
        noise_rows = keyframe_condition_noise(
            ((1, int(lat.shape[3]), int(lat.shape[4])),), (1, 2, 2), int(vae.latent_channels),
            generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED), device=torch.device("cpu"),
        )
        cond_v = sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows).float().contiguous()
    vae.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    nf = align_num_frames(args.seconds * 24 + 4)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h, lat_w = args.height // 16, args.width // 16
    num_aud_lat = audio_latent_num_frames(nf)
    num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS

    clip_seed = args.seed + zlib.crc32(args.clip_id.encode("utf-8")) % 100000
    g_n = torch.Generator("cpu").manual_seed(clip_seed)
    v_rows_init = torch.cat([cond_v, torch.randn((num_v_target, 24 * 4), generator=g_n, dtype=torch.float32)], dim=0)
    a_rows_init = torch.randn((num_a_target, 32), generator=g_n, dtype=torch.float32)

    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=num_vid_lat,
        latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
        patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )

    # =========================================================================
    # A1a: Load Base-H3 with Exact Rank-24 Folded AdaLN (`~36.8 GiB`, -13 GiB vs FP8 AdaLN!)
    # =========================================================================
    t_ld = time.perf_counter()
    dit = load_sprint2_base_h3_dit(args.model_dir, subfolder="transformer", quant_mode="bf16_folded_adaln", adaln_rank=24, enable_fusions=True, device=device)
    load_s = round(time.perf_counter() - t_ld, 2)
    cuda_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    # Sweep A1a parity + A2a GeoShrink+PoSTCache + A2b Exact res_2m / cab2!
    arms = [
        {"name": "s21_folded_adaln_50step_exact",  "mode": "exact",          "steps": 50, "n_exact": 50},
        {"name": "s21_geoshrink_post_28f",         "mode": "geoshrink_post", "steps": 50, "n_exact": 28, "warmup": 8, "tail": 7, "geoshrink_rho": 1.5, "postcache_alpha": 0.5},
        {"name": "s21_geoshrink_post_25f",         "mode": "geoshrink_post", "steps": 50, "n_exact": 25, "warmup": 8, "tail": 6, "geoshrink_rho": 1.5, "postcache_alpha": 0.5},
        {"name": "s21_geoshrink_post_22f",         "mode": "geoshrink_post", "steps": 50, "n_exact": 22, "warmup": 7, "tail": 6, "geoshrink_rho": 1.5, "postcache_alpha": 0.5},
        {"name": "s21_geoshrink_post_20f",         "mode": "geoshrink_post", "steps": 50, "n_exact": 20, "warmup": 6, "tail": 5, "geoshrink_rho": 1.5, "postcache_alpha": 0.5},
        {"name": "s21_res2m_28step_exact",         "mode": "res2m",          "steps": 28},
        {"name": "s21_res2m_24step_exact",         "mode": "res2m",          "steps": 24},
        {"name": "s21_cab2_26step_exact",          "mode": "cab2",           "steps": 26},
    ]

    results = []
    bf16_baseline_s = 451.3
    for arm in arms:
        kw = {k: v for k, v in arm.items() if k != "name"}
        v_raw, a_raw, st = run_sprint2_h3_denoise(dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a, device=device, **kw)
        v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()
        a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()
        v_cos = float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), gt_v_lat.flatten().unsqueeze(0)).item())
        a_cos = float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), gt_a_lat.flatten().unsqueeze(0)).item())

        vae.to(device)
        frames, _ = _decode_frames(vae, v_lat, device)
        vae.to("cpu")
        torch.cuda.empty_cache()
        ssim, psnr = _frame_ssim_psnr(frames, gt_frames)
        _save_strip(frames, args.out_dir / "strips_s2" / f"{arm['name']}.png")

        rec = {
            **arm,
            "load_s": load_s,
            "dit_cuda_gib": cuda_gib,
            **st,
            "speedup_vs_bf16_eager": round(bf16_baseline_s / max(1e-3, st["elapsed_s"]), 2),
            "vCos_vs_bf16_50step": round(v_cos, 5),
            "aCos_vs_bf16_50step": round(a_cos, 5),
            "ssim_vs_bf16_50step": round(ssim, 5),
            "psnr_db": round(psnr, 2),
            "lt2pct_pass": (v_cos >= 0.990) and (a_cos >= 0.990) and (ssim >= 0.945),
        }
        results.append(rec)
        print(
            f"[S2-1] {arm['name']:32s} | {st['elapsed_s']:6.1f}s ({rec['speedup_vs_bf16_eager']:.2f}x, {st['sec_per_computed_step']:.2f}s/fwd, {st['computed_steps']}f) | "
            f"vCos={v_cos:.4f} aCos={a_cos:.4f} SSIM={ssim:.4f} PSNR={psnr:.2f}dB | pass={rec['lt2pct_pass']}",
            flush=True,
        )

    out_payload = {"vae_bench": vae_bench, "arms": results}
    out_json = args.out_dir / "sprint2_s21_summary.json"
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\n[S2-1] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
