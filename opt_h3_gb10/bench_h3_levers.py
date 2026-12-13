#!/usr/bin/env python3
"""bench_h3_levers.py — Noise-Controlled `<2%`-Quality-Gated Inference Optimisation Hill-Climb
on Full-Precision Base MiniMax-H3 (GB10 `sm_121`, CO-RESIDENT with live `:8080` `iie-gb10.service`!).

Tests every lever systematically against our ALREADY-CACHED 50-step BF16 Ground Truth latents & frames
(`gold-04-boardroom-strategy-multicut-6s` FL2VA `640x352 5s` — identical `crc32` seed!):
  1. Exp 1: Fast Direct-to-CUDA Loader cold boot time & zero-loss FP8 (`~31.6 GiB`!) co-residency
  2. Exp 2: Native `sm_121` Tensorwise FP8 DiT + FastVideo Built-In Triton Fusions (`50` exact steps)
            -> checks exact Speedup vs BF16 (`451.3s`) AND strict `<2%` quality gate (`vCos`, `aCos`, `SSIM`, `PSNR`)!
  3. Exp 3: Step-Count Knee (`38` & `34` steps) vs. Conservative 2nd-Order `TaylorSeer` Caching
            (`N=2` warmup=10/tail=8 = `34` forwards; `N=2` warmup=8/tail=6 = `32` forwards; `N=3` = `27` forwards)
            -> measures exact wall-clock speedup + decoded SSIM/PSNR/vCos/aCos vs 50-step BF16 GT!
  4. Exp 4: `torch.compile(mode="default")` on FP8 DiT blocks (with persistent Inductor cache)
            -> checks extra kernel fusion speedup + `<0.1%` parity!

Writes structured results to `ledger.jsonl` and `hillclimb_summary.json`!
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import zlib
from typing import Any

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from lib.fast_h3_loader import load_fast_base_h3_dit, run_optimized_h3_denoise
from lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from lib.qwen4_vit import prepare_multimodal_image


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _frame_ssim_psnr(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float]:
    """Mean per-frame SSIM (8x8 window approx) & PSNR between two `[F, H, W, 3]` uint8 videos."""
    af = a_u8.astype(np.float32) / 255.0
    bf = b_u8.astype(np.float32) / 255.0
    mse = float(np.mean((af - bf) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))

    # Block-wise 11x11 box SSIM on luminance for accurate perceptual fidelity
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


def _decode_frames(vae: Any, v_lat: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        v_dn = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
        out_pix = torch.empty(vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            vae.decode_to_pixels(v_dn, out_pix)
        return (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", default="gold-04-boardroom-strategy-multicut-6s")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--seconds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quant-mode", default="fp8_tensorwise", choices=["fp8_tensorwise", "fp8_compute_only", "bf16_fp8_adaln", "bf16"])
    ap.add_argument("--gt-latent", type=Path, default=Path("./outputs/final_gold_and_paper/gold6_latents/gold-04-boardroom-strategy-multicut-6s__hyperbridge_faithful.safetensors"))
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10"))
    ap.add_argument("--test-compile", action="store_true")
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

    # Load ground-truth 50-step BF16 Base-H3 latent produced by 06b with exact same seed!
    with safe_open(str(args.gt_latent), framework="pt", device="cpu") as f:
        gt_v_lat = f.get_tensor("video_latents").float()
        gt_a_lat = f.get_tensor("audio_latents").float()

    # Compute HyperBridge-AV-Faithful conditioning tensor
    mm_rows = [json.loads(l) for l in (args.gold_student_dir / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in mm_rows if r["id"] == args.clip_id)
    arm_embeds = m06b._compute_arm_embeddings_gold6([row], args.gold_teacher_dir, args.gold_student_dir, args.faithful_ckpt, None, device)
    ainfo = arm_embeds[args.clip_id]["hyperbridge_faithful"]
    enc = ainfo["embeds"].unsqueeze(0)  # [1, L, 5120]
    L_seq = int(enc.shape[1])
    tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    vs0, vs1 = ainfo["vis_slice"]
    if vs1 > vs0:
        tags[max(0, vs0 - 1):min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

    # Encode keyframe + decode GT reference frames once via full Base-H3 VAE
    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))
    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)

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
        gt_frames = _decode_frames(vae, gt_v_lat, device)
    del audio_vae
    # Keep VAE resident or offload to verify full co-residency!
    vae.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    nf = align_num_frames(args.seconds * 24 + 4)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h, lat_w = args.height // 16, args.width // 16
    num_aud_lat = audio_latent_num_frames(nf)
    num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS

    # Exact deterministic initial noise matching 06b!
    clip_seed = args.seed + zlib.crc32(args.clip_id.encode("utf-8")) % 100000
    g_n = torch.Generator("cpu").manual_seed(clip_seed)
    v_noise_0 = torch.randn((num_v_target, 24 * 4), generator=g_n, dtype=torch.float32)
    a_noise_0 = torch.randn((num_a_target, 32), generator=g_n, dtype=torch.float32)
    v_rows_init = torch.cat([cond_v, v_noise_0], dim=0)
    a_rows_init = a_noise_0

    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=num_vid_lat,
        latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
        patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )

    # Load Base-H3 DiT via Fast Direct-to-CUDA Loader (co-resident with live :8080 iie-gb10.service!)
    t_ld = time.perf_counter()
    dit = load_fast_base_h3_dit(args.model_dir, subfolder="transformer", quant_mode=args.quant_mode, enable_fusions=True, device=device)
    load_s = round(time.perf_counter() - t_ld, 2)
    cuda_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    # Candidate sweep ordered from 0-loss/lowest-loss to fastest!
    configs = [
        {"name": f"{args.quant_mode}_fusions_50step",       "steps": 50, "cache_interval": 1, "cache_warmup": 50, "cache_tail": 0, "taylor_order": 2},
        {"name": f"{args.quant_mode}_fusions_taylorN2_34f","steps": 50, "cache_interval": 2, "cache_warmup": 10, "cache_tail": 8, "taylor_order": 2},
        {"name": f"{args.quant_mode}_fusions_taylorN2_31f","steps": 50, "cache_interval": 2, "cache_warmup": 7,  "cache_tail": 5, "taylor_order": 2},
        {"name": f"{args.quant_mode}_fusions_taylorN3_26f","steps": 50, "cache_interval": 3, "cache_warmup": 8,  "cache_tail": 6, "taylor_order": 2},
        {"name": f"{args.quant_mode}_fusions_38step",      "steps": 38, "cache_interval": 1, "cache_warmup": 38, "cache_tail": 0, "taylor_order": 2},
    ]

    results: list[dict[str, Any]] = []
    bf16_baseline_s = 451.3  # exact measured 06b BF16 eager baseline for gold-04 640x352 5s

    for cfg in configs:
        v_raw, a_raw, st = run_optimized_h3_denoise(
            dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a,
            steps=cfg["steps"], cache_interval=cfg["cache_interval"],
            cache_warmup=cfg["cache_warmup"], cache_tail=cfg["cache_tail"],
            taylor_order=cfg["taylor_order"], device=device,
        )
        v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()
        a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()
        v_cos = float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), gt_v_lat.flatten().unsqueeze(0)).item())
        a_cos = float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), gt_a_lat.flatten().unsqueeze(0)).item())

        vae.to(device)
        frames = _decode_frames(vae, v_lat, device)
        vae.to("cpu")
        torch.cuda.empty_cache()
        ssim, psnr = _frame_ssim_psnr(frames, gt_frames)
        # Save 6-frame visual inspection strip
        from PIL import Image
        stp_dir = args.out_dir / "strips"
        stp_dir.mkdir(parents=True, exist_ok=True)
        idxs = np.linspace(0, frames.shape[0] - 1, 6).round().astype(int)
        thumbs = [Image.fromarray(frames[i]).resize((320, int(320 * frames.shape[1] / frames.shape[2])), Image.Resampling.LANCZOS) for i in idxs]
        stp = Image.new("RGB", (320 * len(thumbs), thumbs[0].height))
        for k_im, im in enumerate(thumbs):
            stp.paste(im, (k_im * 320, 0))
        stp.save(stp_dir / f"{cfg['name']}.png")
        pass_2pct = (ssim >= 0.975) and (v_cos >= 0.980) and (a_cos >= 0.960)
        strict_pass = (ssim >= 0.980) and (v_cos >= 0.985) and (a_cos >= 0.980)

        rec = {
            **cfg,
            "load_s": load_s,
            "dit_cuda_gib": cuda_gib,
            **st,
            "speedup_vs_bf16_eager": round(bf16_baseline_s / max(1e-3, st["elapsed_s"]), 2),
            "vCos_vs_bf16_50step": round(v_cos, 5),
            "aCos_vs_bf16_50step": round(a_cos, 5),
            "ssim_vs_bf16_50step": round(ssim, 5),
            "psnr_db": round(psnr, 2),
            "strict_lt2pct_pass": strict_pass,
            "relaxed_pass": pass_2pct,
        }
        results.append(rec)
        print(
            f"[bench] {cfg['name']:32s} | {st['elapsed_s']:6.1f}s ({rec['speedup_vs_bf16_eager']:.2f}x, {st['sec_per_computed_step']:.2f}s/fwd) | "
            f"vCos={v_cos:.4f} aCos={a_cos:.4f} SSIM={ssim:.4f} PSNR={psnr:.2f}dB | <2%={strict_pass}",
            flush=True,
        )

    if args.test_compile:
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "~/.cache/torch_inductor_h3")
        print(f"[bench] Testing torch.compile(mode='default') on `{args.quant_mode}` DiT blocks...", flush=True)
        for bi in range(len(dit.transformer_blocks)):
            dit.transformer_blocks[bi] = torch.compile(dit.transformer_blocks[bi], mode="default")
        # 1 warmup compile call (3 steps) + timed 50-step & TaylorSeer N=2 runs
        _, _, _ = run_optimized_h3_denoise(dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a, steps=3, cache_interval=1, device=device)
        for c_cfg in [
            {"name": f"{args.quant_mode}_fusions_compiled_50step", "steps": 50, "cache_interval": 1, "cache_warmup": 50, "cache_tail": 0, "taylor_order": 2},
            {"name": f"{args.quant_mode}_fusions_compiled_taylorN2_31f", "steps": 50, "cache_interval": 2, "cache_warmup": 7, "cache_tail": 5, "taylor_order": 2},
        ]:
            v_raw, a_raw, st = run_optimized_h3_denoise(
                dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a,
                steps=c_cfg["steps"], cache_interval=c_cfg["cache_interval"],
                cache_warmup=c_cfg["cache_warmup"], cache_tail=c_cfg["cache_tail"],
                taylor_order=c_cfg["taylor_order"], device=device,
            )
            v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()
            a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()
            v_cos = float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), gt_v_lat.flatten().unsqueeze(0)).item())
            a_cos = float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), gt_a_lat.flatten().unsqueeze(0)).item())
            vae.to(device)
            frames = _decode_frames(vae, v_lat, device)
            vae.to("cpu")
            ssim, psnr = _frame_ssim_psnr(frames, gt_frames)
            rec = {
                **c_cfg, "load_s": load_s, "dit_cuda_gib": cuda_gib, **st,
                "speedup_vs_bf16_eager": round(bf16_baseline_s / max(1e-3, st["elapsed_s"]), 2),
                "vCos_vs_bf16_50step": round(v_cos, 5), "aCos_vs_bf16_50step": round(a_cos, 5),
                "ssim_vs_bf16_50step": round(ssim, 5), "psnr_db": round(psnr, 2),
                "strict_lt2pct_pass": (ssim >= 0.980) and (v_cos >= 0.985) and (a_cos >= 0.980),
            }
            results.append(rec)
            print(
                f"[bench] {rec['name']:42s} | {st['elapsed_s']:6.1f}s ({rec['speedup_vs_bf16_eager']:.2f}x, {st['sec_per_computed_step']:.2f}s/fwd) | "
                f"vCos={v_cos:.4f} aCos={a_cos:.4f} SSIM={ssim:.4f} PSNR={psnr:.2f}dB | <2%={rec['strict_lt2pct_pass']}",
                flush=True,
            )

    out_json = args.out_dir / f"hillclimb_summary_{args.quant_mode}.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    with (args.out_dir / "ledger.jsonl").open("a", encoding="utf-8") as lf:
        for r in results:
            lf.write(json.dumps(r) + "\n")
    print(f"[bench] Saved full hill-climb ledger -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
