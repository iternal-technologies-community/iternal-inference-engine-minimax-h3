#!/usr/bin/env python3
"""bench_sprint2_s22.py — Sprint 2 Experiment S2-2 on NVIDIA GB10 (co-resident with live :8080 iie-gb10).

Tests high-fidelity (<2%-loss) GB10 `sm_121` Linear Quantization + Rank-24 Folded AdaLN + `torch.compile`:
  1. `modality_split_fp8` (boundary BF16 layers + `[text]` isolated from `[video|audio]` 195.8 TFLOPS Tensorwise FP8)
  2. `hybrid_mxfp8` (boundary BF16 + FlashInfer cuDNN `MXFP8 (1x32)` on `fc_in` + `ModalitySplitFP8` on QKV/O/FFN_out)
  3. Optional `torch.compile(mode="default")` on whichever passes `<2%` quality gate!
  4. Tests BOTH exact 50-step AND the winning S2-1 step-reduction mode (passed via `--best-mode`, `--best-steps`, etc.)!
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


def _decode_frames(vae: Any, v_lat: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        v_dn = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
        out_pix = torch.empty(vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            vae.decode_to_pixels(v_dn, out_pix)
        return (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()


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
    ap.add_argument("--quant-mode", default="mxfp8_qkv_fcin", choices=["nvlabs_fp8_no_fc2", "mxfp8_qkv_fcin", "modality_split_fp8", "hybrid_mxfp8"])
    ap.add_argument("--boundary-layers", type=int, default=2)
    ap.add_argument("--best-mode", default="geoshrink_post")
    ap.add_argument("--best-steps", type=int, default=50)
    ap.add_argument("--best-n-exact", type=int, default=25)
    ap.add_argument("--best-warmup", type=int, default=8)
    ap.add_argument("--best-tail", type=int, default=6)
    ap.add_argument("--test-compile", action="store_true")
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
    patch_h3_vae_batched_decode(vae, tile_batch=12)

    W, H = 640, 352
    with torch.no_grad():
        gt_frames = _decode_frames(vae, gt_v_lat, device)
        img = prepare_multimodal_image(row["still_path"], W, H)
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

    nf = align_num_frames(5 * 24 + 4)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h, lat_w = H // 16, W // 16
    num_aud_lat = audio_latent_num_frames(nf)
    num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS

    clip_seed = 2026 + zlib.crc32(args.clip_id.encode("utf-8")) % 100000
    g_n = torch.Generator("cpu").manual_seed(clip_seed)
    v_rows_init = torch.cat([cond_v, torch.randn((num_v_target, 24 * 4), generator=g_n, dtype=torch.float32)], dim=0)
    a_rows_init = torch.randn((num_a_target, 32), generator=g_n, dtype=torch.float32)

    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=num_vid_lat,
        latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
        patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )

    t_ld = time.perf_counter()
    dit = load_sprint2_base_h3_dit(
        args.model_dir, subfolder="transformer", quant_mode=args.quant_mode,
        adaln_rank=24, boundary_bf16_layers=args.boundary_layers, enable_fusions=True, device=device,
    )
    load_s = round(time.perf_counter() - t_ld, 2)
    cuda_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    bf16_baseline_s = 451.3
    results = []

    def _eval_arm(name: str, kw: dict[str, Any]) -> dict[str, Any]:
        v_raw, a_raw, st = run_sprint2_h3_denoise(dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a, device=device, **kw)
        v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()
        a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()
        v_cos = float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), gt_v_lat.flatten().unsqueeze(0)).item())
        a_cos = float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), gt_a_lat.flatten().unsqueeze(0)).item())
        vae.to(device)
        frames = _decode_frames(vae, v_lat, device)
        vae.to("cpu")
        torch.cuda.empty_cache()
        ssim, psnr = _frame_ssim_psnr(frames, gt_frames)
        _save_strip(frames, args.out_dir / "strips_s2" / f"{name}.png")
        rec = {
            "name": name, "quant_mode": args.quant_mode, "boundary_layers": args.boundary_layers,
            "load_s": load_s, "dit_cuda_gib": cuda_gib, **st,
            "speedup_vs_bf16_eager": round(bf16_baseline_s / max(1e-3, st["elapsed_s"]), 2),
            "vCos_vs_bf16_50step": round(v_cos, 5), "aCos_vs_bf16_50step": round(a_cos, 5),
            "ssim_vs_bf16_50step": round(ssim, 5), "psnr_db": round(psnr, 2),
            "lt2pct_pass": (v_cos >= 0.985) and (a_cos >= 0.980) and (ssim >= 0.935),
        }
        results.append(rec)
        print(
            f"[S2-2] {name:42s} | {st['elapsed_s']:6.1f}s ({rec['speedup_vs_bf16_eager']:.2f}x, {st['sec_per_computed_step']:.2f}s/fwd) | "
            f"vCos={v_cos:.4f} aCos={a_cos:.4f} SSIM={ssim:.4f} PSNR={psnr:.2f}dB | pass={rec['lt2pct_pass']}",
            flush=True,
        )
        return rec

    tag = f"s22_{args.quant_mode}_bnd{args.boundary_layers}"
    r50 = _eval_arm(f"{tag}_50step", {"mode": "exact", "steps": 50})
    best_kw = {"mode": args.best_mode, "steps": args.best_steps, "n_exact": args.best_n_exact, "warmup": args.best_warmup, "tail": args.best_tail}
    _eval_arm(f"{tag}_{args.best_mode}", best_kw)

    if args.test_compile and r50["vCos_vs_bf16_50step"] >= 0.980:
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "~/.cache/torch_inductor_h3")
        print(f"[S2-2] Compiling DiT blocks for {tag}...", flush=True)
        for bi in range(len(dit.transformer_blocks)):
            dit.transformer_blocks[bi] = torch.compile(dit.transformer_blocks[bi], mode="default")
        run_sprint2_h3_denoise(dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a, steps=3, mode="exact", device=device)
        _eval_arm(f"{tag}_compiled_{args.best_mode}", best_kw)

    out_json = args.out_dir / f"sprint2_s22_{args.quant_mode}_bnd{args.boundary_layers}.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[S2-2] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
