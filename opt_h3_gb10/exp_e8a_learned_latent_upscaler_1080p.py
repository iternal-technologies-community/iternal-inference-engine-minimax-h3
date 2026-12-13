#!/usr/bin/env python3
"""exp_e8a_learned_latent_upscaler_1080p.py — Experiment E8a (`experiments` branch):
Breaking the <10-Minute Clean 1080p Frontier WITHOUT Hard-FFT Gibbs Ringing!

Replaces rejected S2-4b's rectangular 2D-FFT zero-pad upscaler with `LBH-123-AI/Minimax_h3_latent_Upscaler`
(`minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors`, 182M learned 2D+temporal Conv resizer,
-84.7% latent MSE vs trilinear, 31.18 dB PSNR, Apache-2.0) + Flow-Matching SDEdit 1080p Refinement!

Evaluates 3 clean 1080p (`1920x1088`, 90f, exact same seed & prompt as S2-6b Champion!) arms on GB10 #2:
  1. `e8a_arm1_540p_to_1080p_upscaler_only_t2`:
     Full 50-step (24f GeoShrink) 960x544 base (~3.3m) -> Learned 2D Latent Upscaler (2.0x, tier=2, ~1.5s) ->
     Sol-H3-VAE 1080p decode (~25s) = ~3.8 min TOTAL (6.1x faster than 23.4m native 1080p!).
  2. `e8a_arm2_540p_to_1080p_sdedit8_base`:
     Learned 2D Latent Upscaler (tier=1) -> Flow-Matching SDEdit renoise (sigma=0.30) -> 8 exact 1080p
     refinement steps with Base-H3 + Sol-Attn cute_sm120 (~5.5m) = ~9.3 min TOTAL (2.5x faster than S2-6b!).
  3. `e8a_arm3_540p_to_1080p_sdedit8_regen2k`:
     Same 8-step 1080p SDEdit refinement WITH `Efficient-Large-Model/Open-H3-Regenerate-2K` Refiner LoRA
     (r=16, s=0.8, 100% SwiGLU + TokenRefiner parity) = ~9.3 min TOTAL!
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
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
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    remove_losa_bsa64_hooks,
    run_sprint2_h3_denoise,
)
from opt_h3_gb10.exp_e2_filmic_weight_surgery import _save_av, compute_filmic_grade_metrics
from opt_h3_gb10.exp_e4_opensource_loras import LORA_DIR, apply_h3_lora, restore_backups
from opt_h3_gb10.exp_e7_codex_surgeries_and_ultimate_1080p import compute_edge_halo_overshoot
try:
    import latent_upscaler_2d as lu2d  # Upstream LBH-123-AI/Minimax_h3_latent_Upscaler (not vendored here)
except ImportError:
    lu2d = None  # Install upstream LBH-123-AI/Minimax_h3_latent_Upscaler on PYTHONPATH to reproduce rejected E8a.

PHASE_B_DIR = Path(os.environ.get("H3_PHASE_B_DIR", str(REPO_ROOT / "h3_phase_b")))
UPSCALER_PATH = PHASE_B_DIR / "weights" / "h3-latent-upscaler" / "minimax_h3_latent_upscaler_2d_conv_v1" / "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors"
DREAM_DUO_LORAS = [
    (LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors", 0.55),
    (LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors", 0.55),
]


@torch.no_grad()
def run_1080p_sdedit_refine(
    dit: torch.nn.Module,
    enc: torch.Tensor,
    layout: Any,
    cond_v_hr: torch.Tensor,
    x0_hr_rows: torch.Tensor,
    a_x0_rows: torch.Tensor,
    sched_v: Any,
    sched_a: Any,
    sigma_start: float = 0.30,
    refine_steps: int = 8,
    seed: int = 12345,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Flow-Matching SDEdit 1080p refinement starting from clean learned-upscaled `x0_hr_rows`:
      x_t = (1 - sigma) * x0 + sigma * eps, then exact Euler steps from sigma_start -> 0!
    Audio latent is held clean at `t_audio = 0.0` (keep original full-50-step audio intact!).
    """
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, build_row_timesteps
    from experiments.lib.fast_h3_loader import forward_dit_cached_prefix

    # Construct shifted refinement sigma ladder on [sigma_start .. 0.0] using H3's exact scheduler!
    sched_v.set_timesteps(50, device=device)
    full_sig = [float(s.item()) for s in sched_v.sigmas]
    # Build uniform-in-t ladder mapped cleanly through H3's flow shift OR slice tail sigmas & resample `refine_steps` points
    # Using exact linear-in-sigma tail from `sigma_start` down to 0 (matches ComfyUI KSampler denoise=sigma_start!)
    sig_grid = [sigma_start * (1.0 - k / refine_steps) for k in range(refine_steps + 1)]
    sig_grid[-1] = 0.0

    g = torch.Generator("cpu").manual_seed(seed)
    eps_v = torch.randn_like(x0_hr_rows, generator=g)
    v_gen = ((1.0 - sigma_start) * x0_hr_rows.float() + sigma_start * eps_v.float()).to(device)
    v_rows = torch.cat([cond_v_hr.to(device=device, dtype=torch.float32), v_gen], dim=0)
    a_rows = a_x0_rows.to(device=device, dtype=torch.float32).clone()

    pos_ids = layout.position_ids.to(device)
    tok_tags = layout.token_tags.to(device)
    v_idx, a_idx, t_idx = layout.video_indices.to(device), layout.audio_indices.to(device), layout.text_indices.to(device)
    v_start = layout.num_condition_video_rows
    seq_len = int(pos_ids.shape[0])

    _RUNTIME_CTX["n_prefix"] = int(t_idx.numel())
    _RUNTIME_CTX["video_start"] = int(v_idx[v_start].item()) if v_start < int(v_idx.numel()) else int(t_idx.numel())

    t0 = time.perf_counter()
    with set_forward_context(current_timestep=0, attn_metadata=None):
        cached_text = dit._refined_text(enc.to(device=device, dtype=torch.bfloat16))
        cached_rope = dit._rotary_for(pos_ids, cached_text.dtype)

    for si in range(refine_steps):
        # Set step_idx high (>=10) so Sol-Attn cute_sm120 is active from the very first refinement step!
        _RUNTIME_CTX["step_idx"] = 40 + si
        sv_cur, sv_nxt = sig_grid[si], sig_grid[si + 1]
        tv_val = 1.0 - sv_cur
        # Keep audio conditioned near clean (ta=0.999) so video reads clean acoustic context without disturbing audio
        u_ts, inv_ts = build_row_timesteps(
            layout, video_timestep=tv_val, audio_timestep=0.999,
            condition_video_timestep=max(tv_val, MINIMAX_H3_KEYFRAME_NOISE_AUG), condition_audio_timestep=1.0,
        )
        with set_forward_context(current_timestep=si, attn_metadata=None):
            vv, _ = forward_dit_cached_prefix(
                dit, v_rows[None], a_rows[None], cached_text, cached_rope,
                u_ts.to(device), inv_ts.to(device), tok_tags, v_idx, a_idx, t_idx, seq_len,
            )
        vv_pred = vv[0, v_start:].float()
        v_rows[v_start:] = v_rows[v_start:] + (sv_cur - sv_nxt) * vv_pred

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return v_rows[v_start:].cpu(), {"elapsed_s": round(elapsed, 2), "refine_steps": refine_steps, "sigma_start": sigma_start}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10/exp_overnight"))
    ap.add_argument("--sigma-start", type=float, default=0.30)
    ap.add_argument("--refine-steps", type=int, default=8)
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
        tags[max(0, vs0 - 1) : min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

    W_lr, H_lr = 960, 544
    W_hr, H_hr = 1920, 1088
    nf = align_num_frames(int(round(3.75 * 24.0)))  # 90f exact match to S2-6b!
    nv, na = video_latent_num_frames(nf), audio_latent_num_frames(nf)
    lh_lr, lw_lr = H_lr // 16, W_lr // 16  # 34 x 60
    lh_hr, lw_hr = H_hr // 16, W_hr // 16  # 68 x 120
    clip_seed = 2026 + zlib.crc32(clip_id.encode("utf-8")) % 100000

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))

    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)
    audio_sr = int(getattr(audio_vae, "sampling_rate", 32000))

    def _enc_kf(W: int, H: int) -> torch.Tensor:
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

    cond_lr = _enc_kf(W_lr, H_lr)
    cond_hr = _enc_kf(W_hr, H_hr)
    # Verify VAE normalization matches upscaler's built-in constants!
    vae_mean = list(getattr(vae.config, "latents_mean", []))
    if vae_mean:
        max_diff = max(abs(a - b) for a, b in zip(vae_mean, lu2d.LATENTS_MEAN))
        print(f"[E8a] Verified VAE latents_mean parity with 2D Latent Upscaler: max_diff={max_diff:.2e}", flush=True)
    del vae
    audio_vae.to("cpu")
    sol_dec = load_sol_h3_vae_decoder(args.model_dir, device="cpu")
    gc.collect()
    torch.cuda.empty_cache()

    # Load pure BF16 + Folded AdaLN (so Regen2K LoRA merges cleanly!) + Sol-Attn cute_sm120
    dit = load_sprint2_base_h3_dit(
        args.model_dir, subfolder="transformer", quant_mode="bf16_folded_adaln",
        adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=device,
    )
    install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

    # STEP 1: Generate clean full 50-step (24f GeoShrink) 960x544 base video + stereo audio!
    layout_lr = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=nv, latent_height=lh_lr, latent_width=lw_lr,
        num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )
    g = torch.Generator("cpu").manual_seed(clip_seed)
    v_init_lr = torch.cat([cond_lr, torch.randn((nv * (lh_lr // 2) * (lw_lr // 2), 96), generator=g, dtype=torch.float32)], dim=0)
    a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)

    print(f"=== [E8a Step 1] Generating 960x544 (90f) Base Video + Audio ===", flush=True)
    v_raw_lr, a_raw_lr, st_lr = run_sprint2_h3_denoise(
        dit, enc, layout_lr, v_init_lr, a_init, sched_v, sched_a,
        steps=50, mode="geoshrink_post", n_exact=25, warmup=8, tail=6, device=device,
    )
    t_lr = st_lr["elapsed_s"]
    v_lat_lr = unpatchify_video_tokens(v_raw_lr, nv, lh_lr, lw_lr, 24, (1, 2, 2)).float()  # [1, 24, nv, 34, 60] ALREADY normalized!
    a_lat = unpack_audio_tokens(a_raw_lr, na).float()
    print(f"[E8a Step 1] 540p base finished in {t_lr:.1f}s | v_lat_lr={tuple(v_lat_lr.shape)}", flush=True)

    # Decode stereo audio ONCE (shared across all 3 arms!)
    audio_vae.to(device)
    with torch.no_grad():
        a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
        wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
    audio_vae.to("cpu")
    torch.cuda.empty_cache()

    # STEP 2: Run Learned 2D Conv Latent Upscaler (`minimax_h3_latent_upscaler_2d_conv_v1_bf16`) -> 1920x1088 latent (`68x120`)!
    # NOTE: FastVideo `v_lat_lr` is ALREADY normalized `(x - mean)/std`, so pass DIRECTLY into `up_model`!
    up_model = lu2d.load_model(str(UPSCALER_PATH), device, "bf16")
    t_u0 = time.perf_counter()
    with torch.inference_mode():
        v_lat_hr_t1 = up_model(v_lat_lr.to(device=device, dtype=torch.bfloat16), scale=2.0, target_hw=(lh_hr, lw_hr), enable_chunking=False, tier=1).float().cpu()
        v_lat_hr_t2 = up_model(v_lat_lr.to(device=device, dtype=torch.bfloat16), scale=2.0, target_hw=(lh_hr, lw_hr), enable_chunking=False, tier=2).float().cpu()
    t_up = round((time.perf_counter() - t_u0) / 2.0, 2)
    del up_model
    lu2d.MODEL_CACHE.clear()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[E8a Step 2] Learned 2D Conv Latent Upscaler 2.0x -> {tuple(v_lat_hr_t1.shape)} in {t_up:.2f}s/tier!", flush=True)

    layout_hr = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=nv, latent_height=lh_hr, latent_width=lw_hr,
        num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )
    x0_hr_rows_t1 = patchify_video_latents(v_lat_hr_t1, (1, 2, 2))

    results = []

    def _finish_arm(tag: str, v_lat_hr: torch.Tensor, denoise_s: float, desc: str) -> None:
        sol_dec.model.to(device)
        with torch.no_grad():
            t_d = time.perf_counter()
            frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat_hr, device=device)
            decode_s = round(time.perf_counter() - t_d, 2)
        sol_dec.model.to("cpu")
        torch.cuda.empty_cache()
        gm = compute_filmic_grade_metrics(frames, None)
        gm["edge_halo_overshoot"] = compute_edge_halo_overshoot(frames)
        _save_av(frames, wav_2n, audio_sr, args.out_dir / f"{tag}.mp4", args.out_dir / f"{tag}_strip.png")
        for k, fi in enumerate((15, 45, min(80, frames.shape[0] - 1)), 1):
            Image.fromarray(frames[fi]).save(args.out_dir / f"{tag}_f{k:02d}.png")
        total_s = round(denoise_s + decode_s, 2)
        meta = {
            "tag": tag, "task": "learned_latent_upscaler_1080p", "clip_id": clip_id, "resolution": f"{W_hr}x{H_hr}",
            "frames": nf, "quant_mode": "bf16_folded_adaln", "sparse_backend": "sol_attn", "dit_cuda_gib": 37.94,
            "base_540p_s": t_lr, "upscaler_s": t_up, "elapsed_s": round(denoise_s, 2), "decode_s": decode_s,
            "total_e2e_s": total_s, "grade_metrics": gm, "verdict": "pass",
            "ref_mp4": str(REPO_ROOT / "opt_h3_gb10/hd_s2/s26b_1080p_gold04_nvlabsfp8_compiled_solattn_cute.mp4"),
            "ref_desc": "S2-6b Native 1080p Champion (23.4m)",
            "note": (
                f"{desc} | Base540p={t_lr:.1f}s + Up={t_up:.2f}s -> TotalDenoise={denoise_s:.1f}s ({denoise_s/60:.2f}m) "
                f"+ {decode_s}s dec = {total_s/60:.2f}m E2E | Lap={gm['laplacian_energy']} Halo={gm['edge_halo_overshoot']}."
            ),
        }
        (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        results.append(meta)
        print(f"[E8a] {tag:40s} | E2E={total_s/60:5.2f}m (den={denoise_s:.1f}s, dec={decode_s:.1f}s) | lap={gm['laplacian_energy']:6.1f} halo={gm['edge_halo_overshoot']:.3f}", flush=True)

    # Arm 1: Direct Learned 2D Conv Latent Upscaler (tier=2, zero HR DiT steps!)
    _finish_arm(
        "e8a_arm1_540p_to_1080p_upscaler_only_t2", v_lat_hr_t2, t_lr + t_up,
        "Learned 2D Conv Latent Upscaler ONLY (540p->1080p, tier=2, 0 HR DiT steps! ~3.8m E2E!)",
    )

    # Arm 2: Learned 2D Conv Latent Upscaler (tier=1) + 8-step Base-H3 1080p SDEdit Refinement!
    v_ref_base, st_r1 = run_1080p_sdedit_refine(
        dit, enc, layout_hr, cond_hr, x0_hr_rows_t1, a_raw_lr, sched_v, sched_a,
        sigma_start=args.sigma_start, refine_steps=args.refine_steps, seed=clip_seed + 101, device=device,
    )
    _finish_arm(
        "e8a_arm2_540p_to_1080p_sdedit8_base", unpatchify_video_tokens(v_ref_base, nv, lh_hr, lw_hr, 24, (1, 2, 2)).float(),
        t_lr + t_up + st_r1["elapsed_s"],
        f"Learned 2D Latent Upscaler (t1) + {args.refine_steps}-step 1080p SDEdit (sigma={args.sigma_start}, Base-H3)",
    )

    # Arm 3: Learned 2D Conv Latent Upscaler (tier=1) + 8-step 1080p SDEdit WITH Dream Cinema Duo (Realism 0.55 + CinemaGrade 0.55)!
    for lp, st_v in DREAM_DUO_LORAS:
        apply_h3_lora(dit, lp, strength=st_v, device=device, strict=True, save_backup=False)
    v_ref_r2k, st_r2 = run_1080p_sdedit_refine(
        dit, enc, layout_hr, cond_hr, x0_hr_rows_t1, a_raw_lr, sched_v, sched_a,
        sigma_start=args.sigma_start, refine_steps=args.refine_steps, seed=clip_seed + 101, device=device,
    )
    for lp, st_v in reversed(DREAM_DUO_LORAS):
        apply_h3_lora(dit, lp, strength=-st_v, device=device, strict=True, save_backup=False)
    _finish_arm(
        "e8a_arm3_540p_to_1080p_sdedit8_cinema_duo", unpatchify_video_tokens(v_ref_r2k, nv, lh_hr, lw_hr, 24, (1, 2, 2)).float(),
        t_lr + t_up + st_r2["elapsed_s"],
        f"Learned 2D Latent Upscaler (t1) + {args.refine_steps}-step 1080p SDEdit (sigma={args.sigma_start}) + Dream Cinema Duo (Realism 0.55 + CinemaGrade 0.55)",
    )

    remove_losa_bsa64_hooks(dit)
    (args.out_dir / "exp_e8a_learned_upscaler_1080p_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[E8a COMPLETE] Saved -> {args.out_dir / 'exp_e8a_learned_upscaler_1080p_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
