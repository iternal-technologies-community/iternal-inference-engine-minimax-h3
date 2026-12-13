#!/usr/bin/env python3
"""bench_sprint2_s23_s24_hd.py — Sprint 2 Experiments S2-3 (Exact-Prefix LoSA BSA64 Sparse Attn)
& S2-4 (Exact Algebraic 540p shift=6.0 -> 1080p shift=12.0 Spectral Progressive Diffusion + Native 1080p <Picture 1>)
at 720p (`gold-01` vs exact 50-step BF16 GT) AND native 1080p (`gold-04` Actor Medium-Shot vs full-trajectory 1080p!).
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
from safetensors import safe_open
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.qwen4_vit import prepare_multimodal_image
from experiments.lib.sprint2_ops import (
    install_losa_bsa64_hooks,
    install_sol_attn_hooks,
    load_sprint2_base_h3_dit,
    patch_h3_vae_batched_decode,
    remove_losa_bsa64_hooks,
    run_prores_540p_to_1080p,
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


def _save_av_mp4_and_strip(frames_u8: np.ndarray, wav_2n: np.ndarray, sr: int, out_mp4: Path, out_strip: Path, fps: int = 24) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_strip.parent.mkdir(parents=True, exist_ok=True)
    wav_tmp = out_mp4.with_suffix(".wav")
    pcm16 = (np.clip(wav_2n.T, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    F_cnt, H, W, _ = frames_u8.shape
    ffmpeg_bin = "ffmpeg"
    if not Path(ffmpeg_bin).is_file():
        ffmpeg_bin = "ffmpeg"
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(wav_tmp), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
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


def _encode_keyframe(vae: Any, sched_v: Any, still_path: str, W: int, H: int, device: torch.device) -> torch.Tensor:
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_KEYFRAME_ENCODE_SEED,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        keyframe_condition_noise,
        patchify_video_latents,
    )
    img = prepare_multimodal_image(still_path, W, H)
    pix = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None, :, None].to(device=device, dtype=torch.float32).div_(255.0)
    post = vae.encode_keyframe(vae.normalize_pixels(pix)).latent_dist
    lat = vae.normalize_latents(post.sample(generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).to(torch.float16).float()).cpu()
    clean_rows = patchify_video_latents(lat, (1, 2, 2))
    noise_rows = keyframe_condition_noise(
        ((1, int(lat.shape[3]), int(lat.shape[4])),), (1, 2, 2), int(vae.latent_channels),
        generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED), device=torch.device("cpu"),
    )
    return sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows).float().contiguous()


def _decode_av(vae: Any, audio_vae: Any, v_lat: torch.Tensor, a_lat: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        v_dn = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
        out_pix = torch.empty(vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            vae.decode_to_pixels(v_dn, out_pix)
        frames = (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()
        a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
        wav_2n = a_dec[:, 0, :].cpu().numpy().astype(np.float32)
        torch.cuda.synchronize()
        return frames, wav_2n, round(time.perf_counter() - t0, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["s23_720p_losa", "s23_1080p_losa", "s24_1080p_prores"])
    ap.add_argument("--quant-mode", default="mxfp8_qkv_fcin", choices=["bf16_folded_adaln", "nvlabs_fp8_no_fc2", "mxfp8_qkv_fcin", "modality_split_fp8", "hybrid_mxfp8"])
    ap.add_argument("--boundary-layers", type=int, default=2)
    ap.add_argument("--step-mode", default="geoshrink_post")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n-exact", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--losa-mass", type=float, default=0.99)
    ap.add_argument("--losa-min-frac", type=float, default=0.25)
    ap.add_argument("--losa-max-frac", type=float, default=0.45)
    ap.add_argument("--switch-step", type=int, default=30)
    ap.add_argument("--stage1-n-exact", type=int, default=16)
    ap.add_argument("--stage2-n-exact", type=int, default=16)
    ap.add_argument("--use-losa-stage2", action="store_true")
    ap.add_argument("--sparse-backend", default="losa", choices=["losa", "sol_attn", "dense"])
    ap.add_argument("--sol-tau", type=float, default=1.0)
    ap.add_argument("--sol-dense-steps", type=int, default=10)
    ap.add_argument("--compile", action="store_true", help="torch.compile transformer_blocks (default mode)")
    ap.add_argument("--save-latents", action="store_true", help="Save denoised v_lat/a_lat .safetensors for VAE benchmarking")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10/hd_s2"))
    args = ap.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    m06b = _load_mod("m06b_mod", REPO_ROOT / "experiments" / "06b_eval_gold6_and_paper.py")

    from diffusers import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_TEXT_TAG,
        MINIMAX_H3_VIDEO_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )

    clip_id = "gold-01-got-wall-single-5s" if args.task == "s23_720p_losa" else "gold-04-boardroom-strategy-multicut-6s"
    W, H = (1280, 704) if args.task == "s23_720p_losa" else (1920, 1088)
    dur_s = 5.0 if args.task == "s23_720p_losa" else 3.0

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

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))
    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)
    patch_h3_vae_batched_decode(vae, tile_batch=12)
    audio_sr = int(getattr(audio_vae, "sampling_rate", 32000))

    with torch.no_grad():
        cond_v_hr = _encode_keyframe(vae, sched_v, row["still_path"], W, H, device)
        cond_v_lr = _encode_keyframe(vae, sched_v, row["still_path"], W // 2, H // 2, device) if args.task == "s24_1080p_prores" else None
    vae.to("cpu")
    audio_vae.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    nf = align_num_frames(int(round(dur_s * 24.0)) + 4)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h, lat_w = H // 16, W // 16
    num_aud_lat = audio_latent_num_frames(nf)
    clip_seed = 2026 + zlib.crc32(clip_id.encode("utf-8")) % 100000

    dit = load_sprint2_base_h3_dit(
        args.model_dir, subfolder="transformer", quant_mode=args.quant_mode,
        adaln_rank=24, boundary_bf16_layers=args.boundary_layers, enable_fusions=True, device=device,
    )
    cuda_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    if args.task == "s24_1080p_prores":
        if args.use_losa_stage2 and args.sparse_backend == "sol_attn":
            losa_cfg = {"backend": "sol_attn", "tau": args.sol_tau, "warmup_offset": 2}
        elif args.use_losa_stage2 and args.sparse_backend == "losa":
            losa_cfg = {"backend": "losa", "mass_thresh": args.losa_mass, "min_vid_frac": args.losa_min_frac, "max_vid_frac": args.losa_max_frac, "warmup_offset": 2}
        else:
            losa_cfg = None
        v_raw, a_raw, st = run_prores_540p_to_1080p(
            dit, enc, tags, cond_v_lr, cond_v_hr, num_vid_lat, lat_h, lat_w, num_aud_lat,
            sched_v, sched_a, seed=clip_seed, steps=args.steps, switch_step=args.switch_step,
            stage1_n_exact=args.stage1_n_exact, stage2_n_exact=args.stage2_n_exact,
            losa_stage2_cfg=losa_cfg, device=device,
        )
    else:
        g = torch.Generator("cpu").manual_seed(clip_seed)
        num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
        num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
        v_rows_init = torch.cat([cond_v_hr, torch.randn((num_v_target, 24 * 4), generator=g, dtype=torch.float32)], dim=0)
        a_rows_init = torch.randn((num_a_target, 32), generator=g, dtype=torch.float32)
        layout = build_packed_sequence(
            text_token_tags=tags, num_latent_frames=num_vid_lat,
            latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
            patch_size=(1, 2, 2), keyframe_anchors=["first"],
        )
        densities = []
        if args.sparse_backend == "sol_attn":
            install_sol_attn_hooks(dit, dense_steps=args.sol_dense_steps, dense_first_layers=2, dense_last_layers=2, tau=args.sol_tau)
        elif args.sparse_backend == "losa":
            densities = install_losa_bsa64_hooks(
                dit, probe_step=max(0, args.warmup - 1), dense_first_layers=2, dense_last_layers=2,
                mass_thresh=args.losa_mass, min_vid_frac=args.losa_min_frac, max_vid_frac=args.losa_max_frac,
            )
        if args.compile:
            print(f"[S2-HD] Compiling 50 DiT blocks (dynamic=True, mode='default') after {args.sparse_backend} hook...", flush=True)
            for bi in range(len(dit.transformer_blocks)):
                dit.transformer_blocks[bi] = torch.compile(dit.transformer_blocks[bi], mode="default", dynamic=True)
        v_raw, a_raw, st = run_sprint2_h3_denoise(
            dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a,
            steps=args.steps, mode=args.step_mode, n_exact=args.n_exact, warmup=args.warmup, tail=args.tail, device=device,
        )
        if not args.compile:
            remove_losa_bsa64_hooks(dit)
        st["sparse_backend"] = args.sparse_backend
        st["losa_mean_density"] = round(sum(densities) / max(1, len(densities)), 3) if densities else (1.0 if args.sparse_backend == "dense" else -1.0)

    del dit
    gc.collect()
    torch.cuda.empty_cache()

    v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()
    a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()
    if args.save_latents:
        from safetensors.torch import save_file
        save_file({"video_latents": v_lat.cpu(), "audio_latents": a_lat.cpu()}, str(args.out_dir / f"{args.tag}_latents.safetensors"))

    vae.to(device)
    audio_vae.to(device)
    frames, wav_2n, decode_s = _decode_av(vae, audio_vae, v_lat, a_lat, device)
    out_mp4 = args.out_dir / f"{args.tag}.mp4"
    out_strip = args.out_dir / f"{args.tag}_strip.png"
    _save_av_mp4_and_strip(frames, wav_2n, audio_sr, out_mp4, out_strip)

    # Compare against exact 720p GT if gold-01 720p
    gt_metrics = {}
    if args.task == "s23_720p_losa":
        gt_p = Path("./outputs/final_gold_and_paper/gold6_latents/gold-01-got-wall-single-5s__hyperbridge_faithful.safetensors")
        if gt_p.is_file():
            with safe_open(str(gt_p), framework="pt", device="cpu") as f:
                gt_v = f.get_tensor("video_latents").float()
                gt_a = f.get_tensor("audio_latents").float()
            gt_f, _, _ = _decode_av(vae, audio_vae, gt_v, gt_a, device)
            ssim, psnr = _frame_ssim_psnr(frames, gt_f)
            gt_metrics = {
                "vCos_vs_bf16_50step": round(float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), gt_v.flatten().unsqueeze(0)).item()), 5),
                "aCos_vs_bf16_50step": round(float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), gt_a.flatten().unsqueeze(0)).item()), 5),
                "ssim_vs_bf16_50step": round(ssim, 5),
                "psnr_db": round(psnr, 2),
            }

    meta = {
        "tag": args.tag, "task": args.task, "clip_id": clip_id, "resolution": f"{W}x{H}", "frames": nf,
        "quant_mode": args.quant_mode, "dit_cuda_gib": cuda_gib, "decode_s": decode_s, **st, **gt_metrics,
    }
    meta_p = args.out_dir / f"{args.tag}_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[S2-HD] DONE {args.tag}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
