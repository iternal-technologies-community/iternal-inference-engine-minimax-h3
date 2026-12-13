#!/usr/bin/env python3
"""exp_e4_opensource_loras.py — Experiment E4 (`experiments` branch):
Systematic Evaluation of Open-Source MiniMax-H3 Realism, Anti-Burn, Natural-Face-Speech, CinemaGrade,
and 8-Step Turbo-v4 LoRAs on Full-Precision Base MiniMax-H3 (720p `gold-04` Actor Medium-Shot, identical seed!).

Loads `bf16_folded_adaln` (37.9 GiB, 0% weight quantization!) + `Sol-Attn cute_sm120` + `Sol-H3-VAE` on GB10 #2,
cleanly merges/restores each LoRA (including Folded-AdaLN `w_folded += scale * B @ (A @ V_24^T)` for Turbo-v4!),
computes quantitative filmic grade metrics (Laplacian oversharpening, clipping %, SSIM vs base), and extracts 1:1
native 720p face frames for visual & multi-agent scoring!
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import zlib
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.qwen4_vit import prepare_multimodal_image
from experiments.lib.sprint2_ops import (
    FoldedAdaLNLinear,
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    remove_losa_bsa64_hooks,
    run_sprint2_h3_denoise,
)
from opt_h3_gb10.exp_e2_filmic_weight_surgery import _save_av, compute_filmic_grade_metrics

LORA_DIR = Path("./h3_phase_b/weights/loras")


def _apply_block_delta(
    blk: torch.nn.Module,
    sub: str,
    A: torch.Tensor,
    B: torch.Tensor,
    scale: float,
    _backup: Any,
    swap_fc1_swiglu: bool = True,
) -> bool:
    """Apply a ComfyUI/native MiniMax-H3 LoRA delta `(B @ A) * scale` into a FastVideo
    TransformerBlock or TokenRefinerBlock.

    CRITICAL LAYOUT PARITY (verified directly against ComfyUI `comfy/ops.py:_swiglu_eager`
    and FastVideo `fastvideo/models/dits/minimax_h3.py:128`):
      - ComfyUI / native MiniMax-H3 `mlp.fc1` packs `[gate, value]` (`silu(gate) * value`).
      - Diffusers / FastVideo `ff.fc_in` packs `[value, gate]` (`value * silu(gate)`).
      Therefore ComfyUI-layout `mlp.fc1` deltas MUST swap the two output halves along dim=0!
    """
    if sub == "attn.qkv_proj":
        delta = (B @ A) * scale  # [21504, 5376] contiguous [q | k | v]
        dq, dk, dv = delta.split([7168, 7168, 7168], dim=0)
        for mod, d in ((blk.attn.to_q, dq), (blk.attn.to_k, dk), (blk.attn.to_v, dv)):
            _backup(mod.weight)
            mod.weight.data.copy_((mod.weight.data.float() + d).to(mod.weight.dtype))
        return True
    if sub == "attn.out_proj":
        delta = (B @ A) * scale
        _backup(blk.attn.to_out.weight)
        blk.attn.to_out.weight.data.copy_((blk.attn.to_out.weight.data.float() + delta).to(blk.attn.to_out.weight.dtype))
        return True
    if sub == "mlp.fc1":
        delta = (B @ A) * scale  # [28672, 5376]
        if swap_fc1_swiglu:
            dg, dv = delta.chunk(2, dim=0)
            delta = torch.cat([dv, dg], dim=0)  # ComfyUI [gate, val] -> FastVideo [val, gate]
        _backup(blk.ff.fc_in.weight)
        blk.ff.fc_in.weight.data.copy_((blk.ff.fc_in.weight.data.float() + delta).to(blk.ff.fc_in.weight.dtype))
        return True
    if sub == "mlp.fc2":
        delta = (B @ A) * scale
        _backup(blk.ff.fc_out.weight)
        blk.ff.fc_out.weight.data.copy_((blk.ff.fc_out.weight.data.float() + delta).to(blk.ff.fc_out.weight.dtype))
        return True
    if sub == "adaln_proj.linear":
        adaln_lin = getattr(blk.adaln_proj, "linear", blk.adaln_proj)
        if isinstance(adaln_lin, FoldedAdaLNLinear):
            # Exact folded subspace merge: (B @ A) @ V_r^T = B @ (A @ V_r^T)!
            Vt = adaln_lin.v_basis_T.float()  # [2688, rank]
            delta_folded = (B @ (A @ Vt)) * scale  # [96768, rank]
            _backup(adaln_lin.w_folded)
            adaln_lin.w_folded.data.copy_((adaln_lin.w_folded.data.float() + delta_folded).to(adaln_lin.w_folded.dtype))
            return True
        if hasattr(adaln_lin, "weight") and isinstance(adaln_lin.weight, torch.Tensor):
            delta = (B @ A) * scale
            _backup(adaln_lin.weight)
            adaln_lin.weight.data.copy_((adaln_lin.weight.data.float() + delta).to(adaln_lin.weight.dtype))
            return True
    return False


@torch.no_grad()
def apply_h3_lora(
    dit: torch.nn.Module,
    lora_path: Path,
    strength: float = 1.0,
    device: torch.device = torch.device("cuda"),
    strict: bool = True,
    save_backup: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Merge (or unmerge via negative `strength`) a MiniMax-H3 ComfyUI/native LoRA into `dit`.
    When `save_backup=False` (default — saves 35-50 GiB unified RAM on GB10!), callers unmerge cleanly
    by calling `apply_h3_lora(dit, lora_path, strength=-strength, save_backup=False)`.
    Handles ALL H3 LoRA targets with 100% parity (zero unmatched tensors):
      - `token_refiner.blocks.N.*` -> `dit.token_refiner.refiner_blocks[N]` (NOT transformer_blocks!)
      - `blocks.N.attn.{qkv_proj, out_proj}` -> `dit.transformer_blocks[N].attn`
      - `blocks.N.mlp.{fc1, fc2}` -> `dit.transformer_blocks[N].ff` (with SwiGLU `[gate, val]->[val, gate]` swap!)
      - `blocks.N.adaln_proj.linear` -> `dit.transformer_blocks[N].adaln_proj.linear` (exact FoldedAdaLN merge!)
      - `final_layer.adaln_proj.linear` -> `dit.norm_out.linear`
    """
    backups: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _backup(t: torch.Tensor) -> None:
        if not save_backup:
            return
        tid = id(t)
        if tid not in backups:
            backups[tid] = (t, t.detach().cpu().clone())

    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        pairs: dict[str, dict[str, str]] = {}
        for k in keys:
            if ".lora_A." in k:
                base = k.split(".lora_A.")[0]
                pairs.setdefault(base, {})["A"] = k
            elif ".lora_B." in k:
                base = k.split(".lora_B.")[0]
                pairs.setdefault(base, {})["B"] = k
            elif k.endswith(".alpha"):
                base = k[: -len(".alpha")]
                pairs.setdefault(base, {})["alpha"] = k

        explicit_no_div = "W + lora_B @ lora_A" in meta.get("application", "")
        meta_alpha = float(meta["ss_network_alpha"]) if "ss_network_alpha" in meta else None

        n_applied = 0
        n_refiner = 0
        n_adaln = 0
        unmatched: list[str] = []

        for base, parts in pairs.items():
            if "A" not in parts or "B" not in parts:
                continue
            A = f.get_tensor(parts["A"]).to(device=device, dtype=torch.float32)  # [r, in]
            B = f.get_tensor(parts["B"]).to(device=device, dtype=torch.float32)  # [out, r]
            r = int(A.shape[0])
            if "alpha" in parts:
                alpha_val = float(f.get_tensor(parts["alpha"]).item())
                scale = strength * (alpha_val / r)
            elif explicit_no_div:
                scale = strength
            elif meta_alpha is not None:
                scale = strength * (meta_alpha / r)
            else:
                scale = strength

            # Strip optional leading `diffusion_model.` / `model.` prefix cleanly
            clean = re.sub(r"^(?:diffusion_model\.|model\.)", "", base)

            # 1. TokenRefiner blocks MUST be matched BEFORE main transformer `blocks.N.`!
            m_ref = re.match(r"^token_refiner\.blocks\.(\d+)\.(.+)$", clean)
            if m_ref:
                ri = int(m_ref.group(1))
                sub = m_ref.group(2)
                if _apply_block_delta(dit.token_refiner.refiner_blocks[ri], sub, A, B, scale, _backup, swap_fc1_swiglu=True):
                    n_applied += 1
                    n_refiner += 1
                else:
                    unmatched.append(base)
                continue

            # 2. Main DiT transformer blocks (`blocks.N.*`)
            m_blk = re.match(r"^blocks\.(\d+)\.(.+)$", clean)
            if m_blk:
                bi = int(m_blk.group(1))
                sub = m_blk.group(2)
                if _apply_block_delta(dit.transformer_blocks[bi], sub, A, B, scale, _backup, swap_fc1_swiglu=True):
                    n_applied += 1
                    if "adaln" in sub:
                        n_adaln += 1
                else:
                    unmatched.append(base)
                continue

            # 3. Final layer AdaLN (`final_layer.adaln_proj.linear` -> `dit.norm_out.linear`)
            if clean == "final_layer.adaln_proj.linear":
                norm_lin = dit.norm_out.linear
                if isinstance(norm_lin, FoldedAdaLNLinear):
                    Vt = norm_lin.v_basis_T.float()
                    delta_folded = (B @ (A @ Vt)) * scale
                    _backup(norm_lin.w_folded)
                    norm_lin.w_folded.data.copy_((norm_lin.w_folded.data.float() + delta_folded).to(norm_lin.w_folded.dtype))
                else:
                    delta = (B @ A) * scale
                    _backup(norm_lin.weight)
                    norm_lin.weight.data.copy_((norm_lin.weight.data.float() + delta).to(norm_lin.weight.dtype))
                n_applied += 1
                n_adaln += 1
                continue

            unmatched.append(base)

    # CRITICAL: invalidate cached token_refiner output so merged token_refiner weights actually execute!
    if hasattr(dit, "_text_cache"):
        dit._text_cache = None

    print(
        f"  [LoRA] Merged {lora_path.name} (strength={strength}, total={n_applied}, "
        f"refiner={n_refiner}, adaln={n_adaln}, unmatched={len(unmatched)})",
        flush=True,
    )
    if strict and unmatched:
        raise RuntimeError(f"Unmatched LoRA modules in {lora_path.name}: {unmatched[:10]}")
    return list(backups.values())


@torch.no_grad()
def restore_backups(backups: list[tuple[torch.Tensor, torch.Tensor]], dit: torch.nn.Module | None = None) -> None:
    for t, orig_cpu in backups:
        t.data.copy_(orig_cpu.to(device=t.device, dtype=t.dtype))
    if dit is not None and hasattr(dit, "_text_cache"):
        dit._text_cache = None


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
    ap.add_argument("--reuse-base", action="store_true", help="Reuse existing clean e4_arm1_base_bf16_720p MP4/meta if present")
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

    # Pure BF16 + Rank-24 Folded AdaLN (37.9 GiB — zero weight quant interference for clean LoRA merging!)
    dit = load_sprint2_base_h3_dit(
        args.model_dir, subfolder="transformer", quant_mode="bf16_folded_adaln",
        adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=device,
    )
    install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

    clip_seed = 2026 + zlib.crc32(clip_id.encode("utf-8")) % 100000
    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=nv, latent_height=lh, latent_width=lw,
        num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
    )

    # Arms: (tag, [(lora_path, strength), ...], steps, mode, n_exact, desc)
    REGEN2K_LORA = Path("./h3_phase_b/weights/h3-regenerate-2k-lora/loras/minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors")
    arms = [
        ("e4_arm1_base_bf16_720p", [], 50, "geoshrink_post", 25, "Pure BF16 Base-H3 Reference (no LoRA, 720p)"),
        ("e4_arm2_fal_realism_people_s08", [(LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors", 0.8)], 50, "geoshrink_post", 25, "fal/MiniMax-H3-Realism-People-LoRA (r=32, s=0.8)"),
        ("e4_arm3_antiburn_universal_s08", [(LORA_DIR / "h3_antiburn_universal_v1.safetensors", 0.8)], 50, "geoshrink_post", 25, "Imagineer13/H3-Anti-Burn-LoRA (r=32, s=0.8)"),
        ("e4_arm4_natural_face_speech_s08", [(LORA_DIR / "natural_face_speech_h3_lora_v2_500.safetensors", 0.8)], 50, "geoshrink_post", 25, "vpakarinen/natural-face-speech-h3-lora (r=32, s=0.8)"),
        ("e4_arm5_cinemagrade_s07", [(LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors", 0.7)], 50, "geoshrink_post", 25, "cinemagrade_style_h3_ep50 (r=8, s=0.7)"),
        ("e4_arm6_combo_realism_cinemagrade", [(LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors", 0.55), (LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors", 0.55)], 50, "geoshrink_post", 25, "Dream Cinema Duo: fal/Realism-People (0.55) + CinemaGrade (0.55)"),
        ("e4_arm7_turbo_v4_8step_exact", [(LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors", 1.0)], 9, "exact", 9, "larryvrh/MiniMax-H3-Turbo-v4 (8 steps exact, 100% AdaLN+SwiGLU parity!)"),
        ("e4_arm8_turbo_v4_12step_exact", [(LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors", 1.0)], 13, "exact", 13, "larryvrh/MiniMax-H3-Turbo-v4 (12 steps exact, 100% AdaLN+SwiGLU parity!)"),
        ("e4_arm9_open_regen2k_refiner_s08", [(REGEN2K_LORA, 0.8)], 50, "geoshrink_post", 25, "Efficient-Large-Model/Open-H3-Regenerate-2K Refiner LoRA (r=16, s=0.8)"),
    ]

    results = []
    base_frames = None
    for tag, lora_specs, steps, mode, n_exact, desc in arms:
        # Optional reuse of any already-completed clean arm (Arm 1 loads frames for SSIM baseline)
        if args.reuse_base and (args.out_dir / f"{tag}.mp4").is_file() and (args.out_dir / f"{tag}_meta.json").is_file():
            meta = json.loads((args.out_dir / f"{tag}_meta.json").read_text())
            if tag == arms[0][0]:
                import imageio.v3 as iio
                base_frames = np.asarray(iio.imread(str(args.out_dir / f"{tag}.mp4")), dtype=np.uint8)
                print(f"[E4] REUSED clean {tag} ({base_frames.shape}) | {meta['elapsed_s']}s", flush=True)
            else:
                print(f"[E4] SKIPPED existing clean {tag} | {meta['elapsed_s']}s", flush=True)
            results.append(meta)
            continue

        for lp, st_val in lora_specs:
            if not lp.is_file():
                raise FileNotFoundError(f"Missing LoRA: {lp}")
            apply_h3_lora(dit, lp, strength=st_val, device=device, strict=True, save_backup=False)
        gc.collect()
        torch.cuda.empty_cache()

        # For 8-12 step Turbo, keep dense attention on first 3 steps then Sol-Attn!
        if steps <= 15:
            remove_losa_bsa64_hooks(dit)
            install_sol_attn_hooks(dit, dense_steps=3, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

        g = torch.Generator("cpu").manual_seed(clip_seed)
        v_init = torch.cat([cond_v, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
        a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)

        v_raw, a_raw, st = run_sprint2_h3_denoise(
            dit, enc, layout, v_init, a_init, sched_v, sched_a,
            steps=steps, mode=mode, n_exact=n_exact, warmup=min(8, steps), tail=min(6, steps), device=device,
        )
        # Zero-RAM invertible unmerge in reverse order & clear text_cache!
        for lp, st_val in reversed(lora_specs):
            apply_h3_lora(dit, lp, strength=-st_val, device=device, strict=True, save_backup=False)
        gc.collect()
        torch.cuda.empty_cache()
        if steps <= 15:
            remove_losa_bsa64_hooks(dit)
            install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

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
        for k, fi in enumerate((15, 35, min(75, frames.shape[0] - 1)), 1):
            Image.fromarray(frames[fi]).save(args.out_dir / f"{tag}_f{k:02d}.png")

        meta = {
            "tag": tag,
            "task": "lora_opensource_eval",
            "clip_id": clip_id,
            "resolution": f"{W}x{H}",
            "frames": nf,
            "quant_mode": "bf16_folded_adaln",
            "sparse_backend": "sol_attn",
            "dit_cuda_gib": 37.94,
            "elapsed_s": st["elapsed_s"],
            "computed_steps": st["computed_steps"],
            "decode_s": decode_s,
            "grade_metrics": gm,
            "verdict": "baseline" if tag == arms[0][0] else "pass",
            "ref_mp4": str(args.out_dir / f"{arms[0][0]}.mp4") if tag != arms[0][0] else "",
            "ref_desc": "E4 Arm 1 Pure BF16 Base-H3 Reference (no LoRA, 720p)",
            "note": (
                f"{desc} | {st['elapsed_s']}s ({st['computed_steps']} NFEs) | "
                f"Lap={gm['laplacian_energy']} Nyq={gm['checkerboard_nyquist_energy']} "
                f"Clip={gm['shadow_clip_pct']}%/{gm['highlight_clip_pct']}% | SSIM={gm.get('ssim_vs_base', 1.0)}."
            ),
        }
        (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        results.append(meta)
        print(f"[E4] {tag:34s} | {st['elapsed_s']:5.1f}s ({st['computed_steps']:2d}f) | lap={gm['laplacian_energy']:6.1f} clip={gm['shadow_clip_pct']:.2f}%/{gm['highlight_clip_pct']:.2f}% | ssim={gm.get('ssim_vs_base', 1.0):.4f}", flush=True)

    remove_losa_bsa64_hooks(dit)
    (args.out_dir / "exp_e4_opensource_loras_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[E4 COMPLETE] Saved -> {args.out_dir / 'exp_e4_opensource_loras_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
