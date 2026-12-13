#!/usr/bin/env python3
"""exp_p3_t42_turbo_duo_sweep.py — Phase 3 Track 4.2:
Controlled 12-Step Turbo-v4 x Dream Cinema Duo (0.00 / 0.35 / 0.55) Sweep in Sprint-2 FP8
(+ Exp E1 Zero-Music Abliteration + ARRI Scene-Linear Finishing v2)!

Tests Claude DP Pass 2's #1 production speed/quality recommendation:
  Can 12-step Turbo-v4 in Sprint-2 FP8 (`nvlabs_fp8_no_fc2` + pre-quant FP32 LoRA merge)
  with light Dream Cinema Duo (`0.35/0.35`) + E1 Zero-Music + ARRI v2 deliver CLIP-01's
  photoreal skin and grade at ~9 min native 1080p (~3.5-4 min 720p) while keeping CLIP-02's
  crisp Shot-2 motion insert?

Arms (identical gold-04 320-tok H3-native Qwen4 HyperBridge embedding & seed as CLIP-01):
  1. p3_t42_a_720p_turbo12_duo000  (1280x704, 90f/3.75s, 12-step FP8, Turbo@1.0 + Duo@0.00)
  2. p3_t42_b_720p_turbo12_duo035  (1280x704, 90f/3.75s, 12-step FP8, Turbo@1.0 + Duo@0.35/0.35)
  3. p3_t42_d_1080p_turbo12_duo035 (1920x1088, 90f/3.75s, 12-step FP8, Turbo@1.0 + Duo@0.35/0.35) [reuses loaded DiT!]
  4. p3_t42_c_720p_turbo12_duo055  (1280x704, 90f/3.75s, 12-step FP8, Turbo@1.0 + Duo@0.55/0.55)
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.qwen4_vit import prepare_multimodal_image
from experiments.lib.sprint2_ops import (
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    remove_losa_bsa64_hooks,
    run_sprint2_h3_denoise,
)
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.exp_e2_filmic_weight_surgery import _save_av, compute_filmic_grade_metrics
from opt_h3_gb10.exp_e7_codex_surgeries_and_ultimate_1080p import (
    _analyze_wav_inline,
    compute_edge_halo_overshoot,
)

LORA_DIR = Path("./h3_phase_b/weights/loras")
TURBO_LORA = LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors"
REALISM_LORA = LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors"
CINEMA_LORA = LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors"
E1_BASIS_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors"
ENC_320_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e7_gold04_320tok_h3native_enc.pt"
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t42_turbo_duo"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    assert TURBO_LORA.is_file(), f"Missing {TURBO_LORA}"
    assert REALISM_LORA.is_file(), f"Missing {REALISM_LORA}"
    assert CINEMA_LORA.is_file(), f"Missing {CINEMA_LORA}"
    assert E1_BASIS_PATH.is_file(), f"Missing {E1_BASIS_PATH}"
    assert ENC_320_PATH.is_file(), f"Missing {ENC_320_PATH}"

    spec_m = importlib.util.spec_from_file_location("m06b_mod", REPO_ROOT / "experiments" / "06b_eval_gold6_and_paper.py")
    assert spec_m is not None and spec_m.loader is not None
    m06b = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(m06b)

    from diffusers import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_KEYFRAME_ENCODE_SEED,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        keyframe_condition_noise,
        patchify_video_latents,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )

    model_dir = Path(H3_DEFAULT_MODEL_DIR)
    clip_id = "gold-04-boardroom-strategy-multicut-6s"
    mm_rows = [json.loads(l) for l in (REPO_ROOT / "artifacts" / "gold6_student" / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in mm_rows if r["id"] == clip_id)
    clip_seed = 2026 + zlib.crc32(clip_id.encode("utf-8")) % 100000

    blob = torch.load(str(ENC_320_PATH), map_location="cpu", weights_only=False)
    enc = blob["enc"].to(torch.bfloat16)
    tags = blob["tags"].to(torch.long)
    e1_basis = load_file(str(E1_BASIS_PATH))
    e1_probe_blocks = (34, 38, 42, 46, 49)
    e1_ablit_cfg = {
        "blocks": {
            bi: e1_basis[f"blk_{bi}"][:, :8].to(device=device, dtype=torch.bfloat16).contiguous()
            for bi in e1_probe_blocks
            if f"blk_{bi}" in e1_basis
        },
        "out_u": e1_basis["audio_proj_out_in"][:, :8].to(device=device, dtype=torch.float32).contiguous(),
        "alpha": 1.0,
        "rank_k": 8,
    }
    print(f"[T4.2] Loaded cached 320-tok enc={tuple(enc.shape)} + E1 basis ({sorted(e1_ablit_cfg['blocks'].keys())} + out_u)", flush=True)

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "audio_scheduler"))
    vae, audio_vae = m06b._load_fastvideo_vaes(model_dir, device)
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

    cond_720 = _encode_keyframe(1280, 704)
    cond_1080 = _encode_keyframe(1920, 1088)
    del vae
    audio_vae.to("cpu")
    sol_dec = load_sol_h3_vae_decoder(model_dir, device="cpu")
    gc.collect()
    torch.cuda.empty_cache()

    nf = align_num_frames(int(round(3.75 * 24.0)))  # 90f @ 24fps (exact match to CLIP-01 / CLIP-02)
    nv, na = video_latent_num_frames(nf), audio_latent_num_frames(nf)

    def _make_layout(W: int, H: int):
        lh, lw = H // 16, W // 16
        return lh, lw, build_packed_sequence(
            text_token_tags=tags, num_latent_frames=nv, latent_height=lh, latent_width=lw,
            num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=["first"],
        )

    lh720, lw720, layout_720 = _make_layout(1280, 704)
    lh1080, lw1080, layout_1080 = _make_layout(1920, 1088)

    # Group arms by LoRA bundle so we only quantize/load each bundle once!
    groups: list[dict[str, Any]] = [
        {
            "duo_strength": 0.00,
            "loras": [(TURBO_LORA, 1.0)],
            "arms": [
                ("p3_t42_a_720p_turbo12_duo000", 1280, 704, lh720, lw720, layout_720, cond_720),
            ],
        },
        {
            "duo_strength": 0.35,
            "loras": [(TURBO_LORA, 1.0), (REALISM_LORA, 0.35), (CINEMA_LORA, 0.35)],
            "arms": [
                ("p3_t42_b_720p_turbo12_duo035", 1280, 704, lh720, lw720, layout_720, cond_720),
                ("p3_t42_d_1080p_turbo12_duo035", 1920, 1088, lh1080, lw1080, layout_1080, cond_1080),
            ],
        },
        {
            "duo_strength": 0.55,
            "loras": [(TURBO_LORA, 1.0), (REALISM_LORA, 0.55), (CINEMA_LORA, 0.55)],
            "arms": [
                ("p3_t42_c_720p_turbo12_duo055", 1280, 704, lh720, lw720, layout_720, cond_720),
            ],
        },
    ]

    results: list[dict[str, Any]] = []
    ref_720_frames = None

    for grp in groups:
        duo_s = grp["duo_strength"]
        loras = grp["loras"]
        lora_label = " + ".join(f"{p.name}@{s}" for p, s in loras)
        print(f"\n[T4.2] Loading pre-quant FP8 DiT with {lora_label}...", flush=True)
        t_ld = time.perf_counter()
        dit = load_sprint2_base_h3_dit(
            model_dir,
            subfolder="transformer",
            quant_mode="nvlabs_fp8_no_fc2",
            adaln_rank=24,
            boundary_bf16_layers=2,
            enable_fusions=True,
            lora_specs=loras,
            device=device,
        )
        load_s = round(time.perf_counter() - t_ld, 2)
        cuda_gib = round(torch.cuda.memory_allocated() / 1024**3, 2)
        install_sol_attn_hooks(dit, dense_steps=3, dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)
        print(f"[T4.2] Loaded in {load_s}s ({cuda_gib} GiB VRAM)", flush=True)

        for tag, W, H, lh, lw, layout, cond in grp["arms"]:
            g = torch.Generator("cpu").manual_seed(clip_seed)
            v_init = torch.cat([cond, torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)], dim=0)
            a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)

            v_raw, a_raw, st = run_sprint2_h3_denoise(
                dit, enc, layout, v_init, a_init, sched_v, sched_a,
                steps=13, mode="exact", n_exact=13,
                e1_audio_ablit=e1_ablit_cfg,
                device=device,
            )
            v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
            a_lat = unpack_audio_tokens(a_raw, na).float()

            sol_dec.model.to(device)
            audio_vae.to(device)
            with torch.no_grad():
                t_d = time.perf_counter()
                frames_raw = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
                a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
                wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
                decode_s = round(time.perf_counter() - t_d, 2)
            sol_dec.model.to("cpu")
            audio_vae.to("cpu")
            torch.cuda.empty_cache()

            t_g = time.perf_counter()
            frames = apply_arri_filmic_grade_video_array(frames_raw)
            arri_s = round(time.perf_counter() - t_g, 2)

            if W == 1280 and ref_720_frames is None:
                ref_720_frames = frames.copy()

            gm = compute_filmic_grade_metrics(frames, ref_720_frames if W == 1280 else None)
            gm["edge_halo_overshoot"] = compute_edge_halo_overshoot(frames)
            aud = _analyze_wav_inline(wav_2n, audio_sr)

            mp4_p = OUT_DIR / f"{tag}.mp4"
            strip_p = OUT_DIR / f"{tag}_strip.png"
            _save_av(frames, wav_2n, audio_sr, mp4_p, strip_p)
            for k, fi in enumerate((15, 45, min(80, frames.shape[0] - 1)), 1):
                Image.fromarray(frames[fi]).save(OUT_DIR / f"{tag}_f{k:02d}.png")

            meta = {
                "tag": tag,
                "track": "4.2_turbo_duo_sweep",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "clip_id": clip_id,
                "resolution": f"{W}x{H}",
                "frames": nf,
                "steps": 13,
                "quant_mode": "nvlabs_fp8_no_fc2",
                "sparse_backend": "sol_attn",
                "dit_cuda_gib": cuda_gib,
                "load_s": load_s,
                "duo_strength": duo_s,
                "loras": lora_label,
                "e1_abliteration": "k=8,a=1.0",
                "arri_grade_v2": True,
                "elapsed_s": st["elapsed_s"],
                "computed_steps": st["computed_steps"],
                "decode_s": decode_s,
                "arri_s": arri_s,
                "total_s": round(st["elapsed_s"] + decode_s + arri_s, 2),
                "grade_metrics": gm,
                "audio_metrics": aud,
                "note": (
                    f"12-step Turbo-v4@1.0 + Duo@{duo_s:.2f}/{duo_s:.2f} (pre-quant FP8) + E1 + ARRI v2 @ {W}x{H} (90f) | "
                    f"denoise={st['elapsed_s']}s ({st['elapsed_s']/60:.2f}m) + dec={decode_s}s + arri={arri_s}s | "
                    f"Lap={gm['laplacian_energy']} Halo={gm['edge_halo_overshoot']} | music_score={aud['music_score']} floor={aud['quiet_floor_dbfs']}dBFS"
                ),
            }
            (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            results.append(meta)
            print(
                f"[T4.2 DONE] {tag:34s} | {W}x{H} | denoise={st['elapsed_s']:6.1f}s ({st['elapsed_s']/60:.2f}m) | "
                f"dec={decode_s:5.1f}s | lap={gm['laplacian_energy']:5.1f} halo={gm['edge_halo_overshoot']:.3f} | "
                f"mscore={aud['music_score']:.4f} floor={aud['quiet_floor_dbfs']}dBFS",
                flush=True,
            )

        remove_losa_bsa64_hooks(dit)
        del dit
        gc.collect()
        torch.cuda.empty_cache()

    (OUT_DIR / "t42_summary.json").write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"\n[T4.2 ALL COMPLETE] Saved -> {OUT_DIR / 't42_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
