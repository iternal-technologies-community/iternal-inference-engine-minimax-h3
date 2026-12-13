#!/usr/bin/env python3
"""exp_p3_t46c_30s_e1_openvdn.py — Phase 3 Track 4.6C:
Stage-Separated Single-Dell-GB10 30.00-Second (720f) 3-Reference Multi-Shot Cinema Render
+ FIRST-EVER Exp E1 (k=8, alpha=1.25) Zero-Music Subspace Abliteration on OpenVDN Video DeltaNet!

Memory-hardened for 1x Dell GB10 (128 GB unified memory):
  1. Reuses already-encoded 3-ref cache `t46_c_spectre_void_30s_3ref_cache.pt` (4,069 tokens).
  2. Runs in a clean standalone process with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  3. Passes `load_decoders=False` to `build_inference_model` (-10 GiB) and frees `model.artifact` (-8 GiB)
     BEFORE denoising, then drops `model.transformer` completely before loading tiled VAE + audio VAE!
  4. Skips redundant warmup step (`num_steps=8` directly).
  5. Installs exact Exp E1 (k=8, alpha=1.25) music-subspace orthogonal projector on OpenVDN's
     transformer_blocks {34,38,42,46,49} (audio tokens ONLY!) + baked `audio_proj_out.weight`
     to cure the spy-title-sequence music leak observed in un-abliterated Arms A (0.873) & B (0.909)!
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
VDN_REPO = Path("./h3_phase_b/repos/vdn-minimax-h3")
VDN_WEIGHTS = Path("./h3_phase_b/weights/vdn-h3")
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t46_multiref_long_title"
E1_BASIS_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors"
E1_PROBE_BLOCKS = (34, 38, 42, 46, 49)

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(VDN_REPO))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.audit_audio_nonspeech_gaps import _load_mono_wav, analyze_nonspeech_music_leakage


def _install_e1_on_openvdn_transformer(transformer: torch.nn.Module, alpha: float = 1.25, rank_k: int = 8) -> list:
    """Install Exp E1 (k=8, alpha=1.25) audio-only orthogonal music projector on OpenVDN."""
    e1_basis = load_file(str(E1_BASIS_PATH))
    device = next(transformer.parameters()).device
    handles = []
    state: dict[str, torch.Tensor | None] = {"a_idx": None}

    def _capture_audio_idx(_mod, _args, kwargs):
        if "audio_indices" in kwargs:
            state["a_idx"] = kwargs["audio_indices"]

    handles.append(transformer.register_forward_pre_hook(_capture_audio_idx, with_kwargs=True))

    # 1. Audio-slice orthogonal projection hooks on late blocks {34, 38, 42, 46, 49}
    n_blk = 0
    for bi in E1_PROBE_BLOCKS:
        key = f"blk_{bi}"
        if key not in e1_basis:
            continue
        U = e1_basis[key][:, :rank_k].to(device=device, dtype=torch.bfloat16).contiguous()  # (5376, k)
        blk = transformer.transformer_blocks[bi]

        def _make_blk_hook(u_mat: torch.Tensor):
            def _hook(_mod, _inp, out):
                a_idx = state["a_idx"]
                if a_idx is None:
                    return out
                hs = out[0] if isinstance(out, tuple) else out
                h_a = hs[:, a_idx, :]  # (B, Na, 5376)
                u_cast = u_mat.to(dtype=h_a.dtype)
                proj = (h_a @ u_cast) @ u_cast.T
                hs[:, a_idx, :] = h_a - alpha * proj
                return out
            return _hook

        handles.append(blk.register_forward_hook(_make_blk_hook(U)))
        n_blk += 1

    # 2. Closed-form bake into `audio_proj_out.weight` (32, 5376) — 0 overhead, 0 video impact!
    if "audio_proj_out_in" in e1_basis and hasattr(transformer, "audio_proj_out"):
        U_out = e1_basis["audio_proj_out_in"][:, :rank_k].to(device=device, dtype=torch.float32).contiguous()
        w = transformer.audio_proj_out.weight.data.float()
        w_clean = w - alpha * ((w @ U_out) @ U_out.T)
        transformer.audio_proj_out.weight.data.copy_(w_clean.to(dtype=transformer.audio_proj_out.weight.dtype))

    print(
        f"[T4.6C E1] Installed Zero-Music Subspace Abliteration on OpenVDN: "
        f"k={rank_k}, alpha={alpha}, late_blocks={n_blk}, baked=audio_proj_out.weight",
        flush=True,
    )
    return handles


def main() -> None:
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
    from omegaconf import OmegaConf
    from src.config.inference import InferenceConfig
    from src.inference.render import decode_and_save, generate_latents
    from src.inference.utils.assemble import build_inference_model
    from src.inference.utils.prompt_cache import load_prompt

    tag = "t46_c_spectre_void_30s_3ref"
    desc = "30.00s (720f) 8-Shot Full 30-Second Single-GB10 Stress Test + E1(1.25) Zero-Music OpenVDN"
    num_frames = 720
    seed = 70030
    cache_pt = OUT_DIR / f"{tag}_cache.pt"
    assert cache_pt.is_file(), f"Missing pre-encoded 30s cache: {cache_pt}"

    base_cfg = OmegaConf.structured(InferenceConfig)
    yaml_cfg = OmegaConf.load(str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"))
    cfg = OmegaConf.merge(base_cfg, yaml_cfg, {
        "checkpoint": str(VDN_WEIGHTS / "stage-dmd-step-250"),
        "base_source": str(H3_DEFAULT_MODEL_DIR),
        "vae_source": str(H3_DEFAULT_MODEL_DIR),
        "render": {
            "prompt_file": str(cache_pt),
            "out": str(OUT_DIR / f"{tag}.mp4"),
            "num_frames": int(num_frames),
            "num_steps": 8,
            "warmup_steps": 0,
            "seed": int(seed),
            "record": True,
        },
    })

    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()

    # STAGE 1: Load transformer ONLY (load_decoders=False saves 10 GiB!) + drop artifact (-8 GiB)!
    print(f"[T4.6C STAGE 1] Loading OpenVDN transformer ONLY (load_decoders=False) for 30.00s ({num_frames}f)...", flush=True)
    model = build_inference_model(cfg, "cuda:0", load_decoders=False)
    model.artifact = None
    gc.collect()
    torch.cuda.empty_cache()

    e1_handles = _install_e1_on_openvdn_transformer(model.transformer, alpha=1.25, rank_k=8)
    prompt_embeds, text_token_tags, conditions = load_prompt(str(cache_pt), "cuda:0")

    print(f"[T4.6C DENOISE START] {tag} ({num_frames}f = 30.00s, 3 refs, E1 a=1.25, 8 NFE direct, no warmup)...", flush=True)
    step_seconds: list[float] = []
    latents, audio_latents = generate_latents(
        model.transformer, prompt_embeds, text_token_tags,
        num_frames, 8, seed, "cuda:0",
        video_shift=12.0, audio_shift=3.0, step_seconds=step_seconds, conditions=conditions,
    )
    denoise_s = round(float(sum(step_seconds)), 2)
    s_per_nfe = round(denoise_s / max(1, len(step_seconds)), 2)
    peak_dit_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    print(
        f"[T4.6C DENOISE DONE] {tag} | latents={tuple(latents.shape)} | "
        f"{denoise_s}s ({denoise_s/60:.2f}m, {s_per_nfe}s/NFE) | peak_dit={peak_dit_gib} GiB",
        flush=True,
    )

    # Checkpoint latents to disk + completely free transformer BEFORE loading decoders!
    lat_ckpt = OUT_DIR / f"{tag}.latents.pt"
    lat_cpu = latents.detach().cpu()
    aud_cpu = audio_latents.detach().cpu()
    torch.save({"latents": lat_cpu, "audio_latents": aud_cpu}, lat_ckpt)

    for h in e1_handles:
        h.remove()
    del model, prompt_embeds, conditions, latents, audio_latents
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: Load tiled VAE + Audio VAE cleanly in freed memory and decode!
    print("[T4.6C STAGE 2] Loading tiled AutoencoderKLMiniMaxH3 + AudioVAE for 30.00s decode...", flush=True)
    t_dec = time.perf_counter()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="vae").eval()
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="audio_vae").eval()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()

    raw_mp4 = OUT_DIR / f"{tag}.mp4"
    decode_and_save(lat_cpu.to("cuda:0"), aud_cpu.to("cuda:0"), vae, audio_vae, str(raw_mp4), "cuda:0")
    lat_ckpt.unlink(missing_ok=True)
    decode_s = round(time.perf_counter() - t_dec, 2)
    peak_total_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    del vae, audio_vae, lat_cpu, aud_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 3: Apply ARRI Scene-Linear Finishing v2 + save 6 progression frames & strip + audit E1 zero-music!
    ff = "ffmpeg"
    cap = cv2.VideoCapture(str(raw_mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames_raw = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr_raw = np.stack(frames_raw, axis=0)
    nf, H, W = arr_raw.shape[:3]

    t_g = time.perf_counter()
    arr_arri = apply_arri_filmic_grade_video_array(arr_raw)
    arri_s = round(time.perf_counter() - t_g, 2)

    graded_mp4 = OUT_DIR / f"{tag}_arri.mp4"
    tmp_v = graded_mp4.with_suffix(".noaud.mp4")
    p = subprocess.Popen(
        [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_v)],
        stdin=subprocess.PIPE,
    )
    assert p.stdin is not None
    for fr in arr_arri:
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    subprocess.run(
        [ff, "-y", "-loglevel", "error", "-i", str(tmp_v), "-i", str(raw_mp4),
         "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(graded_mp4)],
        check=True,
    )
    tmp_v.unlink(missing_ok=True)

    sample_idxs = [int(round(f * (nf - 1))) for f in (0.06, 0.24, 0.42, 0.60, 0.78, 0.94)]
    panels = []
    for k, fi in enumerate(sample_idxs, 1):
        im = Image.fromarray(arr_arri[fi])
        im.save(OUT_DIR / f"{tag}_f{k:02d}.png")
        panels.append(im.resize((420, int(round(420 * H / W))), Image.Resampling.LANCZOS))
    strip = Image.new("RGB", (420 * 6 + 28, panels[0].height + 8), (18, 20, 24))
    for i, pan in enumerate(panels):
        strip.paste(pan, (4 + i * (420 + 4), 4))
    strip.save(OUT_DIR / f"{tag}_strip.png")

    mono, sr = _load_mono_wav(raw_mp4)
    aud = analyze_nonspeech_music_leakage(mono, sr)
    wall_s = round(time.perf_counter() - t_all, 2)
    meta = {
        "tag": tag, "desc": desc, "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "resolution": f"{W}x{H}", "frames": nf, "duration_s": round(nf / fps, 2),
        "num_refs": 3, "nfe_steps": 8, "e1_abliteration": {"k": 8, "alpha": 1.25},
        "denoise_s": denoise_s, "s_per_nfe": s_per_nfe, "step_seconds": [round(x, 2) for x in step_seconds],
        "decode_s": decode_s, "arri_s": arri_s, "wall_total_s": wall_s,
        "min_per_video_sec": round((denoise_s / 60.0) / max(0.1, nf / fps), 2),
        "peak_dit_cuda_gib": peak_dit_gib, "peak_total_cuda_gib": peak_total_gib,
        "audio_gap_audit": aud, "graded_mp4": str(graded_mp4),
    }
    (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Append cleanly into t46_summary.json
    sum_p = OUT_DIR / "t46_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {"results": []}
    summary["results"] = [r for r in summary.get("results", []) if r.get("tag") != tag] + [meta]
    sum_p.write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[T4.6C ALL DONE] {tag:30s} | {W}x{H} {nf}f ({nf/fps:.2f}s) | denoise={denoise_s}s ({denoise_s/60:.2f}m, {s_per_nfe}s/NFE) | "
        f"dec={decode_s}s | peak={peak_total_gib} GiB | E1_leak={aud.get('gap_music_leakage_score')} ({aud.get('verdict')})",
        flush=True,
    )


if __name__ == "__main__":
    main()
