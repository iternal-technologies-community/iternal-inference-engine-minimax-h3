#!/usr/bin/env python3
"""exp_p3_t47_openvdn_duo_ab.py — Decision #2A Controlled 5-Min A/B Test:
Does stacking Dream Cinema Duo (Realism@0.55 + CinemaGrade@0.55) into OpenVDN/vdn-minimax-h3
(8-NFE FP8 @ 1344x768, 5.17s) + E1 normal (alpha=1.0) + ARRI v2 improve cinematic look vs
our Fixed-AR OpenVDN baseline (`diag_vdn_8nfe_5s_fixed_ar_arri.mp4`)?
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
LORA_DIR = Path("./h3_phase_b/weights/loras")
REALISM_LORA = LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors"
CINEMA_LORA = LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors"
E1_BASIS_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors"
CACHE_PT = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t45_diagnostics" / "gold04_vdn_cache_fixed_ar.pt"
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t47_openvdn_duo_ab"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(VDN_REPO))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.audit_audio_nonspeech_gaps import _load_mono_wav, analyze_nonspeech_music_leakage
from opt_h3_gb10.exp_p3_t46c_30s_e1_openvdn import _install_e1_on_openvdn_transformer


def _frame_metrics(frames_u8: np.ndarray) -> dict[str, float]:
    laps, halos = [], []
    for fi in np.linspace(0, len(frames_u8) - 1, 12).round().astype(int):
        g = cv2.cvtColor(frames_u8[fi], cv2.COLOR_RGB2GRAY).astype(np.float32)
        laps.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        blur = cv2.GaussianBlur(g, (0, 0), 1.6)
        halos.append(float(np.percentile(np.abs(g - blur), 95)))
    return {"lap_var": round(float(np.mean(laps)), 2), "edge_halo_p95": round(float(np.mean(halos)), 3)}


def main() -> None:
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
    from omegaconf import OmegaConf
    from src.config.inference import InferenceConfig
    from src.inference.render import decode_and_save, generate_latents
    from src.inference.utils.assemble import build_inference_model
    from src.inference.utils.prompt_cache import load_prompt

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert CACHE_PT.is_file(), f"Missing fixed-AR cache: {CACHE_PT}"

    # Realism LoRA is rank 32 -> 0.55 * 32 = 17.6; CinemaGrade LoRA is rank 8 -> 0.55 * 8 = 4.4
    base_cfg = OmegaConf.structured(InferenceConfig)
    yaml_cfg = OmegaConf.load(str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"))
    cfg = OmegaConf.merge(base_cfg, yaml_cfg, {
        "checkpoint": str(VDN_WEIGHTS / "stage-dmd-step-250"),
        "base_source": str(H3_DEFAULT_MODEL_DIR),
        "vae_source": str(H3_DEFAULT_MODEL_DIR),
        "external_loras": [
            {"path": str(REALISM_LORA), "alpha": 17.6},
            {"path": str(CINEMA_LORA), "alpha": 4.4},
        ],
        "render": {
            "prompt_file": str(CACHE_PT),
            "out": str(OUT_DIR / "t47_vdn_8nfe_5s_duo055_e1a100.mp4"),
            "num_frames": 124,
            "num_steps": 8,
            "warmup_steps": 0,
            "seed": 42,
            "record": True,
        },
    })

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    print("[T4.7] Loading OpenVDN 8-NFE FP8 + Dream Cinema Duo (0.55 / 0.55) + E1 normal (alpha=1.0)...", flush=True)
    model = build_inference_model(cfg, "cuda:0", load_decoders=False)
    model.artifact = None
    gc.collect()
    torch.cuda.empty_cache()

    e1_handles = _install_e1_on_openvdn_transformer(model.transformer, alpha=1.0, rank_k=8)
    prompt_embeds, text_token_tags, conditions = load_prompt(str(CACHE_PT), "cuda:0")

    step_seconds: list[float] = []
    latents, audio_latents = generate_latents(
        model.transformer, prompt_embeds, text_token_tags,
        124, 8, 42, "cuda:0",
        video_shift=12.0, audio_shift=3.0, step_seconds=step_seconds, conditions=conditions,
    )
    denoise_s = round(float(sum(step_seconds)), 2)
    peak_dit_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    lat_cpu, aud_cpu = latents.detach().cpu(), audio_latents.detach().cpu()

    for h in e1_handles:
        h.remove()
    del model, prompt_embeds, conditions, latents, audio_latents
    gc.collect()
    torch.cuda.empty_cache()

    t_dec = time.perf_counter()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="vae").eval()
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="audio_vae").eval()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    raw_mp4 = OUT_DIR / "t47_vdn_8nfe_5s_duo055_e1a100.mp4"
    decode_and_save(lat_cpu.to("cuda:0"), aud_cpu.to("cuda:0"), vae, audio_vae, str(raw_mp4), "cuda:0")
    decode_s = round(time.perf_counter() - t_dec, 2)
    del vae, audio_vae
    gc.collect()
    torch.cuda.empty_cache()

    ff = "ffmpeg"
    cap = cv2.VideoCapture(str(raw_mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr_raw = np.stack(frames, axis=0)
    nf, H, W = arr_raw.shape[:3]
    arr_arri = apply_arri_filmic_grade_video_array(arr_raw)

    graded_mp4 = OUT_DIR / "t47_vdn_8nfe_5s_duo055_e1a100_arri.mp4"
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

    for k, fi in enumerate((18, nf // 2, nf - 20), 1):
        Image.fromarray(arr_arri[fi]).save(OUT_DIR / f"t47_vdn_8nfe_5s_duo055_f{k:02d}.png")

    fm_duo = _frame_metrics(arr_arri)
    # Also compute same metrics on baseline Fixed-AR OpenVDN for direct A/B comparison
    base_mp4 = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t45_diagnostics" / "diag_vdn_8nfe_5s_fixed_ar_arri.mp4"
    fm_base = {}
    if base_mp4.is_file():
        c2 = cv2.VideoCapture(str(base_mp4))
        b_frs = []
        while True:
            ok, bgr = c2.read()
            if not ok:
                break
            b_frs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        c2.release()
        fm_base = _frame_metrics(np.stack(b_frs, axis=0))

    mono, sr = _load_mono_wav(raw_mp4)
    aud = analyze_nonspeech_music_leakage(mono, sr)
    res = {
        "tag": "t47_vdn_8nfe_5s_duo055_e1a100",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "resolution": f"{W}x{H}", "frames": nf, "duration_s": round(nf / fps, 2),
        "denoise_s": denoise_s, "s_per_nfe": round(denoise_s / 8, 2),
        "decode_s": decode_s, "peak_dit_gib": peak_dit_gib,
        "duo_metrics": fm_duo, "baseline_fixed_ar_metrics": fm_base,
        "audio_audit": aud, "graded_mp4": str(graded_mp4),
    }
    (OUT_DIR / "t47_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[T4.7 DONE] OpenVDN + Duo(0.55/0.55) + E1(1.0) | denoise={denoise_s}s ({denoise_s/60:.2f}m) | "
        f"duo={fm_duo} vs base={fm_base} | leak={aud['gap_music_leakage_score']} ({aud['verdict']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
