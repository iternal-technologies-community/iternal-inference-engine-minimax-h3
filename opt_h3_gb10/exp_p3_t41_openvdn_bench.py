#!/usr/bin/env python3
"""exp_p3_t41_openvdn_bench.py — Phase 3 Track 4.1:
OpenVDN/vdn-minimax-h3 Hybrid Linear-Attention Benchmark on Dell GB10 #2!

Feeds our EXACT Qwen4 + HyperBridge-AV-Faithful 320-tok native zero-music prompt (`gold-04`)
+ `gold-04` keyframe (1344x768) directly into OpenVDN's hybrid window-softmax + Video DeltaNet
linear-attention stack (`stage-dmd-step-250` 8-NFE AND `stage-b-step-2000` 24-NFE), using our
local MiniMax-H3 base weights (zero re-download!) + VDN FP8 + inference kernels!

Arms:
  1. p3_t41_a_vdn_8nfe_5s_fp8   — `stage-dmd-step-250` (8-NFE DMD Turbo Hybrid) @ 1344x768, 124f (5.17s)
  2. p3_t41_b_vdn_8nfe_14s_fp8  — `stage-dmd-step-250` (8-NFE DMD Turbo Hybrid) @ 1344x768, 345f (14.38s!)
  3. p3_t41_c_vdn_24nfe_5s_fp8  — `stage-b-step-2000` (24-NFE Non-Distilled Hybrid) @ 1344x768, 124f (5.17s)
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
VDN_REPO = Path("./h3_phase_b/repos/vdn-minimax-h3")
VDN_WEIGHTS = Path("./h3_phase_b/weights/vdn-h3")
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t41_openvdn"
ENC_320_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e7_gold04_320tok_h3native_enc.pt"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(VDN_REPO))

from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.audit_audio_nonspeech_gaps import _load_mono_wav, analyze_nonspeech_music_leakage
from opt_h3_gb10.exp_e2_filmic_weight_surgery import compute_filmic_grade_metrics
from opt_h3_gb10.exp_e7_codex_surgeries_and_ultimate_1080p import compute_edge_halo_overshoot


def _build_vdn_prompt_cache(cache_pt: Path, device: str = "cuda:0") -> Path:
    """Build a VDN-native prompt cache `.pt` using our Qwen4 + HyperBridge-AV 320-tok embeddings
    + gold-04 keyframe encoded at 1344x768 via diffusers `encode_vae_condition`!
    """
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from src.inference.render import PIXEL_MEAN, PIXEL_STD

    if cache_pt.is_file():
        print(f"[T4.1] Reusing existing VDN prompt cache: {cache_pt}", flush=True)
        return cache_pt

    blob = torch.load(str(ENC_320_PATH), map_location="cpu", weights_only=False)
    enc = blob["enc"]
    if enc.ndim == 3:
        enc = enc[0]
    tags = blob["tags"].to(torch.long)

    mm_rows = [json.loads(l) for l in (REPO_ROOT / "artifacts" / "gold6_student" / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    g4 = next(r for r in mm_rows if "gold-04" in r["id"])
    still_path = Path(g4["still_path"])
    from experiments.lib.qwen4_vit import prepare_multimodal_image
    im = prepare_multimodal_image(still_path, 1344, 768)

    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="vae").to(device).eval()
    with torch.no_grad():
        cond_lat = encode_vae_condition(
            vae,
            torch.from_numpy(np.asarray(im).copy()).to(device).permute(2, 0, 1)[None, :, None],
            PIXEL_MEAN,
            PIXEL_STD,
            42,
        ).cpu()
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prompt": "gold-04 320-tok H3-native zero-music (Qwen4 + HyperBridge-AV-Faithful)",
            "prompt_embeds": enc.to(torch.bfloat16).contiguous().cpu(),
            "text_token_tags": tags.contiguous().cpu(),
            "keyframe_anchors": ["first"],
            "keyframe_files": [str(still_path)],
            "condition_latents": [cond_lat],
            "height": 768,
            "width": 1344,
        },
        cache_pt,
    )
    print(f"[T4.1] Built VDN prompt cache {cache_pt} | embeds={tuple(enc.shape)} cond={tuple(cond_lat.shape)}", flush=True)
    return cache_pt


def _postprocess_vdn_mp4(raw_mp4: Path, tag: str, rec_json: Path, extra_meta: dict[str, Any]) -> dict[str, Any]:
    """Extract 1:1 frames, build 3-frame strip, apply ARRI v2 graded copy, and audit audio leakage."""
    ff = "ffmpeg"
    if not Path(ff).is_file():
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

    # Apply ARRI Scene-Linear Finishing v2 & mux with original VDN audio
    t_g = time.perf_counter()
    arr_arri = apply_arri_filmic_grade_video_array(arr_raw)
    arri_s = round(time.perf_counter() - t_g, 2)

    graded_mp4 = OUT_DIR / f"{tag}_arri.mp4"
    tmp_vid = graded_mp4.with_suffix(".noaud.mp4")
    cmd = [
        ff, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_vid),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in arr_arri:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    subprocess.run(
        [
            ff, "-y", "-loglevel", "error",
            "-i", str(tmp_vid), "-i", str(raw_mp4),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
            str(graded_mp4),
        ],
        check=True,
    )
    tmp_vid.unlink(missing_ok=True)

    # Save 3 native 1:1 stills & 3-panel contact strip
    idxs = [min(18, nf - 1), nf // 2, max(0, nf - 20)]
    panels = []
    for k, fi in enumerate(idxs, 1):
        im = Image.fromarray(arr_arri[fi])
        im.save(OUT_DIR / f"{tag}_f{k:02d}.png")
        panels.append(im.resize((480, int(round(480 * H / W))), Image.Resampling.LANCZOS))
    strip = Image.new("RGB", (480 * 3 + 16, panels[0].height + 8), (18, 20, 24))
    for i, p in enumerate(panels):
        strip.paste(p, (4 + i * (480 + 4), 4))
    strip.save(OUT_DIR / f"{tag}_strip.png")

    gm = compute_filmic_grade_metrics(arr_arri, None)
    gm["edge_halo_overshoot"] = compute_edge_halo_overshoot(arr_arri)
    mono, sr = _load_mono_wav(raw_mp4)
    aud = analyze_nonspeech_music_leakage(mono, sr)

    rec = json.loads(rec_json.read_text()) if rec_json.is_file() else {}
    step_secs = rec.get("timings", {}).get("step_seconds", [])
    denoise_s = round(float(sum(step_secs)), 2) if step_secs else 0.0
    s_per_nfe = round(denoise_s / max(1, len(step_secs)), 2) if step_secs else 0.0

    meta = {
        "tag": tag,
        "track": "4.1_openvdn_hybrid_linear_attn",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "resolution": f"{W}x{H}",
        "frames": nf,
        "duration_s": round(nf / fps, 2),
        "raw_mp4": str(raw_mp4),
        "graded_mp4": str(graded_mp4),
        "denoise_s": denoise_s,
        "s_per_nfe": s_per_nfe,
        "nfe_steps": len(step_secs),
        "step_seconds": [round(float(x), 2) for x in step_secs],
        "arri_s": arri_s,
        "fp8_linears": rec.get("fp8_linears", 0),
        "softmax_backend": rec.get("softmax_backend", {}),
        "flex_backend": rec.get("flex_backend", {}),
        "grade_metrics": gm,
        "audio_gap_audit": aud,
        **extra_meta,
    }
    (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[T4.1 DONE] {tag:30s} | {W}x{H} {nf}f ({nf/fps:.1f}s) | denoise={denoise_s:6.1f}s ({denoise_s/60:.2f}m, {s_per_nfe:.2f}s/NFE) | "
        f"fp8={rec.get('fp8_linears',0)} | softmax={rec.get('softmax_backend',{}).get('resolved')} | "
        f"audio_leak={aud.get('gap_music_leakage_score')} ({aud.get('verdict')})",
        flush=True,
    )
    return meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = _build_vdn_prompt_cache(OUT_DIR / "gold04_qwen4_hyperbridge_vdn_cache.pt")
    py_bin = sys.executable
    infer_py = str(VDN_REPO / "src" / "inference" / "infer.py")
    base_src = str(H3_DEFAULT_MODEL_DIR)

    arms = [
        {
            "tag": "p3_t41_a_vdn_8nfe_5s_fp8",
            "config": str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"),
            "ckpt": str(VDN_WEIGHTS / "stage-dmd-step-250"),
            "frames": 124,
            "steps": 8,
            "warmup": 1,
            "desc": "OpenVDN 8-NFE DMD Turbo Hybrid Linear-Attention (FP8) @ 1344x768, 5.17s (124f)",
        },
        {
            "tag": "p3_t41_b_vdn_8nfe_14s_fp8",
            "config": str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"),
            "ckpt": str(VDN_WEIGHTS / "stage-dmd-step-250"),
            "frames": 345,
            "steps": 8,
            "warmup": 1,
            "desc": "OpenVDN 8-NFE DMD Turbo Hybrid Linear-Attention (FP8) @ 1344x768, FULL 14.38s (345f!)",
        },
        {
            "tag": "p3_t41_c_vdn_24nfe_5s_fp8",
            "config": str(VDN_REPO / "configs" / "inference" / "50nfe_tuned_fp8.yaml"),
            "ckpt": str(VDN_WEIGHTS / "stage-b-step-2000"),
            "frames": 124,
            "steps": 24,
            "warmup": 1,
            "desc": "OpenVDN 24-NFE Non-Distilled Hybrid Linear-Attention (FP8) @ 1344x768, 5.17s (124f)",
        },
    ]

    results = []
    for arm in arms:
        tag = arm["tag"]
        out_mp4 = OUT_DIR / f"{tag}.mp4"
        rec_json = Path(str(out_mp4) + ".inference.json")
        cmd = [
            py_bin, "-u", infer_py,
            "--config", arm["config"],
            f"checkpoint={arm['ckpt']}",
            f"base_source={base_src}",
            f"vae_source={base_src}",
            f"render.prompt_file={cache_pt}",
            f"render.out={out_mp4}",
            f"render.num_frames={arm['frames']}",
            f"render.num_steps={arm['steps']}",
            f"render.warmup_steps={arm['warmup']}",
            "render.seed=42004",
            "render.record=true",
        ]
        if out_mp4.is_file() and rec_json.is_file():
            print(f"\n[T4.1 REUSE] Already rendered {out_mp4.name} — post-processing only!", flush=True)
            wall_s = 0.0
        else:
            print(f"\n[T4.1 LAUNCH] {arm['desc']}\n  CMD: {' '.join(cmd)}", flush=True)
            t0 = time.perf_counter()
            res = subprocess.run(cmd, cwd=str(VDN_REPO), capture_output=False)
            wall_s = round(time.perf_counter() - t0, 2)
            if res.returncode != 0 or not out_mp4.is_file():
                print(f"[T4.1 ERROR] {tag} exited with code {res.returncode}", flush=True)
                results.append({"tag": tag, "status": "failed", "returncode": res.returncode, "wall_s": wall_s, "desc": arm["desc"]})
                continue
        meta = _postprocess_vdn_mp4(out_mp4, tag, rec_json, {"wall_total_s": wall_s, "desc": arm["desc"], "status": "ok"})
        results.append(meta)

    (OUT_DIR / "t41_summary.json").write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"\n[T4.1 ALL COMPLETE] Saved -> {OUT_DIR / 't41_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
