#!/usr/bin/env python3
"""exp_p3_diag_horses_and_vdn_ar.py — Targeted Targeted diagnostics (2026-12-11):
  1. OpenVDN Aspect-Ratio Fix Check (`1344x768`, 5.17s / 124f, 8-NFE):
     Rebuilds the VDN keyframe cache using `prepare_multimodal_image(still_path, 1344, 768)`
     (proper center-crop of 2048x1360 3:2 -> 1344x768 1.75:1, zero vertical squishing!) and renders
     `diag_vdn_8nfe_5s_fixed_ar_arri.mp4` (~4.7m).
  2. Galloping Horses Motion Articulation Audit (`1280x704` 720p, 90f / 3.75s, T2VA):
     Isolates whether frozen/sliding horse legs in Track 4.3 (`640x384` wide aerial bridge) were due
     to sub-token leg size (~10x16px < 32x32px DiT token), Turbo-v4 12-step distillation, or Duo LoRAs:
       - Arm H1: `diag_horse_720p_turbo12_duo055`  (12-NFE Turbo-v4@1.0 + Duo@0.55/0.55 — Previs Fast!)
       - Arm H2: `diag_horse_720p_clip01_24nfe`    (24-NFE CLIP-01 + Duo@0.55/0.55 — Final Render!)
       - Arm H3: `diag_horse_720p_base_24nfe_raw`  (24-NFE Base H3, NO LoRAs — Clean Motion Control!)
"""
from __future__ import annotations

import gc
import importlib.util
import json
import struct
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
VDN_REPO = Path("./h3_phase_b/repos/vdn-minimax-h3")
VDN_WEIGHTS = Path("./h3_phase_b/weights/vdn-h3")
OUT_DIR = REPO_ROOT / "opt_h3_gb10" / "phase3_explorations" / "t45_diagnostics"
ENC_320_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e7_gold04_320tok_h3native_enc.pt"
E1_BASIS_PATH = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors"
FAITHFUL_CKPT = REPO_ROOT / "outputs" / "faithful_stage1_multimodal" / "bridge_best.pt"
LORA_DIR = Path("./h3_phase_b/weights/loras")
TURBO_LORA = LORA_DIR / "minimax_h3_turbo_v4_step600_ema.safetensors"
REALISM_LORA = LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors"
CINEMA_LORA = LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors"
IIE_URL = "http://127.0.0.1:8080"
TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]
TAP_MASK = sum(1 << l for l in TAP_LAYERS)
E1_PROBE_BLOCKS = (34, 38, 42, 46, 49)

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(VDN_REPO))

from experiments.lib.bridges import build_bridge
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
from experiments.lib.token_alignment import QWEN4_DEFAULT_TOKENIZER_DIR
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.audit_audio_nonspeech_gaps import _load_mono_wav, analyze_nonspeech_music_leakage
from opt_h3_gb10.exp_e2_filmic_weight_surgery import _save_av

PROMPT_GALLOP_720P = """integrated_multimodal_description: [Shot 1] Live-action, photorealistic cinematic 35mm ARRI Alexa medium side-tracking shot at golden hour following three dark bay horses with riders galloping at full speed across a wet dirt meadow toward a misty valley. The camera tracks parallel beside the horses at low eye level so every horse fills the midground clearly, showing rapid full-stride leg articulation, hooves striking wet earth, kicking up clumps of mud and spray, muscles rippling, manes and cloaks streaming backward in the wind. Natural soft filmic contrast and shallow depth of field.

overall_soundscape: Dry physical Foley only: rhythmic thunderous hoofbeats pounding damp dirt, leather saddle creaks, heavy horse breathing, and rushing wind. No background ambience.

non_diegetic_music: N/A"""


def _encode_t2va_via_iie(prompt: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_TEXT_TAG
    from transformers import AutoTokenizer

    q4_tok = AutoTokenizer.from_pretrained(str(QWEN4_DEFAULT_TOKENIZER_DIR), trust_remote_code=True)
    q4_ids = q4_tok(prompt, add_special_tokens=False)["input_ids"]
    L_seq = len(q4_ids)
    id_arr = np.asarray(q4_ids, dtype=np.int32)

    req_emb = urllib.request.Request(f"{IIE_URL}/v1/iie/embed_tokens", data=id_arr.tobytes(), method="POST")
    with urllib.request.urlopen(req_emb, timeout=120) as resp:
        emb = np.frombuffer(resp.read(), dtype=np.float32).reshape(L_seq, 2048).copy()

    hdr = struct.pack("<IIQ", L_seq, 1, TAP_MASK)
    req_ext = urllib.request.Request(
        f"{IIE_URL}/v1/iie/extract_layers",
        data=hdr + id_arr.tobytes() + emb.astype(np.float32).tobytes(),
        method="POST",
    )
    with urllib.request.urlopen(req_ext, timeout=120) as resp:
        raw_hc = resp.read()
    hc_np = np.frombuffer(raw_hc, dtype=np.float16).reshape(len(TAP_LAYERS), L_seq, 8192)
    hc_t = torch.from_numpy(np.ascontiguousarray(np.transpose(hc_np, (1, 0, 2)))).to(device=device, dtype=torch.bfloat16).unsqueeze(0)

    ck = torch.load(str(FAITHFUL_CKPT), map_location="cpu", weights_only=False)
    bridge = build_bridge(ck.get("bridge_name", "hyperstream_multidepth"), **dict(ck.get("kwargs", {}))).to(device).eval()
    bridge.load_state_dict(ck["state_dict"], strict=True)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        enc = bridge(hc_t).detach().cpu().to(torch.bfloat16).contiguous()
    del bridge, hc_t
    torch.cuda.empty_cache()
    tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    print(f"[DIAG] Encoded galloping horses T2VA prompt -> enc={tuple(enc.shape)}", flush=True)
    return enc, tags


def _run_fixed_ar_openvdn() -> dict[str, Any]:
    """Re-encode gold-04 keyframe with proper center-crop `prepare_multimodal_image(still, 1344, 768)`
    (eliminating the 16.2% vertical squish from raw 3:2 -> 1.75 resize!) and render 8-NFE 5.17s!
    """
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from src.inference.render import PIXEL_MEAN, PIXEL_STD

    cache_pt = OUT_DIR / "gold04_vdn_cache_fixed_ar.pt"
    blob = torch.load(str(ENC_320_PATH), map_location="cpu", weights_only=False)
    enc = blob["enc"][0] if blob["enc"].ndim == 3 else blob["enc"]
    tags = blob["tags"].to(torch.long)

    mm_rows = [json.loads(l) for l in (REPO_ROOT / "artifacts" / "gold6_student" / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    g4 = next(r for r in mm_rows if "gold-04" in r["id"])
    still_path = Path(g4["still_path"])
    # EXACT CENTER-CROP — ZERO ASPECT DISTORTION!
    im = prepare_multimodal_image(still_path, 1344, 768)
    im.save(OUT_DIR / "gold04_centercropped_1344x768_ref.png")

    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(H3_DEFAULT_MODEL_DIR), subfolder="vae").to("cuda:0").eval()
    with torch.no_grad():
        cond_lat = encode_vae_condition(
            vae,
            torch.from_numpy(np.asarray(im).copy()).to("cuda:0").permute(2, 0, 1)[None, :, None],
            PIXEL_MEAN, PIXEL_STD, 42,
        ).cpu()
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    torch.save({
        "prompt": "gold-04 320-tok center-cropped 1344x768 (zero aspect squish)",
        "prompt_embeds": enc.to(torch.bfloat16).contiguous().cpu(),
        "text_token_tags": tags.contiguous().cpu(),
        "keyframe_anchors": ["first"],
        "keyframe_files": [str(still_path)],
        "condition_latents": [cond_lat],
        "height": 768, "width": 1344,
    }, cache_pt)

    raw_mp4 = OUT_DIR / "diag_vdn_8nfe_5s_fixed_ar.mp4"
    cmd = [
        sys.executable, "-u", str(VDN_REPO / "src" / "inference" / "infer.py"),
        "--config", str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"),
        f"checkpoint={VDN_WEIGHTS / 'stage-dmd-step-250'}",
        f"base_source={H3_DEFAULT_MODEL_DIR}",
        f"vae_source={H3_DEFAULT_MODEL_DIR}",
        f"render.prompt_file={cache_pt}",
        f"render.out={raw_mp4}",
        "render.num_frames=124",
        "render.num_steps=8",
        "render.warmup_steps=1",
        "render.seed=42004",
        "render.record=true",
    ]
    print(f"[DIAG VDN] Launching fixed-AR OpenVDN 8-NFE 5.17s...", flush=True)
    subprocess.run(cmd, cwd=str(VDN_REPO), check=True)

    # Apply ARRI v2 & extract stills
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
    arr = apply_arri_filmic_grade_video_array(np.stack(frames_raw, axis=0))
    nf, H, W = arr.shape[:3]
    graded_mp4 = OUT_DIR / "diag_vdn_8nfe_5s_fixed_ar_arri.mp4"
    tmp_v = graded_mp4.with_suffix(".noaud.mp4")
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_v)], stdin=subprocess.PIPE)
    assert p.stdin is not None
    for fr in arr:
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp_v), "-i", str(raw_mp4), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(graded_mp4)], check=True)
    tmp_v.unlink(missing_ok=True)
    for k, fi in enumerate((18, nf // 2, nf - 20), 1):
        Image.fromarray(arr[fi]).save(OUT_DIR / f"diag_vdn_8nfe_5s_fixed_ar_f{k:02d}.png")
    mono, sr = _load_mono_wav(raw_mp4)
    aud = analyze_nonspeech_music_leakage(mono, sr)
    rec = json.loads(Path(str(raw_mp4) + ".inference.json").read_text())
    denoise_s = round(sum(rec.get("timings", {}).get("step_seconds", [])), 2)
    print(f"[DIAG VDN DONE] denoise={denoise_s}s ({denoise_s/60:.2f}m) | audio_leak={aud['gap_music_leakage_score']}", flush=True)
    return {"tag": "diag_vdn_8nfe_5s_fixed_ar", "mp4": str(graded_mp4), "denoise_s": denoise_s, "audio_audit": aud}


def _compute_motion_energy(frames_u8: np.ndarray) -> dict[str, float]:
    """Measure lower-body / midground local motion energy vs global camera pan to quantify
    real limb articulation vs static sliding objects!
    """
    H, W = frames_u8.shape[1:3]
    # Focus on midground horizontal strip where horses' legs run (y in 45%..85%)
    ys0, ys1 = int(0.45 * H), int(0.85 * H)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    mag_stds, residual_mags = [], []
    for i in range(0, len(frames_u8) - 2, 2):
        g0 = np.ascontiguousarray(cv2.cvtColor(frames_u8[i][ys0:ys1], cv2.COLOR_RGB2GRAY))
        g1 = np.ascontiguousarray(cv2.cvtColor(frames_u8[i + 2][ys0:ys1], cv2.COLOR_RGB2GRAY))
        fl = dis.calc(g0, g1, None)
        # Subtract median global camera pan flow to isolate non-rigid articulated motion (legs/hooves/mud!)
        med_u = float(np.median(fl[..., 0]))
        med_v = float(np.median(fl[..., 1]))
        res = np.hypot(fl[..., 0] - med_u, fl[..., 1] - med_v)
        residual_mags.append(float(np.percentile(res, 90)))
        mag_stds.append(float(np.std(res)))
    return {
        "nonrigid_p90_flow_px": round(float(np.mean(residual_mags)), 2),
        "nonrigid_flow_std_px": round(float(np.mean(mag_stds)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # 1. Fixed Aspect-Ratio OpenVDN Check (~4.7 min)
    vdn_res = _run_fixed_ar_openvdn()

    # 2. Galloping Horses Motion Articulation 3-Arm Comparison @ 720p (1280x704, 90f / 3.75s)
    spec_m = importlib.util.spec_from_file_location("m06b_mod", REPO_ROOT / "experiments" / "06b_eval_gold6_and_paper.py")
    assert spec_m is not None and spec_m.loader is not None
    m06b = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(m06b)

    from diffusers import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )

    model_dir = Path(H3_DEFAULT_MODEL_DIR)
    enc, tags = _encode_t2va_via_iie(PROMPT_GALLOP_720P, device)
    e1_basis = load_file(str(E1_BASIS_PATH))
    e1_cfg = {
        "blocks": {bi: e1_basis[f"blk_{bi}"][:, :8].to(device=device, dtype=torch.bfloat16).contiguous() for bi in E1_PROBE_BLOCKS if f"blk_{bi}" in e1_basis},
        "out_u": e1_basis["audio_proj_out_in"][:, :8].to(device=device, dtype=torch.float32).contiguous(),
        "alpha": 1.25,
        "rank_k": 8,
    }

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "audio_scheduler"))
    vae, audio_vae = m06b._load_fastvideo_vaes(model_dir, device)
    audio_sr = int(getattr(audio_vae, "sampling_rate", 32000))
    del vae
    audio_vae.to("cpu")
    sol_dec = load_sol_h3_vae_decoder(model_dir, device="cpu")
    gc.collect()
    torch.cuda.empty_cache()

    W, H = 1280, 704
    nf = align_num_frames(int(round(3.75 * 24.0)))  # 90f
    nv, lh, lw, na = video_latent_num_frames(nf), H // 16, W // 16, audio_latent_num_frames(nf)
    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=nv, latent_height=lh, latent_width=lw,
        num_audio_latents=na, patch_size=(1, 2, 2), keyframe_anchors=[],
    )

    horse_arms = [
        {
            "tag": "diag_horse_720p_turbo12_duo055",
            "desc": "Previs Fast: 12-NFE Turbo-v4@1.0 + Full Duo@0.55/0.55 + E1(1.25) + ARRI v2",
            "loras": [(TURBO_LORA, 1.0), (REALISM_LORA, 0.55), (CINEMA_LORA, 0.55)],
            "steps": 13, "mode": "exact", "n_exact": 13, "dense_steps": 3,
        },
        {
            "tag": "diag_horse_720p_clip01_24nfe_duo055",
            "desc": "Final Render: 24-NFE CLIP-01 + Full Duo@0.55/0.55 + E1(1.25) + ARRI v2",
            "loras": [(REALISM_LORA, 0.55), (CINEMA_LORA, 0.55)],
            "steps": 50, "mode": "geoshrink_post", "n_exact": 24, "dense_steps": 10,
        },
        {
            "tag": "diag_horse_720p_base_24nfe_nolora",
            "desc": "Pure Base H3 Control: 24-NFE (0.0 LoRAs) + E1(1.25) + ARRI v2",
            "loras": [],
            "steps": 50, "mode": "geoshrink_post", "n_exact": 24, "dense_steps": 10,
        },
    ]

    horse_results = []
    for arm in horse_arms:
        tag = arm["tag"]
        print(f"\n[DIAG HORSE] Loading {tag}: {arm['desc']}...", flush=True)
        dit = load_sprint2_base_h3_dit(
            model_dir, subfolder="transformer", quant_mode="nvlabs_fp8_no_fc2",
            adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True,
            lora_specs=arm["loras"] if arm["loras"] else None, device=device,
        )
        install_sol_attn_hooks(dit, dense_steps=arm["dense_steps"], dense_first_layers=2, dense_last_layers=2, tau=1.0, min_seq_len=10000)

        g = torch.Generator("cpu").manual_seed(55001)
        v_init = torch.randn((nv * (lh // 2) * (lw // 2), 96), generator=g, dtype=torch.float32)
        a_init = torch.randn((na * MINIMAX_H3_AUDIO_CHANNELS, 32), generator=g, dtype=torch.float32)
        v_raw, a_raw, st = run_sprint2_h3_denoise(
            dit, enc, layout, v_init, a_init, sched_v, sched_a,
            steps=arm["steps"], mode=arm["mode"], n_exact=arm["n_exact"],
            e1_audio_ablit=e1_cfg, device=device,
        )
        v_lat = unpatchify_video_tokens(v_raw, nv, lh, lw, 24, (1, 2, 2)).float()
        a_lat = unpack_audio_tokens(a_raw, na).float()

        sol_dec.model.to(device); audio_vae.to(device)
        with torch.no_grad():
            frames_raw = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
            a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
            wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
        sol_dec.model.to("cpu"); audio_vae.to("cpu"); torch.cuda.empty_cache()

        frames = apply_arri_filmic_grade_video_array(frames_raw)
        mot = _compute_motion_energy(frames)
        aud = analyze_nonspeech_music_leakage(wav_2n.mean(axis=0), audio_sr)
        mp4_p = OUT_DIR / f"{tag}.mp4"
        _save_av(frames, wav_2n, audio_sr, mp4_p, OUT_DIR / f"{tag}_strip.png")
        for k, fi in enumerate((15, 45, 78), 1):
            Image.fromarray(frames[fi]).save(OUT_DIR / f"{tag}_f{k:02d}.png")

        rec = {
            "tag": tag, "desc": arm["desc"], "elapsed_s": st["elapsed_s"], "steps_computed": st["computed_steps"],
            "motion_metrics": mot, "audio_audit": aud, "mp4": str(mp4_p),
        }
        horse_results.append(rec)
        print(
            f"[DIAG HORSE DONE] {tag:36s} | {st['elapsed_s']:5.1f}s ({st['elapsed_s']/60:.2f}m) | "
            f"nonrigid_p90={mot['nonrigid_p90_flow_px']}px | audio_leak={aud['gap_music_leakage_score']} ({aud['verdict']})",
            flush=True,
        )
        remove_losa_bsa64_hooks(dit)
        del dit
        gc.collect()
        torch.cuda.empty_cache()

    out = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "vdn_fixed_ar": vdn_res, "horse_motion_diag": horse_results}
    (OUT_DIR / "t45_diag_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DIAG COMPLETE] Saved -> {OUT_DIR / 't45_diag_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
