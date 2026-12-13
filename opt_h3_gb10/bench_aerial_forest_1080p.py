#!/usr/bin/env python3
"""bench_aerial_forest_1080p.py — High-Camera-Motion, High-Spatial-Complexity 1080p Stress Test
(Low-Altitude Sweeping Helicopter over Pacific Northwest Old-Growth Pine Forest & Glacial River Gorge).

Designed to stress-test `LoSA` frozen sparse attention, `GeoShrink+PoSTCache (24f)`, `MXFP8 QKV+FCin`,
and `540p -> 1080p` Spectral Progressive Diffusion under rapid 3D parallax, swaying pine needles,
volumetric sunbeams, and whitewater rapids!

Calls live `:8080` `iie-gb10-server` over localhost or 10GbE (`--iie-url http://127.0.0.1:8080`)
so GB10 #2 (`127.0.0.1`) needs zero local Qwen4 LLM weights!
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.lib.bridges import build_bridge
from experiments.lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from experiments.lib.token_alignment import QWEN4_DEFAULT_TOKENIZER_DIR
from experiments.lib.sprint2_ops import (
    decode_video_latents_sol_h3_vae,
    install_losa_bsa64_hooks,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    patch_h3_vae_batched_decode,
    remove_losa_bsa64_hooks,
    run_prores_540p_to_1080p,
    run_sprint2_h3_denoise,
)

TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]
TAP_MASK = sum(1 << l for l in TAP_LAYERS)

AERIAL_FOREST_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, ultra-cinematic 35mm anamorphic aerial cinematography "
    "shot from a low-altitude helicopter banking hard at 80 knots just sixty feet above a vast, dense Pacific Northwest "
    "old-growth Douglas fir and cedar forest at golden hour. The camera sweeps rapidly forward and rolls clockwise into "
    "a sweeping right-hand banking tracking shot at fast speed following a turquoise glacial river gorge carving through "
    "steep pine-covered canyon ridges. Tens of thousands of individual dark-green conifer treetops whip past underneath "
    "with crisp natural foliage detail and rapid three-dimensional parallax across layered misty mountain ridgelines "
    "receding toward snow-dusted alpine peaks. Warm amber shafts of late-afternoon sunlight pierce through drifting "
    "translucent valley fog, catching sparkling whitewater rapids, wet mossy boulders, and subtle rotor-downwash ripples "
    "swaying the nearest tree crowns. Shot on ARRI Alexa 35 with clean, natural filmic color grading, soft highlight "
    "roll-off, rich shadow depth, no digital oversharpening, subtle natural 35mm motion blur on foreground treetops.\n\n"
    "overall_soundscape: Deep rhythmic helicopter main-rotor thump and turbine whine blended with rushing high-altitude "
    "canyon wind and the distant thunderous roar of glacial river rapids below.\n\n"
    "non_diegetic_music: N/A"
)


def _iie_extract_text_layers(iie_url: str, token_ids: list[int]) -> np.ndarray:
    arr = np.asarray(token_ids, dtype=np.int32)
    hdr = struct.pack("<IIQ", len(token_ids), 0, TAP_MASK)
    req = urllib.request.Request(f"{iie_url.rstrip('/')}/v1/iie/extract_layers", data=hdr + arr.tobytes(), method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
    n_layers = bin(TAP_MASK).count("1")
    hc = np.frombuffer(raw, dtype=np.float16).reshape(n_layers, len(token_ids), 8192)
    return np.ascontiguousarray(np.transpose(hc, (1, 0, 2)))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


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
    ap.add_argument(
        "--arm",
        required=True,
        choices=[
            "dense_bf16_ref",
            "fast_mxfp8_losa",
            "fast_bf16_losa",
            "prores_mxfp8_losa",
            "fast_mxfp8_solattn",
            "fast_bf16_solattn",
            "fast_nvlabsfp8_solattn",
            "prores_mxfp8_solattn",
            "prores_nvlabsfp8_solattn",
        ],
    )
    ap.add_argument("--iie-url", default="http://127.0.0.1:8080")
    ap.add_argument("--size", default="1920x1088")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=77001)
    ap.add_argument("--losa-max-frac", type=float, default=0.40)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--use-sol-vae", action="store_true")
    ap.add_argument("--faithful-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--out-dir", type=Path, default=Path("./opt_h3_gb10/hd_s2"))
    args = ap.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    W, H = [int(x) for x in args.size.lower().split("x")]

    from diffusers import MiniMaxH3Scheduler
    from transformers import AutoTokenizer
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_TEXT_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )

    # 1. Encode T2VA aerial forest prompt via live :8080 iie-gb10 over 10GbE + HyperBridge-AV-Faithful!
    tok = AutoTokenizer.from_pretrained(str(QWEN4_DEFAULT_TOKENIZER_DIR), trust_remote_code=True)
    tids = tok.encode(AERIAL_FOREST_PROMPT, add_special_tokens=False)
    hc_np = _iie_extract_text_layers(args.iie_url, tids)
    ck = torch.load(str(args.faithful_ckpt), map_location="cpu", weights_only=False)
    bridge = build_bridge(ck.get("bridge_name", "hyperstream_multidepth"), **dict(ck.get("kwargs", {}))).to(device).eval()
    bridge.load_state_dict(ck["state_dict"], strict=True)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        hc_t = torch.from_numpy(hc_np).to(device=device, dtype=torch.bfloat16)
        enc = bridge(hc_t.unsqueeze(0)).to(torch.bfloat16).cpu()
    del bridge, hc_t
    torch.cuda.empty_cache()

    L_seq = int(enc.shape[1])
    tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    nf = align_num_frames(int(round(args.seconds * 24.0)) + 4)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h, lat_w = H // 16, W // 16
    num_aud_lat = audio_latent_num_frames(nf)

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))

    if "bf16" in args.arm:
        qmode = "bf16_folded_adaln"
    elif "nvlabsfp8" in args.arm:
        qmode = "nvlabs_fp8_no_fc2"
    else:
        qmode = "mxfp8_qkv_fcin"
    dit = load_sprint2_base_h3_dit(args.model_dir, subfolder="transformer", quant_mode=qmode, adaln_rank=24, boundary_bf16_layers=2, enable_fusions=True, device=device)
    cuda_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    g = torch.Generator("cpu").manual_seed(args.seed)
    num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
    v_rows_init = torch.randn((num_v_target, 24 * 4), generator=g, dtype=torch.float32)
    a_rows_init = torch.randn((num_a_target, 32), generator=g, dtype=torch.float32)
    layout = build_packed_sequence(
        text_token_tags=tags, num_latent_frames=num_vid_lat,
        latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
        patch_size=(1, 2, 2), keyframe_anchors=(),
    )

    if args.arm == "dense_bf16_ref":
        if args.compile:
            for bi in range(len(dit.transformer_blocks)):
                dit.transformer_blocks[bi] = torch.compile(dit.transformer_blocks[bi], mode="default", dynamic=True)
        v_raw, a_raw, st = run_sprint2_h3_denoise(
            dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a,
            steps=50, mode="geoshrink_post", n_exact=34, warmup=10, tail=8, device=device,
        )
        st["losa_mean_density"] = 1.0
    elif args.arm.startswith("fast_"):
        densities = []
        if "solattn" in args.arm:
            install_sol_attn_hooks(dit, dense_steps=10, dense_first_layers=2, dense_last_layers=2, tau=1.0)
        else:
            densities = install_losa_bsa64_hooks(
                dit, probe_step=7, dense_first_layers=2, dense_last_layers=2,
                mass_thresh=0.985, min_vid_frac=0.22, max_vid_frac=args.losa_max_frac,
            )
        if args.compile:
            for bi in range(len(dit.transformer_blocks)):
                dit.transformer_blocks[bi] = torch.compile(dit.transformer_blocks[bi], mode="default", dynamic=True)
        v_raw, a_raw, st = run_sprint2_h3_denoise(
            dit, enc, layout, v_rows_init, a_rows_init, sched_v, sched_a,
            steps=50, mode="geoshrink_post", n_exact=25, warmup=8, tail=6, device=device,
        )
        if not args.compile:
            remove_losa_bsa64_hooks(dit)
        st["losa_mean_density"] = round(sum(densities) / max(1, len(densities)), 3) if densities else -1.0
    else:
        empty_cond = torch.empty((0, 24 * 4), dtype=torch.float32)
        s2_cfg = {"backend": "sol_attn", "tau": 1.0, "warmup_offset": 2} if "solattn" in args.arm else {"backend": "losa", "mass_thresh": 0.985, "min_vid_frac": 0.22, "max_vid_frac": args.losa_max_frac, "warmup_offset": 2}
        v_raw, a_raw, st = run_prores_540p_to_1080p(
            dit, enc, tags, empty_cond, empty_cond, num_vid_lat, lat_h, lat_w, num_aud_lat,
            sched_v, sched_a, seed=args.seed, steps=50, switch_step=30,
            stage1_n_exact=15, stage2_n_exact=14,
            losa_stage2_cfg=s2_cfg,
            device=device,
        )

    del dit
    gc.collect()
    torch.cuda.empty_cache()

    v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).float()
    a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()

    tag = f"aerial_1080p_{args.arm}"
    from safetensors.torch import save_file
    save_file({"video_latents": v_lat.cpu(), "audio_latents": a_lat.cpu()}, str(args.out_dir / f"{tag}_latents.safetensors"))

    m06b = _load_mod("m06b_mod", REPO_ROOT / "experiments" / "06b_eval_gold6_and_paper.py")
    vae, audio_vae = m06b._load_fastvideo_vaes(args.model_dir, device)
    audio_sr = int(getattr(audio_vae, "sampling_rate", 32000))
    if args.use_sol_vae:
        del vae
        gc.collect()
        torch.cuda.empty_cache()
        sol_dec = load_sol_h3_vae_decoder(args.model_dir, device=device)
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        with torch.no_grad():
            frames = decode_video_latents_sol_h3_vae(sol_dec, v_lat, device=device)
            a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
            wav_2n = a_dec[:, 0, :].detach().cpu().numpy().astype(np.float32)
        torch.cuda.synchronize()
        decode_s = round(time.perf_counter() - t_dec0, 2)
        del sol_dec
    else:
        patch_h3_vae_batched_decode(vae, tile_batch=12)
        frames, wav_2n, decode_s = _decode_av(vae, audio_vae, v_lat, a_lat, device)

    _save_av_mp4_and_strip(frames, wav_2n, audio_sr, args.out_dir / f"{tag}.mp4", args.out_dir / f"{tag}_strip.png")
    meta = {
        "tag": tag, "task": "aerial_forest_1080p", "clip_id": "aerial-helicopter-forest-1080p",
        "resolution": f"{W}x{H}", "frames": nf, "quant_mode": qmode, "dit_cuda_gib": cuda_gib,
        "decode_s": decode_s, **st,
    }
    (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[AERIAL-1080p] DONE {tag}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
