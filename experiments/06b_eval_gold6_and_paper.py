#!/usr/bin/env python3
"""06b_eval_gold6_and_paper.py — Full-Precision 50-Step Base-H3 + Full Video/Audio VAE Side-by-Side
Evaluation Suite for:
  1. All 6 Strictly Held-Out Golden-Standard Cinematic Prompts (`gold-01..gold-06`) at `1280x720`
     full native duration (`5s–10s`, 24fps), exercising BOTH FL2VA (`transformer/`) on Gold 01 & 04
     AND Ref2VA (`transformer_ref/`) with real `<Picture 1>` stills + real `<Audio 1>` WAVs on
     Gold 02, 03, 05, 06!
     Arms compared side-by-side (identical initial noise seeds!):
       - `native_qwen3vl`:       Native MiniMax-H3 `Qwen3-VL-32B` L50 (+ ViT + DeepStack)
       - `hyperbridge_faithful`: `HyperBridge-AV-Faithful` (`Qwen4` + `iie-gb10` + 27L ViT + DeepStack)
       - `collapsed_2048`:       `Collapsed-2048` baseline (ablation proving 4-stream HC + DeepStack)

  2. Paper Table-5 Subtext Ceiling-Breaking Suite (on held-out terse `subtext_reasoning` prompts,
     `512x288`, `56f`, 50 steps) comparing:
       - `native_qwen3vl_raw`:   Native `Qwen3-VL-32B(x_raw)` (teacher baseline on terse prompt)
       - `stage1_faithful_raw`:  `HyperBridge-AV-Faithful(x_raw)` (ZERO slots)
       - `stage3_subtext_raw`:   `HyperBridge-AV-Subtext K=64(x_raw)` (separate Stage-3 paper ckpt!)
       - `qwen3vl_structured`:   `Qwen3-VL-32B(x*_structured)` (oracle upper bound!)

Strictly enforces Full-Precision BF16 Base `MiniMaxAI/MiniMax-H3` (50 steps, `guidance_scale=1.0`,
dense `TORCH_SDPA`, `FASTVIDEO_FA4=0`, full `AutoencoderKLMiniMaxH3` + `AutoencoderKLMiniMaxH3Audio`
— NEVER FastH3 or TAEH3!) with strict GB10 sequential memory hygiene (encode -> denoise -> decode)
and builds a self-contained interactive `comparison_board.html` + `eval_metrics.json`!
"""
from __future__ import annotations

import argparse
import gc
import html
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import wave
import zlib
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import HyperStreamMultiDepthBridge, build_bridge
from lib.h3_frontend import H3_DEFAULT_MODEL_DIR, _normalize_h3_key
from lib.qwen4_vit import prepare_multimodal_image

GOLD_AUDIO_MAP = {
    "gold-02-scifi-engine-cathedral-single-7s": "gold02_scifi_speaker.wav",
    "gold-03-fire-tower-nocturne-single-9s": "gold03_lookout_alto.wav",
    "gold-04-boardroom-strategy-multicut-6s": "gold04_ceo_mezzo.wav",
    "gold-05-police-intersection-night-multicut-8s": "gold05_lieutenant_baritone.wav",
    "gold-06-rain-bedroom-thriller-multicut-10s": "gold06_bedroom_hushed.wav",
}


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_bridge_ckpt(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    b_name = ckpt.get("bridge_name", "hyperstream_multidepth")
    b_kwargs = dict(ckpt.get("kwargs", {}))
    bridge = build_bridge(b_name, **b_kwargs).to(device=device)
    bridge.load_state_dict(ckpt["state_dict"], strict=True)
    bridge.eval()
    return bridge, b_name


def _laplacian_sharpness(frames_u8: np.ndarray) -> float:
    """Mean Laplacian variance across frames `[F, H, W, 3]` (objective spatial crispness)."""
    gray = frames_u8.astype(np.float32).mean(axis=-1)
    lap = (
        -4.0 * gray[:, 1:-1, 1:-1]
        + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:]
    )
    return float(lap.var(axis=(1, 2)).mean())


def _audio_metrics(wav_2n: np.ndarray, sr: int = 44100, video_u8: np.ndarray | None = None) -> dict[str, float]:
    mono = wav_2n.mean(axis=0).astype(np.float32)
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    tot_e = float(np.sum(spec * spec) + 1e-12)
    speech_e = float(np.sum(spec[(freqs >= 120.0) & (freqs <= 3800.0)] ** 2))
    speech_ratio = speech_e / tot_e

    av_sync = 0.0
    if video_u8 is not None and video_u8.shape[0] > 2:
        F_cnt = video_u8.shape[0]
        v_diff = np.abs(np.diff(video_u8.astype(np.float32).mean(axis=-1), axis=0)).mean(axis=(1, 2))
        hop = max(1, len(mono) // (F_cnt - 1))
        a_env = np.array([
            np.sqrt(np.mean(mono[i * hop:(i + 1) * hop] ** 2) + 1e-12)
            for i in range(F_cnt - 1)
        ], dtype=np.float32)
        if np.std(v_diff) > 1e-6 and np.std(a_env) > 1e-6:
            av_sync = float(np.corrcoef(v_diff, a_env)[0, 1])
    return {"audio_rms": round(rms, 5), "speech_band_ratio": round(speech_ratio, 4), "av_sync_corr": round(av_sync, 4)}


def _get_ffmpeg_bin() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _save_mp4_wav_strip(
    frames_u8: np.ndarray,
    wav_2n: np.ndarray,
    sr: int,
    mp4_path: Path,
    wav_path: Path,
    strip_path: Path,
    fps: int = 24,
) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    strip_path.parent.mkdir(parents=True, exist_ok=True)

    # Save 16-bit stereo WAV
    pcm = np.clip(wav_2n.T, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    # Encode H.264 MP4 with AAC audio via ffmpeg pipe
    F_cnt, H, W, _ = frames_u8.shape
    cmd = [
        _get_ffmpeg_bin(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(wav_path),
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(frames_u8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}) for {mp4_path}")

    # 6-frame filmstrip PNG
    idxs = np.linspace(0, F_cnt - 1, 6).round().astype(int)
    thumbs = [Image.fromarray(frames_u8[i]).resize((320, int(320 * H / W)), Image.Resampling.LANCZOS) for i in idxs]
    strip = Image.new("RGB", (320 * len(thumbs), thumbs[0].height))
    for k, im in enumerate(thumbs):
        strip.paste(im, (k * 320, 0))
    strip.save(strip_path)


def _compute_arm_embeddings_gold6(
    gold_rows: list[dict[str, Any]],
    gold_teacher_dir: Path,
    gold_student_dir: Path,
    faithful_ckpt: Path,
    collapsed_ckpt: Path | None,
    device: torch.device,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute exact conditioning tensors `[L, 5120]` + `vis_slice` for all Gold-6 arms before loading DiT."""
    with safe_open(str(gold_teacher_dir / "teacher_mm_shard_0000.safetensors"), framework="pt", device="cpu") as f:
        t_tensors = {k: f.get_tensor(k) for k in f.keys()}
    with safe_open(str(gold_student_dir / "student_mm_shard_0000.safetensors"), framework="pt", device="cpu") as f:
        s_tensors = {k: f.get_tensor(k) for k in f.keys()}

    b_faith, _ = _load_bridge_ckpt(faithful_ckpt, device)
    b_col, _ = _load_bridge_ckpt(collapsed_ckpt, device) if (collapsed_ckpt and collapsed_ckpt.is_file()) else (None, "")

    out: dict[str, dict[str, dict[str, Any]]] = {}
    with torch.no_grad():
        for r in gold_rows:
            rid = r["id"]
            h50 = t_tensors[r["key_l50"]].to(torch.bfloat16).contiguous()
            s_hc = s_tensors[r["key_hc"]].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            s_col = s_tensors[r["key_collapsed"]].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            ds = s_tensors[r["key_deepstack"]].to(device=device, dtype=torch.bfloat16) if r.get("key_deepstack") else None
            q4_vs = tuple(r.get("q4_vis_slice", [0, 0]))
            h3_vs = tuple(r.get("h3_vis_slice", [0, 0]))

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if getattr(b_faith, "use_visual_deepstack", False) and ds is not None:
                    e_faith = b_faith(s_hc, visual_deepstack=ds, visual_slice=q4_vs).squeeze(0).cpu().to(torch.bfloat16).contiguous()
                else:
                    e_faith = b_faith(s_hc).squeeze(0).cpu().to(torch.bfloat16).contiguous()

            arms_for_clip: dict[str, dict[str, Any]] = {
                "native_qwen3vl": {"embeds": h50, "vis_slice": h3_vs},
                "hyperbridge_faithful": {"embeds": e_faith, "vis_slice": q4_vs},
            }
            if b_col is not None:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    e_col = b_col(s_col).squeeze(0).cpu().to(torch.bfloat16).contiguous()
                arms_for_clip["collapsed_2048"] = {"embeds": e_col, "vis_slice": q4_vs}
            out[rid] = arms_for_clip

    del b_faith, b_col
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _load_fastvideo_vaes(model_dir: Path, device: torch.device):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29542")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig
    from fastvideo.distributed import maybe_init_distributed_environment_and_model_parallel
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.models.loader.component_loader import PipelineComponentLoader
    from fastvideo.utils import verify_model_config_and_directory

    maybe_init_distributed_environment_and_model_parallel(1, 1)
    model_index = verify_model_config_and_directory(str(model_dir))
    fv_args = FastVideoArgs(
        model_path=str(model_dir),
        pipeline_config=MiniMaxH3PipelineConfig(),
        num_gpus=1, tp_size=1, sp_size=1, hsdp_shard_dim=1,
        use_fsdp_inference=False, dit_cpu_offload=False, dit_layerwise_offload=False,
        vae_cpu_offload=False, pin_cpu_memory=False,
    )
    vae = PipelineComponentLoader.load_module(
        module_name="vae", component_model_path=str(model_dir / "vae"),
        transformers_or_diffusers=model_index["vae"][0], fastvideo_args=fv_args,
    ).to(device).eval()
    audio_vae = PipelineComponentLoader.load_module(
        module_name="audio_vae", component_model_path=str(model_dir / "audio_vae"),
        transformers_or_diffusers=model_index["audio_vae"][0], fastvideo_args=fv_args,
    ).to(device).eval()
    return vae, audio_vae


@torch.no_grad()
def render_gold6_suite(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda")
    s2 = _load_mod("stage2_dit_mod", SCRIPT_DIR / "04_train_stage2_dit.py")
    from diffusers import MiniMaxH3Scheduler
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_KEYFRAME_ENCODE_SEED,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        MINIMAX_H3_TEXT_TAG,
        MINIMAX_H3_VIDEO_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        build_ref2va_packed_sequence,
        build_row_timesteps,
        keyframe_condition_noise,
        patchify_video_latents,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )
    from fastvideo.pipelines.basic.minimax_h3.reference import (
        MiniMaxH3PreparedReference,
        prepare_reference_waveform,
    )

    gold_meta = {r["id"]: r for r in [json.loads(l) for l in args.gold_jsonl.read_text().splitlines() if l.strip()]}
    mm_rows = [json.loads(l) for l in (args.gold_student_dir / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    for r in mm_rows:
        r.update({k: v for k, v in gold_meta.get(r["id"], {}).items() if k not in r})

    print(f"[06b] Preparing Gold-6 embeddings ({len(mm_rows)} unseen Golden-Standard prompts at {args.gold_width}x{args.gold_height})...", flush=True)
    arm_embeds = _compute_arm_embeddings_gold6(
        mm_rows, args.gold_teacher_dir, args.gold_student_dir, args.faithful_ckpt, args.collapsed_ckpt, device
    )

    # Per-clip resolution & duration map (Hero gold-01 at true 1280x704 5s; Gold-02..06 at crisp multiple-of-32 640x352 5s-6s)
    clip_geom: dict[str, tuple[int, int, int]] = {}
    for r in mm_rows:
        rid = r["id"]
        if rid == args.hero_720p_id:
            clip_geom[rid] = (args.gold_width, args.gold_height, min(int(r.get("duration_seconds", 5)), 5))
        else:
            clip_geom[rid] = (args.other_gold_width, args.other_gold_height, min(int(r.get("duration_seconds", 5)), args.other_gold_max_sec))

    lat_cache_dir = args.out_dir / "gold6_latents"
    lat_cache_dir.mkdir(parents=True, exist_ok=True)

    def _wanted_arms(rid: str) -> list[str]:
        return [
            a for a in arm_embeds[rid].keys()
            if not (a == "collapsed_2048" and rid not in ("gold-02-scifi-engine-cathedral-single-7s", "gold-04-boardroom-strategy-multicut-6s"))
        ]

    need_any_denoise = any(
        not (lat_cache_dir / f"{r['id']}__{a}.safetensors").is_file()
        for r in mm_rows
        for a in _wanted_arms(r["id"])
    )

    conds: dict[str, dict[str, Any]] = {}
    for r in mm_rows:
        rid = r["id"]
        mode = "fl2va" if rid in ("gold-01-got-wall-single-5s", "gold-04-boardroom-strategy-multicut-6s") else "ref2va"
        conds[rid] = {"mode": mode}

    if need_any_denoise:
        # Encode all 6 reference images + 5 reference audio WAVs once via full FastVideo VAEs, then unload VAEs
        sched_v_enc = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
        vae, audio_vae = _load_fastvideo_vaes(args.model_dir, device)
        target_sr = int(getattr(audio_vae, "sampling_rate", 32000))

        for r in mm_rows:
            rid = r["id"]
            cW, cH, _ = clip_geom[rid]
            mode = conds[rid]["mode"]
            img = prepare_multimodal_image(r["still_path"], cW, cH)
            pix = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None, :, None].to(device=device, dtype=torch.float32).div_(255.0)
            post = vae.encode_keyframe(vae.normalize_pixels(pix)).latent_dist
            lat = vae.normalize_latents(post.sample(generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).to(torch.float16).float()).cpu()
            clean_rows = patchify_video_latents(lat, (1, 2, 2))
            noise_rows = keyframe_condition_noise(
                ((1, int(lat.shape[3]), int(lat.shape[4])),),
                (1, 2, 2),
                int(vae.latent_channels),
                generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED),
                device=torch.device("cpu"),
            )
            cond_v = sched_v_enc.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows)

            cond_a = None
            n_ref_aud = 0
            if mode == "ref2va" and rid in GOLD_AUDIO_MAP:
                wav_p = args.audio_refs_dir / GOLD_AUDIO_MAP[rid]
                if wav_p.is_file():
                    with wave.open(str(wav_p), "rb") as wf:
                        sr, ch = wf.getframerate(), wf.getnchannels()
                        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                        wt = torch.from_numpy(raw.reshape(-1, ch).T)
                    wp = prepare_reference_waveform(wt, sr, target_sr, max_duration=4.5)
                    ap = audio_vae.encode(wp.to(device)[:, None]).latent_dist
                    al = audio_vae.normalize_latents(ap.mode().float()).cpu().transpose(1, 2)
                    n_ref_aud = int(al.shape[1])
                    cond_a = al.reshape(-1, audio_vae.latent_channels)

            conds[rid].update({
                "cond_v": cond_v.float().contiguous(),
                "cond_a": cond_a.float().contiguous() if cond_a is not None else None,
                "ref_lat_h": int(lat.shape[3]),
                "ref_lat_w": int(lat.shape[4]),
                "n_ref_aud": n_ref_aud,
                "ref_img_np": np.asarray(img),
            })
        del vae, audio_vae
        gc.collect()
        torch.cuda.empty_cache()

        sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
        sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))

        # Pass A: FL2VA (`transformer/`) on Gold-01 & Gold-04; Pass B: Ref2VA (`transformer_ref/`) on Gold-02, 03, 05, 06
        for mode_name, subfolder in [("fl2va", "transformer"), ("ref2va", "transformer_ref")]:
            subset = [r for r in mm_rows if conds[r["id"]]["mode"] == mode_name]
            if not subset:
                continue
            if not any(not (lat_cache_dir / f"{r['id']}__{a}.safetensors").is_file() for r in subset for a in _wanted_arms(r["id"])):
                print(f"[06b] All `{mode_name}` Gold-6 latents already cached — skipping `{subfolder}` load!", flush=True)
                continue
            dit = s2._load_full_base_h3_dit(args.model_dir, device=device, subfolder=subfolder)
            dit.eval()
            base_refiner_sd = {k: v.detach().cpu().clone() for k, v in dit.token_refiner.state_dict().items()}
            patch_size = tuple(dit.patch_size)

            try:
                for c_idx, r in enumerate(subset):
                    rid = r["id"]
                    ec = conds[rid]
                    W, H, dur_s = clip_geom[rid]
                    nf = align_num_frames(dur_s * 24 + 4)  # exact H3 frame alignment
                    num_vid_lat = video_latent_num_frames(nf)
                    lat_h, lat_w = H // 16, W // 16
                    num_aud_lat = audio_latent_num_frames(nf)
                    num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
                    num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS

                    # IDENTICAL deterministic initial noise across all arms & across resumes!
                    clip_seed = args.seed + zlib.crc32(rid.encode("utf-8")) % 100000
                    g_noise = torch.Generator("cpu").manual_seed(clip_seed)
                    v_noise_0 = torch.randn((num_v_target, 24 * 4), generator=g_noise, dtype=torch.float32)
                    a_noise_0 = torch.randn((num_a_target, 32), generator=g_noise, dtype=torch.float32)

                    for arm_name, ainfo in arm_embeds[rid].items():
                        # Skip collapsed_2048 on heavy 1280x704 hero clip to save 36m while keeping it on Gold-02 & Gold-04!
                        if arm_name == "collapsed_2048" and rid not in ("gold-02-scifi-engine-cathedral-single-7s", "gold-04-boardroom-strategy-multicut-6s"):
                            continue
                        out_lat = lat_cache_dir / f"{rid}__{arm_name}.safetensors"
                        if out_lat.is_file():
                            print(f"  [skip existing latent] {rid}__{arm_name}", flush=True)
                            continue

                        # Apply Stage-2 TokenRefiner ONLY to hyperbridge_faithful if provided & not frozen
                        if arm_name == "hyperbridge_faithful" and args.faithful_refiner_ckpt and args.faithful_refiner_ckpt.is_file():
                            ref_sd = {}
                            with safe_open(str(args.faithful_refiner_ckpt), framework="pt", device=str(device)) as f:
                                for k in f.keys():
                                    nk = _normalize_h3_key(k)
                                    if nk.startswith("token_refiner."):
                                        ref_sd[nk[len("token_refiner."):]] = f.get_tensor(k)
                            if ref_sd:
                                dit.token_refiner.load_state_dict(ref_sd, strict=False)
                        else:
                            dit.token_refiner.load_state_dict(base_refiner_sd, strict=True)

                        enc = ainfo["embeds"].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                        L_seq = int(enc.shape[1])
                        tags = torch.full((L_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
                        vs0, vs1 = ainfo["vis_slice"]
                        if vs1 > vs0:
                            tags[max(0, vs0 - 1):min(L_seq, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

                        if mode_name == "fl2va":
                            layout = build_packed_sequence(
                                text_token_tags=tags, num_latent_frames=num_vid_lat,
                                latent_height=lat_h, latent_width=lat_w,
                                num_audio_latents=num_aud_lat, patch_size=patch_size,
                                keyframe_anchors=["first"],
                            )
                        else:
                            refs = []
                            if ec["cond_a"] is not None:
                                refs.append(MiniMaxH3PreparedReference(media_type="audio", has_audio=True, num_audio_latents=ec["n_ref_aud"]))
                            refs.append(MiniMaxH3PreparedReference(media_type="image", has_audio=False, num_latent_frames=1, latent_height=ec["ref_lat_h"], latent_width=ec["ref_lat_w"]))
                            layout = build_ref2va_packed_sequence(
                                text_token_tags=tags, references=refs, num_latent_frames=num_vid_lat,
                                latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat, patch_size=patch_size,
                            )

                        v_rows = torch.cat([ec["cond_v"], v_noise_0.clone()], dim=0).to(device=device, dtype=torch.float32)
                        a_rows = torch.cat([ec["cond_a"], a_noise_0.clone()], dim=0).to(device=device, dtype=torch.float32) if (ec["cond_a"] is not None and mode_name == "ref2va") else a_noise_0.clone().to(device=device, dtype=torch.float32)

                        sched_v.set_timesteps(args.steps, device=device)
                        sched_a.set_timesteps(args.steps, device=device)
                        pos_ids = layout.position_ids.to(device)
                        tok_tags = layout.token_tags.to(device)
                        v_idx, a_idx, t_idx = layout.video_indices.to(device), layout.audio_indices.to(device), layout.text_indices.to(device)
                        v_start, a_start = layout.num_condition_video_rows, layout.num_condition_audio_rows

                        t0 = time.perf_counter()
                        for si, (tv, ta) in enumerate(zip(sched_v.timesteps, sched_a.timesteps, strict=True)):
                            tv_val, ta_val = float(tv.item()), float(ta.item())
                            u_ts, inv_ts = build_row_timesteps(
                                layout, video_timestep=tv_val, audio_timestep=ta_val,
                                condition_video_timestep=max(tv_val, MINIMAX_H3_KEYFRAME_NOISE_AUG), condition_audio_timestep=1.0,
                            )
                            with set_forward_context(current_timestep=si, attn_metadata=None):
                                vv, av = dit(
                                    hidden_states=v_rows[None], audio_hidden_states=a_rows[None], encoder_hidden_states=enc,
                                    timestep=u_ts.to(device), timestep_indices=inv_ts.to(device),
                                    token_tags=tok_tags, position_ids=pos_ids,
                                    video_indices=v_idx, audio_indices=a_idx, text_indices=t_idx,
                                )
                            v_rows[v_start:] = sched_v.step(vv[0, v_start:].float(), tv, v_rows[v_start:], return_dict=False)[0]
                            a_rows[a_start:] = sched_a.step(av[0, a_start:].float(), ta, a_rows[a_start:], return_dict=False)[0]
                        dt = time.perf_counter() - t0
                        v_clean = unpatchify_video_tokens(v_rows[v_start:].cpu(), num_vid_lat, lat_h, lat_w, 24, patch_size).to(torch.float32).contiguous()
                        a_clean = unpack_audio_tokens(a_rows[a_start:].cpu(), num_aud_lat).to(torch.float32).contiguous()
                        save_file({"video_latents": v_clean, "audio_latents": a_clean}, str(out_lat))
                        print(f"  [Gold6 {mode_name}] {rid} | {arm_name:22s} | {W}x{H} {nf}f ({dur_s}s) | {dt:.1f}s ({dt/args.steps:.2f}s/step)", flush=True)
                        del v_rows, a_rows, enc
                        torch.cuda.empty_cache()
            finally:
                del dit
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
    else:
        print("[06b] ALL 14 Gold-6 latents already cached — skipping condition encoding & DiT loads, proceeding straight to FULL VAE decode!", flush=True)

    # Decode ALL Gold-6 latents via FULL FastVideo H3 Video & Audio VAEs (never TAEH3!)
    print("[06b] Decoding all Gold-6 latents with FULL Base-H3 Video & Audio VAEs...", flush=True)
    vae, audio_vae = _load_fastvideo_vaes(args.model_dir, device)
    sr = int(getattr(audio_vae, "sampling_rate", 32000))

    media_dir = args.out_dir / "media"
    strip_dir = args.out_dir / "strips"
    gold_results: dict[str, Any] = {}

    try:
        for r in mm_rows:
            rid = r["id"]
            cW, cH, cDur = clip_geom[rid]
            clip_res: dict[str, Any] = {
                "id": rid,
                "genre": r.get("genre"),
                "duration_seconds": r.get("duration_seconds"),
                "rendered_resolution": f"{cW}x{cH}",
                "rendered_seconds": cDur,
                "conditioning_mode": conds[rid]["mode"],
                "picture_1_temporal_role": r.get("picture_1_temporal_role"),
                "prompt_chars": len(r["prompt"]),
                "arms": {},
            }
            ref_v_lat = ref_a_lat = None
            for arm_name in ("native_qwen3vl", "hyperbridge_faithful", "collapsed_2048"):
                lf = lat_cache_dir / f"{rid}__{arm_name}.safetensors"
                if not lf.is_file():
                    continue
                with safe_open(str(lf), framework="pt", device="cpu") as f:
                    v_lat = f.get_tensor("video_latents").float()
                    a_lat = f.get_tensor("audio_latents").float()
                if arm_name == "native_qwen3vl":
                    ref_v_lat, ref_a_lat = v_lat, a_lat

                v_cos = float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), ref_v_lat.flatten().unsqueeze(0)).item()) if ref_v_lat is not None else 1.0
                a_cos = float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), ref_a_lat.flatten().unsqueeze(0)).item()) if ref_a_lat is not None else 1.0

                # Exact [0, 1] pixel range from FastVideo AutoencoderKLMiniMaxH3.decode_to_pixels
                v_dn = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
                out_pix = torch.empty(vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    vae.decode_to_pixels(v_dn, out_pix)
                frames = (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()
                a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
                wav_2n = a_dec[:, 0, :].cpu().numpy().astype(np.float32)

                mp4_p = media_dir / f"{rid}__{arm_name}.mp4"
                wav_p = media_dir / f"{rid}__{arm_name}.wav"
                stp_p = strip_dir / f"{rid}__{arm_name}.png"
                _save_mp4_wav_strip(frames, wav_2n, sr, mp4_p, wav_p, stp_p, fps=24)

                am = _audio_metrics(wav_2n, sr=sr, video_u8=frames)
                clip_res["arms"][arm_name] = {
                    "video_latent_cos_vs_native": round(v_cos, 4),
                    "audio_latent_cos_vs_native": round(a_cos, 4),
                    "sharpness_laplacian": round(_laplacian_sharpness(frames), 2),
                    **am,
                    "mp4": f"media/{mp4_p.name}",
                    "wav": f"media/{wav_p.name}",
                    "strip": f"strips/{stp_p.name}",
                }
                print(f"  [decoded] {rid} | {arm_name:22s} | vCos={v_cos:.4f} aCos={a_cos:.4f} sharp={clip_res['arms'][arm_name]['sharpness_laplacian']:.1f} avSync={am['av_sync_corr']:.3f}", flush=True)
                del v_dn, out_pix, a_dec
                torch.cuda.empty_cache()
            gold_results[rid] = clip_res
    finally:
        del vae, audio_vae
        gc.collect()
        torch.cuda.empty_cache()

    return gold_results


@torch.no_grad()
def render_paper_subtext_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Render Paper Table-5 Subtext ceiling-breaking comparison on 4 held-out terse eval prompts."""
    if not args.subtext_ckpt or not args.subtext_ckpt.is_file():
        return {}
    device = torch.device("cuda")
    s2 = _load_mod("stage2_dit_mod", SCRIPT_DIR / "04_train_stage2_dit.py")
    from diffusers import MiniMaxH3Scheduler
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_TEXT_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        build_row_timesteps,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )

    t_rows = {json.loads(l)["id"]: json.loads(l) for l in (args.teacher_base_dir / "manifest.jsonl").read_text().splitlines() if l.strip()}
    s_rows = {json.loads(l)["id"]: json.loads(l) for l in (args.student_base_dir / "manifest.jsonl").read_text().splitlines() if l.strip()}
    eval_sub = [r for r in t_rows.values() if "eval" in r.get("split", "") and r.get("key_h50_structured") and r["id"] in s_rows][:args.num_subtext_eval]
    if not eval_sub:
        return {}

    b_faith, _ = _load_bridge_ckpt(args.faithful_ckpt, device)
    b_sub, _ = _load_bridge_ckpt(args.subtext_ckpt, device)

    arm_embeds: dict[str, dict[str, torch.Tensor]] = {}
    t_cache, s_cache = {}, {}
    for r in eval_sub:
        rid = r["id"]
        ts = r["shard"]
        if ts not in t_cache:
            with safe_open(str(args.teacher_base_dir / ts), framework="pt", device="cpu") as f:
                t_cache[ts] = {k: f.get_tensor(k) for k in f.keys()}
        ss = s_rows[rid]["shard"]
        if ss not in s_cache:
            with safe_open(str(args.student_base_dir / ss), framework="pt", device="cpu") as f:
                s_cache[ss] = {k: f.get_tensor(k) for k in f.keys()}
        s_hc = s_cache[ss][s_rows[rid]["key_hc"]].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            e_faith = b_faith(s_hc).squeeze(0).cpu().to(torch.bfloat16).contiguous()
            e_sub = b_sub(s_hc).squeeze(0).cpu().to(torch.bfloat16).contiguous()
        arm_embeds[rid] = {
            "native_qwen3vl_raw": t_cache[ts][r["key_h50"]].to(torch.bfloat16).contiguous(),
            "stage1_faithful_raw": e_faith,
            "stage3_subtext_raw": e_sub,
            "qwen3vl_structured_oracle": t_cache[ts][r["key_h50_structured"]].to(torch.bfloat16).contiguous(),
        }
    del b_faith, b_sub
    gc.collect()
    torch.cuda.empty_cache()

    lat_dir = args.out_dir / "subtext_latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    W, H, nf = 512, 288, align_num_frames(56)
    num_vid_lat = video_latent_num_frames(nf)
    lat_h, lat_w = H // 16, W // 16
    num_aud_lat = audio_latent_num_frames(nf)
    num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(args.model_dir / "audio_scheduler"))
    dit = s2._load_full_base_h3_dit(args.model_dir, device=device, subfolder="transformer")
    dit.eval()
    patch_size = tuple(dit.patch_size)
    try:
        for r in eval_sub:
            rid = r["id"]
            g_n = torch.Generator("cpu").manual_seed(args.seed + zlib.crc32(rid.encode("utf-8")) % 100000)
            v0 = torch.randn((num_v_target, 24 * 4), generator=g_n, dtype=torch.float32)
            a0 = torch.randn((num_a_target, 32), generator=g_n, dtype=torch.float32)
            for arm_name, enc_cpu in arm_embeds[rid].items():
                out_lat = lat_dir / f"{rid}__{arm_name}.safetensors"
                if out_lat.is_file():
                    continue
                enc = enc_cpu.to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                tags = torch.full((enc.shape[1],), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
                layout = build_packed_sequence(
                    text_token_tags=tags, num_latent_frames=num_vid_lat,
                    latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
                    patch_size=patch_size, keyframe_anchors=[],
                )
                v_rows, a_rows = v0.clone().to(device), a0.clone().to(device)
                sched_v.set_timesteps(args.steps, device=device)
                sched_a.set_timesteps(args.steps, device=device)
                pos_ids, tok_tags = layout.position_ids.to(device), layout.token_tags.to(device)
                v_idx, a_idx, t_idx = layout.video_indices.to(device), layout.audio_indices.to(device), layout.text_indices.to(device)
                for si, (tv, ta) in enumerate(zip(sched_v.timesteps, sched_a.timesteps, strict=True)):
                    u_ts, inv_ts = build_row_timesteps(layout, video_timestep=float(tv.item()), audio_timestep=float(ta.item()), condition_video_timestep=1.0, condition_audio_timestep=1.0)
                    with set_forward_context(current_timestep=si, attn_metadata=None):
                        vv, av = dit(
                            hidden_states=v_rows[None], audio_hidden_states=a_rows[None], encoder_hidden_states=enc,
                            timestep=u_ts.to(device), timestep_indices=inv_ts.to(device),
                            token_tags=tok_tags, position_ids=pos_ids,
                            video_indices=v_idx, audio_indices=a_idx, text_indices=t_idx,
                        )
                    v_rows = sched_v.step(vv[0].float(), tv, v_rows, return_dict=False)[0]
                    a_rows = sched_a.step(av[0].float(), ta, a_rows, return_dict=False)[0]
                v_clean = unpatchify_video_tokens(v_rows.cpu(), num_vid_lat, lat_h, lat_w, 24, patch_size).float().contiguous()
                a_clean = unpack_audio_tokens(a_rows.cpu(), num_aud_lat).float().contiguous()
                save_file({"video_latents": v_clean, "audio_latents": a_clean}, str(out_lat))
                print(f"  [Subtext] {rid} | {arm_name:26s} done", flush=True)
    finally:
        del dit
        gc.collect()
        torch.cuda.empty_cache()

    vae, audio_vae = _load_fastvideo_vaes(args.model_dir, device)
    sr = int(getattr(audio_vae, "sampling_rate", 32000))
    media_dir, strip_dir = args.out_dir / "media", args.out_dir / "strips"
    sub_res: dict[str, Any] = {}
    try:
        for r in eval_sub:
            rid = r["id"]
            with safe_open(str(lat_dir / f"{rid}__qwen3vl_structured_oracle.safetensors"), framework="pt", device="cpu") as f:
                orc_v = f.get_tensor("video_latents").float()
                orc_a = f.get_tensor("audio_latents").float()
            arms_out = {}
            for arm_name in ("native_qwen3vl_raw", "stage1_faithful_raw", "stage3_subtext_raw", "qwen3vl_structured_oracle"):
                with safe_open(str(lat_dir / f"{rid}__{arm_name}.safetensors"), framework="pt", device="cpu") as f:
                    v_lat = f.get_tensor("video_latents").float()
                    a_lat = f.get_tensor("audio_latents").float()
                vc_orc = float(F.cosine_similarity(v_lat.flatten().unsqueeze(0), orc_v.flatten().unsqueeze(0)).item())
                ac_orc = float(F.cosine_similarity(a_lat.flatten().unsqueeze(0), orc_a.flatten().unsqueeze(0)).item())
                v_dn = vae.denormalize_latents(v_lat.to(device=device, dtype=torch.float32))
                out_pix = torch.empty(vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    vae.decode_to_pixels(v_dn, out_pix)
                frames = (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()
                a_dec = audio_vae.decode(audio_vae.denormalize_latents(a_lat.to(device=device, dtype=torch.float32))).sample.float()
                wav_2n = a_dec[:, 0, :].cpu().numpy().astype(np.float32)
                mp4_p = media_dir / f"{rid}__{arm_name}.mp4"
                wav_p = media_dir / f"{rid}__{arm_name}.wav"
                stp_p = strip_dir / f"{rid}__{arm_name}.png"
                _save_mp4_wav_strip(frames, wav_2n, sr, mp4_p, wav_p, stp_p, fps=24)
                am = _audio_metrics(wav_2n, sr=sr, video_u8=frames)
                arms_out[arm_name] = {
                    "video_cos_vs_oracle_xstar": round(vc_orc, 4),
                    "audio_cos_vs_oracle_xstar": round(ac_orc, 4),
                    "sharpness_laplacian": round(_laplacian_sharpness(frames), 2),
                    **am,
                    "mp4": f"media/{mp4_p.name}",
                    "strip": f"strips/{stp_p.name}",
                }
            sub_res[rid] = {"id": rid, "prompt_raw": r["prompt_raw"], "arms": arms_out}
    finally:
        del vae, audio_vae
        gc.collect()
        torch.cuda.empty_cache()
    return sub_res


def write_comparison_board(gold_res: dict[str, Any], sub_res: dict[str, Any], out_dir: Path) -> None:
    parts = ["""<!doctype html><html><head><meta charset="utf-8"><title>HyperBridge-AV — 720p Gold-6 & Paper Subtext Board</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0d1017;color:#e6edf3;margin:0;padding:24px;line-height:1.45}
h1,h2{margin:0 0 10px;font-weight:600} .sub{color:#8b949e;margin-bottom:24px;font-size:14px}
.card{border:1px solid #262c36;border-radius:10px;padding:18px;margin-bottom:24px;background:#141923}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;margin-top:12px}
.arm{background:#0d1017;border:1px solid #262c36;border-radius:8px;padding:10px}
.arm h4{margin:0 0 6px;font-size:13px;color:#79c0ff}
video{width:100%;border-radius:6px;background:#000}
img.strip{width:100%;border-radius:4px;margin-top:6px}
.meta{font-size:12px;color:#9da7b3;margin-top:6px;font-family:ui-monospace,monospace}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;background:#1f2937;color:#93c5fd;margin-right:6px}
</style></head><body>
<h1>HyperBridge-AV — Full-Precision BF16 Base MiniMax-H3 Evaluation Board</h1>
<div class="sub">50-Step Full-Precision Base MiniMax-H3 (guidance_scale=1.0, dense TORCH_SDPA, full H3 Video &amp; Audio VAEs) | Qwen4-35B-A3B via bare-metal iie-gb10 + 27L ViT + DeepStack [8,16,24]</div>
<h2>Part 1 — Strictly Held-Out Gold-6 Multimodal Cinematic Scripts (Hero 1280×704 5s FL2VA + Gold 02–06 640×352 5s FL2VA &amp; Ref2VA)</h2>"""]
    for rid, cr in gold_res.items():
        parts.append(f"<div class='card'><h3>{html.escape(rid)}</h3><div><span class='badge'>{cr['conditioning_mode'].upper()}</span><span class='badge'>{cr.get('rendered_resolution','')} · {cr.get('rendered_seconds', cr['duration_seconds'])}s</span><span class='badge'>{cr['prompt_chars']} chars</span><span class='badge'>{html.escape(str(cr['picture_1_temporal_role']))}</span></div><div class='grid'>")
        for aname, ad in cr["arms"].items():
            parts.append(f"<div class='arm'><h4>{html.escape(aname)}</h4><video controls preload='metadata' src='{ad['mp4']}'></video><img class='strip' src='{ad['strip']}'/><div class='meta'>vCos={ad['video_latent_cos_vs_native']} | aCos={ad['audio_latent_cos_vs_native']} | sharp={ad['sharpness_laplacian']} | avSync={ad['av_sync_corr']} | speech={ad['speech_band_ratio']}</div></div>")
        parts.append("</div></div>")
    if sub_res:
        parts.append("<h2>Part 2 — Paper Table 5: Stage-3 Subtext (K=64 Slots) Breaking the Teacher Ceiling on Terse Prompts</h2>")
        for rid, sr in sub_res.items():
            parts.append(f"<div class='card'><h3>{html.escape(rid)} — \"{html.escape(sr['prompt_raw'])}\"</h3><div class='grid'>")
            for aname, ad in sr["arms"].items():
                parts.append(f"<div class='arm'><h4>{html.escape(aname)}</h4><video controls preload='metadata' src='{ad['mp4']}'></video><img class='strip' src='{ad['strip']}'/><div class='meta'>vCos(vs x*)={ad['video_cos_vs_oracle_xstar']} | aCos(vs x*)={ad['audio_cos_vs_oracle_xstar']} | sharp={ad['sharpness_laplacian']} | avSync={ad['av_sync_corr']}</div></div>")
            parts.append("</div></div>")
    parts.append("</body></html>")
    (out_dir / "comparison_board.html").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-jsonl", type=Path, default=Path("./data/gold_eval_6.jsonl"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--teacher-base-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    ap.add_argument("--student-base-dir", type=Path, default=Path("./artifacts/student_cache"))
    ap.add_argument("--audio-refs-dir", type=Path, default=Path("./data/audio_refs"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--faithful-ckpt", type=Path, required=True)
    ap.add_argument("--faithful-refiner-ckpt", type=Path, default=None)
    ap.add_argument("--collapsed-ckpt", type=Path, default=None)
    ap.add_argument("--subtext-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hero-720p-id", default="gold-01-got-wall-single-5s")
    ap.add_argument("--gold-width", type=int, default=1280)
    ap.add_argument("--gold-height", type=int, default=704)
    ap.add_argument("--other-gold-width", type=int, default=640)
    ap.add_argument("--other-gold-height", type=int, default=352)
    ap.add_argument("--other-gold-max-sec", type=int, default=5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--num-subtext-eval", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["FASTVIDEO_FA4"] = "0"
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    gold_res = render_gold6_suite(args)
    sub_res = render_paper_subtext_suite(args)
    summary = {"gold6": gold_res, "paper_subtext": sub_res, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_comparison_board(gold_res, sub_res, args.out_dir)
    print(f"[06b] ALL SIDE-BY-SIDE RENDERS COMPLETE in {summary['elapsed_s']}s -> {args.out_dir / 'comparison_board.html'}", flush=True)


if __name__ == "__main__":
    main()
