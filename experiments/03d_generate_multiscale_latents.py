#!/usr/bin/env python3
"""03d_generate_multiscale_latents.py — Mixed Multi-Scale (480p + 720p) Multimodal FL2VA + Ref2VA
Teacher Latent Generator on Full-Precision BF16 Base MiniMax-H3.

Synthesizes clean 50-step Base-H3 teacher latents across our diverse 20-aesthetic net-new
long-form multimodal corpus:
  - 18 diverse clips at 832x480 5s (124f) for broad genre, multi-cut, FL2VA+Ref2VA, & dialogue coverage
  -  8 diverse clips at 1280x720 5s (124f) for sharp high-resolution cross-attention detail scale

Strictly sequential 3-stage GB10 memory discipline (peak unified RAM <= 66 GiB):
  Stage 0: Encode all 26 `<Picture 1>` images via `AutoencoderKLMiniMaxH3` + optional `<Audio 1>`
           reference WAVs via `AutoencoderKLMiniMaxH3Audio` -> unload VAEs completely!
  Stage 1: Load BF16 Base H3 `transformer/` (FL2VA) -> denoise all FL2VA clips -> unload completely!
  Stage 2: Load BF16 Base H3 `transformer_ref/` (Ref2VA) -> denoise all Ref2VA clips -> unload!

100% resumable: skips any `{id}.safetensors` already written, and enforces `--max-wall-minutes` cleanly!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from lib.qwen4_vit import prepare_multimodal_image


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _select_multiscale_plan(
    manifest_rows: list[dict[str, Any]],
    num_480p: int = 18,
    num_720p: int = 8,
    audio_refs: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Select maximally diverse clips across all 20 worlds, balancing FL2VA & Ref2VA + Dialogue & Foley."""
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in manifest_rows:
        by_world[r.get("genre") or r.get("world") or "world"].append(r)
    worlds = sorted(by_world.keys())

    # Round-robin across worlds, alternating Frame-0 (FL2VA) and Non-Frame-0 (Ref2VA)
    plan: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def pick_one(w: str, want_ref2va: bool) -> dict[str, Any] | None:
        pool = by_world[w]
        for cand in pool:
            if cand["id"] in used_ids:
                continue
            is_ref = cand.get("picture_1_temporal_role", "") != "frame_0_start_lock"
            if is_ref == want_ref2va:
                used_ids.add(cand["id"])
                return cand
        for cand in pool:
            if cand["id"] not in used_ids:
                used_ids.add(cand["id"])
                return cand
        return None

    # 8 high-detail 720p clips spread evenly across 8 very distinct aesthetics (4 FL2VA + 4 Ref2VA)
    step720 = max(1, len(worlds) // max(1, num_720p))
    w720 = [worlds[(i * step720) % len(worlds)] for i in range(num_720p)]
    for i, w in enumerate(w720):
        want_ref = (i % 2 == 1)
        row = pick_one(w, want_ref)
        if row is not None:
            plan.append({
                **row,
                "target_width": 1280,
                "target_height": 704,  # Exact H3 multiple-of-32 720p canvas (44x80 latents, divisible by patch (1,2,2)!)
                "target_frames": 124,  # 5s @ 24fps (exact H3 chunk multiple: 1 + 123 -> 31+1 latents)
                "pipeline_mode": "ref2va" if want_ref else "fl2va",
                "tier": "720p_5s",
            })

    # 18 broad-diversity 480p clips covering ALL remaining worlds + extra Ref2VA/multi-cut diversity
    for i in range(num_480p):
        w = worlds[i % len(worlds)]
        want_ref = (i % 9 < 5)  # 10 Ref2VA + 8 FL2VA
        row = pick_one(w, want_ref)
        if row is not None:
            plan.append({
                **row,
                "target_width": 832,
                "target_height": 480,
                "target_frames": 124,
                "pipeline_mode": "ref2va" if want_ref else "fl2va",
                "tier": "480p_5s",
            })

    # Attach real 44.1kHz stereo reference audio WAVs to Ref2VA dialogue clips
    wavs = sorted(audio_refs or [])
    for idx, item in enumerate(plan):
        if item["pipeline_mode"] == "ref2va" and item.get("has_audio") and wavs:
            item["audio_ref_path"] = str(wavs[idx % len(wavs)])
        else:
            item["audio_ref_path"] = None

    return plan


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


def _encode_all_conditions(
    plan: list[dict[str, Any]],
    model_dir: Path,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Encode all reference images & audio WAVs once via full FastVideo H3 VAEs, then free VAEs completely."""
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_KEYFRAME_ENCODE_SEED,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        keyframe_condition_noise,
        patchify_video_latents,
    )
    from fastvideo.pipelines.basic.minimax_h3.reference import prepare_reference_waveform

    print(f"[03d] Stage 0: Encoding {len(plan)} reference images + audio refs via full H3 VAEs...", flush=True)
    from diffusers import MiniMaxH3Scheduler
    sched_v = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "scheduler"))
    vae, audio_vae = _load_fastvideo_vaes(model_dir, device)
    target_sr = int(getattr(audio_vae, "sampling_rate", 32000))

    encoded: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for item in plan:
            rid = item["id"]
            W, H = item["target_width"], item["target_height"]
            img = prepare_multimodal_image(item["still_path"], W, H)
            pix = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None, :, None]
            pix = pix.to(device=device, dtype=torch.float32).div_(255.0)
            post = vae.encode_keyframe(vae.normalize_pixels(pix)).latent_dist
            gen = torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)
            lat = vae.normalize_latents(post.sample(generator=gen).to(torch.float16).float()).cpu()  # [1,24,1,H/16,W/16]
            clean_rows = patchify_video_latents(lat, (1, 2, 2))
            noise_rows = keyframe_condition_noise(
                ((1, int(lat.shape[3]), int(lat.shape[4])),),
                (1, 2, 2),
                int(vae.latent_channels),
                generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED),
                device=torch.device("cpu"),
            )
            cond_v_rows = sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows)

            cond_a_rows = None
            num_ref_aud_lat = 0
            if item.get("audio_ref_path") and Path(item["audio_ref_path"]).is_file():
                import wave
                with wave.open(item["audio_ref_path"], "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    wav_t = torch.from_numpy(raw.reshape(-1, ch).T)  # [C, N]
                wav_prep = prepare_reference_waveform(wav_t, sr, target_sr, max_duration=4.5)
                a_post = audio_vae.encode(wav_prep.to(device)[:, None]).latent_dist
                a_lat = audio_vae.normalize_latents(a_post.mode().float()).cpu().transpose(1, 2)
                num_ref_aud_lat = int(a_lat.shape[1])
                cond_a_rows = a_lat.reshape(-1, audio_vae.latent_channels)

            encoded[rid] = {
                "cond_video_rows": cond_v_rows.to(torch.float32).contiguous(),
                "ref_lat_h": int(lat.shape[3]),
                "ref_lat_w": int(lat.shape[4]),
                "cond_audio_rows": cond_a_rows.to(torch.float32).contiguous() if cond_a_rows is not None else None,
                "num_ref_aud_lat": num_ref_aud_lat,
            }

    del vae, audio_vae
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[03d] Encoded {len(encoded)} reference conditions cleanly & freed VAEs.", flush=True)
    return encoded


@torch.no_grad()
def _denoise_pass(
    items: list[dict[str, Any]],
    subfolder: str,
    model_dir: Path,
    teacher_mm_dir: Path,
    encoded_conds: dict[str, dict[str, Any]],
    out_dir: Path,
    steps: int,
    seed: int,
    t_global_start: float,
    max_wall_minutes: float,
) -> list[dict[str, Any]]:
    if not items:
        return []
    device = torch.device("cuda")
    s2 = _load_mod("stage2_dit_mod", SCRIPT_DIR / "04_train_stage2_dit.py")
    from diffusers import MiniMaxH3Scheduler
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        MINIMAX_H3_TEXT_TAG,
        MINIMAX_H3_VIDEO_TAG,
        align_num_frames,
        audio_latent_num_frames,
        build_packed_sequence,
        build_ref2va_packed_sequence,
        build_row_timesteps,
        unpack_audio_tokens,
        unpatchify_video_tokens,
        video_latent_num_frames,
    )
    from fastvideo.pipelines.basic.minimax_h3.reference import MiniMaxH3PreparedReference

    sched_v = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "scheduler"))
    sched_a = MiniMaxH3Scheduler.from_pretrained(str(model_dir / "audio_scheduler"))

    t_load = time.perf_counter()
    dit = s2._load_full_base_h3_dit(model_dir, device=device, subfolder=subfolder)
    dit.eval()
    print(f"[03d] Loaded BF16 Base H3 `{subfolder}` in {time.perf_counter()-t_load:.1f}s | alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    done_meta: list[dict[str, Any]] = []

    try:
        for idx, item in enumerate(items, 1):
            rid = item["id"]
            out_file = out_dir / f"{rid}.safetensors"
            if out_file.is_file():
                print(f"  [skip existing] {rid}", flush=True)
                done_meta.append(item)
                continue
            elapsed_min = (time.perf_counter() - t_global_start) / 60.0
            if elapsed_min >= max_wall_minutes:
                print(f"  [budget cap] Reached {elapsed_min:.1f}m >= {max_wall_minutes:.1f}m; stopping pass cleanly!", flush=True)
                break

            # Load Teacher Qwen3-VL L50 [L_tgt, 5120]
            t_shard = item["teacher_shard"]
            if t_shard not in t_cache:
                t_cache.clear()
                with safe_open(str(teacher_mm_dir / t_shard), framework="pt", device="cpu") as f:
                    t_cache[t_shard] = {k: f.get_tensor(k) for k in f.keys()}
            h50 = t_cache[t_shard][item["key_l50"]].to(device=device, dtype=torch.bfloat16).unsqueeze(0)  # [1, L_tgt, 5120]
            L_tgt = int(h50.shape[1])

            # Build exact text_token_tags matching FastVideo (0=text, 1=vision block including start/end)
            tags = torch.full((L_tgt,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
            vs0, vs1 = item["h3_vis_slice"]
            if vs1 > vs0:
                tags[max(0, vs0 - 1):min(L_tgt, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

            W, H = int(item["target_width"]), int(item["target_height"])
            nf = align_num_frames(int(item["target_frames"]))
            num_vid_lat = video_latent_num_frames(nf)
            lat_h, lat_w = H // 16, W // 16
            num_aud_lat = audio_latent_num_frames(nf)
            patch_size = tuple(dit.patch_size)
            ec = encoded_conds[rid]

            if subfolder == "transformer":
                layout = build_packed_sequence(
                    text_token_tags=tags,
                    num_latent_frames=num_vid_lat,
                    latent_height=lat_h,
                    latent_width=lat_w,
                    num_audio_latents=num_aud_lat,
                    patch_size=patch_size,
                    keyframe_anchors=["first"],
                )
            else:
                refs: list[MiniMaxH3PreparedReference] = []
                if ec["cond_audio_rows"] is not None:
                    refs.append(MiniMaxH3PreparedReference(media_type="audio", has_audio=True, num_audio_latents=ec["num_ref_aud_lat"]))
                refs.append(MiniMaxH3PreparedReference(
                    media_type="image",
                    has_audio=False,
                    num_latent_frames=1,
                    latent_height=ec["ref_lat_h"],
                    latent_width=ec["ref_lat_w"],
                ))
                layout = build_ref2va_packed_sequence(
                    text_token_tags=tags,
                    references=refs,
                    num_latent_frames=num_vid_lat,
                    latent_height=lat_h,
                    latent_width=lat_w,
                    num_audio_latents=num_aud_lat,
                    patch_size=patch_size,
                )

            num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
            num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
            g_cpu = torch.Generator("cpu").manual_seed(seed + idx * 131)
            v_noise = torch.randn((num_v_target, 24 * 4), generator=g_cpu, dtype=torch.float32)
            a_noise = torch.randn((num_a_target, 32), generator=g_cpu, dtype=torch.float32)

            v_lat_rows = torch.cat([ec["cond_video_rows"], v_noise], dim=0).to(device=device, dtype=torch.float32)
            if ec["cond_audio_rows"] is not None and subfolder == "transformer_ref":
                a_lat_rows = torch.cat([ec["cond_audio_rows"], a_noise], dim=0).to(device=device, dtype=torch.float32)
            else:
                a_lat_rows = a_noise.to(device=device, dtype=torch.float32)

            sched_v.set_timesteps(steps, device=device)
            sched_a.set_timesteps(steps, device=device)
            v_ts_list = sched_v.timesteps
            a_ts_list = sched_a.timesteps

            pos_ids = layout.position_ids.to(device)
            tok_tags = layout.token_tags.to(device)
            v_idx = layout.video_indices.to(device)
            a_idx = layout.audio_indices.to(device)
            t_idx = layout.text_indices.to(device)
            v_start = layout.num_condition_video_rows
            a_start = layout.num_condition_audio_rows

            t0 = time.perf_counter()
            for step_i, (tv, ta) in enumerate(zip(v_ts_list, a_ts_list, strict=True)):
                tv_val, ta_val = float(tv.item()), float(ta.item())
                u_ts, inv_ts = build_row_timesteps(
                    layout,
                    video_timestep=tv_val,
                    audio_timestep=ta_val,
                    condition_video_timestep=max(tv_val, MINIMAX_H3_KEYFRAME_NOISE_AUG),
                    condition_audio_timestep=1.0,
                )
                with set_forward_context(current_timestep=step_i, attn_metadata=None):
                    vv, av = dit(
                        hidden_states=v_lat_rows[None],
                        audio_hidden_states=a_lat_rows[None],
                        encoder_hidden_states=h50,
                        timestep=u_ts.to(device),
                        timestep_indices=inv_ts.to(device),
                        token_tags=tok_tags,
                        position_ids=pos_ids,
                        video_indices=v_idx,
                        audio_indices=a_idx,
                        text_indices=t_idx,
                    )
                v_lat_rows[v_start:] = sched_v.step(vv[0, v_start:].float(), tv, v_lat_rows[v_start:], return_dict=False)[0]
                a_lat_rows[a_start:] = sched_a.step(av[0, a_start:].float(), ta, a_lat_rows[a_start:], return_dict=False)[0]

            dt = time.perf_counter() - t0
            v_clean = unpatchify_video_tokens(v_lat_rows[v_start:].cpu(), num_vid_lat, lat_h, lat_w, 24, patch_size).to(torch.bfloat16).contiguous()
            a_clean = unpack_audio_tokens(a_lat_rows[a_start:].cpu(), num_aud_lat).to(torch.bfloat16).contiguous()

            tensors = {
                "video_latents": v_clean,
                "audio_latents": a_clean,
                "cond_video_rows": ec["cond_video_rows"].to(torch.bfloat16).contiguous(),
            }
            if ec["cond_audio_rows"] is not None and subfolder == "transformer_ref":
                tensors["cond_audio_rows"] = ec["cond_audio_rows"].to(torch.bfloat16).contiguous()
            save_file(tensors, str(out_file))

            rec = {
                **item,
                "subfolder": subfolder,
                "denoise_s": round(dt, 2),
                "sec_per_step": round(dt / steps, 3),
                "num_vid_lat": num_vid_lat,
                "lat_h": lat_h,
                "lat_w": lat_w,
                "num_aud_lat": num_aud_lat,
                "ref_lat_h": ec["ref_lat_h"],
                "ref_lat_w": ec["ref_lat_w"],
                "num_ref_aud_lat": ec["num_ref_aud_lat"],
                "latent_file": out_file.name,
            }
            done_meta.append(rec)
            print(f"  [{subfolder} {idx}/{len(items)}] {rid} ({item['tier']}, {W}x{H} {nf}f, L={L_tgt}) -> {dt:.1f}s ({dt/steps:.2f}s/step)", flush=True)
            del v_lat_rows, a_lat_rows, h50
            torch.cuda.empty_cache()
    finally:
        del dit
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    return done_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-mm-dir", type=Path, required=True)
    ap.add_argument("--student-mm-dir", type=Path, required=True)
    ap.add_argument("--audio-refs-dir", type=Path, default=Path("./data/audio_refs"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-480p", type=int, default=18)
    ap.add_argument("--num-720p", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-wall-minutes", type=float, default=140.0)
    args = ap.parse_args()

    os.environ["FASTVIDEO_FA4"] = "0"
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    rows = [json.loads(l) for l in (args.student_mm_dir / "manifest_multimodal.jsonl").read_text().splitlines() if l.strip()]
    wavs = sorted(args.audio_refs_dir.glob("*.wav")) if args.audio_refs_dir.is_dir() else []
    plan = _select_multiscale_plan(rows, num_480p=args.num_480p, num_720p=args.num_720p, audio_refs=wavs)
    (args.out_dir / "multiscale_plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    fl2va_items = [x for x in plan if x["pipeline_mode"] == "fl2va"]
    ref2va_items = [x for x in plan if x["pipeline_mode"] == "ref2va"]
    print(f"[03d] Mixed Multi-Scale Plan: total={len(plan)} (720p={sum(x['tier']=='720p_5s' for x in plan)}, 480p={sum(x['tier']=='480p_5s' for x in plan)}) | FL2VA={len(fl2va_items)}, Ref2VA={len(ref2va_items)}", flush=True)

    t0 = time.perf_counter()
    encoded_conds = _encode_all_conditions(plan, args.model_dir, device)

    done_all: list[dict[str, Any]] = []
    # Run 480p + 720p FL2VA first (transformer/), then 480p + 720p Ref2VA (transformer_ref/)
    # Order 480p before 720p inside each pass OR interleave so even if cap hits we get BOTH scales!
    def _interleave(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        hi = [x for x in items if x["tier"] == "720p_5s"]
        lo = [x for x in items if x["tier"] != "720p_5s"]
        out: list[dict[str, Any]] = []
        i = j = 0
        while i < len(lo) or j < len(hi):
            if i < len(lo): out.append(lo[i]); i += 1
            if i < len(lo): out.append(lo[i]); i += 1
            if j < len(hi): out.append(hi[j]); j += 1
        return out

    fl2va_ordered = _interleave(fl2va_items)
    ref2va_ordered = _interleave(ref2va_items)

    done_all.extend(_denoise_pass(fl2va_ordered, "transformer", args.model_dir, args.teacher_mm_dir, encoded_conds, args.out_dir, args.steps, args.seed, t0, args.max_wall_minutes * 0.50))
    done_all.extend(_denoise_pass(ref2va_ordered, "transformer_ref", args.model_dir, args.teacher_mm_dir, encoded_conds, args.out_dir, args.steps, args.seed + 777, t0, args.max_wall_minutes))

    manifest_out = args.out_dir / "manifest_latents.jsonl"
    with manifest_out.open("w", encoding="utf-8") as f:
        for r in done_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[03d] DONE! Generated {len(done_all)}/{len(plan)} mixed-scale latents in {(time.perf_counter()-t0)/60:.1f} min -> {manifest_out}", flush=True)


if __name__ == "__main__":
    main()
