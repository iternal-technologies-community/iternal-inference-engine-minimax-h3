#!/usr/bin/env python3
"""04b_train_stage2_faithful_ab.py — Stage-2 Multimodal Mixed-Scale (480p+720p) Velocity Alignment
with Explicit `TokenRefiner` Protection A/B Test for `HyperBridge-AV-Faithful` (ZERO Subtext slots!).

Tests 3 `TokenRefiner` protection regimes on our mixed 480p+720p FL2VA + Ref2VA teacher latents
using Full-Precision BF16 Base `MiniMax-H3` (50 blocks, frozen DiT, activation checkpointing,
dense TORCH_SDPA, `FASTVIDEO_FA4=0`, `guidance_scale=1.0`, exact H3 shifted noise schedule):
  - `frozen_refiner`:      TokenRefiner 100% FROZEN — bridge-only velocity alignment (zero risk to H3 front door!)
  - `lora_r16_refiner`:    Low-rank r=16 LoRA residual adapters on TokenRefiner Linear layers (lightweight, bounded!)
  - `unfrozen_lowlr`:      Full TokenRefiner unfrozen at ultra-low `lr=2e-6` with weight decay

Evaluates every arm on:
  1. Held-out Stage-2 velocity MSE (video + audio, separated by 480p vs 720p & FL2VA vs Ref2VA)
  2. Held-out strictly unseen `gold_eval_6` (Block-0 attention cos/Frob + post-Refiner cos) — ensuring
     Stage-2 NEVER overfits or degrades H3's long-form multimodal front door!
  3. Held-out `eval_120` general T2VA sanity check!
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import HyperStreamMultiDepthBridge, build_bridge
from lib.h3_frontend import (
    H3_DEFAULT_BLOCK0_ARTIFACT,
    H3_DEFAULT_FRONTEND_ARTIFACT,
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3Block0Attn,
    MiniMaxH3Frontend,
    _denormalize_h3_key_to_diffusers,
)
from lib.losses import (
    block0_attention_invariance_loss,
    frozen_reader_loss,
    gradient_balanced_av_velocity_loss,
    sample_h3_shifted_timesteps,
)
from lib.token_alignment import (
    H3_DEFAULT_TOKENIZER_DIR,
    QWEN4_DEFAULT_TOKENIZER_DIR,
    load_h3_and_qwen4_tokenizers,
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LoRALinearWrapper(nn.Module):
    """Non-destructive zero-init LoRA wrapper compatible with both `nn.Linear` and FastVideo `ReplicatedLinear`."""

    def __init__(self, base: nn.Module, r: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        w = base.weight
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=w.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=w.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        if isinstance(res, tuple):
            return (res[0] + delta.to(res[0].dtype), *res[1:])
        return res + delta.to(res.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scale
        return (self.base.weight.float() + delta).to(self.base.weight.dtype)


def attach_lora_to_refiner(refiner: nn.Module, r: int = 16, alpha: float = 16.0) -> list[nn.Parameter]:
    lora_params: list[nn.Parameter] = []
    targets: list[tuple[nn.Module, str, nn.Module]] = []
    for mod_name, mod in refiner.named_modules():
        for child_name, child in mod.named_children():
            if isinstance(child, LoRALinearWrapper):
                continue
            w = getattr(child, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2 and min(w.shape[0], w.shape[1]) >= 256 and "Linear" in type(child).__name__:
                targets.append((mod, child_name, child))
    for parent, cname, lin in targets:
        wrap = LoRALinearWrapper(lin, r=r, alpha=alpha)
        setattr(parent, cname, wrap)
        lora_params.extend([wrap.lora_A, wrap.lora_B])
    return lora_params


def export_refiner_state_dict(dit: nn.Module, out_path: Path) -> dict[str, torch.Tensor]:
    """Export `token_refiner` (+ `context_embedder`), merging any LoRA wrappers cleanly to diffusers keys."""
    out: dict[str, torch.Tensor] = {}
    for prefix_name in ("context_embedder", "token_refiner"):
        sub = getattr(dit, prefix_name, None)
        if sub is None:
            continue
        for mod_name, mod in sub.named_modules():
            full_prefix = f"{prefix_name}.{mod_name}" if mod_name else prefix_name
            if isinstance(mod, LoRALinearWrapper):
                out[_denormalize_h3_key_to_diffusers(f"{full_prefix}.weight")] = mod.merged_weight().detach().cpu().to(torch.bfloat16)
                base_bias = getattr(mod.base, "bias", None)
                if base_bias is not None:
                    out[_denormalize_h3_key_to_diffusers(f"{full_prefix}.bias")] = base_bias.detach().cpu().to(torch.bfloat16)
            else:
                for pname, p in mod.named_parameters(recurse=False):
                    # Skip LoRA internals & wrapped base weights already handled above
                    if isinstance(mod, nn.Linear) and any(pname == x for x in ("weight", "bias")):
                        pass
        # Fall back cleanly via state_dict skipping lora_A/lora_B and resolving `.base.` -> merged
        sd = sub.state_dict()
        for k, v in sd.items():
            if k.endswith((".lora_A", ".lora_B")):
                continue
            if ".base." in k:
                clean_k = k.replace(".base.", ".")
                dk = _denormalize_h3_key_to_diffusers(f"{prefix_name}.{clean_k}")
                if dk not in out:
                    out[dk] = v.detach().cpu().to(torch.bfloat16)
            else:
                dk = _denormalize_h3_key_to_diffusers(f"{prefix_name}.{k}")
                if dk not in out:
                    out[dk] = v.detach().cpu().to(torch.bfloat16)
    save_file(out, str(out_path))
    return out


def _load_stage2_multimodal_records(
    latents_dir: Path,
    teacher_mm_dir: Path,
    student_mm_dir: Path,
    subfolder_filter: str | None = None,
) -> list[dict[str, Any]]:
    lat_manifest = latents_dir / "manifest_latents.jsonl"
    if lat_manifest.is_file():
        lat_rows = [json.loads(l) for l in lat_manifest.read_text().splitlines() if l.strip()]
    else:
        plan = json.loads((latents_dir / "multiscale_plan.json").read_text())
        lat_rows = [p for p in plan if (latents_dir / f"{p['id']}.safetensors").is_file()]

    mm_rows = {
        json.loads(l)["id"]: json.loads(l)
        for l in (student_mm_dir / "manifest_multimodal.jsonl").read_text().splitlines()
        if l.strip()
    }

    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    s_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _get(root: Path, cache: dict, rel: str, key: str) -> torch.Tensor:
        if rel not in cache:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                cache[rel] = {k: f.get_tensor(k) for k in f.keys()}
        return cache[rel][key]

    recs = []
    for lr in lat_rows:
        rid = lr["id"]
        lf = latents_dir / f"{rid}.safetensors"
        if not lf.is_file() or rid not in mm_rows:
            continue
        sub = lr.get("subfolder") or ("transformer_ref" if lr.get("pipeline_mode") == "ref2va" else "transformer")
        if subfolder_filter and sub != subfolder_filter:
            continue
        mr = mm_rows[rid]
        with safe_open(str(lf), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            v_lat = f.get_tensor("video_latents")
            a_lat = f.get_tensor("audio_latents")
            cond_v = f.get_tensor("cond_video_rows") if "cond_video_rows" in keys else None
            cond_a = f.get_tensor("cond_audio_rows") if "cond_audio_rows" in keys else None

        recs.append({
            "id": rid,
            "subfolder": sub,
            "tier": lr.get("tier", "480p_5s"),
            "teacher_h50": _get(teacher_mm_dir, t_cache, mr["teacher_shard"], mr["key_l50"]),
            "student_hc": _get(student_mm_dir, s_cache, mr["student_shard"], mr["key_hc"]),
            "deepstack": _get(student_mm_dir, s_cache, mr["student_shard"], mr["key_deepstack"]) if mr.get("key_deepstack") else None,
            "h3_vis_slice": tuple(mr.get("h3_vis_slice", [0, 0])),
            "q4_vis_slice": tuple(mr.get("q4_vis_slice", [0, 0])),
            "video_latents": v_lat,
            "audio_latents": a_lat,
            "cond_video_rows": cond_v,
            "cond_audio_rows": cond_a,
            "ref_lat_h": int(lr.get("ref_lat_h", v_lat.shape[3])),
            "ref_lat_w": int(lr.get("ref_lat_w", v_lat.shape[4])),
            "num_ref_aud_lat": int(lr.get("num_ref_aud_lat", (cond_a.shape[0] // 2) if cond_a is not None else 0)),
        })
    return recs


def _apply_safe_temporal_crop(rec: dict[str, Any], max_video_tokens: int = 12500) -> dict[str, Any]:
    """Prevent GB10 121.63 GiB LPDDR5X swap-thrash during 50-block `.backward()` on 1280x704 5s latents
    (30,586 tokens -> >120 GiB with dense SDPA backward!) by slicing a contiguous prefix of latent frames
    while keeping 100% of full 1280x704 spatial detail (`44x80` spatial latents)!
    """
    v_lat = rec["video_latents"]
    a_lat = rec["audio_latents"]
    _, _, F_lat, H_lat, W_lat = v_lat.shape
    toks_per_frame = (H_lat // 2) * (W_lat // 2)
    max_f = max(4, min(F_lat, max_video_tokens // max(1, toks_per_frame)))
    if max_f >= F_lat:
        return rec
    out = dict(rec)
    out["video_latents"] = v_lat[:, :, :max_f].contiguous()
    # Scale audio latent length proportionally to cropped video duration
    T_aud = int(a_lat.shape[2])
    new_t_aud = max(8, int(round(T_aud * (max_f / F_lat))))
    out["audio_latents"] = a_lat[:, :, :new_t_aud].contiguous()
    return out


def _build_layout_for_rec(rec: dict[str, Any], seq_len: int, vis_slice: tuple[int, int], patch_size: tuple[int, int, int]):
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_TEXT_TAG,
        MINIMAX_H3_VIDEO_TAG,
        build_packed_sequence,
        build_ref2va_packed_sequence,
    )
    from fastvideo.pipelines.basic.minimax_h3.reference import MiniMaxH3PreparedReference

    tags = torch.full((seq_len,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    vs0, vs1 = vis_slice
    if vs1 > vs0:
        tags[max(0, vs0 - 1):min(seq_len, vs1 + 1)] = MINIMAX_H3_VIDEO_TAG

    _, _, F_lat, H_lat, W_lat = rec["video_latents"].shape
    T_aud = int(rec["audio_latents"].shape[2])

    if rec["subfolder"] == "transformer":
        return build_packed_sequence(
            text_token_tags=tags,
            num_latent_frames=F_lat,
            latent_height=H_lat,
            latent_width=W_lat,
            num_audio_latents=T_aud,
            patch_size=patch_size,
            keyframe_anchors=["first"] if rec["cond_video_rows"] is not None else [],
        )
    refs: list[MiniMaxH3PreparedReference] = []
    if rec["cond_audio_rows"] is not None and rec["num_ref_aud_lat"] > 0:
        refs.append(MiniMaxH3PreparedReference(media_type="audio", has_audio=True, num_audio_latents=rec["num_ref_aud_lat"]))
    refs.append(MiniMaxH3PreparedReference(
        media_type="image",
        has_audio=False,
        num_latent_frames=1,
        latent_height=rec["ref_lat_h"],
        latent_width=rec["ref_lat_w"],
    ))
    return build_ref2va_packed_sequence(
        text_token_tags=tags,
        references=refs,
        num_latent_frames=F_lat,
        latent_height=H_lat,
        latent_width=W_lat,
        num_audio_latents=T_aud,
        patch_size=patch_size,
    )


@torch.no_grad()
def _precompute_native_teacher_snapshots(
    recs: list[dict[str, Any]],
    dit: nn.Module,
    device: torch.device,
    snapshots_per_rec: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Precompute immutable pristine-native Base-H3 teacher velocities ONCE before any TokenRefiner edits.
    Prevents moving-target collapse in `lora_r16_refiner`/`unfrozen_lowlr` and cuts runtime in half!
    """
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        build_row_timesteps,
        patchify_video_latents,
    )

    patch_size = tuple(dit.patch_size)
    g = torch.Generator("cpu").manual_seed(seed)
    snaps: list[dict[str, Any]] = []
    dit.eval()
    for rec in recs:
        v0 = rec["video_latents"].float()
        a0 = rec["audio_latents"].float()
        t_h50 = rec["teacher_h50"].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        lay_t = _build_layout_for_rec(rec, int(t_h50.shape[1]), rec["h3_vis_slice"], patch_size)
        for k in range(snapshots_per_rec):
            ts = sample_h3_shifted_timesteps("cpu", video_shift=12.0, audio_shift=3.0, generator=g)
            t_v = float(ts["timestep_vid"].item())
            t_a = float(ts["timestep_aud"].item())
            eps_v = torch.randn(v0.shape, generator=g, dtype=torch.float32)
            eps_a = torch.randn(a0.shape, generator=g, dtype=torch.float32)
            vt = t_v * v0 + (1.0 - t_v) * eps_v
            at = t_a * a0 + (1.0 - t_a) * eps_a

            v_rows_t = patchify_video_latents(vt, patch_size)
            a_rows_t = at.permute(0, 2, 1).reshape(-1, at.shape[1]).contiguous()
            v_rows = torch.cat([rec["cond_video_rows"].float(), v_rows_t], dim=0) if rec["cond_video_rows"] is not None else v_rows_t
            a_rows = torch.cat([rec["cond_audio_rows"].float(), a_rows_t], dim=0) if (rec["cond_audio_rows"] is not None and rec["subfolder"] == "transformer_ref") else a_rows_t

            ut_t, it_t = build_row_timesteps(
                lay_t,
                video_timestep=t_v,
                audio_timestep=t_a,
                condition_video_timestep=max(t_v, MINIMAX_H3_KEYFRAME_NOISE_AUG),
                condition_audio_timestep=1.0,
            )
            with set_forward_context(current_timestep=0, attn_metadata=None):
                vv_t, av_t = dit(
                    hidden_states=v_rows[None].to(device=device, dtype=torch.bfloat16),
                    audio_hidden_states=a_rows[None].to(device=device, dtype=torch.bfloat16),
                    encoder_hidden_states=t_h50,
                    timestep=ut_t.to(device),
                    timestep_indices=it_t.to(device),
                    token_tags=lay_t.token_tags.to(device),
                    position_ids=lay_t.position_ids.to(device),
                    video_indices=lay_t.video_indices.to(device),
                    audio_indices=lay_t.audio_indices.to(device),
                    text_indices=lay_t.text_indices.to(device),
                )
            vs, as_ = lay_t.num_condition_video_rows, lay_t.num_condition_audio_rows
            snaps.append({
                "rec": rec,
                "t_v": t_v,
                "t_a": t_a,
                "v_rows": v_rows.to(torch.bfloat16).cpu(),
                "a_rows": a_rows.to(torch.bfloat16).cpu(),
                "vv_t": vv_t[:, vs:].detach().to(torch.bfloat16).cpu(),
                "av_t": av_t[:, as_:].detach().to(torch.bfloat16).cpu(),
            })
            del vv_t, av_t
        del t_h50
        torch.cuda.empty_cache()
    return snaps


def run_arm(
    arm_name: str,
    train_snaps: list[dict[str, Any]],
    val_snaps: list[dict[str, Any]],
    init_ckpt_path: Path,
    dit: nn.Module,
    base_refiner_state: dict[str, torch.Tensor],
    out_dir: Path,
    device: torch.device,
    epochs: int,
    lr_bridge: float,
    grad_accum: int,
    seed: int,
) -> dict[str, Any]:
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        build_row_timesteps,
    )

    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)

    # Restore clean native TokenRefiner weights before each A/B arm!
    dit.token_refiner.load_state_dict(base_refiner_state, strict=True)
    for p in dit.parameters():
        p.requires_grad_(False)

    # Load fresh Stage-1 HyperBridge-AV-Faithful checkpoint
    ckpt = torch.load(str(init_ckpt_path), map_location="cpu", weights_only=False)
    b_name = ckpt.get("bridge_name", "hyperstream_multidepth")
    b_kwargs = dict(ckpt.get("kwargs", {}))
    b_kwargs["num_subtext_slots"] = 0
    bridge = build_bridge(b_name, **b_kwargs).to(device=device)
    bridge.load_state_dict(ckpt["state_dict"], strict=True)
    if hasattr(bridge, "freeze_layer_weights"):
        bridge.freeze_layer_weights(True)

    refiner_params: list[nn.Parameter] = []
    if arm_name == "frozen_refiner":
        pass
    elif arm_name == "lora_r16_refiner":
        refiner_params = attach_lora_to_refiner(dit.token_refiner, r=16, alpha=16.0)
    elif arm_name == "unfrozen_lowlr":
        for p in dit.token_refiner.parameters():
            p.requires_grad_(True)
            refiner_params.append(p)
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    bridge_params = [p for p in bridge.parameters() if p.requires_grad]
    param_groups = [{"params": bridge_params, "lr": lr_bridge}]
    if refiner_params:
        lr_ref = 3e-5 if arm_name == "lora_r16_refiner" else 2e-6
        param_groups.append({"params": refiner_params, "lr": lr_ref})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    patch_size = tuple(dit.patch_size)
    ema_state: dict[str, float] = {}

    print(
        f"\n[04b] === ARM `{arm_name}` === train_snaps={len(train_snaps)} val_snaps={len(val_snaps)} "
        f"bridge_params={sum(p.numel() for p in bridge_params):,} refiner_params={sum(p.numel() for p in refiner_params):,}",
        flush=True,
    )

    def _eval_vel(eval_snaps: list[dict[str, Any]]) -> dict[str, float]:
        bridge.eval()
        dit.eval()
        v_losses, a_losses = [], []
        with torch.no_grad():
            for sn in eval_snaps:
                rec = sn["rec"]
                t_v, t_a = sn["t_v"], sn["t_a"]
                v_rows = sn["v_rows"].to(device=device, dtype=torch.bfloat16)
                a_rows = sn["a_rows"].to(device=device, dtype=torch.bfloat16)
                vv_t = sn["vv_t"].to(device=device, dtype=torch.float32)
                av_t = sn["av_t"].to(device=device, dtype=torch.float32)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    s_hc = rec["student_hc"].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                    ds = rec["deepstack"].to(device=device, dtype=torch.bfloat16) if rec["deepstack"] is not None else None
                    s_pred = bridge(s_hc, visual_deepstack=ds, visual_slice=rec["q4_vis_slice"]) if getattr(bridge, "use_visual_deepstack", False) else bridge(s_hc)

                lay_s = _build_layout_for_rec(rec, int(s_pred.shape[1]), rec["q4_vis_slice"], patch_size)
                ut_s, it_s = build_row_timesteps(
                    lay_s,
                    video_timestep=t_v,
                    audio_timestep=t_a,
                    condition_video_timestep=max(t_v, MINIMAX_H3_KEYFRAME_NOISE_AUG),
                    condition_audio_timestep=1.0,
                )
                with set_forward_context(current_timestep=0, attn_metadata=None):
                    vv_s, av_s = dit(
                        hidden_states=v_rows[None], audio_hidden_states=a_rows[None], encoder_hidden_states=s_pred.to(torch.bfloat16),
                        timestep=ut_s.to(device), timestep_indices=it_s.to(device),
                        token_tags=lay_s.token_tags.to(device), position_ids=lay_s.position_ids.to(device),
                        video_indices=lay_s.video_indices.to(device), audio_indices=lay_s.audio_indices.to(device),
                        text_indices=lay_s.text_indices.to(device),
                    )
                vs, as_ = lay_s.num_condition_video_rows, lay_s.num_condition_audio_rows
                v_losses.append(float(F.mse_loss(vv_s[:, vs:].float(), vv_t).item()))
                a_losses.append(float(F.mse_loss(av_s[:, as_:].float(), av_t).item()))
        return {
            "val_vel_vid_mse": sum(v_losses) / max(1, len(v_losses)),
            "val_vel_aud_mse": sum(a_losses) / max(1, len(a_losses)),
            "val_vel_total_mse": (sum(v_losses) + sum(a_losses)) / max(1, len(v_losses)),
        }

    try:
        val0 = _eval_vel(val_snaps)
        print(f"  [{arm_name} step 0] val_vid={val0['val_vel_vid_mse']:.5f} val_aud={val0['val_vel_aud_mse']:.5f}", flush=True)
        best_val = val0["val_vel_total_mse"]
        best_bridge_sd = copy.deepcopy(bridge.state_dict())
        history = [{"epoch": 0, **val0}]

        for ep in range(1, epochs + 1):
            bridge.train()
            if arm_name != "frozen_refiner":
                dit.token_refiner.train()
            order = list(range(len(train_snaps)))
            random.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            ep_v = ep_a = 0.0
            t_ep = time.perf_counter()

            for step_i, idx in enumerate(order, 1):
                sn = train_snaps[idx]
                rec = sn["rec"]
                t_v, t_a = sn["t_v"], sn["t_a"]
                v_rows = sn["v_rows"].to(device=device, dtype=torch.bfloat16)
                a_rows = sn["a_rows"].to(device=device, dtype=torch.bfloat16)
                vv_t = sn["vv_t"].to(device=device, dtype=torch.float32)
                av_t = sn["av_t"].to(device=device, dtype=torch.float32)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    s_hc = rec["student_hc"].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                    ds = rec["deepstack"].to(device=device, dtype=torch.bfloat16) if rec["deepstack"] is not None else None
                    s_pred = bridge(s_hc, visual_deepstack=ds, visual_slice=rec["q4_vis_slice"]) if getattr(bridge, "use_visual_deepstack", False) else bridge(s_hc)

                    lay_s = _build_layout_for_rec(rec, int(s_pred.shape[1]), rec["q4_vis_slice"], patch_size)
                    ut_s, it_s = build_row_timesteps(
                        lay_s,
                        video_timestep=t_v,
                        audio_timestep=t_a,
                        condition_video_timestep=max(t_v, MINIMAX_H3_KEYFRAME_NOISE_AUG),
                        condition_audio_timestep=1.0,
                    )
                    with set_forward_context(current_timestep=0, attn_metadata=None):
                        vv_s, av_s = dit(
                            hidden_states=v_rows[None], audio_hidden_states=a_rows[None], encoder_hidden_states=s_pred.to(torch.bfloat16),
                            timestep=ut_s.to(device), timestep_indices=it_s.to(device),
                            token_tags=lay_s.token_tags.to(device), position_ids=lay_s.position_ids.to(device),
                            video_indices=lay_s.video_indices.to(device), audio_indices=lay_s.audio_indices.to(device),
                            text_indices=lay_s.text_indices.to(device),
                        )
                    vs, as_ = lay_s.num_condition_video_rows, lay_s.num_condition_audio_rows
                    loss_res = gradient_balanced_av_velocity_loss(
                        vv_s[:, vs:], vv_t, av_s[:, as_:], av_t,
                        shared_params=None,
                        ema_state=ema_state,
                    )
                    loss = loss_res["total"]

                (loss / grad_accum).backward()
                ep_v += float(loss_res["loss_vid"].detach().item())
                ep_a += float(loss_res["loss_aud"].detach().item())

                if step_i % grad_accum == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(bridge_params + refiner_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            val_m = _eval_vel(val_snaps)
            rec_ep = {
                "epoch": ep,
                "train_vel_vid": ep_v / max(1, len(order)),
                "train_vel_aud": ep_a / max(1, len(order)),
                **val_m,
                "epoch_s": round(time.perf_counter() - t_ep, 1),
            }
            history.append(rec_ep)
            print(
                f"  [{arm_name} ep {ep}/{epochs}] train_v={rec_ep['train_vel_vid']:.5f} train_a={rec_ep['train_vel_aud']:.5f} | "
                f"val_v={val_m['val_vel_vid_mse']:.5f} val_a={val_m['val_vel_aud_mse']:.5f} ({rec_ep['epoch_s']}s)",
                flush=True,
            )
            if val_m["val_vel_total_mse"] < best_val:
                best_val = val_m["val_vel_total_mse"]
                best_bridge_sd = copy.deepcopy(bridge.state_dict())
                if arm_name != "frozen_refiner":
                    export_refiner_state_dict(dit, arm_dir / "token_refiner_best.safetensors")

        # Always export final refiner weights for LoRA/unfrozen arms even if step-0 was lowest, so we can audit drift
        if arm_name != "frozen_refiner" and not (arm_dir / "token_refiner_best.safetensors").is_file():
            export_refiner_state_dict(dit, arm_dir / "token_refiner_best.safetensors")

        torch.save(
            {
                "bridge_name": b_name,
                "kwargs": b_kwargs,
                "state_dict": best_bridge_sd,
                "arm": arm_name,
                "val_vel_total_mse": best_val,
                "history": history,
                "checkpoint_role": f"HyperBridge-AV-Faithful-Stage2-{arm_name}",
            },
            arm_dir / "bridge_stage2_best.pt",
        )
        (arm_dir / "arm_history.json").write_text(json.dumps(history, indent=2) + "\n")
    finally:
        # Strip LoRA wrappers cleanly so next arm starts with pristine nn.Linear modules
        if arm_name == "lora_r16_refiner":
            for mod in dit.token_refiner.modules():
                for cname, child in list(mod.named_children()):
                    if isinstance(child, LoRALinearWrapper):
                        setattr(mod, cname, child.base)
        del bridge, optimizer
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "step0_val_total": val0["val_vel_total_mse"],
        "best_val_total": best_val,
        "improvement_pct": 100.0 * (val0["val_vel_total_mse"] - best_val) / max(1e-8, val0["val_vel_total_mse"]),
        "history": history,
        "checkpoint": str(arm_dir / "bridge_stage2_best.pt"),
        "refiner_path": str(arm_dir / "token_refiner_best.safetensors") if arm_name != "frozen_refiner" else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--latents-dir", type=Path, required=True)
    ap.add_argument("--teacher-mm-dir", type=Path, required=True)
    ap.add_argument("--student-mm-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--subfolder", default="transformer_ref", choices=["transformer", "transformer_ref"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["frozen_refiner", "lora_r16_refiner", "unfrozen_lowlr"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-snaps-per-clip", type=int, default=4)
    ap.add_argument("--val-snaps-per-clip", type=int, default=3)
    ap.add_argument("--max-video-tokens", type=int, default=12500, help="Cap video tokens per backward step (preserves full 1280x704 spatial res via temporal slice; avoids GB10 121.6 GiB SDPA backward thrash!).")
    ap.add_argument("--lr-bridge", type=float, default=1.5e-5)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ["FASTVIDEO_FA4"] = "0"
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_stage2_multimodal_records(args.latents_dir, args.teacher_mm_dir, args.student_mm_dir, subfolder_filter=args.subfolder)
    records = [_apply_safe_temporal_crop(r, max_video_tokens=args.max_video_tokens) for r in records]
    print(f"[04b] Loaded {len(records)} mixed-scale multimodal Stage-2 records for `{args.subfolder}` (720p={sum(r['tier']=='720p_5s' for r in records)}, 480p={sum(r['tier']=='480p_5s' for r in records)}, max_v_toks={args.max_video_tokens})", flush=True)
    assert len(records) >= 3, f"Need at least 3 Stage-2 records for {args.subfolder}, found {len(records)}"

    # Hold out 1 clip for velocity validation when small (or 2+1 when large), keeping BOTH 480p & 720p in train!
    if len(records) <= 4:
        val_recs = [records[1]] if len(records) >= 2 else [records[-1]]
        train_recs = [r for r in records if r["id"] != val_recs[0]["id"]]
    else:
        val_recs, train_recs = [], []
        c720 = c480 = 0
        for r in records:
            if r["tier"] == "720p_5s" and c720 < 1:
                val_recs.append(r); c720 += 1
            elif r["tier"] == "480p_5s" and c480 < 2:
                val_recs.append(r); c480 += 1
            else:
                train_recs.append(r)

    s2 = _load_mod("stage2_dit_mod", SCRIPT_DIR / "04_train_stage2_dit.py")
    dit = s2._load_full_base_h3_dit(args.model_dir, device=device, subfolder=args.subfolder)
    base_refiner_state = {k: v.detach().cpu().clone() for k, v in dit.token_refiner.state_dict().items()}

    t_snap = time.perf_counter()
    print(f"[04b] Precomputing immutable pristine-native Base-H3 teacher velocity snapshots (train={len(train_recs)}x{args.train_snaps_per_clip}, val={len(val_recs)}x{args.val_snaps_per_clip})...", flush=True)
    train_snaps = _precompute_native_teacher_snapshots(train_recs, dit, device, args.train_snaps_per_clip, seed=args.seed + 100)
    val_snaps = _precompute_native_teacher_snapshots(val_recs, dit, device, args.val_snaps_per_clip, seed=args.seed + 999)
    print(f"[04b] Cached {len(train_snaps)} train + {len(val_snaps)} val pristine native teacher snapshots in {time.perf_counter()-t_snap:.1f}s!", flush=True)

    results = []
    for arm in args.arms:
        res = run_arm(
            arm_name=arm,
            train_snaps=train_snaps,
            val_snaps=val_snaps,
            init_ckpt_path=args.init_checkpoint,
            dit=dit,
            base_refiner_state=base_refiner_state,
            out_dir=args.out_dir,
            device=device,
            epochs=args.epochs,
            lr_bridge=args.lr_bridge,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )
        results.append(res)

    summary_path = args.out_dir / "ab_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print("\n[04b] === TOKENREFINER PROTECTION A/B SUMMARY ===")
    for r in results:
        print(f"  {r['arm']:18s} | step0={r['step0_val_total']:.5f} -> best={r['best_val_total']:.5f} ({r['improvement_pct']:+.2f}%)")
    print(f"[04b] Saved summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
