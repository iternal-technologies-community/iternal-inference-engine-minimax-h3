#!/usr/bin/env python3
"""05_train_stage3_subtext.py — Asymmetric Audio-Visual Subtext Distillation (Breaking the Teacher Ceiling!).

Implements `HyperBridge-AV` Stage 3 (`Subtext` `arXiv:2611.38550` + `Scaling Text Conditioning`
`arXiv:2607.29679`):
  - **Student Input:** `Qwen4-35B-A3B` 4-stream `8,192`-d multi-layer features of RAW terse /
    ambiguous / physics-implicit prompt `x_raw` + **`K = 64` unmasked learnable Subtext reasoning slots**
    appended to the conditioning sequence (`[H_prompt(x_raw); S_subtext(1..64)]`).
  - **Teacher Target:** Frozen Base `MiniMax-H3` conditioned on `Qwen3-VL-32B(x*_structured)`,
    where `x*_structured` is Qwen4's offline high-GPG/ED structured audiovisual physical & acoustic
    specification (never verbose literary fluff!).
  - **Joint Objective (Zero Real Training Videos!):**
      1. Video + Audio Velocity Matching (full 50-block BF16 Base H3 `--mode full_dit` OR fast
         Blocks 0..3 `--mode early_blocks` in `<15 GiB` VRAM) against `c_Qwen3VL(x*_structured)`.
      2. **Mean-Centered Hungarian Set-Matching Loss** (`mean_centered_hungarian_set_loss`)
         matching the `K = 64` Subtext slots 1-to-1 against newly inferred non-stopword content
         tokens in `x*_structured \\ x_raw` (both pre-refiner L50 and post-`TokenRefiner` space!),
         automatically balanced via `Subtext` Eq. 6 gradient-norm matching!
      3. Optional prompt-token preservation anchor so non-slot prompt tokens stay aligned.

Supports `--synthetic` dry-run mode (<500 MiB RAM) for fast smoke-testing!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import HyperStreamJourneyBridge, build_bridge
from lib.h3_frontend import (
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3EarlyBlocks,
    MiniMaxH3FrontendConfig,
    build_minimal_t2va_layout,
    build_t2va_row_timesteps,
)
from lib.losses import (
    gradient_balanced_av_velocity_loss,
    mean_centered_hungarian_set_loss,
    sample_h3_shifted_timesteps,
)
from lib.token_alignment import (
    H3_DEFAULT_TOKENIZER_DIR,
    extract_subtext_novel_token_mask,
)

# Reuse exact packing/loader helpers from Stage 2
import importlib.util


def _import_stage2_helpers():
    spec = importlib.util.spec_from_file_location("stage2_dit_mod", SCRIPT_DIR / "04_train_stage2_dit.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stage2_dit_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class SubtextSample:
    """Paired asymmetric `(x_raw -> x*_structured)` sample with novel-token mask & clean latents."""

    sample_id: str
    student_raw_hc: torch.Tensor  # [L_src_raw, N_L, hc_dim]
    teacher_struct_h50: torch.Tensor  # [L_tgt_struct, out_dim]
    novel_token_mask: torch.Tensor  # [L_tgt_struct] bool (x* \ x)
    video_latents: torch.Tensor  # [1, C_v, F_lat, H_lat, W_lat]
    audio_latents: torch.Tensor  # [2, C_a, T_aud]


def _slot_effective_rank(slots: torch.Tensor) -> float:
    m = slots.detach().float().cpu().reshape(-1, slots.shape[-1])
    if m.shape[0] < 2:
        return 1.0
    m = m - m.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(m)
    s = s[s > 1e-7]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(math.exp(-(p * torch.log(p)).sum().item()))


def _build_synthetic_subtext_setup(
    mode: str,
    num_samples: int = 8,
    num_slots: int = 64,
    num_layers: int = 8,
    stream_dim: int = 64,
    out_dim: int = 128,
    dit_dim: int = 128,
    seed: int = 42,
):
    s2 = _import_stage2_helpers()
    g = torch.Generator().manual_seed(seed)
    cfg = MiniMaxH3FrontendConfig(
        text_dim=out_dim,
        hidden_size=dit_dim,
        num_attention_heads=4,
        attention_head_dim=dit_dim // 4,
        ffn_dim=dit_dim * 2,
        num_refiner_layers=2,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        freq_dim=64,
        time_embed_hidden_dim=dit_dim,
        time_embed_dim=dit_dim // 2,
        rope_freq_dim=4,
    )
    bridge = HyperStreamJourneyBridge(
        num_layers=num_layers,
        hc_count=4,
        stream_dim=stream_dim,
        out_dim=out_dim,
        num_blocks=2,
        ffn_dim=128,
        depth_residual_rank=32,
        gate_hidden_dim=64,
        use_token0_sink=True,
        num_subtext_slots=num_slots,
        subtext_slot_dim=128,
    )
    if mode == "early_blocks":
        dit = MiniMaxH3EarlyBlocks(cfg=cfg, num_blocks=4)
    else:
        dit = s2._SyntheticMiniH3FullDiT(cfg=cfg, num_blocks=4)

    mu_t = F.normalize(torch.randn(out_dim, generator=g), dim=0) * 80.0
    samples: list[SubtextSample] = []
    for i in range(num_samples):
        L_raw = 8 + (i % 4)
        L_struct = 24 + (i % 12)
        s_hc = torch.randn((L_raw, num_layers, 4 * stream_dim), generator=g)
        t_h50 = mu_t[None, :] + torch.randn((L_struct, out_dim), generator=g) * 12.0
        novel = torch.zeros(L_struct, dtype=torch.bool)
        novel[5 : min(L_struct, 5 + 14)] = True
        v_lat = torch.randn((1, cfg.in_channels, 2, 4, 4), generator=g)
        a_lat = torch.randn((2, cfg.audio_in_channels, 6), generator=g)
        samples.append(SubtextSample(f"sub_{i:03d}", s_hc, t_h50, novel, v_lat, a_lat))

    stats = {"h50_mean": mu_t}
    return samples, bridge, dit, stats, cfg.patch_size


def _load_real_subtext_samples(
    teacher_dir: Path,
    student_dir: Path,
    latents_dir: Path,
    h3_tok_dir: Path,
    max_samples: int | None = None,
) -> tuple[list[SubtextSample], dict[str, torch.Tensor]]:
    from transformers import AutoTokenizer

    h3_tok = AutoTokenizer.from_pretrained(str(h3_tok_dir))
    t_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (teacher_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    s_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (student_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    stats: dict[str, torch.Tensor] = {}
    with safe_open(str(teacher_dir / "teacher_stats.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            stats[k] = f.get_tensor(k).float()

    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    s_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _read(root: Path, cache: dict[str, dict[str, torch.Tensor]], rel: str, key: str) -> torch.Tensor:
        if rel not in cache:
            if len(cache) >= 2:
                cache.clear()
            d: dict[str, torch.Tensor] = {}
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                for k in f.keys():
                    d[k] = f.get_tensor(k)
            cache[rel] = d
        return cache[rel][key]

    samples: list[SubtextSample] = []
    for lf in sorted(latents_dir.glob("*.safetensors")):
        rid = lf.stem
        if rid not in t_rows or rid not in s_rows:
            continue
        tr = t_rows[rid]
        if not tr.get("prompt_structured") or not tr.get("key_h50_structured"):
            continue
        sr = s_rows[rid]
        with safe_open(str(lf), framework="pt", device="cpu") as f:
            v_lat = f.get_tensor("video_latents")
            a_lat = f.get_tensor("audio_latents")
        s_hc = _read(student_dir, s_cache, sr["shard"], sr.get("key_hc", f"{rid}__hc"))
        t_h50_s = _read(teacher_dir, t_cache, tr["shard"], tr["key_h50_structured"])
        novel_mask = extract_subtext_novel_token_mask(tr["prompt_raw"], tr["prompt_structured"], h3_tok)
        L_s = int(t_h50_s.shape[0])
        if novel_mask.shape[0] > L_s:
            novel_mask = novel_mask[:L_s]
        elif novel_mask.shape[0] < L_s:
            pad = torch.zeros(L_s - novel_mask.shape[0], dtype=torch.bool)
            novel_mask = torch.cat([novel_mask, pad], dim=0)
        samples.append(SubtextSample(rid, s_hc, t_h50_s, novel_mask, v_lat, a_lat))
        if max_samples is not None and len(samples) >= max_samples:
            break

    if not samples:
        raise RuntimeError(
            f"No paired Subtext (prompt_raw + prompt_structured + latents) samples found across "
            f"{teacher_dir}, {student_dir}, {latents_dir}"
        )
    return samples, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("early_blocks", "full_dit"), default="early_blocks")
    parser.add_argument("--bridge-ckpt", type=Path, default=None, help="Stage 1 or Stage 2 HyperStreamJourneyBridge checkpoint.")
    parser.add_argument("--refiner-ckpt", type=Path, default=None, help="Optional Stage 2 unfrozen token_refiner safetensors.")
    parser.add_argument("--teacher-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    parser.add_argument("--student-dir", type=Path, default=Path("./artifacts/student_cache"))
    parser.add_argument("--latents-dir", type=Path, default=Path("./artifacts/teacher_latents_subtext"))
    parser.add_argument("--model-dir", type=Path, default=Path("./models/base_h3_fl2va"))
    parser.add_argument("--h3-tokenizer-dir", type=Path, default=Path(H3_DEFAULT_TOKENIZER_DIR))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/stage3_subtext"))
    parser.add_argument("--num-subtext-slots", type=int, default=64)
    parser.add_argument("--subtext-slot-dim", type=int, default=1024)
    parser.add_argument("--num-early-blocks", type=int, default=4)
    parser.add_argument("--unfreeze-refiner", action="store_true", default=True)
    parser.add_argument("--freeze-refiner", dest="unfreeze_refiner", action="store_false")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr-slots", type=float, default=1e-4)
    parser.add_argument("--lr-bridge", type=float, default=2e-5)
    parser.add_argument("--lr-refiner", type=float, default=1e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true", help="Run tiny <500 MiB synthetic Subtext dry-run.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)

    s2 = _import_stage2_helpers()

    bridge_name = "hyperstream_journey"
    bridge_kwargs: dict[str, Any] = {}
    if args.synthetic:
        samples, bridge, dit, stats, patch_size = _build_synthetic_subtext_setup(
            args.mode, num_slots=args.num_subtext_slots, seed=args.seed
        )
        bridge = bridge.to(device=device)
        dit = dit.to(device=device)
    else:
        samples, stats = _load_real_subtext_samples(
            args.teacher_dir, args.student_dir, args.latents_dir, args.h3_tokenizer_dir, max_samples=args.max_samples
        )
        if args.bridge_ckpt is not None and args.bridge_ckpt.is_file():
            ckpt = torch.load(str(args.bridge_ckpt), map_location="cpu", weights_only=False)
            bridge_name = str(ckpt.get("bridge_name", "hyperstream_journey"))
            bridge_kwargs = dict(ckpt.get("kwargs") or {})
            bridge = build_bridge(bridge_name, **bridge_kwargs)
            bridge.load_state_dict(ckpt["state_dict"], strict=False)
        else:
            bridge_kwargs = {"num_subtext_slots": args.num_subtext_slots, "subtext_slot_dim": args.subtext_slot_dim}
            bridge = HyperStreamJourneyBridge(**bridge_kwargs)
        if isinstance(bridge, HyperStreamJourneyBridge) and bridge.subtext_head is None:
            bridge.enable_subtext_slots(num_slots=args.num_subtext_slots, subtext_slot_dim=args.subtext_slot_dim)
        bridge_kwargs["num_subtext_slots"] = args.num_subtext_slots
        bridge_kwargs["subtext_slot_dim"] = args.subtext_slot_dim
        bridge = bridge.to(device=device)

        if args.mode == "early_blocks":
            dit = MiniMaxH3EarlyBlocks.from_pretrained(
                args.model_dir, num_blocks=args.num_early_blocks, device=device, dtype=torch.bfloat16
            )
            patch_size = dit.cfg.patch_size
        else:
            dit = s2._load_full_base_h3_dit(args.model_dir, device=device)
            patch_size = tuple(dit.patch_size)

        if args.refiner_ckpt is not None and args.refiner_ckpt.is_file():
            from lib.h3_frontend import _normalize_h3_key

            ref_state: dict[str, torch.Tensor] = {}
            with safe_open(str(args.refiner_ckpt), framework="pt", device=str(device)) as f:
                for k in f.keys():
                    ref_state[_normalize_h3_key(k)] = f.get_tensor(k)
            dit.load_state_dict(ref_state, strict=False)

    # Freeze DiT backbone; unfreeze Subtext slots + bridge + optionally token_refiner
    for p in dit.parameters():
        p.requires_grad_(False)
    refiner_params: list[nn.Parameter] = []
    if args.unfreeze_refiner and hasattr(dit, "token_refiner"):
        for p in dit.token_refiner.parameters():
            p.requires_grad_(True)
            refiner_params.append(p)

    if isinstance(bridge, HyperStreamJourneyBridge):
        bridge.freeze_layer_weights(True)

    slot_params = list(bridge.subtext_head.parameters()) if getattr(bridge, "subtext_head", None) is not None else []
    slot_param_ids = {id(p) for p in slot_params}
    core_bridge_params = [p for p in bridge.parameters() if p.requires_grad and id(p) not in slot_param_ids]

    param_groups = []
    if slot_params:
        param_groups.append({"params": slot_params, "lr": args.lr_slots})
    if core_bridge_params:
        param_groups.append({"params": core_bridge_params, "lr": args.lr_bridge})
    if refiner_params:
        param_groups.append({"params": refiner_params, "lr": args.lr_refiner})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)

    h50_mean = stats["h50_mean"].to(device=device, dtype=torch.float32)
    ref_mean = stats.get("ref_mean")
    if ref_mean is not None:
        ref_mean = ref_mean.to(device=device, dtype=torch.float32)

    shared_params_for_balance = slot_params[:6] if slot_params else core_bridge_params[:6]
    ema_state: dict[str, float] = {}

    forward_ctx_fn = None
    if args.mode == "full_dit" and not args.synthetic:
        from fastvideo.forward_context import set_forward_context

        forward_ctx_fn = set_forward_context

    print(
        f"[05_train_stage3_subtext] mode={args.mode} K={args.num_subtext_slots} samples={len(samples)} "
        f"slot_params={sum(p.numel() for p in slot_params):,} "
        f"bridge_params={sum(p.numel() for p in core_bridge_params):,} "
        f"refiner_params={sum(p.numel() for p in refiner_params):,}"
    )

    log_path = args.output_dir / "stage3_subtext_log.jsonl"
    log_f = log_path.open("w", encoding="utf-8")
    last_rec: dict[str, Any] = {}

    try:
        for epoch in range(args.epochs):
            bridge.train()
            if args.unfreeze_refiner and hasattr(dit, "token_refiner"):
                dit.token_refiner.train()
            order = list(range(len(samples)))
            random.shuffle(order)
            optimizer.zero_grad(set_to_none=True)

            ep_total = ep_vid = ep_aud = ep_hun = ep_hun_cos = ep_erank = 0.0
            for step_i, s_idx in enumerate(order):
                samp = samples[s_idx]
                s_hc = samp.student_raw_hc.unsqueeze(0).to(device=device, dtype=autocast_dtype)
                t_struct = samp.teacher_struct_h50.unsqueeze(0).to(device=device, dtype=autocast_dtype)
                novel_mask = samp.novel_token_mask.to(device=device)
                v_clean = samp.video_latents.to(device=device, dtype=torch.float32)
                a_clean = samp.audio_latents.to(device=device, dtype=torch.float32)

                ts = sample_h3_shifted_timesteps(device, video_shift=12.0, audio_shift=3.0)
                t_v = float(ts["timestep_vid"].item())
                t_a = float(ts["timestep_aud"].item())
                v_noisy = t_v * v_clean + (1.0 - t_v) * torch.randn_like(v_clean)
                a_noisy = t_a * a_clean + (1.0 - t_a) * torch.randn_like(a_clean)
                v_rows = s2._patchify_video(v_noisy, patch_size).to(autocast_dtype)
                a_rows = s2._pack_audio(a_noisy).to(autocast_dtype)

                _, _, F_lat, H_lat, W_lat = v_clean.shape
                T_aud = int(a_clean.shape[-1])

                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                    prompt_out, subtext_slots = bridge(s_hc, return_parts=True)
                    assert subtext_slots is not None, "Bridge must have Subtext slots enabled for Stage 3"
                    full_student_cond = torch.cat([prompt_out, subtext_slots], dim=1)  # [1, L_raw + K, D]

                    # 1. Mean-Centered Hungarian Set-Matching on newly inferred tokens in x*_structured \ x_raw
                    novel_tgts_l50 = t_struct[0][novel_mask]  # [M, D]
                    hun_l50 = mean_centered_hungarian_set_loss(subtext_slots[0], novel_tgts_l50, teacher_mean=h50_mean)
                    set_loss = hun_l50["loss"]

                    # Also match in post-TokenRefiner DiT readout space (directly as in Subtext arXiv:2611.38550!)
                    if hasattr(dit, "context_embedder") and hasattr(dit, "token_refiner"):
                        def _run_refiner(h_in: torch.Tensor) -> torch.Tensor:
                            ce_w = dit.context_embedder.weight
                            x_ce = dit.context_embedder(h_in.to(ce_w.dtype))
                            if isinstance(x_ce, tuple):
                                x_ce = x_ce[0]
                            if args.mode == "full_dit":
                                if forward_ctx_fn is not None:
                                    with forward_ctx_fn(current_timestep=0, attn_metadata=None):
                                        return dit.token_refiner(x_ce, int(x_ce.shape[1]))
                                return dit.token_refiner(x_ce, int(x_ce.shape[1]))
                            return dit.token_refiner(x_ce)

                        with torch.no_grad():
                            t_ref_struct = _run_refiner(t_struct)
                        s_ref_full = _run_refiner(full_student_cond)
                        s_ref_slots = s_ref_full[0, prompt_out.shape[1] :, :]
                        t_ref_novel = t_ref_struct[0][novel_mask]
                        hun_ref = mean_centered_hungarian_set_loss(s_ref_slots, t_ref_novel, teacher_mean=ref_mean)
                        set_loss = 0.5 * set_loss + 0.5 * hun_ref["loss"]
                        matched_cos = float(hun_ref["mean_matched_cos"].item())
                    else:
                        matched_cos = float(hun_l50["mean_matched_cos"].item())

                    # 2. Asymmetric Frozen Base H3 Video+Audio Target conditioned on x*_structured!
                    L_t = int(t_struct.shape[1])
                    lay_t = build_minimal_t2va_layout(L_t, F_lat, H_lat, W_lat, T_aud, patch_size=patch_size)
                    ut_t, it_t = build_t2va_row_timesteps(int(lay_t["sequence_length"].item()), lay_t["audio_indices"], t_v, t_a)

                    L_s = int(full_student_cond.shape[1])
                    lay_s = build_minimal_t2va_layout(L_s, F_lat, H_lat, W_lat, T_aud, patch_size=patch_size)
                    ut_s, it_s = build_t2va_row_timesteps(int(lay_s["sequence_length"].item()), lay_s["audio_indices"], t_v, t_a)

                    if args.mode == "early_blocks":
                        assert isinstance(dit, MiniMaxH3EarlyBlocks)
                        with torch.no_grad():
                            tv, ta = dit.forward_blocks(
                                v_rows, a_rows, t_struct, ut_t.to(device), it_t.to(device),
                                lay_t["token_tags"].to(device), lay_t["position_ids"].to(device),
                                lay_t["video_indices"].to(device), lay_t["audio_indices"].to(device),
                                lay_t["text_indices"].to(device), return_all_blocks=True, use_checkpointing=False,
                            )
                        sv, sa = dit.forward_blocks(
                            v_rows, a_rows, full_student_cond, ut_s.to(device), it_s.to(device),
                            lay_s["token_tags"].to(device), lay_s["position_ids"].to(device),
                            lay_s["video_indices"].to(device), lay_s["audio_indices"].to(device),
                            lay_s["text_indices"].to(device), return_all_blocks=True, use_checkpointing=True,
                        )
                        v_pred, v_tgt = torch.cat(sv, dim=1), torch.cat(tv, dim=1)
                        a_pred, a_tgt = torch.cat(sa, dim=1), torch.cat(ta, dim=1)
                    else:
                        def _run_dit(enc_h, ut, it, lay):
                            kw = dict(
                                hidden_states=v_rows, audio_hidden_states=a_rows, encoder_hidden_states=enc_h,
                                timestep=ut.to(device), timestep_indices=it.to(device),
                                token_tags=lay["token_tags"].to(device), position_ids=lay["position_ids"].to(device),
                                video_indices=lay["video_indices"].to(device), audio_indices=lay["audio_indices"].to(device),
                                text_indices=lay["text_indices"].to(device),
                            )
                            if forward_ctx_fn is not None:
                                with forward_ctx_fn(current_timestep=ut.to(device), attn_metadata=None):
                                    return dit(**kw)
                            return dit(**kw)

                        with torch.no_grad():
                            v_tgt, a_tgt = _run_dit(t_struct, ut_t, it_t, lay_t)
                        v_pred, a_pred = _run_dit(full_student_cond, ut_s, it_s, lay_s)

                # 3. Video + Audio Velocity + Hungarian Set Loss (skip 3x 50-block autograd.grad in full_dit mode!)
                use_shared = shared_params_for_balance if (args.mode != "full_dit" and step_i % max(1, args.grad_accum) == 0) else None
                loss_res = gradient_balanced_av_velocity_loss(
                    v_pred,
                    v_tgt,
                    a_pred,
                    a_tgt,
                    extra_loss=set_loss,
                    shared_params=use_shared,
                    ema_state=ema_state,
                )
                loss = loss_res["total"]
                assert isinstance(loss, torch.Tensor)
                (loss / max(1, args.grad_accum)).backward()

                ep_total += float(loss.detach().item())
                ep_vid += float(loss_res["loss_vid"].detach().item())
                ep_aud += float(loss_res["loss_aud"].detach().item())
                ep_hun += float(set_loss.detach().item())
                ep_hun_cos += matched_cos
                ep_erank += _slot_effective_rank(subtext_slots[0])

                if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == len(order):
                    torch.nn.utils.clip_grad_norm_(slot_params + core_bridge_params + refiner_params, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            n = max(1, len(order))
            last_rec = {
                "epoch": epoch + 1,
                "loss_total": ep_total / n,
                "loss_vid": ep_vid / n,
                "loss_aud": ep_aud / n,
                "loss_hungarian": ep_hun / n,
                "slot_matched_cos": ep_hun_cos / n,
                "slot_effective_rank": ep_erank / n,
                "lambda_aud": ema_state.get("lambda_aud", 1.0),
                "lambda_set": ema_state.get("lambda_extra", 1.0),
            }
            log_f.write(json.dumps(last_rec) + "\n")
            log_f.flush()
            print(
                f"  [stage3 ep {epoch + 1}/{args.epochs}] total={last_rec['loss_total']:.5f} "
                f"vid={last_rec['loss_vid']:.5f} aud={last_rec['loss_aud']:.5f} "
                f"hun={last_rec['loss_hungarian']:.4f} cos={last_rec['slot_matched_cos']:.4f} "
                f"slot_eRank={last_rec['slot_effective_rank']:.2f}"
            )
    finally:
        log_f.close()

    torch.save(
        {
            "stage": "3_subtext",
            "bridge_name": bridge_name,
            "kwargs": bridge_kwargs,
            "num_subtext_slots": args.num_subtext_slots,
            "state_dict": bridge.state_dict(),
            "metrics": last_rec,
        },
        args.output_dir / "bridge_stage3_subtext.pt",
    )
    if args.unfreeze_refiner:
        s2._export_token_refiner_diffusers(dit, args.output_dir / "token_refiner_stage3_diffusers.safetensors")
    (args.output_dir / "stage3_subtext_metrics.json").write_text(json.dumps(last_rec, indent=2))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[05_train_stage3_subtext] Completed in {time.time() - t0:.1f}s -> {args.output_dir}")


if __name__ == "__main__":
    main()
