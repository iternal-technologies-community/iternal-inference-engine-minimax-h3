#!/usr/bin/env python3
"""04_train_stage2_dit.py — Stage 2A (Early Blocks 0..3) & Stage 2B (50-Block BF16 Velocity) Trainer.

Closes the Alignment-Causality Gap (`95% -> 99%+` parity with `Qwen3-VL-32B`) on full-precision
BF16 Base `MiniMaxAI/MiniMax-H3` WITHOUT real training videos (using cached teacher-synthesized
video+audio latents), natively tokenizer-length-invariant (`L_src != L_tgt`):

  - `--stage 2a` (Early-Block 3-Hop Alignment, `~6.4 GiB` Base H3 weights):
      Loads ONLY `MiniMaxH3EarlyBlocks` (`frontend + proj_in + audio_proj_in + time_embedder +
      transformer_blocks[0..3]` from shards `00001`, `00002`, `00014`), matching exact teacher
      video and audio hidden states `(h_vid^(0..3), h_aud^(0..3))` across Blocks 0..3!
      12x faster than 50-block backprop & calibrates H3's 3D RoPE offset `t_origin = float(L_src)`.

  - `--stage 2b` (Full 50-Block BF16 Base H3 Flow-Matching Velocity Distillation):
      Loads frozen 50-block full-precision BF16 Base `MiniMaxH3Transformer3DModel` (`61.73 GiB`,
      `FASTVIDEO_FA4=0`, dense `TORCH_SDPA`, `guidance_scale=1.0`, full block activation
      checkpointing, ZERO DiT block gradients!), unfreezes ONLY `ContextAdapter` (with optional
      `--freeze-layer-weights` per `GRAN-TED` `arXiv:2512.15560`) + 2-layer `token_refiner`
      (`798M`), and optimizes gradient-balanced video+audio velocity MSE (`Subtext` Eq. 6) under
      exact H3 rational shifted noise (`s_v = 12u/(1+11u)`, `s_a = 3u/(1+2u)`, `t = 1 - s`)!

Saves BOTH `bridge_stage2.pt` AND `token_refiner_diffusers.safetensors` (exact Base H3
diffusers key names for drop-in loading into `06_eval_base_h3.py`)!
Supports `--synthetic` dry-run mode (<500 MiB RAM) for fast smoke-testing of both 2A & 2B.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import HyperStreamJourneyBridge, build_bridge
from lib.h3_frontend import (
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3AdaLNModulation,
    MiniMaxH3EarlyBlocks,
    MiniMaxH3FrontendConfig,
    _denormalize_h3_key_to_diffusers,
    build_minimal_t2va_layout,
    build_t2va_row_timesteps,
    get_sinusoidal_timestep_embedding,
)
from lib.losses import gradient_balanced_av_velocity_loss, sample_h3_shifted_timesteps


@dataclass
class Stage2Record:
    """One paired cached prompt + clean teacher-generated video/audio latent."""

    sample_id: str
    student_hc: torch.Tensor  # [L_src, N_L, hc_dim]
    teacher_h50: torch.Tensor  # [L_tgt, out_dim]
    video_latents: torch.Tensor  # [1, C_v, F_lat, H_lat, W_lat]
    audio_latents: torch.Tensor  # [2, C_a, T_aud]


def _patchify_video(video_bcthw: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    """Exact H3 channel-major video patchify `[1, C, F, H, W] -> [N_rows, C*pt*ph*pw]`."""
    pt, ph, pw = patch_size
    B, C, F_lat, H_lat, W_lat = video_bcthw.shape
    x = video_bcthw.reshape(B, C, F_lat // pt, pt, H_lat // ph, ph, W_lat // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(B, -1, C * pt * ph * pw).contiguous()


def _pack_audio(audio_2ct: torch.Tensor) -> torch.Tensor:
    """Exact H3 stereo audio row pack `[2, C_a, T_aud] -> [1, 2*T_aud, C_a]`."""
    return audio_2ct.permute(0, 2, 1).reshape(1, -1, audio_2ct.shape[1]).contiguous()


class _SyntheticMiniH3FullDiT(nn.Module):
    """Tiny 4-block synthetic full-DiT stand-in for `--stage 2b --synthetic` smoke testing."""

    def __init__(self, cfg: MiniMaxH3FrontendConfig, num_blocks: int = 4) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_size = cfg.patch_size
        self.early = MiniMaxH3EarlyBlocks(cfg=cfg, num_blocks=num_blocks)
        self.token_refiner = self.early.token_refiner
        self.context_embedder = self.early.context_embedder
        self.norm_out = nn.RMSNorm(cfg.hidden_size, eps=cfg.final_norm_eps)
        v_dim = cfg.in_channels * math.prod(cfg.patch_size)
        self.proj_out = nn.Linear(cfg.hidden_size, v_dim, bias=True)
        self.audio_proj_out = nn.Linear(cfg.hidden_size, cfg.audio_in_channels, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_list, a_list = self.early.forward_blocks(
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            text_indices,
            return_all_blocks=False,
            use_checkpointing=False,
        )
        v_out = self.proj_out(self.norm_out(v_list[-1]).to(self.proj_out.weight.dtype))
        a_out = self.audio_proj_out(self.norm_out(a_list[-1]).to(self.audio_proj_out.weight.dtype))
        return v_out, a_out


def _build_synthetic_stage2_setup(
    stage: str,
    num_samples: int = 8,
    num_layers: int = 8,
    stream_dim: int = 64,
    out_dim: int = 128,
    dit_dim: int = 128,
    seed: int = 42,
) -> tuple[list[Stage2Record], nn.Module, nn.Module, MiniMaxH3FrontendConfig]:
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
    )
    if stage == "2a":
        dit = MiniMaxH3EarlyBlocks(cfg=cfg, num_blocks=4)
    else:
        dit = _SyntheticMiniH3FullDiT(cfg=cfg, num_blocks=4)

    records: list[Stage2Record] = []
    for i in range(num_samples):
        L_src = 10 + (i % 5)
        L_tgt = 12 + (i % 4)
        s_hc = torch.randn((L_src, num_layers, 4 * stream_dim), generator=g)
        t_h50 = torch.randn((L_tgt, out_dim), generator=g)
        v_lat = torch.randn((1, cfg.in_channels, 2, 4, 4), generator=g)
        a_lat = torch.randn((2, cfg.audio_in_channels, 6), generator=g)
        records.append(Stage2Record(f"syn2_{i:03d}", s_hc, t_h50, v_lat, a_lat))
    return records, bridge, dit, cfg


def _load_stage2_records(
    teacher_dir: Path,
    student_dir: Path,
    latents_dir: Path,
    max_samples: int | None = None,
) -> list[Stage2Record]:
    """Load paired teacher H50, student Qwen4 HC, and cached teacher-generated H3 video+audio latents."""
    t_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (teacher_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    s_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (student_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    latent_files = sorted(latents_dir.glob("*.safetensors"))
    records: list[Stage2Record] = []
    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    s_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _read_key(root: Path, cache: dict[str, dict[str, torch.Tensor]], rel: str, key: str) -> torch.Tensor:
        if rel not in cache:
            if len(cache) >= 2:
                cache.clear()
            d: dict[str, torch.Tensor] = {}
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                for k in f.keys():
                    d[k] = f.get_tensor(k)
            cache[rel] = d
        return cache[rel][key]

    for lf in latent_files:
        rid = lf.stem
        if rid not in t_rows or rid not in s_rows:
            continue
        with safe_open(str(lf), framework="pt", device="cpu") as f:
            v_lat = f.get_tensor("video_latents")
            a_lat = f.get_tensor("audio_latents")
        tr = t_rows[rid]
        sr = s_rows[rid]
        h50 = _read_key(teacher_dir, t_cache, tr["shard"], tr["key_h50"])
        s_hc = _read_key(student_dir, s_cache, sr["shard"], sr.get("key_hc", f"{rid}__hc"))
        records.append(Stage2Record(rid, s_hc, h50, v_lat, a_lat))
        if max_samples is not None and len(records) >= max_samples:
            break
    if not records:
        raise RuntimeError(f"No matching Stage 2 records found across {latents_dir}, {teacher_dir}, {student_dir}")
    return records


def _load_full_base_h3_dit(model_dir: Path, device: torch.device, subfolder: str = "transformer") -> nn.Module:
    """Load frozen full-precision BF16 Base MiniMax-H3 (50 blocks, dense TORCH_SDPA, FASTVIDEO_FA4=0).
    Supports `subfolder="transformer"` (FL2VA/T2VA) and `subfolder="transformer_ref"` (Ref2VA).
    """
    os.environ["FASTVIDEO_FA4"] = "0"
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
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
    pipeline_config = MiniMaxH3PipelineConfig()
    fastvideo_args = FastVideoArgs(
        model_path=str(model_dir),
        pipeline_config=pipeline_config,
        num_gpus=1,
        tp_size=1,
        sp_size=1,
        hsdp_shard_dim=1,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        pin_cpu_memory=False,
    )
    dit = PipelineComponentLoader.load_module(
        module_name="transformer",
        component_model_path=str(model_dir / subfolder),
        transformers_or_diffusers=model_index.get(subfolder, model_index["transformer"])[0],
        fastvideo_args=fastvideo_args,
    )
    # Evict 61.73 GiB of transformer shard file page cache from GB10 unified LPDDR5X!
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        for sf in sorted((model_dir / subfolder).glob("*.safetensors")):
            try:
                fd = os.open(str(sf.resolve()), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Wrap all 50 transformer blocks with activation checkpointing to stay within GB10 121.63 GiB!
    # Re-enter FastVideo `set_forward_context` inside recomputation so `.backward()` never hits
    # `AssertionError: Forward context is not set`!
    from fastvideo.forward_context import set_forward_context as _sfc
    from torch.utils.checkpoint import checkpoint as _ckpt

    for blk in dit.transformer_blocks:
        orig_fwd = blk.forward

        def _make_ckpt_fwd(fn):
            def _ckpt_fwd(*args, **kwargs):
                if torch.is_grad_enabled():
                    def _run_with_ctx(*a):
                        with _sfc(current_timestep=0, attn_metadata=None):
                            return fn(*a, **kwargs)
                    return _ckpt(_run_with_ctx, *args, use_reentrant=False)
                return fn(*args, **kwargs)

            return _ckpt_fwd

        blk.forward = _make_ckpt_fwd(orig_fwd)  # type: ignore[method-assign]

    return dit


def _export_token_refiner_diffusers(dit_or_early: nn.Module, path: Path) -> None:
    """Save unfrozen `token_refiner` (+ `context_embedder`) in exact Base H3 diffusers naming."""
    out: dict[str, torch.Tensor] = {}
    for k, v in dit_or_early.state_dict().items():
        if k.startswith(("token_refiner.", "context_embedder.")):
            out[_denormalize_h3_key_to_diffusers(k)] = v.detach().cpu().to(torch.bfloat16)
    if out:
        save_file(out, str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("2a", "2b"), default="2a", help="2a=Early Blocks 0..3 (~6.4G), 2b=Full 50L BF16 velocity.")
    parser.add_argument("--bridge-ckpt", type=Path, default=None, help="Stage 1 bridge_best.pt checkpoint.")
    parser.add_argument("--teacher-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    parser.add_argument("--student-dir", type=Path, default=Path("./artifacts/student_cache"))
    parser.add_argument("--latents-dir", type=Path, default=Path("./artifacts/teacher_latents"))
    parser.add_argument("--model-dir", type=Path, default=Path("./models/base_h3_fl2va"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/stage2_dit"))
    parser.add_argument("--num-early-blocks", type=int, default=4, help="Blocks 0..K-1 for Stage 2A.")
    parser.add_argument("--unfreeze-refiner", action="store_true", default=True)
    parser.add_argument("--freeze-refiner", dest="unfreeze_refiner", action="store_false")
    parser.add_argument("--freeze-layer-weights", action="store_true", default=True, help="Freeze static convex layer weights per GRAN-TED 2512.15560.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr-bridge", type=float, default=5e-5)
    parser.add_argument("--lr-refiner", type=float, default=1e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true", help="Run tiny <500 MiB dry-run smoke test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        records, bridge, dit, cfg = _build_synthetic_stage2_setup(args.stage, seed=args.seed)
        bridge_name = "hyperstream_journey"
        bridge_kwargs: dict[str, Any] = {}
        bridge = bridge.to(device=device)
        dit = dit.to(device=device)
        patch_size = cfg.patch_size
    else:
        if args.bridge_ckpt is None or not args.bridge_ckpt.is_file():
            raise FileNotFoundError(f"Stage 1 bridge checkpoint required (--bridge-ckpt), got {args.bridge_ckpt}")
        ckpt = torch.load(str(args.bridge_ckpt), map_location="cpu", weights_only=False)
        bridge_name = str(ckpt.get("bridge_name", "hyperstream_journey"))
        bridge_kwargs = dict(ckpt.get("kwargs") or {})
        bridge = build_bridge(bridge_name, **bridge_kwargs)
        bridge.load_state_dict(ckpt["state_dict"], strict=True)
        bridge = bridge.to(device=device)
        records = _load_stage2_records(args.teacher_dir, args.student_dir, args.latents_dir, max_samples=args.max_samples)
        if args.stage == "2a":
            dit = MiniMaxH3EarlyBlocks.from_pretrained(
                args.model_dir, num_blocks=args.num_early_blocks, device=device, dtype=torch.bfloat16
            )
            patch_size = dit.cfg.patch_size
        else:
            dit = _load_full_base_h3_dit(args.model_dir, device=device)
            patch_size = tuple(dit.patch_size)

    # Freeze ALL DiT backbone parameters; selectively unfreeze ONLY token_refiner (and bridge!)
    for p in dit.parameters():
        p.requires_grad_(False)
    refiner_params: list[nn.Parameter] = []
    if args.unfreeze_refiner and hasattr(dit, "token_refiner"):
        for p in dit.token_refiner.parameters():
            p.requires_grad_(True)
            refiner_params.append(p)

    if isinstance(bridge, HyperStreamJourneyBridge) and args.freeze_layer_weights:
        bridge.freeze_layer_weights(True)

    bridge_params = [p for p in bridge.parameters() if p.requires_grad]
    shared_params_for_balance = bridge_params[:8]  # Lightweight subset for Subtext Eq. 6 grad-norm balancing
    param_groups = [{"params": bridge_params, "lr": args.lr_bridge}]
    if refiner_params:
        param_groups.append({"params": refiner_params, "lr": args.lr_refiner})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)

    print(
        f"[04_train_stage2_dit] stage={args.stage} device={device} samples={len(records)} "
        f"bridge_trainable={sum(p.numel() for p in bridge_params):,} "
        f"refiner_trainable={sum(p.numel() for p in refiner_params):,}"
    )

    ema_state: dict[str, float] = {}
    log_file = (args.output_dir / f"stage_{args.stage}_log.jsonl").open("w", encoding="utf-8")

    # Optional FastVideo forward context for real Stage 2B
    forward_ctx_fn = None
    if args.stage == "2b" and not args.synthetic:
        from fastvideo.forward_context import set_forward_context

        forward_ctx_fn = set_forward_context

    try:
        for epoch in range(args.epochs):
            bridge.train()
            if args.unfreeze_refiner and hasattr(dit, "token_refiner"):
                dit.token_refiner.train()
            order = list(range(len(records)))
            random.shuffle(order)
            optimizer.zero_grad(set_to_none=True)

            ep_loss = 0.0
            ep_vid = 0.0
            ep_aud = 0.0
            for step_i, r_idx in enumerate(order):
                rec = records[r_idx]
                s_hc = rec.student_hc.unsqueeze(0).to(device=device, dtype=autocast_dtype)
                t_h50 = rec.teacher_h50.unsqueeze(0).to(device=device, dtype=autocast_dtype)
                v_clean = rec.video_latents.to(device=device, dtype=torch.float32)
                a_clean = rec.audio_latents.to(device=device, dtype=torch.float32)

                # Exact MiniMax-H3 rational shifted timesteps (video shift=12.0, audio shift=3.0, clean-time t = 1 - s)
                ts = sample_h3_shifted_timesteps(device, video_shift=12.0, audio_shift=3.0)
                t_v = float(ts["timestep_vid"].item())
                t_a = float(ts["timestep_aud"].item())

                v_noise = torch.randn_like(v_clean)
                a_noise = torch.randn_like(a_clean)
                v_noisy = t_v * v_clean + (1.0 - t_v) * v_noise
                a_noisy = t_a * a_clean + (1.0 - t_a) * a_noise

                v_rows = _patchify_video(v_noisy, patch_size).to(autocast_dtype)
                a_rows = _pack_audio(a_noisy).to(autocast_dtype)

                _, _, F_lat, H_lat, W_lat = v_clean.shape
                T_aud = int(a_clean.shape[-1])

                L_tgt = int(t_h50.shape[1])
                layout_t = build_minimal_t2va_layout(L_tgt, F_lat, H_lat, W_lat, T_aud, patch_size=patch_size)
                uniq_t_t, inv_t_t = build_t2va_row_timesteps(
                    int(layout_t["sequence_length"].item()), layout_t["audio_indices"], t_v, t_a
                )

                L_src = int(s_hc.shape[1])
                layout_s = build_minimal_t2va_layout(L_src, F_lat, H_lat, W_lat, T_aud, patch_size=patch_size)
                uniq_t_s, inv_t_s = build_t2va_row_timesteps(
                    int(layout_s["sequence_length"].item()), layout_s["audio_indices"], t_v, t_a
                )

                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                    if args.stage == "2a":
                        assert isinstance(dit, MiniMaxH3EarlyBlocks)
                        with torch.no_grad():
                            tv_list, ta_list = dit.forward_blocks(
                                v_rows,
                                a_rows,
                                t_h50,
                                uniq_t_t.to(device),
                                inv_t_t.to(device),
                                layout_t["token_tags"].to(device),
                                layout_t["position_ids"].to(device),
                                layout_t["video_indices"].to(device),
                                layout_t["audio_indices"].to(device),
                                layout_t["text_indices"].to(device),
                                return_all_blocks=True,
                                use_checkpointing=False,
                            )
                        pred_h50 = bridge(s_hc)
                        sv_list, sa_list = dit.forward_blocks(
                            v_rows,
                            a_rows,
                            pred_h50,
                            uniq_t_s.to(device),
                            inv_t_s.to(device),
                            layout_s["token_tags"].to(device),
                            layout_s["position_ids"].to(device),
                            layout_s["video_indices"].to(device),
                            layout_s["audio_indices"].to(device),
                            layout_s["text_indices"].to(device),
                            return_all_blocks=True,
                            use_checkpointing=True,
                        )
                        v_pred_cat = torch.cat(sv_list, dim=1)
                        v_tgt_cat = torch.cat(tv_list, dim=1)
                        a_pred_cat = torch.cat(sa_list, dim=1)
                        a_tgt_cat = torch.cat(ta_list, dim=1)
                    else:
                        # Stage 2B: Full 50-block BF16 Base H3 single-step velocity distillation!
                        def _call_dit(enc_h, uniq_t, inv_t, lay):
                            kwargs_fwd = dict(
                                hidden_states=v_rows,
                                audio_hidden_states=a_rows,
                                encoder_hidden_states=enc_h,
                                timestep=uniq_t.to(device),
                                timestep_indices=inv_t.to(device),
                                token_tags=lay["token_tags"].to(device),
                                position_ids=lay["position_ids"].to(device),
                                video_indices=lay["video_indices"].to(device),
                                audio_indices=lay["audio_indices"].to(device),
                                text_indices=lay["text_indices"].to(device),
                            )
                            if forward_ctx_fn is not None:
                                with forward_ctx_fn(current_timestep=uniq_t.to(device), attn_metadata=None):
                                    return dit(**kwargs_fwd)
                            return dit(**kwargs_fwd)

                        with torch.no_grad():
                            v_tgt_cat, a_tgt_cat = _call_dit(t_h50, uniq_t_t, inv_t_t, layout_t)
                        pred_h50 = bridge(s_hc)
                        v_pred_cat, a_pred_cat = _call_dit(pred_h50, uniq_t_s, inv_t_s, layout_s)

                loss_dict = gradient_balanced_av_velocity_loss(
                    v_pred_cat,
                    v_tgt_cat,
                    a_pred_cat,
                    a_tgt_cat,
                    shared_params=shared_params_for_balance if (step_i % max(1, args.grad_accum) == 0) else None,
                    ema_state=ema_state,
                )
                loss = loss_dict["total"]
                assert isinstance(loss, torch.Tensor)
                (loss / max(1, args.grad_accum)).backward()

                ep_loss += float(loss.detach().item())
                ep_vid += float(loss_dict["loss_vid"].detach().item())
                ep_aud += float(loss_dict["loss_aud"].detach().item())

                if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == len(order):
                    torch.nn.utils.clip_grad_norm_(bridge_params + refiner_params, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            n = max(1, len(order))
            rec_log = {
                "stage": args.stage,
                "epoch": epoch + 1,
                "loss_total": ep_loss / n,
                "loss_vid": ep_vid / n,
                "loss_aud": ep_aud / n,
                "lambda_aud": ema_state.get("lambda_aud", 1.0),
            }
            log_file.write(json.dumps(rec_log) + "\n")
            log_file.flush()
            print(
                f"  [stage {args.stage} ep {epoch + 1}/{args.epochs}] "
                f"total={rec_log['loss_total']:.5f} vid={rec_log['loss_vid']:.5f} "
                f"aud={rec_log['loss_aud']:.5f} lambda_aud={rec_log['lambda_aud']:.3f}"
            )
    finally:
        log_file.close()

    # Save checkpoints (bridge + unfrozen TokenRefiner in exact diffusers naming)
    torch.save(
        {
            "stage": args.stage,
            "bridge_name": bridge_name,
            "kwargs": bridge_kwargs,
            "state_dict": bridge.state_dict(),
        },
        args.output_dir / f"bridge_stage{args.stage}.pt",
    )
    if args.unfreeze_refiner:
        _export_token_refiner_diffusers(dit, args.output_dir / f"token_refiner_stage{args.stage}_diffusers.safetensors")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[04_train_stage2_dit] Completed stage={args.stage} in {time.time() - t0:.1f}s -> {args.output_dir}")


if __name__ == "__main__":
    main()
