#!/usr/bin/env python3
"""dump_gate1_ref.py — Dump exact PyTorch Layer-0 (BF16) and Layer-2 (FP8) reference tensors for Hard Gate 1.

Dumps binary files into `--out-dir` for BOTH S=1024 (with full stage-by-stage intermediate probes)
and S=50688 (full 1080p shape) using the exact same weights & LoRAs as `h3_final_cinema_duo055.iie`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.lib.sprint2_ops import load_sprint2_base_h3_dit


def save_raw(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().contiguous()
    if arr.dtype == torch.bfloat16:
        raw = arr.view(torch.uint16).numpy().tobytes()
    elif arr.dtype == torch.float32:
        raw = arr.numpy().tobytes()
    elif arr.dtype == torch.int32:
        raw = arr.numpy().tobytes()
    elif arr.dtype == torch.uint8:
        raw = arr.numpy().tobytes()
    elif arr.dtype == torch.float64:
        raw = arr.numpy().tobytes()
    else:
        raise TypeError(f"Unsupported dtype {arr.dtype}")
    path.write_bytes(raw)


@torch.no_grad()
def dump_shape(dit, out_dir: Path, S: int, dump_intermediates: bool) -> None:
    from fastvideo.forward_context import set_forward_context

    sub = out_dir / f"S{S}"
    sub.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(42 + S)

    # Realistic hidden state from actual proj_in(randn) (true DiT distribution!)
    v_noise = torch.randn((1, S, 96), generator=gen, dtype=torch.float32)
    x, _ = dit.proj_in(v_noise.to(dev))
    x = x.to(torch.bfloat16)
    u_ts = torch.tensor([0.25, 0.60, 0.999], device=dev, dtype=torch.float32)

    ts_idx_np = np.zeros(S, dtype=np.int32)
    tags_np = np.zeros(S, dtype=np.uint8)
    # First 10% text (tag=1, ts=0), next 5% audio (tag=2, ts=1), next 5% cond video (tag=0, ts=2), rest video (tag=0, ts=0)
    n_txt = max(16, S // 10)
    n_aud = max(16, S // 20)
    n_cnd = max(16, S // 20)
    tags_np[:n_txt] = 1
    ts_idx_np[:n_txt] = 0
    tags_np[n_txt : n_txt + n_aud] = 2
    ts_idx_np[n_txt : n_txt + n_aud] = 1
    tags_np[n_txt + n_aud : n_txt + n_aud + n_cnd] = 0
    ts_idx_np[n_txt + n_aud : n_txt + n_aud + n_cnd] = 2

    ts_idx = torch.from_numpy(ts_idx_np).to(device=dev, dtype=torch.long)
    tok_tags = torch.from_numpy(tags_np).to(device=dev, dtype=torch.long)
    adaln_idx = ts_idx * 3 + tok_tags

    pos_np = np.zeros((S, 3), dtype=np.float64)
    for i in range(S):
        pos_np[i, 0] = float(i // 2040)
        pos_np[i, 1] = float((i % 2040) // 60)
        pos_np[i, 2] = float(i % 60)
    pos_ids = torch.from_numpy(pos_np).to(device=dev, dtype=torch.float64)

    temb = dit.time_proj(u_ts)
    temb = dit.time_embedder(temb.to(dit.time_embedder.fc_in.weight.dtype))  # [3, 2688] FP32
    cos96, sin96 = dit._rotary_for(pos_ids, torch.bfloat16)  # [S, 96] BF16

    save_raw(sub / "x_in.bf16", x[0])
    save_raw(sub / "u_ts.f32", u_ts)
    save_raw(sub / "temb.f32", temb)
    save_raw(sub / "ts_idx.i32", ts_idx.to(torch.int32))
    save_raw(sub / "token_tags.u8", tok_tags.to(torch.uint8))
    save_raw(sub / "adaln_idx.i32", adaln_idx.to(torch.int32))
    save_raw(sub / "pos_ids.f64", pos_ids)
    save_raw(sub / "cos96.bf16", cos96)
    save_raw(sub / "sin96.bf16", sin96)

    meta = {"S": S, "M_t": int(u_ts.shape[0])}

    for blk_id in (0, 2):
        blk = dit.transformer_blocks[blk_id]
        with set_forward_context(current_timestep=0, attn_metadata=None):
            y_ref = blk(x, temb, adaln_idx, (cos96, sin96), S)
        save_raw(sub / f"blk{blk_id}_y_out.bf16", y_ref[0])

        if dump_intermediates:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                t.to(torch.bfloat16) for t in blk.adaln_proj(temb)
            )
            h1 = blk.norm1(x) * (1.0 + scale_msa.index_select(0, adaln_idx)) + shift_msa.index_select(0, adaln_idx)
            q, _ = blk.attn.to_q(h1)
            k, _ = blk.attn.to_k(h1)
            v, _ = blk.attn.to_v(h1)
            q = q.unflatten(-1, (56, 128))
            k = k.unflatten(-1, (56, 128))
            v = v.unflatten(-1, (56, 128))
            q = blk.attn._apply_rotary_emb(blk.attn.norm_q(q), (cos96, sin96))
            k = blk.attn._apply_rotary_emb(blk.attn.norm_k(k), (cos96, sin96))
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False
            ).transpose(1, 2).contiguous().flatten(2, 3).to(torch.bfloat16)
            proj, _ = blk.attn.to_out(attn_out)
            x1 = x + gate_msa.index_select(0, adaln_idx) * proj
            h2 = blk.norm2(x1) * (1.0 + scale_mlp.index_select(0, adaln_idx)) + shift_mlp.index_select(0, adaln_idx)
            fc1_out, _ = blk.ff.fc_in(h2)
            val, gate = fc1_out.chunk(2, dim=-1)
            sw = val * F.silu(gate)
            fc2_out, _ = blk.ff.fc_out(sw)
            y_manual = x1 + gate_mlp.index_select(0, adaln_idx) * fc2_out
            diff = float((y_manual.float() - y_ref.float()).abs().max().item())
            print(f"[dump_gate1_ref] S={S} blk={blk_id}: manual vs blk max_abs_diff={diff:.3e}", flush=True)
            save_raw(sub / f"blk{blk_id}_h1.bf16", h1[0])
            save_raw(sub / f"blk{blk_id}_q.bf16", q[0])
            save_raw(sub / f"blk{blk_id}_k.bf16", k[0])
            save_raw(sub / f"blk{blk_id}_v.bf16", v[0])
            save_raw(sub / f"blk{blk_id}_attn_out.bf16", attn_out[0])
            save_raw(sub / f"blk{blk_id}_x1.bf16", x1[0])
            save_raw(sub / f"blk{blk_id}_sw.bf16", sw[0])

    (sub / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[dump_gate1_ref] Saved S={S} reference tensors to {sub}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--shapes", type=str, default="1024,50688")
    args = ap.parse_args()

    lora_specs = []
    for item in args.lora:
        p, s = item.rsplit(":", 1)
        lora_specs.append((p, float(s)))

    dit = load_sprint2_base_h3_dit(
        args.model_dir,
        subfolder="transformer",
        quant_mode="nvlabs_fp8_no_fc2",
        adaln_rank=24,
        boundary_bf16_layers=2,
        enable_fusions=False,
        device="cuda",
        lora_specs=lora_specs or None,
    )

    for s_str in args.shapes.split(","):
        S = int(s_str.strip())
        dump_shape(dit, args.out_dir, S, dump_intermediates=(S <= 2048))


if __name__ == "__main__":
    main()
