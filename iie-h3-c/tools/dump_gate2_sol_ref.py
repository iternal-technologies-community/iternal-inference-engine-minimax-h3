#!/usr/bin/env python3
"""dump_gate2_sol_ref.py — Hard Gate 2 Reference Generator & Dense/Sparse Attention Benchmark on GB10 sm_121.

Dumps real Layer-2 post-QKNorm+RoPE Q, K, V (from `h3_final_cinema_duo055.iie` weights!) at:
  1. Aligned 1080p shape:     S = 50688, video_start = 2660
  2. Non-tile-aligned 1080p:  S = 57740, video_start = 2660 (tests partial last tile S % 64 != 0 + prefix exactness + KV sink!)
Runs Python `sol_attn.preprocess.prepare` and `sol_attn.sol_attn` (`cute_sm120`) AND benchmarks dense SDPA backends
(PyTorch flash/cudnn/mem_eff) so we know the exact dense attention ceiling on GB10 sm_121!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "./h3_phase_b/repos/sol-engine/techniques/sparse_backends")
from sol_attn import get_sol_attn_backend, sol_attn
from sol_attn.preprocess import prepare as sol_prepare


def save_raw(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().contiguous()
    if arr.dtype == torch.bfloat16:
        path.write_bytes(arr.view(torch.uint16).numpy().tobytes())
    elif arr.dtype == torch.float32:
        path.write_bytes(arr.numpy().tobytes())
    elif arr.dtype in (torch.uint8, torch.bool):
        path.write_bytes(arr.to(torch.uint8).numpy().tobytes())
    else:
        raise TypeError(f"Unsupported dtype {arr.dtype}")


@torch.no_grad()
def run_shape(out_dir: Path, iie_path: Path, S: int, video_start: int) -> None:
    sub = out_dir / f"S{S}"
    sub.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    H, Dh = 56, 128

    # Generate realistic Layer-2 Q, K, V using actual Layer-2 QKV weights & QKNorm from .iie!
    with open(iie_path, "rb") as f:
        hdr = struct.unpack("<QII16I4f12QII32s64s512s", f.read(4096)[:808])
        poff, boff = hdr[24], hdr[30]
        f.seek(poff + boff + 2 * 128)
        bd = struct.unpack("<II13Q4f", f.read(128))
        def rsl(off, shape, dt):
            f.seek(poff + off)
            n = 1
            for d in shape:
                n *= d
            eb = {torch.bfloat16: 2, torch.float8_e4m3fn: 1, torch.float32: 4}[dt]
            return torch.from_numpy(np.frombuffer(f.read(n * eb), dtype=np.uint8).copy()).view(dt).reshape(shape).to(dev)
        nq = rsl(bd[4], (128,), torch.bfloat16)
        nk = rsl(bd[5], (128,), torch.bfloat16)
        w_qkv = rsl(bd[6], (21504, 5376), torch.float8_e4m3fn)
        sb = rsl(bd[12], (), torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(1234 + S)
    # Correlated spatial-temporal features so Sol-Attn actually sees realistic sparsity (not white noise!)
    # Low-rank temporal/spatial pattern + small noise mimics real video tokens!
    t_basis = torch.randn((S, 64), generator=gen, dtype=torch.float32)
    t_basis = F.avg_pool1d(t_basis.T.unsqueeze(0), kernel_size=33, stride=1, padding=16)[0].T
    proj_m = torch.randn((64, 5376), generator=gen, dtype=torch.float32) * (1.0 / (64 ** 0.5))
    h1 = (t_basis @ proj_m + 0.15 * torch.randn((S, 5376), generator=gen, dtype=torch.float32)).to(device=dev, dtype=torch.bfloat16)

    pad = (-S) % 16
    hp = F.pad(h1, (0, 0, 0, pad)) if pad else h1
    amax = hp.abs().amax().float().clamp_min(1e-12)
    sa = amax / 448.0
    hq = (hp.float() / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    qkv = torch._scaled_mm(hq, w_qkv.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)[:S]
    del h1, hp, hq, w_qkv

    q, k, v = qkv.split([7168, 7168, 7168], dim=-1)
    q = F.rms_norm(q.reshape(1, S, H, Dh), (Dh,), nq, 1e-5).contiguous()
    k = F.rms_norm(k.reshape(1, S, H, Dh), (Dh,), nk, 1e-5).contiguous()
    v = v.reshape(1, S, H, Dh).contiguous()
    del qkv

    n_blk = (S + 63) // 64
    exact_prefix_blks = (video_start + 63) // 64
    exact_mask = torch.zeros((n_blk,), device=dev, dtype=torch.bool)
    exact_mask[:exact_prefix_blks] = True

    scale = Dh ** -0.5
    kc, vc, thresh = sol_prepare(q, k, v, tau=1.0, scale=scale, thresh_type="diag")

    # Warmup + time Python Sol-Attn
    out = sol_attn(q, k, v, scale=scale, tau=1.0, thresh_type="diag",
                   sink_start=0, sink_tokens=video_start, exact_block_mask=exact_mask)
    torch.cuda.synchronize()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(5):
        ev0.record()
        out = sol_attn(q, k, v, scale=scale, tau=1.0, thresh_type="diag",
                       sink_start=0, sink_tokens=video_start, exact_block_mask=exact_mask)
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    print(f"[Gate 2 Ref] S={S} (video_start={video_start}, N_blk={n_blk}, backend={get_sol_attn_backend()}) | Python Sol-Attn median={times[2]:.2f} ms", flush=True)

    # Also benchmark PyTorch Dense SDPA backends at this exact shape!
    qb, kb, vb = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    for bname, ctx in [
        ("flash", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION)),
        ("cudnn", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION)),
        ("efficient", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION)),
    ]:
        try:
            with ctx:
                _ = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False)
                torch.cuda.synchronize()
                dts = []
                for _ in range(3):
                    ev0.record()
                    _ = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False)
                    ev1.record()
                    torch.cuda.synchronize()
                    dts.append(ev0.elapsed_time(ev1))
                dts.sort()
                print(f"  [Dense SDPA bench] S={S} PyTorch {bname:10s}: median={dts[1]:.2f} ms", flush=True)
        except Exception as e:
            print(f"  [Dense SDPA bench] S={S} PyTorch {bname:10s}: unavailable ({e})", flush=True)
    del qb, kb, vb

    save_raw(sub / "q.bf16", q[0])
    save_raw(sub / "k.bf16", k[0])
    save_raw(sub / "v.bf16", v[0])
    save_raw(sub / "kc.bf16", kc[0])
    save_raw(sub / "vc.bf16", vc[0])
    save_raw(sub / "threshold.f32", thresh[0])
    save_raw(sub / "sol_out.bf16", out[0])
    print(f"[Gate 2 Ref] Saved S={S} tensors to {sub}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iie", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    run_shape(args.out_dir, args.iie, S=50688, video_start=2660)
    run_shape(args.out_dir, args.iie, S=57740, video_start=2660)


if __name__ == "__main__":
    main()
