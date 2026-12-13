#!/usr/bin/env python3
"""export_sol_attn_sm120.py — Phase 2 CuTe AOT C Export of NVlabs `SolAttnForwardSm120` (`sm_120`/`sm_121`).

Compiles TWO dynamic-sequence-length C-callable object files + C headers:
  1. `sol_attn_sm120_masked.{h,o}`   (with `exact_block_mask [N_blk]` uint8 — required for Exact-Prefix Safety Contract!)
  2. `sol_attn_sm120_unmasked.{h,o}` (with `exact_block_mask = None`)

Zero Python, zero Triton, zero CuteDSL JIT at runtime! Links directly into `libiie_h3_c.so`
with `libcuda_dialect_runtime_static.a`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, "./h3_phase_b/repos/sol-engine/techniques/sparse_backends")

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from sol_attn.sm120 import make_kernel


def export_variant(out_dir: Path, name: str, with_mask: bool, heads: int = 56, head_dim: int = 128) -> None:
    op = make_kernel()

    # Dynamic sequence length T and dynamic block count N_blk = ceil(T/64), B=1, H=56, D=128
    T = cute.sym_int32()
    N_blk = cute.sym_int32()

    # Contiguous BTHD: stride_order=(3, 2, 1, 0) -> D stride 1, H stride D, T stride H*D, B stride T*H*D
    q = make_fake_compact_tensor(cutlass.BFloat16, (1, T, heads, head_dim), stride_order=(3, 2, 1, 0), assumed_align=16)
    k = make_fake_compact_tensor(cutlass.BFloat16, (1, T, heads, head_dim), stride_order=(3, 2, 1, 0), assumed_align=16)
    v = make_fake_compact_tensor(cutlass.BFloat16, (1, T, heads, head_dim), stride_order=(3, 2, 1, 0), assumed_align=16)
    o = make_fake_compact_tensor(cutlass.BFloat16, (1, T, heads, head_dim), stride_order=(3, 2, 1, 0), assumed_align=16)

    kc = make_fake_compact_tensor(cutlass.BFloat16, (1, N_blk, heads, head_dim), stride_order=(3, 2, 1, 0), assumed_align=16)
    vc = make_fake_compact_tensor(cutlass.BFloat16, (1, N_blk, heads, head_dim), stride_order=(3, 2, 1, 0), assumed_align=16)

    threshold = make_fake_compact_tensor(cutlass.Float32, (1, N_blk, heads), stride_order=(2, 1, 0), assumed_align=16)
    lse = make_fake_compact_tensor(cutlass.Float32, (1, T, heads), stride_order=(2, 1, 0), assumed_align=16)

    mask = (
        make_fake_compact_tensor(cutlass.Uint8, (N_blk,), stride_order=(0,), assumed_align=1)
        if with_mask
        else None
    )
    stream = make_fake_stream()

    print(f"[export_sol_attn_sm120] Compiling `{name}` (with_mask={with_mask}, H={heads}, D={head_dim})...", flush=True)
    compiled = cute.compile(
        op,
        q, k, v, o, kc, vc, threshold, lse,
        cutlass.Float32(0.0883883476),
        cutlass.Int32(0),
        cutlass.Int32(0),
        mask,
        stream,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    compiled.export_to_c(str(out_dir), name, function_prefix=name)
    h_path = out_dir / f"{name}.h"
    o_path = out_dir / f"{name}.o"
    print(f"[export_sol_attn_sm120] Exported {h_path} ({h_path.stat().st_size} B) + {o_path} ({o_path.stat().st_size} B)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("./iie-h3-c/aot/build"))
    args = ap.parse_args()

    export_variant(args.out_dir, "sol_attn_sm120_masked", with_mask=True)
    export_variant(args.out_dir, "sol_attn_sm120_unmasked", with_mask=False)


if __name__ == "__main__":
    main()
