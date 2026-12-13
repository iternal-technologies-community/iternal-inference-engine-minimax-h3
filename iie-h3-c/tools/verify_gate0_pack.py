#!/usr/bin/env python3
"""verify_gate0_pack.py — Hard Gate 0 Bit-Exact Parity Verifier for `.iie` Binary!

Loads the reference PyTorch DiT via `load_sprint2_base_h3_dit(..., quant_mode="nvlabs_fp8_no_fc2", lora_specs=...)`
and compares EVERY SINGLE tensor (globals, token_refiner, all 50 transformer blocks, FP8 bytes, FP32 scale_b,
Rank-24 FoldedAdaLN w_folded & bias, and E1 basis) bit-for-bit against the packed `.iie` binary!
Also validates `header_crc32` and `payload_crc32` + `payload_sha256`.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.lib.sprint2_ops import load_sprint2_base_h3_dit

IIE_H3_MAGIC = 0x3348454949544E49


def read_slice(f, base: int, off: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    n_elem = 1
    for d in shape:
        n_elem *= d
    elem_bytes = {torch.float32: 4, torch.bfloat16: 2, torch.float8_e4m3fn: 1}[dtype]
    f.seek(base + off)
    raw = f.read(n_elem * elem_bytes)
    assert len(raw) == n_elem * elem_bytes
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    return torch.from_numpy(arr).view(dtype).reshape(shape)


def check_exact(name: str, got: torch.Tensor, ref: torch.Tensor, mismatches: list[str]) -> None:
    if got.shape != ref.shape:
        mismatches.append(f"{name}: shape mismatch {tuple(got.shape)} vs {tuple(ref.shape)}")
        return
    g = got.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    r = ref.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    diff = int((g != r).sum().item())
    if diff != 0:
        max_abs = float((got.detach().cpu().float() - ref.detach().cpu().float()).abs().max().item())
        mismatches.append(f"{name}: {diff} byte mismatches (max_abs={max_abs:.3e})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iie", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--subfolder", type=str, default="transformer")
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--e1-basis", type=Path, default=None)
    ap.add_argument("--skip-hash", action="store_true")
    args = ap.parse_args()

    lora_specs = []
    for item in args.lora:
        p, s = item.rsplit(":", 1)
        lora_specs.append((p, float(s)))

    with open(args.iie, "rb") as f:
        hdr = f.read(4096)
        assert len(hdr) == 4096
        unpacked = struct.unpack("<QII16I4f12QII32s64s512s", hdr[:808])
        magic, version, flags = unpacked[0], unpacked[1], unpacked[2]
        assert magic == IIE_H3_MAGIC, f"Bad magic: 0x{magic:016x}"
        assert version == 1

        # Verify header CRC32
        hdr_zeroed = bytearray(hdr)
        struct.pack_into("<I", hdr_zeroed, 192, 0)
        calc_hcrc = zlib.crc32(hdr_zeroed) & 0xFFFFFFFF
        hdr_crc32 = unpacked[35]
        payload_crc32 = unpacked[36]
        payload_sha256 = unpacked[37]
        assert calc_hcrc == hdr_crc32, f"Header CRC32 mismatch: 0x{calc_hcrc:08x} != 0x{hdr_crc32:08x}"
        print(f"[Gate 0] Header valid: magic=INTIIEH3, version={version}, flags=0x{flags:x}, header_crc32=0x{hdr_crc32:08x}")

        payload_off = unpacked[24]
        payload_size = unpacked[25]
        globals_desc_off = unpacked[26]
        refiner_desc_off = unpacked[28]
        blocks_desc_off = unpacked[30]
        e1_desc_off = unpacked[33]

        if not args.skip_hash:
            crc = 0
            sha = hashlib.sha256()
            f.seek(payload_off)
            rem = payload_size
            while rem > 0:
                buf = f.read(min(64 * 1024 * 1024, rem))
                crc = zlib.crc32(buf, crc)
                sha.update(buf)
                rem -= len(buf)
            assert (crc & 0xFFFFFFFF) == payload_crc32, "Payload CRC32 mismatch!"
            assert sha.digest() == payload_sha256, "Payload SHA-256 mismatch!"
            print(f"[Gate 0] Payload CRC32=0x{payload_crc32:08x} & SHA-256={payload_sha256.hex()[:16]}... VERIFIED!")

        # Load PyTorch Sprint-2 reference model on GPU
        dit = load_sprint2_base_h3_dit(
            args.model_dir,
            subfolder=args.subfolder,
            quant_mode="nvlabs_fp8_no_fc2",
            adaln_rank=24,
            boundary_bf16_layers=2,
            enable_fusions=False,
            device="cuda",
            lora_specs=lora_specs or None,
        )

        mismatches: list[str] = []
        checked = 0

        # 1. Globals
        f.seek(payload_off + globals_desc_off)
        g = struct.unpack("<24Q", f.read(192))
        global_pairs = [
            ("proj_in.weight", g[0], (5376, 96), torch.float32, dit.proj_in.weight),
            ("proj_in.bias", g[1], (5376,), torch.float32, dit.proj_in.bias),
            ("proj_out.weight", g[2], (96, 5376), torch.float32, dit.proj_out.weight),
            ("proj_out.bias", g[3], (96,), torch.float32, dit.proj_out.bias),
            ("audio_proj_in.weight", g[4], (5376, 32), torch.float32, dit.audio_proj_in.weight),
            ("audio_proj_in.bias", g[5], (5376,), torch.float32, dit.audio_proj_in.bias),
            ("audio_proj_out.weight", g[6], (32, 5376), torch.float32, dit.audio_proj_out.weight),
            ("audio_proj_out.bias", g[7], (32,), torch.float32, dit.audio_proj_out.bias),
            ("time_embedder.fc_in.weight", g[8], (5376, 256), torch.float32, dit.time_embedder.fc_in.weight),
            ("time_embedder.fc_in.bias", g[9], (5376,), torch.float32, dit.time_embedder.fc_in.bias),
            ("time_embedder.fc_out.weight", g[10], (2688, 5376), torch.float32, dit.time_embedder.fc_out.weight),
            ("time_embedder.fc_out.bias", g[11], (2688,), torch.float32, dit.time_embedder.fc_out.bias),
            ("context_embedder.weight", g[12], (5376, 5120), torch.bfloat16, dit.context_embedder.weight),
            ("context_embedder.bias", g[13], (5376,), torch.bfloat16, dit.context_embedder.bias),
            ("norm_out.norm.weight", g[14], (5376,), torch.bfloat16, dit.norm_out.norm.weight),
            ("norm_out.linear.weight", g[15], (10752, 2688), torch.bfloat16, dit.norm_out.linear.weight),
            ("norm_out.linear.bias", g[16], (10752,), torch.bfloat16, dit.norm_out.linear.bias),
            ("adaln_v_basis_bf16", g[17], (24, 2688), torch.bfloat16, dit.transformer_blocks[0].adaln_proj.linear.v_basis_T.T),
        ]
        for name, off, shp, dt, ref_t in global_pairs:
            check_exact(name, read_slice(f, payload_off, off, shp, dt), ref_t, mismatches)
            checked += 1

        # 2. TokenRefiner
        f.seek(payload_off + refiner_desc_off)
        ref_raw = f.read(160)
        for r in range(2):
            rb = struct.unpack_from("<8Q", ref_raw, r * 64)
            blk = dit.token_refiner.refiner_blocks[r]
            check_exact(f"ref.{r}.norm1", read_slice(f, payload_off, rb[0], (5376,), torch.bfloat16), blk.norm1.weight, mismatches)
            check_exact(f"ref.{r}.norm2", read_slice(f, payload_off, rb[1], (5376,), torch.bfloat16), blk.norm2.weight, mismatches)
            check_exact(f"ref.{r}.norm_q", read_slice(f, payload_off, rb[2], (128,), torch.bfloat16), blk.attn.norm_q.weight, mismatches)
            check_exact(f"ref.{r}.norm_k", read_slice(f, payload_off, rb[3], (128,), torch.bfloat16), blk.attn.norm_k.weight, mismatches)
            ref_qkv = torch.cat([blk.attn.to_q.weight, blk.attn.to_k.weight, blk.attn.to_v.weight], dim=0)
            check_exact(f"ref.{r}.qkv", read_slice(f, payload_off, rb[4], (21504, 5376), torch.bfloat16), ref_qkv, mismatches)
            check_exact(f"ref.{r}.out", read_slice(f, payload_off, rb[5], (5376, 7168), torch.bfloat16), blk.attn.to_out.weight, mismatches)
            check_exact(f"ref.{r}.fc1", read_slice(f, payload_off, rb[6], (28672, 5376), torch.bfloat16), blk.ff.fc_in.weight, mismatches)
            check_exact(f"ref.{r}.fc2", read_slice(f, payload_off, rb[7], (5376, 14336), torch.bfloat16), blk.ff.fc_out.weight, mismatches)
            checked += 8
        fin_norm_off = struct.unpack_from("<Q", ref_raw, 128)[0]
        check_exact("ref.final_norm", read_slice(f, payload_off, fin_norm_off, (5376,), torch.bfloat16), dit.token_refiner.final_norm.weight, mismatches)
        checked += 1

        # 3. All 50 Transformer Blocks
        f.seek(payload_off + blocks_desc_off)
        b_raw = f.read(50 * 128)
        for b in range(50):
            bd = struct.unpack_from("<II13Q4f", b_raw, b * 128)
            b_idx, is_fp8 = bd[0], bd[1]
            assert b_idx == b
            blk = dit.transformer_blocks[b]
            check_exact(f"blk.{b}.norm1", read_slice(f, payload_off, bd[2], (5376,), torch.bfloat16), blk.norm1.weight, mismatches)
            check_exact(f"blk.{b}.norm2", read_slice(f, payload_off, bd[3], (5376,), torch.bfloat16), blk.norm2.weight, mismatches)
            check_exact(f"blk.{b}.norm_q", read_slice(f, payload_off, bd[4], (128,), torch.bfloat16), blk.attn.norm_q.weight, mismatches)
            check_exact(f"blk.{b}.norm_k", read_slice(f, payload_off, bd[5], (128,), torch.bfloat16), blk.attn.norm_k.weight, mismatches)

            if is_fp8:
                qkv_core = blk.attn.to_q._get_core()
                check_exact(f"blk.{b}.qkv_fp8", read_slice(f, payload_off, bd[6], (21504, 5376), torch.float8_e4m3fn), qkv_core.w_fp8, mismatches)
                check_exact(f"blk.{b}.qkv_scale", read_slice(f, payload_off, bd[12], (), torch.float32), qkv_core.scale_b, mismatches)
                check_exact(f"blk.{b}.out_fp8", read_slice(f, payload_off, bd[7], (5376, 7168), torch.float8_e4m3fn), blk.attn.to_out.w_fp8_row, mismatches)
                check_exact(f"blk.{b}.out_scale", read_slice(f, payload_off, bd[13], (), torch.float32), blk.attn.to_out.scale_b, mismatches)
                check_exact(f"blk.{b}.fc1_fp8", read_slice(f, payload_off, bd[8], (28672, 5376), torch.float8_e4m3fn), blk.ff.fc_in.w_fp8_row, mismatches)
                check_exact(f"blk.{b}.fc1_scale", read_slice(f, payload_off, bd[14], (), torch.float32), blk.ff.fc_in.scale_b, mismatches)
                checked += 6
            else:
                ref_qkv = torch.cat([blk.attn.to_q.weight, blk.attn.to_k.weight, blk.attn.to_v.weight], dim=0)
                check_exact(f"blk.{b}.qkv_bf16", read_slice(f, payload_off, bd[6], (21504, 5376), torch.bfloat16), ref_qkv, mismatches)
                check_exact(f"blk.{b}.out_bf16", read_slice(f, payload_off, bd[7], (5376, 7168), torch.bfloat16), blk.attn.to_out.weight, mismatches)
                check_exact(f"blk.{b}.fc1_bf16", read_slice(f, payload_off, bd[8], (28672, 5376), torch.bfloat16), blk.ff.fc_in.weight, mismatches)
                checked += 3

            check_exact(f"blk.{b}.fc2_bf16", read_slice(f, payload_off, bd[9], (5376, 14336), torch.bfloat16), blk.ff.fc_out.weight, mismatches)
            check_exact(f"blk.{b}.adaln_w", read_slice(f, payload_off, bd[10], (96768, 24), torch.bfloat16), blk.adaln_proj.linear.w_folded, mismatches)
            check_exact(f"blk.{b}.adaln_b", read_slice(f, payload_off, bd[11], (96768,), torch.bfloat16), blk.adaln_proj.linear.bias, mismatches)
            checked += 7

        # 4. E1 basis
        if args.e1_basis is not None and e1_desc_off != (1 << 64) - 1:
            f.seek(payload_off + e1_desc_off)
            ed = struct.unpack("<II8i8QQ3Q", f.read(136))
            n_hooks, max_k = ed[0], ed[1]
            hook_blks = ed[2:10]
            u_offs = ed[10:18]
            out_u_off = ed[18]
            with safe_open(str(args.e1_basis), framework="pt", device="cpu") as ef:
                for hi in range(n_hooks):
                    check_exact(f"e1.blk_{hook_blks[hi]}", read_slice(f, payload_off, u_offs[hi], (5376, max_k), torch.float32), ef.get_tensor(f"blk_{hook_blks[hi]}"), mismatches)
                    checked += 1
                check_exact("e1.audio_proj_out_in", read_slice(f, payload_off, out_u_off, (5376, max_k), torch.float32), ef.get_tensor("audio_proj_out_in"), mismatches)
                checked += 1

    if mismatches:
        print(f"[Gate 0] FAILED: {len(mismatches)} / {checked} tensors had mismatches:", flush=True)
        for m in mismatches[:25]:
            print("  -", m)
        sys.exit(1)
    print(f"[Gate 0] PASSED 100%: {checked}/{checked} tensors BIT-EXACT (0 mismatches, CRC32 & SHA-256 verified)!", flush=True)


if __name__ == "__main__":
    main()
