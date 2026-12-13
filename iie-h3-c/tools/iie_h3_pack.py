#!/usr/bin/env python3
"""iie_h3_pack.py — Phase 0 Offline Weight Packer for MiniMax-H3 33B Native C++/CUDA Engine (`iie-h3-c`).

Streams the 14 Diffusers safetensors shards sequentially (peak host RAM < 4 GiB),
merges optional ComfyUI LoRAs in FP32 (with exact `mlp.fc1` `[gate,val] -> [val,gate]` half-swap
and `Turbo-v4` `W + lora_B @ lora_A` scaling), computes exact Rank-24 SVD `V_24` on GPU,
folds all 50 `adaln_proj.linear` matrices, quantizes middle blocks `{2..47}` (`qkv`, `to_out`, `fc1`)
to per-tensor FP8 E4M3 while keeping boundary blocks `{0,1,48,49}` and ALL 50 `fc2` in pure BF16,
embeds Exp E1 pure-music orthogonal basis (`6 x [5376, 16]` FP32), and writes ONE 4KB-aligned `.iie`
binary (~24.52 GiB) with IEEE CRC32 + SHA-256 verification.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import time
import zlib

from safetensors import safe_open
import torch
import torch.nn.functional as F

IIE_H3_MAGIC = 0x3348454949544E49
IIE_H3_VERSION = 1

IIE_H3_FLAG_FP8_NO_FC2 = 1 << 0
IIE_H3_FLAG_FOLDED_ADALN_24 = 1 << 1
IIE_H3_FLAG_E1_BASIS = 1 << 2
IIE_H3_FLAG_FC1_PAIRED_SWIGLU = 1 << 3
IIE_H3_FLAG_LORAS_MERGED = 1 << 4
IIE_H3_FLAG_REF2VA = 1 << 5

FP8_E4M3_MAX = 448.0
E1_HOOK_BLOCKS = [34, 38, 42, 46, 49]

_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


def fadvise_dontneed(path: Path) -> None:
    if _LIBC is None:
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            _LIBC.posix_fadvise(fd, 0, 0, 4)  # POSIX_FADV_DONTNEED = 4
        finally:
            os.close(fd)
    except Exception:
        pass


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    """Convert any CPU tensor (FP32, BF16, FP8 E4M3) to raw contiguous little-endian bytes."""
    t_cpu = t.detach().cpu().contiguous()
    return bytes(t_cpu.view(torch.uint8).numpy().tobytes())


def get_timestep_embedding_exact(
    timesteps: torch.Tensor,
    embedding_dim: int = 256,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    max_period: int = 10000,
) -> torch.Tensor:
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    return emb


def build_comfy_lora_index(
    lora_specs: list[tuple[str, float]],
) -> tuple[dict[str, list[tuple[torch.Tensor, torch.Tensor, float, str]]], list[dict]]:
    """Index ComfyUI LoRAs by Diffusers checkpoint key so they merge identically to sprint2_ops.py!"""
    index: dict[str, list[tuple[torch.Tensor, torch.Tensor, float, str]]] = {}
    manifest: list[dict] = []
    for lp_raw, strength in lora_specs:
        lp = Path(lp_raw)
        if not lp.is_file():
            raise FileNotFoundError(f"LoRA file not found: {lp}")
        with safe_open(str(lp), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            pairs: dict[str, dict[str, str]] = {}
            for k in f.keys():
                if ".lora_A." in k:
                    pairs.setdefault(k.split(".lora_A.")[0], {})["A"] = k
                elif ".lora_B." in k:
                    pairs.setdefault(k.split(".lora_B.")[0], {})["B"] = k
                elif k.endswith(".alpha"):
                    pairs.setdefault(k[: -len(".alpha")], {})["alpha"] = k

            explicit_no_div = "W + lora_B @ lora_A" in meta.get("application", "")
            meta_alpha = float(meta["ss_network_alpha"]) if "ss_network_alpha" in meta else None

            n_mod = 0
            unmatched: list[str] = []
            for base, parts in pairs.items():
                if "A" not in parts or "B" not in parts:
                    continue
                A = f.get_tensor(parts["A"]).to(torch.float32).contiguous()
                B = f.get_tensor(parts["B"]).to(torch.float32).contiguous()
                r = int(A.shape[0])
                if "alpha" in parts:
                    scale = float(strength) * (float(f.get_tensor(parts["alpha"]).item()) / r)
                elif explicit_no_div:
                    scale = float(strength)
                elif meta_alpha is not None:
                    scale = float(strength) * (meta_alpha / r)
                else:
                    scale = float(strength)

                clean = re.sub(r"^(?:diffusion_model\.|model\.)", "", base)
                m_ref = re.match(r"^token_refiner\.blocks\.(\d+)\.(.+)$", clean)
                m_blk = re.match(r"^blocks\.(\d+)\.(.+)$", clean)
                if m_ref:
                    prefix = f"token_refiner.refiner_blocks.{int(m_ref.group(1))}"
                    sub = m_ref.group(2)
                elif m_blk:
                    prefix = f"transformer_blocks.{int(m_blk.group(1))}"
                    sub = m_blk.group(2)
                elif clean == "final_layer.adaln_proj.linear":
                    index.setdefault("norm_out.linear.weight", []).append((A, B, scale, "direct"))
                    n_mod += 1
                    continue
                else:
                    unmatched.append(base)
                    continue

                if sub == "attn.qkv_proj":
                    bq, bk, bv = B.split([7168, 7168, 7168], dim=0)
                    index.setdefault(f"{prefix}.attn.to_q.weight", []).append((A, bq.contiguous(), scale, "direct"))
                    index.setdefault(f"{prefix}.attn.to_k.weight", []).append((A, bk.contiguous(), scale, "direct"))
                    index.setdefault(f"{prefix}.attn.to_v.weight", []).append((A, bv.contiguous(), scale, "direct"))
                    n_mod += 1
                elif sub == "attn.out_proj":
                    index.setdefault(f"{prefix}.attn.to_out.0.weight", []).append((A, B, scale, "direct"))
                    n_mod += 1
                elif sub == "mlp.fc1":
                    index.setdefault(f"{prefix}.ff.net.0.proj.weight", []).append((A, B, scale, "swap_halves"))
                    n_mod += 1
                elif sub == "mlp.fc2":
                    index.setdefault(f"{prefix}.ff.net.2.weight", []).append((A, B, scale, "direct"))
                    n_mod += 1
                elif sub == "adaln_proj.linear":
                    index.setdefault(f"{prefix}.adaln_proj.linear.weight", []).append((A, B, scale, "direct"))
                    n_mod += 1
                else:
                    unmatched.append(base)

            if unmatched:
                raise RuntimeError(f"Unmatched LoRA modules in {lp.name}: {unmatched[:10]}")
            manifest.append({"file": lp.name, "strength": strength, "modules": n_mod})
            print(f"[iie_h3_pack] Indexed LoRA {lp.name} (strength={strength}, modules={n_mod}, unmatched=0)", flush=True)
    return index, manifest


class ShardReader:
    """Streaming single-shard cache with POSIX_FADV_DONTNEED eviction to cap host RAM < 4 GiB."""

    def __init__(self, sub_dir: Path) -> None:
        self.sub_dir = sub_dir
        idx_file = sub_dir / "diffusion_pytorch_model.safetensors.index.json"
        self.key_to_shard: dict[str, Path] = {}
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            for k, sf in wmap.items():
                self.key_to_shard[k] = sub_dir / sf
        else:
            for sf in sorted(sub_dir.glob("*.safetensors")):
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.key_to_shard[k] = sf
        self.cur_path: Path | None = None
        self.cur_handle = None
        self.consumed_keys: set[str] = set()

    def get(self, key: str) -> torch.Tensor:
        sf = self.key_to_shard[key]
        if self.cur_path != sf:
            if self.cur_handle is not None:
                prev = self.cur_path
                self.cur_handle = None
                if prev is not None:
                    fadvise_dontneed(prev)
            self.cur_handle = safe_open(str(sf), framework="pt", device="cpu")
            self.cur_path = sf
        self.consumed_keys.add(key)
        return self.cur_handle.get_tensor(key)

    def close(self) -> None:
        if self.cur_handle is not None:
            prev = self.cur_path
            self.cur_handle = None
            if prev is not None:
                fadvise_dontneed(prev)


def apply_lora_if_present(
    key: str,
    t_cpu: torch.Tensor,
    lora_index: dict[str, list[tuple[torch.Tensor, torch.Tensor, float, str]]],
    dev: torch.device,
) -> torch.Tensor:
    if key not in lora_index:
        return t_cpu
    # Exact parity with sprint2_ops.py lines 797-804:
    # FP32 accumulate on GPU, swap halves on mlp.fc1, round back to original dtype (BF16)!
    w_acc = t_cpu.to(device=dev, dtype=torch.float32)
    for A_cpu, B_cpu, sc_val, kind in lora_index.pop(key):
        d_w = (B_cpu.to(dev) @ A_cpu.to(dev)) * sc_val
        if kind == "swap_halves":
            dg, dv = d_w.chunk(2, dim=0)
            d_w = torch.cat([dv, dg], dim=0)
        w_acc.add_(d_w)
    return w_acc.to(t_cpu.dtype).cpu()


def quantize_fp8_tensorwise(w_bf16_or_f32: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, float]:
    w = w_bf16_or_f32.to(device=dev, dtype=torch.float32)
    amax = w.abs().amax().clamp_min(1e-12)
    sb = amax / FP8_E4M3_MAX
    wq = (w / sb).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return wq.cpu(), float(sb.item())


def interleave_fc1_paired_tiles(w_28672_5376: torch.Tensor, tile_n: int) -> torch.Tensor:
    """Interleave value [0:14336] and gate [14336:28672] in chunks of `tile_n` rows for Phase 3 fused FC1+SwiGLU."""
    assert tile_n > 0 and 14336 % tile_n == 0
    val = w_28672_5376[:14336].view(14336 // tile_n, tile_n, -1)
    gate = w_28672_5376[14336:].view(14336 // tile_n, tile_n, -1)
    paired = torch.cat([val, gate], dim=1).reshape(28672, -1).contiguous()
    return paired


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack MiniMax-H3 33B DiT into single contiguous .iie binary")
    ap.add_argument("--model-dir", type=Path, required=True, help="MiniMax-H3 snapshot root directory")
    ap.add_argument("--subfolder", type=str, default="transformer", choices=["transformer", "transformer_ref"])
    ap.add_argument("--output", type=Path, required=True, help="Destination .iie binary path")
    ap.add_argument("--model-tag", type=str, default="final_cinema_duo055")
    ap.add_argument("--lora", action="append", default=[], help="path.safetensors:strength (repeatable)")
    ap.add_argument("--e1-basis", type=Path, default=None, help="Path to e1_pure_music_basis.safetensors")
    ap.add_argument("--adaln-rank", type=int, default=24)
    ap.add_argument("--boundary-bf16", type=int, default=2, help="First/last N layers kept BF16 (default 2 -> {0,1,48,49})")
    ap.add_argument("--fc1-pair-tile-n", type=int, default=0, help="0=standard [val|gate], 64=interleaved for fused epilogue")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    sub_dir = args.model_dir / args.subfolder
    cfg = json.loads((sub_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["hidden_size"] == 5376
    assert cfg["num_layers"] == 50
    assert cfg["num_refiner_layers"] == 2
    assert cfg["num_attention_heads"] == 56
    assert cfg["attention_head_dim"] == 128
    assert cfg["ffn_dim"] == 14336

    lora_specs: list[tuple[str, float]] = []
    for item in args.lora:
        p_str, s_str = item.rsplit(":", 1)
        lora_specs.append((p_str, float(s_str)))
    lora_index, lora_manifest = build_comfy_lora_index(lora_specs)

    reader = ShardReader(sub_dir)
    assert len(reader.key_to_shard) == 638, f"Expected 638 keys, found {len(reader.key_to_shard)}"

    # Step 1: Compute exact Rank-R SVD V_r basis from time_embedder on GPU (matches compute_adaln_basis!)
    te1_w = reader.get("time_embedder.linear_1.weight").to(dev, torch.float32)
    te1_b = reader.get("time_embedder.linear_1.bias").to(dev, torch.float32)
    te2_w = reader.get("time_embedder.linear_2.weight").to(dev, torch.float32)
    te2_b = reader.get("time_embedder.linear_2.bias").to(dev, torch.float32)
    with torch.no_grad():
        t_grid = torch.linspace(0.0, 1.0, 4096, device=dev, dtype=torch.float32)
        emb = get_timestep_embedding_exact(t_grid, embedding_dim=256, flip_sin_to_cos=True, downscale_freq_shift=0.0)
        h = F.silu(F.linear(emb, te1_w, te1_b))
        temb = F.linear(h, te2_w, te2_b)
        act = F.silu(temb).float()
        _, S_sv, Vh = torch.linalg.svd(act, full_matrices=False)
        V_r_f32 = Vh[: args.adaln_rank].contiguous()  # [24, 2688] FP32
        recon = (act @ V_r_f32.T) @ V_r_f32
        rel_rms = float((act - recon).norm() / act.norm().clamp_min(1e-12))
        # Exact parity with sprint2_ops.FoldedAdaLNLinear: v_basis_T stored BF16 then cast to FP32 for folding!
        V_r_bf16 = V_r_f32.to(torch.bfloat16).contiguous()
        V_r_t_fold_f32 = V_r_bf16.T.to(device=dev, dtype=torch.float32).contiguous()  # [2688, 24]
    print(f"[iie_h3_pack] Rank-{args.adaln_rank} FoldedAdaLN SVD | rel_RMS={rel_rms:.3e} | S[r-1]/S[0]={float(S_sv[args.adaln_rank-1]/S_sv[0]):.3e}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(".iie.tmp")

    # Payload descriptor offsets (all relative to payload_offset = 4096)
    PAYLOAD_OFFSET = 4096
    GLOBALS_DESC_OFF = 0        # 192 B (pad to 256)
    REFINER_DESC_OFF = 256      # 160 B (pad to 256)
    BLOCKS_DESC_OFF = 512       # 50 * 128 = 6400 B (ends 6912, pad to 8192)
    E1_DESC_OFF = 8192          # 136 B (pad to 4096 -> data starts at 12288)
    DATA_START_OFF = 12288

    cursor = DATA_START_OFF  # payload-relative byte cursor

    with open(tmp_out, "wb+") as fout:
        # Reserve header (4096) + descriptor table (12288)
        fout.write(b"\x00" * (PAYLOAD_OFFSET + DATA_START_OFF))

        def write_aligned(raw: bytes, align: int = 256) -> int:
            nonlocal cursor
            aligned = align_up(cursor, align)
            if aligned > cursor:
                fout.write(b"\x00" * (aligned - cursor))
                cursor = aligned
            off = cursor
            fout.write(raw)
            cursor += len(raw)
            return off

        def write_tensor(t: torch.Tensor, align: int = 256) -> int:
            return write_aligned(tensor_to_bytes(t), align=align)

        # ------------------------------------------------------------------
        # Section 1: Globals (FP32 heads/time_embedder + BF16 context/norm_out + V_24)
        # ------------------------------------------------------------------
        globals_start = align_up(cursor, 4096)
        if globals_start > cursor:
            fout.write(b"\x00" * (globals_start - cursor))
            cursor = globals_start

        g_offs: list[int] = []
        fp32_global_keys = [
            "proj_in.weight", "proj_in.bias",
            "proj_out.weight", "proj_out.bias",
            "audio_proj_in.weight", "audio_proj_in.bias",
            "audio_proj_out.weight", "audio_proj_out.bias",
            "time_embedder.linear_1.weight", "time_embedder.linear_1.bias",
            "time_embedder.linear_2.weight", "time_embedder.linear_2.bias",
        ]
        for k in fp32_global_keys:
            t = apply_lora_if_present(k, reader.get(k), lora_index, dev).to(torch.float32)
            g_offs.append(write_tensor(t))

        bf16_global_keys = [
            "context_embedder.weight", "context_embedder.bias",
            "norm_out.norm.weight",
            "norm_out.linear.weight", "norm_out.linear.bias",
        ]
        for k in bf16_global_keys:
            t = apply_lora_if_present(k, reader.get(k), lora_index, dev).to(torch.bfloat16)
            g_offs.append(write_tensor(t))

        g_offs.append(write_tensor(V_r_bf16))
        g_offs.append(write_tensor(V_r_f32))
        globals_end = align_up(cursor, 4096)
        if globals_end > cursor:
            fout.write(b"\x00" * (globals_end - cursor))
            cursor = globals_end
        globals_size = globals_end - globals_start

        # Pack IieH3GlobalsDesc (19 offsets + 5 reserved = 24 uint64)
        globals_desc_bytes = struct.pack("<24Q", *(g_offs + [0] * 5))
        assert len(globals_desc_bytes) == 192

        # ------------------------------------------------------------------
        # Section 2: TokenRefiner (2 BF16 blocks + final_norm)
        # ------------------------------------------------------------------
        refiner_start = cursor
        ref_blk_bytes = bytearray()
        for r in range(2):
            p = f"token_refiner.refiner_blocks.{r}"
            n1 = write_tensor(reader.get(f"{p}.norm1.weight").to(torch.bfloat16))
            n2 = write_tensor(reader.get(f"{p}.norm2.weight").to(torch.bfloat16))
            nq = write_tensor(reader.get(f"{p}.attn.norm_q.weight").to(torch.bfloat16))
            nk = write_tensor(reader.get(f"{p}.attn.norm_k.weight").to(torch.bfloat16))

            wq = apply_lora_if_present(f"{p}.attn.to_q.weight", reader.get(f"{p}.attn.to_q.weight"), lora_index, dev).to(torch.bfloat16)
            wk = apply_lora_if_present(f"{p}.attn.to_k.weight", reader.get(f"{p}.attn.to_k.weight"), lora_index, dev).to(torch.bfloat16)
            wv = apply_lora_if_present(f"{p}.attn.to_v.weight", reader.get(f"{p}.attn.to_v.weight"), lora_index, dev).to(torch.bfloat16)
            qkv_off = write_tensor(torch.cat([wq, wk, wv], dim=0))
            del wq, wk, wv

            wo = apply_lora_if_present(f"{p}.attn.to_out.0.weight", reader.get(f"{p}.attn.to_out.0.weight"), lora_index, dev).to(torch.bfloat16)
            out_off = write_tensor(wo)
            del wo

            wfc1 = apply_lora_if_present(f"{p}.ff.net.0.proj.weight", reader.get(f"{p}.ff.net.0.proj.weight"), lora_index, dev).to(torch.bfloat16)
            fc1_off = write_tensor(wfc1)
            del wfc1

            wfc2 = apply_lora_if_present(f"{p}.ff.net.2.weight", reader.get(f"{p}.ff.net.2.weight"), lora_index, dev).to(torch.bfloat16)
            fc2_off = write_tensor(wfc2)
            del wfc2

            ref_blk_bytes += struct.pack("<8Q", n1, n2, nq, nk, qkv_off, out_off, fc1_off, fc2_off)

        fin_norm_off = write_tensor(reader.get("token_refiner.final_norm.weight").to(torch.bfloat16))
        refiner_end = align_up(cursor, 4096)
        if refiner_end > cursor:
            fout.write(b"\x00" * (refiner_end - cursor))
            cursor = refiner_end
        refiner_size = refiner_end - refiner_start
        refiner_desc_bytes = bytes(ref_blk_bytes) + struct.pack("<4Q", fin_norm_off, 0, 0, 0)
        assert len(refiner_desc_bytes) == 160

        # ------------------------------------------------------------------
        # Section 3: 50 Transformer Blocks (Boundary BF16 + Middle FP8 no-FC2 + FoldedAdaLN)
        # ------------------------------------------------------------------
        blocks_data_off = cursor
        boundary_mask = 0
        for b in range(50):
            if b < args.boundary_bf16 or b >= 50 - args.boundary_bf16:
                boundary_mask |= 1 << b

        blocks_desc_bytes = bytearray()
        for b in range(50):
            p = f"transformer_blocks.{b}"
            is_boundary = bool((boundary_mask >> b) & 1)
            is_fp8 = 0 if is_boundary else 1

            n1 = write_tensor(reader.get(f"{p}.norm1.weight").to(torch.bfloat16))
            n2 = write_tensor(reader.get(f"{p}.norm2.weight").to(torch.bfloat16))
            nq = write_tensor(reader.get(f"{p}.attn.norm_q.weight").to(torch.bfloat16))
            nk = write_tensor(reader.get(f"{p}.attn.norm_k.weight").to(torch.bfloat16))

            wq = apply_lora_if_present(f"{p}.attn.to_q.weight", reader.get(f"{p}.attn.to_q.weight"), lora_index, dev)
            wk = apply_lora_if_present(f"{p}.attn.to_k.weight", reader.get(f"{p}.attn.to_k.weight"), lora_index, dev)
            wv = apply_lora_if_present(f"{p}.attn.to_v.weight", reader.get(f"{p}.attn.to_v.weight"), lora_index, dev)

            if is_fp8:
                w_qkv_cat = torch.cat([wq.float(), wk.float(), wv.float()], dim=0)
                w_qkv_q, sc_qkv = quantize_fp8_tensorwise(w_qkv_cat, dev)
                qkv_off = write_tensor(w_qkv_q)
                qkv_sc_off = write_aligned(struct.pack("<f", sc_qkv), align=256)
                del w_qkv_cat, w_qkv_q
            else:
                qkv_off = write_tensor(torch.cat([wq.to(torch.bfloat16), wk.to(torch.bfloat16), wv.to(torch.bfloat16)], dim=0))
                sc_qkv = 1.0
                qkv_sc_off = 0
            del wq, wk, wv

            wo = apply_lora_if_present(f"{p}.attn.to_out.0.weight", reader.get(f"{p}.attn.to_out.0.weight"), lora_index, dev)
            if is_fp8:
                wo_q, sc_out = quantize_fp8_tensorwise(wo, dev)
                out_off = write_tensor(wo_q)
                out_sc_off = write_aligned(struct.pack("<f", sc_out), align=256)
                del wo_q
            else:
                out_off = write_tensor(wo.to(torch.bfloat16))
                sc_out = 1.0
                out_sc_off = 0
            del wo

            wfc1 = apply_lora_if_present(f"{p}.ff.net.0.proj.weight", reader.get(f"{p}.ff.net.0.proj.weight"), lora_index, dev)
            if is_fp8:
                wfc1_q, sc_fc1 = quantize_fp8_tensorwise(wfc1, dev)
                if args.fc1_pair_tile_n > 0:
                    wfc1_q = interleave_fc1_paired_tiles(wfc1_q, args.fc1_pair_tile_n)
                fc1_off = write_tensor(wfc1_q)
                fc1_sc_off = write_aligned(struct.pack("<f", sc_fc1), align=256)
                del wfc1_q
            else:
                wfc1_bf = wfc1.to(torch.bfloat16)
                if args.fc1_pair_tile_n > 0:
                    wfc1_bf = interleave_fc1_paired_tiles(wfc1_bf, args.fc1_pair_tile_n)
                fc1_off = write_tensor(wfc1_bf)
                sc_fc1 = 1.0
                fc1_sc_off = 0
                del wfc1_bf
            del wfc1

            # fc2: ALWAYS PURE BF16 on ALL 50 blocks!
            wfc2 = apply_lora_if_present(f"{p}.ff.net.2.weight", reader.get(f"{p}.ff.net.2.weight"), lora_index, dev).to(torch.bfloat16)
            fc2_off = write_tensor(wfc2)
            del wfc2

            # Rank-24 FoldedAdaLN: W_eff [96768, 2688] @ V_r_bf16.T [2688, 24] in FP32 -> BF16
            wad = apply_lora_if_present(f"{p}.adaln_proj.linear.weight", reader.get(f"{p}.adaln_proj.linear.weight"), lora_index, dev)
            with torch.no_grad():
                w_folded = (wad.to(device=dev, dtype=torch.float32) @ V_r_t_fold_f32).to(torch.bfloat16).cpu()
            adaln_w_off = write_tensor(w_folded)
            del wad, w_folded

            bad = reader.get(f"{p}.adaln_proj.linear.bias").to(torch.bfloat16)
            adaln_b_off = write_tensor(bad)
            del bad

            blocks_desc_bytes += struct.pack(
                "<II13Q4f",
                b, is_fp8,
                n1, n2, nq, nk,
                qkv_off, out_off, fc1_off, fc2_off,
                adaln_w_off, adaln_b_off,
                qkv_sc_off, out_sc_off, fc1_sc_off,
                sc_qkv, sc_out, sc_fc1, 0.0,
            )

            if b % 10 == 0 or b == 49:
                print(
                    f"[iie_h3_pack] Block {b:02d}/49 ({'FP8' if is_fp8 else 'BF16'}) | "
                    f"scales=({sc_qkv:.5f},{sc_out:.5f},{sc_fc1:.5f}) | payload={cursor / (1024**3):.2f} GiB",
                    flush=True,
                )

        blocks_end = align_up(cursor, 4096)
        if blocks_end > cursor:
            fout.write(b"\x00" * (blocks_end - cursor))
            cursor = blocks_end
        blocks_data_size = blocks_end - blocks_data_off
        assert len(blocks_desc_bytes) == 50 * 128

        # ------------------------------------------------------------------
        # Section 4: Exp E1 Pure-Music Orthogonal Basis (6 x [5376, 16] FP32)
        # ------------------------------------------------------------------
        e1_size = 0
        e1_desc_off_hdr = (1 << 64) - 1
        e1_desc_bytes = None
        if args.e1_basis is not None:
            e1_start = cursor
            e1_desc_off_hdr = E1_DESC_OFF
            hook_blocks = [-1] * 8
            block_u_offs = [0] * 8
            with safe_open(str(args.e1_basis), framework="pt", device="cpu") as ef:
                for hi, blk_id in enumerate(E1_HOOK_BLOCKS):
                    hook_blocks[hi] = blk_id
                    u = ef.get_tensor(f"blk_{blk_id}").to(torch.float32).contiguous()
                    assert list(u.shape) == [5376, 16], f"Unexpected E1 shape {u.shape}"
                    block_u_offs[hi] = write_tensor(u)
                out_u = ef.get_tensor("audio_proj_out_in").to(torch.float32).contiguous()
                assert list(out_u.shape) == [5376, 16]
                out_u_off = write_tensor(out_u)
            e1_end = align_up(cursor, 4096)
            if e1_end > cursor:
                fout.write(b"\x00" * (e1_end - cursor))
                cursor = e1_end
            e1_size = e1_end - e1_start
            e1_desc_bytes = struct.pack(
                "<II8i8QQ3Q",
                len(E1_HOOK_BLOCKS), 16,
                *hook_blocks,
                *block_u_offs,
                out_u_off, 0, 0, 0,
            )
            assert len(e1_desc_bytes) == 136

        payload_size = align_up(cursor, 4096)
        if payload_size > cursor:
            fout.write(b"\x00" * (payload_size - cursor))
            cursor = payload_size

        # Sanity asserts: ALL 638 checkpoint keys consumed & ZERO unconsumed LoRAs!
        reader.close()
        assert len(reader.consumed_keys) == 638, f"Consumed {len(reader.consumed_keys)} / 638 keys!"
        assert not lora_index, f"Unconsumed LoRA targets: {list(lora_index.keys())[:10]}"

        # Seek back and write descriptor tables at payload start
        fout.seek(PAYLOAD_OFFSET + GLOBALS_DESC_OFF)
        fout.write(globals_desc_bytes)
        fout.seek(PAYLOAD_OFFSET + REFINER_DESC_OFF)
        fout.write(refiner_desc_bytes)
        fout.seek(PAYLOAD_OFFSET + BLOCKS_DESC_OFF)
        fout.write(blocks_desc_bytes)
        if e1_desc_bytes is not None:
            fout.seek(PAYLOAD_OFFSET + E1_DESC_OFF)
            fout.write(e1_desc_bytes)
        fout.flush()

        # Compute streaming payload CRC32 + SHA-256 in 64 MiB chunks
        print(f"[iie_h3_pack] Computing payload CRC32 + SHA-256 over {payload_size / (1024**3):.2f} GiB...", flush=True)
        crc = 0
        sha = hashlib.sha256()
        fout.seek(PAYLOAD_OFFSET)
        rem = payload_size
        chunk_sz = 64 * 1024 * 1024
        while rem > 0:
            buf = fout.read(min(chunk_sz, rem))
            if not buf:
                raise IOError("Unexpected EOF while hashing payload")
            crc = zlib.crc32(buf, crc)
            sha.update(buf)
            rem -= len(buf)
        payload_crc32 = crc & 0xFFFFFFFF
        payload_sha256 = sha.digest()

        # Build 4096-byte IieH3Header
        flags = IIE_H3_FLAG_FP8_NO_FC2 | IIE_H3_FLAG_FOLDED_ADALN_24
        if args.e1_basis is not None:
            flags |= IIE_H3_FLAG_E1_BASIS
        if args.fc1_pair_tile_n > 0:
            flags |= IIE_H3_FLAG_FC1_PAIRED_SWIGLU
        if lora_manifest:
            flags |= IIE_H3_FLAG_LORAS_MERGED
        if args.subfolder == "transformer_ref":
            flags |= IIE_H3_FLAG_REF2VA

        tag_b = args.model_tag.encode("utf-8")[:63].ljust(64, b"\x00")
        man_str = json.dumps({"subfolder": args.subfolder, "loras": lora_manifest, "rel_rms": round(rel_rms, 9)})
        man_b = man_str.encode("utf-8")[:511].ljust(512, b"\x00")

        hdr_prefix = struct.pack(
            "<QII16I4f12QII32s64s512s",
            IIE_H3_MAGIC, IIE_H3_VERSION, flags,
            5376, 50, 2, 56, 128, 14336, 5120, 96, 32, 256, 5376, 2688, args.adaln_rank, 16, 16, args.fc1_pair_tile_n,
            10000.0, 1e-5, 1e-5, 1e-5,
            boundary_mask,
            PAYLOAD_OFFSET, payload_size,
            GLOBALS_DESC_OFF, globals_size,
            REFINER_DESC_OFF, refiner_size,
            BLOCKS_DESC_OFF, blocks_data_off, blocks_data_size,
            e1_desc_off_hdr, e1_size,
            0, payload_crc32,
            payload_sha256, tag_b, man_b,
        )
        assert len(hdr_prefix) == 808, f"Header prefix mismatch: {len(hdr_prefix)}"
        hdr_zeroed = hdr_prefix + b"\x00" * (4096 - len(hdr_prefix))
        header_crc32 = zlib.crc32(hdr_zeroed) & 0xFFFFFFFF

        hdr_final = bytearray(hdr_zeroed)
        struct.pack_into("<I", hdr_final, 192, header_crc32)
        assert len(hdr_final) == 4096

        fout.seek(0)
        fout.write(hdr_final)
        fout.flush()
        os.fsync(fout.fileno())

    tmp_out.rename(args.output)
    fadvise_dontneed(args.output)
    dt = time.perf_counter() - t0
    print(
        f"[iie_h3_pack] DONE: {args.output} | {(PAYLOAD_OFFSET + payload_size) / (1024**3):.3f} GiB | "
        f"header_crc32=0x{header_crc32:08x} payload_crc32=0x{payload_crc32:08x} sha256={payload_sha256.hex()[:16]}... | "
        f"elapsed={dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
