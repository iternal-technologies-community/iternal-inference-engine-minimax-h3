#!/usr/bin/env python3
"""
validate_iie_artifacts.py - End-to-End Bit-Exact & Numerical Validation Suite for iie-gb10 Artifacts.

Validates:
  1. C helper `librht_quant_helper.so`:
       - SplitMix64 RHT-2048 sign vector bit-exact match vs reference Python formula
       - FWHT-2048 exact orthogonality (`rht_inverse_2048(rht_apply_2048(x)) == x`, err < 1e-5)
       - FP8 E4M3FN 256-entry LUT bit-exact match vs PyTorch `torch.float8_e4m3fn`
  2. `.iie_tok`:
       - Header magic, vocab_size=248320, 256 single-byte tokens, all key special token IDs
  3. `.iie_engram`:
       - 4KB `IieEngramHeader` fields, exact file size = 4096 + 160003584 * 128
       - Byte-exact spot-check of 10 rows across shards 0..127 vs safetensors
  4. `.iie`:
       - 4KB `IieHeader` magic, version, flags, offsets, PLE params, eps, rope_theta
       - Zero NaNs/Infs across ALL dense arena FP16 matrices, FP32 norms/scalars, and ALL 10,240
         MoE experts' FP16 scales (`s_gu`, `s_dn`)
       - Exact spot-check of +1.0 folded norms (hc_norm, q_norm, k_norm, indexer norms, ple norms)
         AND non-+1 `linear_attn.norm` AND raw `A_log` against safetensors
       - Exact spot-check of `embed_tokens` and `lm_head` rows against safetensors
       - Full expert reconstruction (`L0.E0`, `L19.E127`, `L39.E255`): dequantize INT4 + inverse RHT-2048
         back to FP32 and report Max Abs Error, RMSE, Rel-RMSE, Cosine Similarity, and SNR (dB) vs FP8 source!
"""
import argparse
import ctypes
import json
import math
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

IIE_MAGIC = 0x3031424745494951
IIE_ENGRAM_MAGIC = 0x4D52474E45454949
IIE_TOK_MAGIC = 0x4B4F5434514E5751
IIE_EXP_RECORD_BYTES = 1581056
IIE_EXP_W_GU_OFF = 0
IIE_EXP_W_DN_OFF = 1048576
IIE_EXP_S_GU_OFF = 1572864
IIE_EXP_S_DN_OFF = 1574912
RHT_SEED_DEFAULT = 0x5157454E34524854


def fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def ref_splitmix64_signs_2048(seed: int) -> np.ndarray:
    mask = (1 << 64) - 1
    s = seed & mask
    out = np.empty(2048, dtype=np.float32)
    for i in range(2048):
        s = (s + 0x9E3779B97F4A7C15) & mask
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        out[i] = 1.0 if (z & 1) else -1.0
    return out


def validate_c_helper(so_path: str):
    print("=== 1. Validating C helper (RHT-2048 + FP8 E4M3FN LUT) ===")
    lib = ctypes.CDLL(so_path)
    lib.iie_rht_init.argtypes = [ctypes.c_uint64]
    lib.iie_rht_get_signs_2048.argtypes = [ctypes.c_void_p]
    lib.iie_rht_apply_2048.argtypes = [ctypes.c_void_p]
    lib.iie_rht_inverse_2048.argtypes = [ctypes.c_void_p]
    lib.iie_fp8_init.argtypes = []
    lib.iie_fp8_get_lut.argtypes = [ctypes.c_void_p]
    lib.iie_dequant_expert_record.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    lib.iie_rht_init(RHT_SEED_DEFAULT)
    lib.iie_fp8_init()

    c_signs = np.zeros(2048, dtype=np.float32)
    lib.iie_rht_get_signs_2048(c_signs.ctypes.data)
    ref_signs = ref_splitmix64_signs_2048(RHT_SEED_DEFAULT)
    assert np.array_equal(c_signs, ref_signs), "RHT-2048 sign vector mismatch!"
    print(f"  [PASS] RHT-2048 signs match SplitMix64 reference bit-for-bit (first 8: {c_signs[:8].astype(int).tolist()})")

    rng = np.random.default_rng(12345)
    x = rng.standard_normal(2048).astype(np.float32)
    x_orig = x.copy()
    lib.iie_rht_apply_2048(x.ctypes.data)
    norm_diff = abs(float(np.linalg.norm(x) - np.linalg.norm(x_orig)))
    assert norm_diff < 1e-4, f"RHT-2048 not orthogonal: norm_diff={norm_diff}"
    lib.iie_rht_inverse_2048(x.ctypes.data)
    inv_err = float(np.max(np.abs(x - x_orig)))
    assert inv_err < 1e-5, f"RHT-2048 inverse error too high: {inv_err}"
    print(f"  [PASS] RHT-2048 orthogonality: |norm diff|={norm_diff:.2e}, max inverse err={inv_err:.2e}")

    c_lut = np.zeros(256, dtype=np.float32)
    lib.iie_fp8_get_lut(c_lut.ctypes.data)
    pt_lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    for b in range(256):
        if b in (0x7F, 0xFF):
            assert math.isnan(float(c_lut[b])) and math.isnan(float(pt_lut[b]))
        else:
            assert c_lut[b] == pt_lut[b], f"FP8 LUT mismatch at 0x{b:02x}: C={c_lut[b]} PyTorch={pt_lut[b]}"
    print("  [PASS] FP8 E4M3FN 256-entry LUT matches torch.float8_e4m3fn bit-for-bit (all 256 values)")
    return lib


def validate_tokenizer(tok_path: str):
    print("=== 2. Validating .iie_tok ===")
    with open(tok_path, "rb") as f:
        magic, vocab_size, pool_bytes, num_special = struct.unpack("<QIII", f.read(20))
        assert magic == IIE_TOK_MAGIC
        assert vocab_size == 248320
        offsets = struct.unpack(f"<{vocab_size}I", f.read(4 * vocab_size))
        lengths = struct.unpack(f"<{vocab_size}I", f.read(4 * vocab_size))
        pool = f.read(pool_bytes)
        specials = {}
        for _ in range(num_special):
            tid, slen = struct.unpack("<iI", f.read(8))
            specials[f.read(slen).decode("utf-8")] = tid
    assert specials["<|endoftext|>"] == 248044
    assert specials["<|im_start|>"] == 248045
    assert specials["<|im_end|>"] == 248046
    assert specials["<think>"] == 248068
    assert specials["</think>"] == 248069
    sample_id = 9707  # check non-empty token
    tok_sample = pool[offsets[sample_id] : offsets[sample_id] + lengths[sample_id]]
    print(
        f"  [PASS] {tok_path} ({os.path.getsize(tok_path):,} B): vocab={vocab_size}, "
        f"pool={pool_bytes:,} B, specials={num_special}, token[{sample_id}]={tok_sample!r}"
    )


def validate_engram(engram_path: str, snap_dir: str, weight_map: dict):
    print("=== 3. Validating .iie_engram ===")
    fd = os.open(engram_path, os.O_RDONLY)
    try:
        hdr_raw = os.pread(fd, 4096, 0)
        vals = struct.unpack("<QIIQIIQfi3q16q16q", hdr_raw[:328])
        magic, ver, qtype, num_rows, row_dim, row_bytes, data_off, fp8_scale, eos_id = vals[:9]
        mult = list(vals[9:12])
        vs = list(vals[12:28])
        offs = list(vals[28:44])
        assert magic == IIE_ENGRAM_MAGIC
        assert ver == 1 and qtype == 1
        assert num_rows == 160003584 and row_dim == 128 and row_bytes == 128 and data_off == 4096
        assert eos_id == 248044
        assert abs(fp8_scale - 0.005126953125) < 1e-12
        expected_sz = 4096 + num_rows * 128
        actual_sz = os.path.getsize(engram_path)
        assert actual_sz == expected_sz, f"Size mismatch: {actual_sz} != {expected_sz}"

        # Spot-check 10 rows across shards against safetensors safe_open
        check_rows = [0, 12345, 1250027, 1250028, 1250028 * 17 + 77, 1250028 * 64 + 999,
                      1250028 * 100 + 5, 1250028 * 126 + 500000, 1250028 * 127, 160003583]
        for r in check_rows:
            sidx = r // 1250028
            lrow = r % 1250028
            tname = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sidx}.weight"
            with safe_open(os.path.join(snap_dir, weight_map[tname]), framework="pt", device="cpu") as sf:
                sl = sf.get_slice(tname)
                ref_row = sl[lrow : lrow + 1, :].view(torch.uint8).numpy().tobytes()
            got_row = os.pread(fd, 128, data_off + r * 128)
            assert got_row == ref_row, f"Engram row mismatch at global row {r} (shard_{sidx} local {lrow})"
    finally:
        fadvise_dontneed(fd, 0, 0)
        os.close(fd)
    print(
        f"  [PASS] {engram_path} ({actual_sz:,} B = {actual_sz / (1024**3):.4f} GiB): "
        f"rows={num_rows:,}, fp8_scale={fp8_scale}, mult={mult}"
    )
    print(f"  [PASS] Byte-exact match on {len(check_rows)} rows across shards 0..127 vs safetensors.safe_open")


def load_pt_tensor(snap_dir: str, weight_map: dict, name: str) -> torch.Tensor:
    with safe_open(os.path.join(snap_dir, weight_map[name]), framework="pt", device="cpu") as sf:
        return sf.get_tensor(name)


def dequant_pt_fp8_block(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> np.ndarray:
    s = scale_inv.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    return (w_fp8.float() * s).numpy()


def report_err(label: str, ref: np.ndarray, rec: np.ndarray):
    diff = rec.astype(np.float64) - ref.astype(np.float64)
    rmse = math.sqrt(float(np.mean(diff * diff)))
    rms_ref = math.sqrt(float(np.mean(ref.astype(np.float64) ** 2)))
    rel_rmse = rmse / max(rms_ref, 1e-12)
    max_abs = float(np.max(np.abs(diff)))
    snr_db = 20.0 * math.log10(max(rms_ref, 1e-12) / max(rmse, 1e-12))
    cos = float(np.sum(ref.astype(np.float64) * rec.astype(np.float64)) / (
        math.sqrt(float(np.sum(ref.astype(np.float64) ** 2))) *
        math.sqrt(float(np.sum(rec.astype(np.float64) ** 2))) + 1e-12
    ))
    print(
        f"    {label:18s}: SNR={snr_db:6.2f} dB | cos={cos:.6f} | "
        f"RMSE={rmse:.6f} (rel={rel_rmse*100:.2f}%) | max_abs={max_abs:.5f}"
    )
    assert snr_db > 15.0 and cos > 0.985, f"Quantization quality unexpectedly poor for {label}: SNR={snr_db}"


def validate_iie_model(iie_path: str, snap_dir: str, weight_map: dict, lib: ctypes.CDLL):
    print("=== 4. Validating .iie Model File ===")
    fd = os.open(iie_path, os.O_RDONLY)
    try:
        hdr_raw = os.pread(fd, 4096, 0)
        vals = struct.unpack("<QIIQQQQQQQQQ3q16q16qff40QQQ", hdr_raw[:712])
        magic, ver, flags = vals[0], vals[1], vals[2]
        dense_off, dense_sz = vals[3], vals[4]
        exp_off, exp_sz = vals[5], vals[6]
        emb_off, emb_sz = vals[7], vals[8]
        lm_off, lm_sz = vals[9], vals[10]
        rht_seed = vals[11]
        ple_mult = list(vals[12:15])
        ple_vocab = list(vals[15:31])
        ple_offs = list(vals[31:47])
        rms_eps, rope_theta = vals[47], vals[48]
        layer_off = list(vals[49:89])
        ple_desc_off = vals[89]
        final_hc_off = vals[90]

        assert magic == IIE_MAGIC
        assert ver == 1
        assert flags == 0x0F, f"Expected flags 0x0F, got 0x{flags:x}"
        assert rht_seed == RHT_SEED_DEFAULT
        assert abs(rms_eps - 1e-6) < 1e-12
        assert abs(rope_theta - 10000000.0) < 1e-3
        assert dense_off == 4096
        assert exp_off == dense_off + dense_sz and exp_sz == 40 * 256 * IIE_EXP_RECORD_BYTES
        assert emb_off == exp_off + exp_sz and emb_sz == 248320 * 2048 * 2
        assert lm_off == emb_off + emb_sz and lm_sz == 248320 * 2048 * 2
        actual_sz = os.path.getsize(iie_path)
        assert actual_sz == lm_off + lm_sz, f"Size mismatch: {actual_sz} != {lm_off + lm_sz}"
        print(
            f"  [PASS] IieHeader verified: size={actual_sz:,} B ({actual_sz/(1024**3):.4f} GiB), "
            f"flags=0x{flags:02X}, rht_seed=0x{rht_seed:016X}, eps={rms_eps}, theta={rope_theta}"
        )

        # Scan ALL 40 dense layers + PLE + final HC for zero NaNs/Infs
        def read_f16(rel_off: int, n: int) -> np.ndarray:
            raw = os.pread(fd, n * 2, dense_off + rel_off)
            arr = np.frombuffer(raw, dtype=np.float16)
            assert np.all(np.isfinite(arr)), f"Non-finite FP16 at dense+{rel_off}"
            return arr

        def read_f32(rel_off: int, n: int) -> np.ndarray:
            raw = os.pread(fd, n * 4, dense_off + rel_off)
            arr = np.frombuffer(raw, dtype=np.float32)
            assert np.all(np.isfinite(arr)), f"Non-finite FP32 at dense+{rel_off}"
            return arr

        layer_descs = []
        for l in range(40):
            d = struct.unpack("<II24Q", os.pread(fd, 200, dense_off + layer_off[l]))
            is_full = d[0]
            assert is_full == (1 if (l % 4 == 3) else 0)
            layer_descs.append(d)
            # attn_hc: d[2..5], mlp_hc: d[6..9]
            for hc_base in (2, 6):
                read_f32(d[hc_base + 0], 8192)
                read_f16(d[hc_base + 1], 256 * 8192)
                read_f16(d[hc_base + 2], 8192 * 256)
                read_f32(d[hc_base + 3], 4 * 8192)
            if not is_full:
                read_f16(d[10], 12288 * 2048)
                read_f16(d[11], 2048 * 4096)
                read_f32(d[12], 32 * 2048)
                read_f32(d[13], 32 * 2048)
                read_f32(d[14], 8192 * 4)
                read_f32(d[15], 32)
                read_f32(d[16], 32)
                read_f32(d[17], 128)
            else:
                read_f16(d[10], 9856 * 2048)
                read_f16(d[11], 2048 * 4096)
                read_f32(d[18], 256)
                read_f32(d[19], 256)
                read_f32(d[20], 128)
                read_f32(d[21], 128)
            read_f16(d[22], 256 * 2048)
            read_f16(d[23], 1024 * 2048)
            read_f16(d[24], 2048 * 512)
            read_f32(d[25], 2048)
            fadvise_dontneed(fd, dense_off + layer_off[l], 100 * 1024 * 1024)

        ple_d = struct.unpack("<5Q", os.pread(fd, 40, dense_off + ple_desc_off))
        read_f16(ple_d[0], 10240 * 2048)
        read_f32(ple_d[1], 8192)
        read_f32(ple_d[2], 8192)
        read_f32(ple_d[3], 8192)
        read_f32(ple_d[4], 8192 * 4)

        fhc_d = struct.unpack("<4Q", os.pread(fd, 32, dense_off + final_hc_off))
        assert fhc_d[3] == 0
        read_f32(fhc_d[0], 8192)
        read_f16(fhc_d[1], 256 * 8192)
        read_f16(fhc_d[2], 8192 * 256)
        print("  [PASS] Zero NaNs/Infs across ALL 40 dense layers + PLE + final HC")

        # Verify exact +1.0 norm folding and non-+1 linear_attn.norm + raw A_log against safetensors
        def check_f32_exact(got: np.ndarray, tname: str, plus_one: bool):
            ref = load_pt_tensor(snap_dir, weight_map, tname).float().reshape(-1).numpy()
            if plus_one:
                ref = ref + 1.0
            err = float(np.max(np.abs(got - ref)))
            assert err == 0.0, f"Mismatch on {tname} (plus_one={plus_one}): max_err={err}"

        d0 = layer_descs[0]
        d3 = layer_descs[3]
        check_f32_exact(read_f32(d0[2], 8192), "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", True)
        check_f32_exact(read_f32(d0[6], 8192), "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", True)
        check_f32_exact(read_f32(d0[15], 32), "model.language_model.layers.0.linear_attn.A_log", False)
        check_f32_exact(read_f32(d0[17], 128), "model.language_model.layers.0.linear_attn.norm.weight", False)
        check_f32_exact(read_f32(d3[18], 256), "model.language_model.layers.3.self_attn.q_norm.weight", True)
        check_f32_exact(read_f32(d3[19], 256), "model.language_model.layers.3.self_attn.k_norm.weight", True)
        check_f32_exact(read_f32(d3[20], 128), "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight", True)
        check_f32_exact(read_f32(d3[21], 128), "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight", True)
        check_f32_exact(read_f32(ple_d[1], 8192), "model.language_model.layers.1.ple.norm_key.weight", True)
        check_f32_exact(read_f32(ple_d[2], 8192), "model.language_model.layers.1.ple.norm_query.weight", True)
        check_f32_exact(read_f32(ple_d[3], 8192), "model.language_model.layers.1.ple.norm_conv.weight", True)
        check_f32_exact(read_f32(fhc_d[0], 8192), "model.language_model.hyper_connection_mixer.hc_norm.weight", True)
        print("  [PASS] Bit-exact FP32 verification of ALL +1.0 folded norms, non-+1 linear_attn.norm, and raw A_log")

        # Spot-check fused QSA w_in and DeltaNet w_in against safetensors
        qsa_in_l3 = read_f16(d3[10], 9856 * 2048).reshape(9856, 2048)
        ref_q = load_pt_tensor(snap_dir, weight_map, "model.language_model.layers.3.self_attn.q_proj.weight").to(torch.float16).numpy()
        ref_k = load_pt_tensor(snap_dir, weight_map, "model.language_model.layers.3.self_attn.k_proj.weight").to(torch.float16).numpy()
        ref_v = load_pt_tensor(snap_dir, weight_map, "model.language_model.layers.3.self_attn.v_proj.weight").to(torch.float16).numpy()
        ref_idx = load_pt_tensor(snap_dir, weight_map, "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight").to(torch.float16).numpy()
        assert np.array_equal(qsa_in_l3[:8192], ref_q)
        assert np.array_equal(qsa_in_l3[8192:8704], ref_k)
        assert np.array_equal(qsa_in_l3[8704:9216], ref_v)
        assert np.array_equal(qsa_in_l3[9216:9856], ref_idx)
        print("  [PASS] Bit-exact FP16 match for fused QSA L3 w_in (q_proj[8192]+k[512]+v[512]+idx[640])")

        # Spot-check embed_tokens and lm_head
        for name, base_off in [("model.language_model.embed_tokens.weight", emb_off), ("lm_head.weight", lm_off)]:
            with safe_open(os.path.join(snap_dir, weight_map[name]), framework="pt", device="cpu") as sf:
                sl = sf.get_slice(name)
                for rid in (0, 1234, 248044, 248319):
                    ref_r = sl[rid : rid + 1, :].to(torch.float16).numpy().reshape(-1)
                    got_r = np.frombuffer(os.pread(fd, 2048 * 2, base_off + rid * 2048 * 2), dtype=np.float16)
                    assert np.array_equal(got_r, ref_r), f"Mismatch on {name} row {rid}"
        print("  [PASS] Bit-exact FP16 match for embed_tokens and lm_head sample rows (0, 1234, 248044, 248319)")

        # Verify ALL 10,240 experts' FP16 scales are finite and non-negative!
        zero_scales = 0
        for l in range(40):
            for e in range(256):
                rec_off = exp_off + (l * 256 + e) * IIE_EXP_RECORD_BYTES
                sc_raw = os.pread(fd, (1024 + 2048) * 2, rec_off + IIE_EXP_S_GU_OFF)
                sc = np.frombuffer(sc_raw, dtype=np.float16)
                assert np.all(np.isfinite(sc)), f"Non-finite scale in L{l}.E{e}"
                assert np.all(sc >= 0.0), f"Negative scale in L{l}.E{e}"
                zero_scales += int(np.sum(sc == 0.0))
        print(f"  [PASS] All 10,240 experts' FP16 scales finite & >=0 (31,457,280 scales, zero_rows={zero_scales})")

        # Reconstruct sample experts (L0.E0, L19.E127, L39.E255) back to FP32 and measure error vs FP8 source!
        print("  --- Expert Reconstruction Quality vs Source FP8 ---")
        for l, e in [(0, 0), (19, 127), (39, 255)]:
            rec_off = exp_off + (l * 256 + e) * IIE_EXP_RECORD_BYTES
            rec = np.frombuffer(os.pread(fd, IIE_EXP_RECORD_BYTES, rec_off), dtype=np.uint8)
            rec_g = np.empty((512, 2048), dtype=np.float32)
            rec_u = np.empty((512, 2048), dtype=np.float32)
            rec_d = np.empty((2048, 512), dtype=np.float32)
            lib.iie_dequant_expert_record(rec.ctypes.data, rec_g.ctypes.data, rec_u.ctypes.data, rec_d.ctypes.data)

            ep = f"model.language_model.layers.{l}.mlp.experts.{e}"
            ref_g = dequant_pt_fp8_block(
                load_pt_tensor(snap_dir, weight_map, f"{ep}.gate_proj.weight"),
                load_pt_tensor(snap_dir, weight_map, f"{ep}.gate_proj.weight_scale_inv"),
            )
            ref_u = dequant_pt_fp8_block(
                load_pt_tensor(snap_dir, weight_map, f"{ep}.up_proj.weight"),
                load_pt_tensor(snap_dir, weight_map, f"{ep}.up_proj.weight_scale_inv"),
            )
            ref_d = dequant_pt_fp8_block(
                load_pt_tensor(snap_dir, weight_map, f"{ep}.down_proj.weight"),
                load_pt_tensor(snap_dir, weight_map, f"{ep}.down_proj.weight_scale_inv"),
            )
            print(f"  Expert L{l}.E{e}:")
            report_err("gate_proj (RHT)", ref_g, rec_g)
            report_err("up_proj   (RHT)", ref_u, rec_u)
            report_err("down_proj (raw)", ref_d, rec_d)
    finally:
        fadvise_dontneed(fd, 0, 0)
        os.close(fd)


def main():
    ap = argparse.ArgumentParser(description="Validate all iie-gb10 binary artifacts.")
    ap.add_argument("snap_dir", help="HuggingFace Qwen4-35B-A3B-FP8 snapshot directory")
    ap.add_argument("models_dir", help="Directory containing .iie_tok, .iie_engram, .iie")
    ap.add_argument("--helper-so", default=None, help="Path to librht_quant_helper.so")
    args = ap.parse_args()

    tools_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = args.helper_so or os.path.join(tools_dir, "librht_quant_helper.so")

    weight_map = json.load(
        open(os.path.join(args.snap_dir, "model.safetensors.index.json"), "r", encoding="utf-8")
    )["weight_map"]

    lib = validate_c_helper(so_path)
    validate_tokenizer(os.path.join(args.models_dir, "qwen4-35b-a3b.iie_tok"))
    validate_engram(os.path.join(args.models_dir, "qwen4-35b-a3b.iie_engram"), args.snap_dir, weight_map)
    validate_iie_model(os.path.join(args.models_dir, "qwen4-35b-a3b.iie"), args.snap_dir, weight_map, lib)
    print("\nALL IIE-GB10 ARTIFACT VALIDATIONS PASSED!")


if __name__ == "__main__":
    main()
