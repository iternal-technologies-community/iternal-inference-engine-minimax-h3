#!/usr/bin/env python3
"""
pack_iie_engram.py - Zero-RAM streaming packer for Qwen4-35B-A3B's 20B PLE/Engram table.

Streams `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`
in exact numeric order (0, 1, 2, ..., 127) directly from HF safetensors to a flat 4KB-header
`.iie_engram` file matching `IieEngramHeader` in `iie-gb10/include/iie_format.h` bit-for-bit!

Peak RAM: < 64 MiB (32 MiB streaming buffer + POSIX_FADV_DONTNEED page cache eviction).
Output size: 4096 + 160,003,584 * 128 = 20,480,462,848 bytes (~19.074 GiB).
"""
import argparse
import json
import os
import random
import struct
import sys
import time

IIE_ENGRAM_MAGIC = 0x4D52474E45454949  # "IIEENGRM" little-endian
IIE_VERSION = 1
QUANT_TYPE_F8_E4M3 = 1
DATA_OFFSET = 4096
EXPECTED_NUM_SHARDS = 128
EXPECTED_SHARD_ROWS = 1250028
EXPECTED_ROW_DIM = 128
EXPECTED_TOTAL_ROWS = EXPECTED_NUM_SHARDS * EXPECTED_SHARD_ROWS  # 160,003,584
CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB streaming chunks

PREFIX = "model.language_model.layers.1.ple.ple_embedding"


def fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def read_safetensors_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return 8 + hlen, hdr


def bf16_scalar_to_f32(raw_2b: bytes) -> float:
    u16 = struct.unpack("<H", raw_2b)[0]
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def read_small_tensor(snap_dir: str, weight_map: dict, header_cache: dict, name: str):
    shard = weight_map[name]
    shard_path = os.path.join(snap_dir, shard)
    if shard not in header_cache:
        header_cache[shard] = read_safetensors_header(shard_path)
    data_start, hdr = header_cache[shard]
    meta = hdr[name]
    off0, off1 = meta["data_offsets"]
    fd = os.open(shard_path, os.O_RDONLY)
    try:
        raw = os.pread(fd, off1 - off0, data_start + off0)
    finally:
        os.close(fd)
    return meta["dtype"], meta["shape"], raw


def pack_engram_header(
    num_rows: int,
    row_dim: int,
    row_bytes: int,
    fp8_scale: float,
    eos_id: int,
    ple_mult: list[int],
    ple_vocab: list[int],
    ple_off: list[int],
) -> bytes:
    assert len(ple_mult) == 3
    assert len(ple_vocab) == 16
    assert len(ple_off) == 16
    body = struct.pack(
        "<QIIQIIQfi3q16q16q",
        IIE_ENGRAM_MAGIC,
        IIE_VERSION,
        QUANT_TYPE_F8_E4M3,
        num_rows,
        row_dim,
        row_bytes,
        DATA_OFFSET,
        fp8_scale,
        eos_id,
        *ple_mult,
        *ple_vocab,
        *ple_off,
    )
    assert len(body) == 328, f"Unexpected IieEngramHeader body len {len(body)}"
    return body + b"\x00" * (4096 - len(body))


def verify_random_rows(
    out_path: str,
    snap_dir: str,
    weight_map: dict,
    header_cache: dict,
    num_checks: int = 8,
    seed: int = 42,
):
    rng = random.Random(seed)
    # Always include first row, last row, shard boundary rows, plus random rows across shards
    test_rows = [
        0,
        EXPECTED_SHARD_ROWS - 1,
        EXPECTED_SHARD_ROWS,
        EXPECTED_TOTAL_ROWS - 1,
    ]
    while len(test_rows) < num_checks:
        test_rows.append(rng.randint(0, EXPECTED_TOTAL_ROWS - 1))

    out_fd = os.open(out_path, os.O_RDONLY)
    try:
        for row_idx in test_rows:
            shard_idx = row_idx // EXPECTED_SHARD_ROWS
            local_row = row_idx % EXPECTED_SHARD_ROWS
            tname = f"{PREFIX}.ngram_embedding.shard_{shard_idx}.weight"
            shard_file = weight_map[tname]
            shard_path = os.path.join(snap_dir, shard_file)
            data_start, hdr = header_cache[shard_file]
            off0, _ = hdr[tname]["data_offsets"]

            src_fd = os.open(shard_path, os.O_RDONLY)
            try:
                expected_bytes = os.pread(
                    src_fd, EXPECTED_ROW_DIM, data_start + off0 + local_row * EXPECTED_ROW_DIM
                )
            finally:
                os.close(src_fd)

            got_bytes = os.pread(
                out_fd, EXPECTED_ROW_DIM, DATA_OFFSET + row_idx * EXPECTED_ROW_DIM
            )
            assert got_bytes == expected_bytes, (
                f"Row mismatch at row={row_idx} (shard_{shard_idx} local={local_row})!"
            )
    finally:
        fadvise_dontneed(out_fd, 0, 0)
        os.close(out_fd)
    return test_rows


def main():
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B 20B PLE/Engram to .iie_engram")
    ap.add_argument("snap_dir", help="HuggingFace Qwen4-35B-A3B-FP8 snapshot directory")
    ap.add_argument("out_path", help="Output .iie_engram file path")
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.load(open(os.path.join(args.snap_dir, "config.json"), "r", encoding="utf-8"))
    tcfg = cfg["text_config"]
    eos_id = tcfg["eos_token_id"]
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    eos_id = int(eos_id)
    assert eos_id == 248044, f"Unexpected eos_token_id={eos_id}"

    idx = json.load(
        open(os.path.join(args.snap_dir, "model.safetensors.index.json"), "r", encoding="utf-8")
    )
    weight_map = idx["weight_map"]
    header_cache: dict[str, tuple[int, dict]] = {}

    # Load PLE hash buffers & global FP8 scale
    dt_m, sh_m, raw_m = read_small_tensor(
        args.snap_dir, weight_map, header_cache, f"{PREFIX}.layer_multipliers"
    )
    assert dt_m == "I64" and sh_m == [3], f"Bad layer_multipliers: {dt_m} {sh_m}"
    ple_mult = list(struct.unpack("<3q", raw_m))

    dt_v, sh_v, raw_v = read_small_tensor(
        args.snap_dir, weight_map, header_cache, f"{PREFIX}.ngram_heads_vocab_sizes"
    )
    assert dt_v == "I64" and sh_v == [16], f"Bad ngram_heads_vocab_sizes: {dt_v} {sh_v}"
    ple_vocab = list(struct.unpack("<16q", raw_v))

    dt_o, sh_o, raw_o = read_small_tensor(
        args.snap_dir, weight_map, header_cache, f"{PREFIX}.ngram_heads_offsets"
    )
    assert dt_o == "I64" and sh_o == [16], f"Bad ngram_heads_offsets: {dt_o} {sh_o}"
    ple_off = list(struct.unpack("<16q", raw_o))

    dt_s, sh_s, raw_s = read_small_tensor(
        args.snap_dir, weight_map, header_cache, f"{PREFIX}.ngram_embedding.weight_scale"
    )
    if dt_s == "BF16":
        fp8_scale = bf16_scalar_to_f32(raw_s)
    elif dt_s == "F32":
        fp8_scale = struct.unpack("<f", raw_s)[0]
    else:
        raise ValueError(f"Unsupported weight_scale dtype: {dt_s}")

    # Verify all 128 shard tensors exist and have exact shape/dtype BEFORE writing
    shard_specs = []
    total_rows = 0
    for sidx in range(EXPECTED_NUM_SHARDS):
        tname = f"{PREFIX}.ngram_embedding.shard_{sidx}.weight"
        assert tname in weight_map, f"Missing {tname}"
        sf = weight_map[tname]
        if sf not in header_cache:
            header_cache[sf] = read_safetensors_header(os.path.join(args.snap_dir, sf))
        data_start, hdr = header_cache[sf]
        meta = hdr[tname]
        assert meta["dtype"] == "F8_E4M3", f"{tname}: expected F8_E4M3, got {meta['dtype']}"
        assert meta["shape"] == [EXPECTED_SHARD_ROWS, EXPECTED_ROW_DIM], (
            f"{tname}: unexpected shape {meta['shape']}"
        )
        off0, off1 = meta["data_offsets"]
        nbytes = off1 - off0
        assert nbytes == EXPECTED_SHARD_ROWS * EXPECTED_ROW_DIM
        shard_specs.append((sidx, sf, data_start + off0, nbytes))
        total_rows += EXPECTED_SHARD_ROWS

    assert total_rows == EXPECTED_TOTAL_ROWS
    assert ple_off[-1] + ple_vocab[-1] <= total_rows, "PLE offsets exceed total_rows!"

    print(
        f"[iie_engram] Packing {EXPECTED_NUM_SHARDS} shards ({total_rows:,} x {EXPECTED_ROW_DIM} F8_E4M3 = "
        f"{total_rows * EXPECTED_ROW_DIM / (1024**3):.3f} GiB), fp8_scale={fp8_scale:.12g}, eos_id={eos_id}"
    )

    header_bytes = pack_engram_header(
        num_rows=total_rows,
        row_dim=EXPECTED_ROW_DIM,
        row_bytes=EXPECTED_ROW_DIM,
        fp8_scale=fp8_scale,
        eos_id=eos_id,
        ple_mult=ple_mult,
        ple_vocab=ple_vocab,
        ple_off=ple_off,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    tmp_path = args.out_path + ".tmp"
    out_fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    total_written = 0
    open_src_file = None
    open_src_fd = -1

    try:
        # Write 4KB header
        w = os.write(out_fd, header_bytes)
        assert w == 4096
        total_written += w

        for sidx, sf, src_off, nbytes in shard_specs:
            if sf != open_src_file:
                if open_src_fd >= 0:
                    fadvise_dontneed(open_src_fd, 0, 0)
                    os.close(open_src_fd)
                open_src_file = sf
                open_src_fd = os.open(os.path.join(args.snap_dir, sf), os.O_RDONLY)

            rem = nbytes
            cur_off = src_off
            while rem > 0:
                take = CHUNK_BYTES if rem > CHUNK_BYTES else rem
                buf = os.pread(open_src_fd, take, cur_off)
                assert len(buf) == take, f"Short read on {sf} at {cur_off}"
                mv = memoryview(buf)
                written = 0
                while written < take:
                    n = os.write(out_fd, mv[written:])
                    assert n > 0
                    written += n
                cur_off += take
                rem -= take
                total_written += take

            # Evict written chunk from OS page cache to keep live GB10 system RAM untouched
            fadvise_dontneed(out_fd, total_written - nbytes, nbytes)
            if (sidx + 1) % 16 == 0 or sidx == EXPECTED_NUM_SHARDS - 1:
                dt = time.monotonic() - t0
                gbps = (total_written / (1024**3)) / max(dt, 1e-6)
                print(
                    f"  shard {sidx + 1:3d}/{EXPECTED_NUM_SHARDS} | "
                    f"{total_written / (1024**3):6.2f} GiB | {dt:5.1f}s ({gbps:.2f} GiB/s)",
                    flush=True,
                )

        os.fsync(out_fd)
    finally:
        if open_src_fd >= 0:
            fadvise_dontneed(open_src_fd, 0, 0)
            os.close(open_src_fd)
        fadvise_dontneed(out_fd, 0, 0)
        os.close(out_fd)

    os.replace(tmp_path, args.out_path)

    expected_size = DATA_OFFSET + EXPECTED_TOTAL_ROWS * EXPECTED_ROW_DIM
    actual_size = os.path.getsize(args.out_path)
    assert actual_size == expected_size, f"Size mismatch: {actual_size} != {expected_size}"

    checked = verify_random_rows(args.out_path, args.snap_dir, weight_map, header_cache, num_checks=8)
    elapsed = time.monotonic() - t0
    print(
        f"[iie_engram] SUCCESS! Wrote {os.path.abspath(args.out_path)} "
        f"({actual_size:,} B = {actual_size / (1024**3):.4f} GiB) in {elapsed:.1f}s"
    )
    print(f"[iie_engram] Byte-exact spot-check passed on {len(checked)} rows: {checked}")


if __name__ == "__main__":
    main()
