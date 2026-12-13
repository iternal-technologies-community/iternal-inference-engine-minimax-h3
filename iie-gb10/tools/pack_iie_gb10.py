#!/usr/bin/env python3
"""
pack_iie_gb10.py - Zero-Download Streaming Safetensors -> .iie Bare-Metal Weight Packer
for Qwen/Qwen4-35B-A3B-FP8 on NVIDIA Dell GB10 (sm_121, CUDA 13.0).

Streams all 33 safetensors shards sequentially using direct POSIX pread + POSIX_FADV_DONTNEED
and calls compiled OpenMP C helper `librht_quant_helper.so` across all 20 ARMv9 cores.
Peak RSS stays strictly < 1 GiB (safe to run alongside live services!).

Output layout matches `iie-gb10/include/iie_format.h` bit-for-bit:
  [0 .. 4095]                        4KB IieHeader (magic=IIE_MAGIC, ver=1, flags=0x0F)
  [dense_offset .. +dense_size]      Dense Arena (~3.38 GiB, all tensors 4KB-aligned)
                                       - 40 x IieLayerDenseDesc + native FP16 projections + FP32 norms (+1 pre-folded!)
                                       - IiePleDenseDesc + Layer 1 PLE dense weights
                                       - Final IieHcOffsets + hyper_connection_mixer weights
  [experts_offset .. +experts_size]  40 x 256 MoE Experts (15.078 GiB, 1,581,056 B/expert)
                                       - RHT-2048 rotated 7-alpha MSE INT4 w_gu [1024, 2048]
                                       - Unrotated 7-alpha MSE INT4 w_dn [2048, 512]
                                       - Exact IEEE FP16 row scales s_gu [1024], s_dn [2048]
  [embed_offset .. +embed_size]      embed_tokens [248320, 2048] native FP16 (970 MiB)
  [lm_head_offset .. +lm_head_size]  lm_head [248320, 2048] native FP16 (970 MiB)
"""
import argparse
import ctypes
import json
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field

# Constants from iie-gb10/include/iie_format.h
IIE_MAGIC = 0x3031424745494951
IIE_VERSION = 1

IIE_NUM_LAYERS = 40
IIE_HIDDEN_SIZE = 2048
IIE_HC_COUNT = 4
IIE_HC_HIDDEN = 8192
IIE_HC_LOWRANK = 256
IIE_VOCAB_SIZE = 248320

IIE_NUM_EXPERTS = 256
IIE_MOE_INTER = 512

IIE_DN_QKV_DIM = 8192
IIE_DN_V_DIM = 4096
IIE_DN_IN_DIM = 12288

IIE_QSA_Q_DIM = 4096
IIE_QSA_KV_DIM = 512
IIE_QSA_IDX_DIM = 640
IIE_QSA_IN_DIM = 9856

IIE_EXP_RECORD_BYTES = 1581056

IIE_FLAG_EXP_RHT_2048 = 1 << 0
IIE_FLAG_NORM_PLUS1 = 1 << 1
IIE_FLAG_DENSE_FP16 = 1 << 2
IIE_FLAG_LM_HEAD_FP16 = 1 << 3

DEFAULT_RHT_SEED = 0x5157454E34524854  # "QWEN4RHT"


def align_4k(x: int) -> int:
    return (x + 4095) & ~4095


def fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def write_all(fd: int, data) -> None:
    mv = memoryview(data)
    total = len(mv)
    written = 0
    while written < total:
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError("os.write returned <= 0")
        written += n


class SafetensorsIndex:
    """Zero-mmap pread-based reader for sharded HuggingFace safetensors."""

    def __init__(self, snap_dir: str):
        self.snap_dir = snap_dir
        idx_path = os.path.join(snap_dir, "model.safetensors.index.json")
        self.weight_map: dict[str, str] = json.load(open(idx_path, "r", encoding="utf-8"))[
            "weight_map"
        ]
        self.shards = sorted(set(self.weight_map.values()))
        # tensor_name -> (shard_name, abs_file_offset, byte_len, dtype, shape)
        self.tensors: dict[str, tuple[str, int, int, str, list[int]]] = {}
        self._fds: dict[str, int] = {}

        for sh in self.shards:
            p = os.path.join(snap_dir, sh)
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            data_start = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                o0, o1 = v["data_offsets"]
                self.tensors[k] = (sh, data_start + o0, o1 - o0, v["dtype"], v["shape"])

    def _get_fd(self, shard: str) -> int:
        fd = self._fds.get(shard)
        if fd is None:
            fd = os.open(os.path.join(self.snap_dir, shard), os.O_RDONLY)
            self._fds[shard] = fd
        return fd

    def drop_shard_cache(self, shard: str) -> None:
        fd = self._fds.pop(shard, None)
        if fd is not None:
            fadvise_dontneed(fd, 0, 0)
            os.close(fd)

    def drop_all_caches(self) -> None:
        for shard in list(self._fds.keys()):
            self.drop_shard_cache(shard)

    def meta(self, name: str):
        if name not in self.tensors:
            raise KeyError(f"Missing safetensors key: {name}")
        return self.tensors[name]

    def read_raw(
        self,
        name: str,
        expected_dtype: str | None = None,
        expected_shape: list[int] | None = None,
    ) -> bytes:
        sh, off, nbytes, dt, shape = self.meta(name)
        if expected_dtype is not None and dt != expected_dtype:
            raise ValueError(f"{name}: expected dtype {expected_dtype}, got {dt}")
        if expected_shape is not None and shape != expected_shape:
            raise ValueError(f"{name}: expected shape {expected_shape}, got {shape}")
        fd = self._get_fd(sh)
        raw = os.pread(fd, nbytes, off)
        if len(raw) != nbytes:
            raise OSError(f"Short pread on {name}: {len(raw)} != {nbytes}")
        return raw

    def read_slice(self, name: str, byte_offset: int, byte_len: int) -> bytes:
        sh, off, nbytes, _, _ = self.meta(name)
        assert byte_offset + byte_len <= nbytes
        fd = self._get_fd(sh)
        raw = os.pread(fd, byte_len, off + byte_offset)
        if len(raw) != byte_len:
            raise OSError(f"Short slice pread on {name}")
        return raw


def load_or_compile_helper(tools_dir: str) -> ctypes.CDLL:
    c_src = os.path.join(tools_dir, "rht_quant_helper.c")
    so_path = os.path.join(tools_dir, "librht_quant_helper.so")
    need_build = (not os.path.isfile(so_path)) or (
        os.path.getmtime(c_src) > os.path.getmtime(so_path)
    )
    if need_build:
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-shared",
            "-fPIC",
            "-o",
            so_path,
            c_src,
            "-lm",
        ]
        print(f"[pack] Compiling C helper: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(so_path)
    lib.iie_rht_init.argtypes = [ctypes.c_uint64]
    lib.iie_rht_init.restype = None

    lib.iie_fp8_init.argtypes = []
    lib.iie_fp8_init.restype = None

    lib.iie_bf16_to_fp16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.iie_bf16_to_fp16.restype = None

    lib.iie_bf16_to_fp32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.iie_bf16_to_fp32.restype = None

    lib.iie_pack_experts_batch_fp8.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.iie_pack_experts_batch_fp8.restype = ctypes.c_uint64

    return lib


@dataclass
class HcOffsets:
    hc_norm_off: int = 0
    w_down_off: int = 0
    w_up_off: int = 0
    w_inject_off: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<4Q", self.hc_norm_off, self.w_down_off, self.w_up_off, self.w_inject_off
        )


@dataclass
class LayerDenseDesc:
    is_full_attn: int = 0
    attn_hc: HcOffsets = field(default_factory=HcOffsets)
    mlp_hc: HcOffsets = field(default_factory=HcOffsets)
    w_in_off: int = 0
    w_out_off: int = 0
    dn_wa_off: int = 0
    dn_wb_off: int = 0
    dn_conv_off: int = 0
    dn_alog_off: int = 0
    dn_dtbias_off: int = 0
    dn_norm_off: int = 0
    qsa_qnorm_off: int = 0
    qsa_knorm_off: int = 0
    qsa_idxqnorm_off: int = 0
    qsa_idxknorm_off: int = 0
    router_w_off: int = 0
    sh_gu_w_off: int = 0
    sh_dn_w_off: int = 0
    sh_gate_w_off: int = 0

    def pack(self) -> bytes:
        b = (
            struct.pack("<II", self.is_full_attn, 0)
            + self.attn_hc.pack()
            + self.mlp_hc.pack()
            + struct.pack(
                "<16Q",
                self.w_in_off,
                self.w_out_off,
                self.dn_wa_off,
                self.dn_wb_off,
                self.dn_conv_off,
                self.dn_alog_off,
                self.dn_dtbias_off,
                self.dn_norm_off,
                self.qsa_qnorm_off,
                self.qsa_knorm_off,
                self.qsa_idxqnorm_off,
                self.qsa_idxknorm_off,
                self.router_w_off,
                self.sh_gu_w_off,
                self.sh_dn_w_off,
                self.sh_gate_w_off,
            )
        )
        assert len(b) == 200
        return b


@dataclass
class PleDenseDesc:
    w_kv_off: int = 0
    norm_key_off: int = 0
    norm_qry_off: int = 0
    norm_conv_off: int = 0
    conv1d_w_off: int = 0

    def pack(self) -> bytes:
        b = struct.pack(
            "<5Q",
            self.w_kv_off,
            self.norm_key_off,
            self.norm_qry_off,
            self.norm_conv_off,
            self.conv1d_w_off,
        )
        assert len(b) == 40
        return b


def compute_dense_layout():
    off = 0

    def a4k(sz: int) -> int:
        nonlocal off
        off = align_4k(off)
        start = off
        off += sz
        return start

    layer_dense_off = []
    ldesc: list[LayerDenseDesc] = []
    for l in range(IIE_NUM_LAYERS):
        is_full = (l % 4) == 3
        L = LayerDenseDesc(is_full_attn=1 if is_full else 0)
        layer_dense_off.append(a4k(200))

        # attn_hc
        L.attn_hc.hc_norm_off = a4k(IIE_HC_HIDDEN * 4)
        L.attn_hc.w_down_off = a4k(IIE_HC_LOWRANK * IIE_HC_HIDDEN * 2)
        L.attn_hc.w_up_off = a4k(IIE_HC_HIDDEN * IIE_HC_LOWRANK * 2)
        L.attn_hc.w_inject_off = a4k(IIE_HC_COUNT * IIE_HC_HIDDEN * 4)

        # mlp_hc
        L.mlp_hc.hc_norm_off = a4k(IIE_HC_HIDDEN * 4)
        L.mlp_hc.w_down_off = a4k(IIE_HC_LOWRANK * IIE_HC_HIDDEN * 2)
        L.mlp_hc.w_up_off = a4k(IIE_HC_HIDDEN * IIE_HC_LOWRANK * 2)
        L.mlp_hc.w_inject_off = a4k(IIE_HC_COUNT * IIE_HC_HIDDEN * 4)

        if not is_full:
            L.w_in_off = a4k(IIE_DN_IN_DIM * IIE_HIDDEN_SIZE * 2)
            L.w_out_off = a4k(IIE_HIDDEN_SIZE * IIE_DN_V_DIM * 2)
            L.dn_wa_off = a4k(32 * IIE_HIDDEN_SIZE * 4)
            L.dn_wb_off = a4k(32 * IIE_HIDDEN_SIZE * 4)
            L.dn_conv_off = a4k(IIE_DN_QKV_DIM * 4 * 4)
            L.dn_alog_off = a4k(32 * 4)
            L.dn_dtbias_off = a4k(32 * 4)
            L.dn_norm_off = a4k(128 * 4)
        else:
            L.w_in_off = a4k(IIE_QSA_IN_DIM * IIE_HIDDEN_SIZE * 2)
            L.w_out_off = a4k(IIE_HIDDEN_SIZE * IIE_QSA_Q_DIM * 2)
            L.qsa_qnorm_off = a4k(256 * 4)
            L.qsa_knorm_off = a4k(256 * 4)
            L.qsa_idxqnorm_off = a4k(128 * 4)
            L.qsa_idxknorm_off = a4k(128 * 4)

        L.router_w_off = a4k(IIE_NUM_EXPERTS * IIE_HIDDEN_SIZE * 2)
        L.sh_gu_w_off = a4k(2 * IIE_MOE_INTER * IIE_HIDDEN_SIZE * 2)
        L.sh_dn_w_off = a4k(IIE_HIDDEN_SIZE * IIE_MOE_INTER * 2)
        L.sh_gate_w_off = a4k(IIE_HIDDEN_SIZE * 4)
        ldesc.append(L)

    ple_dense_off = a4k(40)
    ple = PleDenseDesc(
        w_kv_off=a4k(10240 * IIE_HIDDEN_SIZE * 2),
        norm_key_off=a4k(IIE_HC_HIDDEN * 4),
        norm_qry_off=a4k(IIE_HC_HIDDEN * 4),
        norm_conv_off=a4k(IIE_HC_HIDDEN * 4),
        conv1d_w_off=a4k(IIE_HC_HIDDEN * 4 * 4),
    )

    final_hc_off = a4k(32)
    final_hc = HcOffsets(
        hc_norm_off=a4k(IIE_HC_HIDDEN * 4),
        w_down_off=a4k(IIE_HC_LOWRANK * IIE_HC_HIDDEN * 2),
        w_up_off=a4k(IIE_HC_HIDDEN * IIE_HC_LOWRANK * 2),
        w_inject_off=0,
    )

    dense_size = align_4k(off)
    return dense_size, layer_dense_off, ldesc, ple_dense_off, ple, final_hc_off, final_hc


class DenseArenaWriter:
    """Sequential streaming writer for the dense arena with strict 4KB offset assertions."""

    def __init__(self, out_fd: int, base_file_off: int, total_size: int):
        self.fd = out_fd
        self.base = base_file_off
        self.total_size = total_size
        self.rel = 0
        self._zero_page = b"\x00" * 4096

    def _pad_to(self, target_rel: int) -> None:
        if target_rel < self.rel:
            raise RuntimeError(f"Non-monotonic dense write: target {target_rel} < cur {self.rel}")
        pad = target_rel - self.rel
        while pad > 0:
            take = 4096 if pad >= 4096 else pad
            write_all(self.fd, self._zero_page[:take])
            pad -= take
            self.rel += take

    def write_at(self, target_rel: int, payload) -> None:
        self._pad_to(target_rel)
        write_all(self.fd, payload)
        self.rel += len(payload)

    def finish(self) -> None:
        self._pad_to(self.total_size)
        fadvise_dontneed(self.fd, self.base, self.total_size)


def bf16_bytes_to_fp16_buf(lib: ctypes.CDLL, raw_bf16: bytes, tag: str) -> tuple[bytearray, float]:
    n = len(raw_bf16) // 2
    assert n * 2 == len(raw_bf16)
    src = (ctypes.c_uint16 * n).from_buffer_copy(raw_bf16)
    dst_ba = bytearray(n * 2)
    dst = (ctypes.c_uint16 * n).from_buffer(dst_ba)
    nonfin = ctypes.c_uint64(0)
    maxabs = ctypes.c_float(0.0)
    lib.iie_bf16_to_fp16(src, dst, n, ctypes.byref(nonfin), ctypes.byref(maxabs))
    if nonfin.value != 0:
        raise ValueError(f"Non-finite or FP16-overflow ({nonfin.value} elems, maxabs={maxabs.value}) in {tag}")
    return dst_ba, maxabs.value


def bf16_bytes_to_fp32_buf(lib: ctypes.CDLL, raw_bf16: bytes, add_bias: float, tag: str) -> bytearray:
    n = len(raw_bf16) // 2
    assert n * 2 == len(raw_bf16)
    src = (ctypes.c_uint16 * n).from_buffer_copy(raw_bf16)
    dst_ba = bytearray(n * 4)
    dst = (ctypes.c_float * n).from_buffer(dst_ba)
    nonfin = ctypes.c_uint64(0)
    lib.iie_bf16_to_fp32(src, dst, n, ctypes.c_float(add_bias), ctypes.byref(nonfin))
    if nonfin.value != 0:
        raise ValueError(f"Non-finite ({nonfin.value} elems) in {tag}")
    return dst_ba


def pack_iie_header(
    dense_offset: int,
    dense_size: int,
    experts_offset: int,
    experts_size: int,
    embed_offset: int,
    embed_size: int,
    lm_head_offset: int,
    lm_head_size: int,
    rht_seed: int,
    ple_mult: list[int],
    ple_vocab: list[int],
    ple_off: list[int],
    rms_norm_eps: float,
    rope_theta: float,
    layer_dense_off: list[int],
    ple_dense_off: int,
    final_hc_off: int,
) -> bytes:
    flags = (
        IIE_FLAG_EXP_RHT_2048
        | IIE_FLAG_NORM_PLUS1
        | IIE_FLAG_DENSE_FP16
        | IIE_FLAG_LM_HEAD_FP16
    )
    body = struct.pack(
        "<QIIQQQQQQQQQ3q16q16qff40QQQ",
        IIE_MAGIC,
        IIE_VERSION,
        flags,
        dense_offset,
        dense_size,
        experts_offset,
        experts_size,
        embed_offset,
        embed_size,
        lm_head_offset,
        lm_head_size,
        rht_seed,
        *ple_mult,
        *ple_vocab,
        *ple_off,
        rms_norm_eps,
        rope_theta,
        *layer_dense_off,
        ple_dense_off,
        final_hc_off,
    )
    assert len(body) == 712, f"Expected 712-byte IieHeader body, got {len(body)}"
    return body + b"\x00" * (4096 - len(body))


def main():
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B-FP8 safetensors -> .iie")
    ap.add_argument("snap_dir", help="HuggingFace Qwen4-35B-A3B-FP8 snapshot directory")
    ap.add_argument("out_path", help="Output .iie file path")
    ap.add_argument("--rht-seed", type=lambda x: int(x, 0), default=DEFAULT_RHT_SEED)
    ap.add_argument("--expert-batch", type=int, default=64, help="Experts per C/OpenMP batch (divisor of 256)")
    args = ap.parse_args()

    assert 256 % args.expert_batch == 0, "--expert-batch must divide 256"

    t0 = time.monotonic()
    tools_dir = os.path.dirname(os.path.abspath(__file__))
    lib = load_or_compile_helper(tools_dir)
    lib.iie_rht_init(args.rht_seed)
    lib.iie_fp8_init()

    cfg = json.load(open(os.path.join(args.snap_dir, "config.json"), "r", encoding="utf-8"))
    tcfg = cfg["text_config"]
    rms_norm_eps = float(tcfg["rms_norm_eps"])
    rope_theta = float(tcfg["rope_parameters"]["rope_theta"])
    assert tcfg["num_hidden_layers"] == IIE_NUM_LAYERS
    assert tcfg["hidden_size"] == IIE_HIDDEN_SIZE
    assert tcfg["vocab_size"] == IIE_VOCAB_SIZE
    assert tcfg["num_experts"] == IIE_NUM_EXPERTS
    assert tcfg["moe_intermediate_size"] == IIE_MOE_INTER

    st = SafetensorsIndex(args.snap_dir)
    print(f"[pack] Indexed {len(st.tensors):,} tensors across {len(st.shards)} shards ({time.monotonic() - t0:.2f}s)", flush=True)

    ple_prefix = "model.language_model.layers.1.ple.ple_embedding"
    ple_mult = list(struct.unpack("<3q", st.read_raw(f"{ple_prefix}.layer_multipliers", "I64", [3])))
    ple_vocab = list(struct.unpack("<16q", st.read_raw(f"{ple_prefix}.ngram_heads_vocab_sizes", "I64", [16])))
    ple_off = list(struct.unpack("<16q", st.read_raw(f"{ple_prefix}.ngram_heads_offsets", "I64", [16])))

    (
        dense_size,
        layer_dense_off,
        ldesc,
        ple_dense_off,
        ple,
        final_hc_off,
        final_hc,
    ) = compute_dense_layout()

    dense_offset = 4096
    experts_offset = dense_offset + dense_size
    experts_size = IIE_NUM_LAYERS * IIE_NUM_EXPERTS * IIE_EXP_RECORD_BYTES
    embed_offset = experts_offset + experts_size
    embed_size = IIE_VOCAB_SIZE * IIE_HIDDEN_SIZE * 2
    lm_head_offset = embed_offset + embed_size
    lm_head_size = IIE_VOCAB_SIZE * IIE_HIDDEN_SIZE * 2
    total_file_size = lm_head_offset + lm_head_size

    assert dense_offset % 4096 == 0
    assert experts_offset % 4096 == 0
    assert embed_offset % 4096 == 0
    assert lm_head_offset % 4096 == 0

    print(
        f"[pack] Target layout ({total_file_size / (1024**3):.3f} GiB total):\n"
        f"  header  : off={0:12d}  size={4096:12d}\n"
        f"  dense   : off={dense_offset:12d}  size={dense_size:12d} ({dense_size / (1024**3):.3f} GiB)\n"
        f"  experts : off={experts_offset:12d}  size={experts_size:12d} ({experts_size / (1024**3):.3f} GiB)\n"
        f"  embed   : off={embed_offset:12d}  size={embed_size:12d} ({embed_size / (1024**2):.1f} MiB)\n"
        f"  lm_head : off={lm_head_offset:12d}  size={lm_head_size:12d} ({lm_head_size / (1024**2):.1f} MiB)\n"
        f"  rht_seed=0x{args.rht_seed:016X}  eps={rms_norm_eps}  rope_theta={rope_theta}",
        flush=True,
    )

    hdr_bytes = pack_iie_header(
        dense_offset=dense_offset,
        dense_size=dense_size,
        experts_offset=experts_offset,
        experts_size=experts_size,
        embed_offset=embed_offset,
        embed_size=embed_size,
        lm_head_offset=lm_head_offset,
        lm_head_size=lm_head_size,
        rht_seed=args.rht_seed,
        ple_mult=ple_mult,
        ple_vocab=ple_vocab,
        ple_off=ple_off,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        layer_dense_off=layer_dense_off,
        ple_dense_off=ple_dense_off,
        final_hc_off=final_hc_off,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    tmp_path = args.out_path + ".tmp"
    out_fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)

    max_dense_fp16 = 0.0

    def emit_fp16(dw: DenseArenaWriter, rel_off: int, tensor_specs: list[tuple[str, list[int]]]):
        nonlocal max_dense_fp16
        chunks = [st.read_raw(name, "BF16", shape) for name, shape in tensor_specs]
        raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        del chunks
        buf, ma = bf16_bytes_to_fp16_buf(lib, raw, tensor_specs[0][0])
        if ma > max_dense_fp16:
            max_dense_fp16 = ma
        dw.write_at(rel_off, buf)

    def emit_fp32(dw: DenseArenaWriter, rel_off: int, name: str, shape: list[int], plus_one: bool = False):
        raw = st.read_raw(name, "BF16", shape)
        buf = bf16_bytes_to_fp32_buf(lib, raw, 1.0 if plus_one else 0.0, name)
        dw.write_at(rel_off, buf)

    try:
        # 1. Write 4KB Header
        write_all(out_fd, hdr_bytes)

        # 2. Stream Dense Arena (40 layers + PLE + Final HC)
        print("[pack] Phase 1/4: Streaming Dense Arena (40 layers + PLE + Final HC)...", flush=True)
        t_dense = time.monotonic()
        dw = DenseArenaWriter(out_fd, dense_offset, dense_size)

        for l in range(IIE_NUM_LAYERS):
            L = ldesc[l]
            pfx = f"model.language_model.layers.{l}"
            dw.write_at(layer_dense_off[l], L.pack())

            # attn_hyper_connection (hc_norm is 1-centered -> +1.0 pre-folded!)
            emit_fp32(dw, L.attn_hc.hc_norm_off, f"{pfx}.attn_hyper_connection.hc_norm.weight", [8192], plus_one=True)
            emit_fp16(dw, L.attn_hc.w_down_off, [(f"{pfx}.attn_hyper_connection.input_mix_weight_down.weight", [256, 8192])])
            emit_fp16(dw, L.attn_hc.w_up_off, [(f"{pfx}.attn_hyper_connection.input_mix_weight_up.weight", [8192, 256])])
            emit_fp32(dw, L.attn_hc.w_inject_off, f"{pfx}.attn_hyper_connection.block_inject_weight.weight", [4, 8192], plus_one=False)

            # mlp_hyper_connection (hc_norm is 1-centered -> +1.0 pre-folded!)
            emit_fp32(dw, L.mlp_hc.hc_norm_off, f"{pfx}.mlp_hyper_connection.hc_norm.weight", [8192], plus_one=True)
            emit_fp16(dw, L.mlp_hc.w_down_off, [(f"{pfx}.mlp_hyper_connection.input_mix_weight_down.weight", [256, 8192])])
            emit_fp16(dw, L.mlp_hc.w_up_off, [(f"{pfx}.mlp_hyper_connection.input_mix_weight_up.weight", [8192, 256])])
            emit_fp32(dw, L.mlp_hc.w_inject_off, f"{pfx}.mlp_hyper_connection.block_inject_weight.weight", [4, 8192], plus_one=False)

            if not L.is_full_attn:
                # Gated DeltaNet
                emit_fp16(
                    dw,
                    L.w_in_off,
                    [
                        (f"{pfx}.linear_attn.in_proj_qkv.weight", [8192, 2048]),
                        (f"{pfx}.linear_attn.in_proj_z.weight", [4096, 2048]),
                    ],
                )
                emit_fp16(dw, L.w_out_off, [(f"{pfx}.linear_attn.out_proj.weight", [2048, 4096])])
                emit_fp32(dw, L.dn_wa_off, f"{pfx}.linear_attn.in_proj_a.weight", [32, 2048], plus_one=False)
                emit_fp32(dw, L.dn_wb_off, f"{pfx}.linear_attn.in_proj_b.weight", [32, 2048], plus_one=False)
                emit_fp32(dw, L.dn_conv_off, f"{pfx}.linear_attn.conv1d.weight", [8192, 1, 4], plus_one=False)
                emit_fp32(dw, L.dn_alog_off, f"{pfx}.linear_attn.A_log", [32], plus_one=False)
                emit_fp32(dw, L.dn_dtbias_off, f"{pfx}.linear_attn.dt_bias", [32], plus_one=False)
                # CRITICAL: linear_attn.norm (Qwen4ExpTextRMSNormGated) is NOT 1-centered!
                emit_fp32(dw, L.dn_norm_off, f"{pfx}.linear_attn.norm.weight", [128], plus_one=False)
            else:
                # QSA Full Attention
                emit_fp16(
                    dw,
                    L.w_in_off,
                    [
                        (f"{pfx}.self_attn.q_proj.weight", [8192, 2048]),
                        (f"{pfx}.self_attn.k_proj.weight", [512, 2048]),
                        (f"{pfx}.self_attn.v_proj.weight", [512, 2048]),
                        (f"{pfx}.self_attn.indexer.index_qk_proj.weight", [640, 2048]),
                    ],
                )
                emit_fp16(dw, L.w_out_off, [(f"{pfx}.self_attn.o_proj.weight", [2048, 4096])])
                # ALL 4 QSA norms are Qwen4ExpTextRMSNorm -> +1.0 pre-folded!
                emit_fp32(dw, L.qsa_qnorm_off, f"{pfx}.self_attn.q_norm.weight", [256], plus_one=True)
                emit_fp32(dw, L.qsa_knorm_off, f"{pfx}.self_attn.k_norm.weight", [256], plus_one=True)
                emit_fp32(dw, L.qsa_idxqnorm_off, f"{pfx}.self_attn.indexer.q_layernorm.weight", [128], plus_one=True)
                emit_fp32(dw, L.qsa_idxknorm_off, f"{pfx}.self_attn.indexer.k_layernorm.weight", [128], plus_one=True)

            # MoE Router + Shared Expert
            emit_fp16(dw, L.router_w_off, [(f"{pfx}.mlp.gate.weight", [256, 2048])])
            emit_fp16(
                dw,
                L.sh_gu_w_off,
                [
                    (f"{pfx}.mlp.shared_expert.gate_proj.weight", [512, 2048]),
                    (f"{pfx}.mlp.shared_expert.up_proj.weight", [512, 2048]),
                ],
            )
            emit_fp16(dw, L.sh_dn_w_off, [(f"{pfx}.mlp.shared_expert.down_proj.weight", [2048, 512])])
            emit_fp32(dw, L.sh_gate_w_off, f"{pfx}.mlp.shared_expert_gate.weight", [1, 2048], plus_one=False)

            if (l + 1) % 10 == 0:
                print(
                    f"  dense layer {l + 1:2d}/{IIE_NUM_LAYERS} ({time.monotonic() - t_dense:.1f}s)",
                    flush=True,
                )

        # Layer 1 PLE Dense
        dw.write_at(ple_dense_off, ple.pack())
        emit_fp16(
            dw,
            ple.w_kv_off,
            [
                ("model.language_model.layers.1.ple.key_proj.weight", [8192, 2048]),
                ("model.language_model.layers.1.ple.value_proj.weight", [2048, 2048]),
            ],
        )
        emit_fp32(dw, ple.norm_key_off, "model.language_model.layers.1.ple.norm_key.weight", [8192], plus_one=True)
        emit_fp32(dw, ple.norm_qry_off, "model.language_model.layers.1.ple.norm_query.weight", [8192], plus_one=True)
        emit_fp32(dw, ple.norm_conv_off, "model.language_model.layers.1.ple.norm_conv.weight", [8192], plus_one=True)
        emit_fp32(dw, ple.conv1d_w_off, "model.language_model.layers.1.ple.conv1d.weight", [8192, 1, 4], plus_one=False)

        # Final Hyper-Connection Mixer (no block_inject_weight)
        dw.write_at(final_hc_off, final_hc.pack())
        emit_fp32(dw, final_hc.hc_norm_off, "model.language_model.hyper_connection_mixer.hc_norm.weight", [8192], plus_one=True)
        emit_fp16(dw, final_hc.w_down_off, [("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", [256, 8192])])
        emit_fp16(dw, final_hc.w_up_off, [("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", [8192, 256])])

        dw.finish()
        st.drop_all_caches()
        print(
            f"[pack] Dense Arena complete ({dense_size / (1024**3):.3f} GiB, max_fp16_abs={max_dense_fp16:.4f}, "
            f"{time.monotonic() - t_dense:.1f}s)",
            flush=True,
        )

        # 3. Stream MoE Experts (40 x 256 -> RHT-2048 INT4 w_gu + unrotated INT4 w_dn)
        print(
            f"[pack] Phase 2/4: Packing {IIE_NUM_LAYERS} x {IIE_NUM_EXPERTS} MoE experts "
            f"(batch={args.expert_batch}, OpenMP C helper)...",
            flush=True,
        )
        t_exp = time.monotonic()
        B = args.expert_batch
        gate_fp8_buf = (ctypes.c_uint8 * (B * 512 * 2048))()
        gate_sc_buf = (ctypes.c_float * (B * 64))()
        up_fp8_buf = (ctypes.c_uint8 * (B * 512 * 2048))()
        up_sc_buf = (ctypes.c_float * (B * 64))()
        down_fp8_buf = (ctypes.c_uint8 * (B * 2048 * 512))()
        down_sc_buf = (ctypes.c_float * (B * 64))()
        out_rec_ba = bytearray(B * IIE_EXP_RECORD_BYTES)
        out_rec_ptr = (ctypes.c_uint8 * (B * IIE_EXP_RECORD_BYTES)).from_buffer(out_rec_ba)

        g_mv = memoryview(gate_fp8_buf).cast("B")
        gs_mv = memoryview(gate_sc_buf).cast("B")
        u_mv = memoryview(up_fp8_buf).cast("B")
        us_mv = memoryview(up_sc_buf).cast("B")
        d_mv = memoryview(down_fp8_buf).cast("B")
        ds_mv = memoryview(down_sc_buf).cast("B")

        exp_written = 0
        for l in range(IIE_NUM_LAYERS):
            for e0 in range(0, IIE_NUM_EXPERTS, B):
                for j in range(B):
                    e = e0 + j
                    ep = f"model.language_model.layers.{l}.mlp.experts.{e}"
                    g_off = j * (512 * 2048)
                    s_off = j * (64 * 4)
                    g_mv[g_off : g_off + 512 * 2048] = st.read_raw(f"{ep}.gate_proj.weight", "F8_E4M3", [512, 2048])
                    gs_mv[s_off : s_off + 256] = st.read_raw(f"{ep}.gate_proj.weight_scale_inv", "F32", [4, 16])
                    u_mv[g_off : g_off + 512 * 2048] = st.read_raw(f"{ep}.up_proj.weight", "F8_E4M3", [512, 2048])
                    us_mv[s_off : s_off + 256] = st.read_raw(f"{ep}.up_proj.weight_scale_inv", "F32", [4, 16])
                    d_mv[g_off : g_off + 2048 * 512] = st.read_raw(f"{ep}.down_proj.weight", "F8_E4M3", [2048, 512])
                    ds_mv[s_off : s_off + 256] = st.read_raw(f"{ep}.down_proj.weight_scale_inv", "F32", [16, 4])

                nonfin = lib.iie_pack_experts_batch_fp8(
                    B,
                    gate_fp8_buf,
                    gate_sc_buf,
                    up_fp8_buf,
                    up_sc_buf,
                    down_fp8_buf,
                    down_sc_buf,
                    out_rec_ptr,
                )
                if nonfin != 0:
                    raise ValueError(f"Non-finite values ({nonfin}) in layer {l} experts {e0}..{e0+B-1}")

                write_all(out_fd, out_rec_ba)
                fadvise_dontneed(out_fd, experts_offset + exp_written, len(out_rec_ba))
                exp_written += len(out_rec_ba)

            # Evict input shard page cache after every layer so RAM stays flat!
            st.drop_all_caches()
            if (l + 1) % 4 == 0 or l == IIE_NUM_LAYERS - 1:
                dt = time.monotonic() - t_exp
                rate = ((l + 1) * IIE_NUM_EXPERTS) / max(dt, 1e-6)
                print(
                    f"  experts layer {l + 1:2d}/{IIE_NUM_LAYERS} | {dt:5.1f}s ({rate:.1f} experts/s)",
                    flush=True,
                )

        assert exp_written == experts_size
        del g_mv, gs_mv, u_mv, us_mv, d_mv, ds_mv, out_rec_ptr, out_rec_ba
        del gate_fp8_buf, gate_sc_buf, up_fp8_buf, up_sc_buf, down_fp8_buf, down_sc_buf

        # 4. Stream embed_tokens [248320, 2048] FP16 (4096-row chunks)
        print("[pack] Phase 3/4: Streaming embed_tokens [248320, 2048] -> FP16...", flush=True)
        t_emb = time.monotonic()
        CHUNK_ROWS = 4096
        emb_name = "model.language_model.embed_tokens.weight"
        _, _, _, emb_dt, emb_sh = st.meta(emb_name)
        assert emb_dt == "BF16" and emb_sh == [IIE_VOCAB_SIZE, IIE_HIDDEN_SIZE]
        emb_max = 0.0
        for r0 in range(0, IIE_VOCAB_SIZE, CHUNK_ROWS):
            nr = min(CHUNK_ROWS, IIE_VOCAB_SIZE - r0)
            raw = st.read_slice(emb_name, r0 * IIE_HIDDEN_SIZE * 2, nr * IIE_HIDDEN_SIZE * 2)
            buf, ma = bf16_bytes_to_fp16_buf(lib, raw, emb_name)
            if ma > emb_max:
                emb_max = ma
            write_all(out_fd, buf)
        fadvise_dontneed(out_fd, embed_offset, embed_size)
        st.drop_all_caches()
        print(f"  embed_tokens done (maxabs={emb_max:.4f}, {time.monotonic() - t_emb:.1f}s)", flush=True)

        # 5. Stream lm_head [248320, 2048] FP16 (4096-row chunks)
        print("[pack] Phase 4/4: Streaming lm_head [248320, 2048] -> FP16...", flush=True)
        t_lm = time.monotonic()
        lm_name = "lm_head.weight"
        _, _, _, lm_dt, lm_sh = st.meta(lm_name)
        assert lm_dt == "BF16" and lm_sh == [IIE_VOCAB_SIZE, IIE_HIDDEN_SIZE]
        lm_max = 0.0
        for r0 in range(0, IIE_VOCAB_SIZE, CHUNK_ROWS):
            nr = min(CHUNK_ROWS, IIE_VOCAB_SIZE - r0)
            raw = st.read_slice(lm_name, r0 * IIE_HIDDEN_SIZE * 2, nr * IIE_HIDDEN_SIZE * 2)
            buf, ma = bf16_bytes_to_fp16_buf(lib, raw, lm_name)
            if ma > lm_max:
                lm_max = ma
            write_all(out_fd, buf)
        fadvise_dontneed(out_fd, lm_head_offset, lm_head_size)
        st.drop_all_caches()
        print(f"  lm_head done (maxabs={lm_max:.4f}, {time.monotonic() - t_lm:.1f}s)", flush=True)

        os.fsync(out_fd)
    finally:
        st.drop_all_caches()
        fadvise_dontneed(out_fd, 0, 0)
        os.close(out_fd)

    os.replace(tmp_path, args.out_path)
    actual_size = os.path.getsize(args.out_path)
    assert actual_size == total_file_size, f"Size mismatch: {actual_size} != {total_file_size}"

    elapsed = time.monotonic() - t0
    print(
        f"[pack] SUCCESS! Wrote {os.path.abspath(args.out_path)} "
        f"({actual_size:,} B = {actual_size / (1024**3):.4f} GiB) in {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
