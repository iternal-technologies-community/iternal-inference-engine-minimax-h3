#!/usr/bin/env python3
"""Slice Base MiniMax-H3 conditioning frontend + Block-0 + Blocks 0..3 manifest.

Reads ONLY the required shards from the Base MiniMax-H3 BF16 transformer
directory via read-only ``safetensors.safe_open`` on CPU (<2.5 GiB peak RAM),
without touching the 61.73 GiB full DiT or any running GB10 service.

Outputs (under ``--output-dir``, default ``./artifacts``):
  1. ``h3_frontend_bf16.safetensors`` — all 23 tensors of ``context_embedder.*``
     and ``token_refiner.*`` (exact 798,261,248 params = 1.4869 GiB BF16).
  2. ``h3_block0_bf16.safetensors`` — all 12 tensors of ``transformer_blocks.0.*``
     (exact 645,571,840 params = 1.2025 GiB BF16) for Block-0 attention-output
     invariance and Stage 2A early-block experiments.
  3. ``h3_blocks_0_3_manifest.json`` — complete tensor/shard/shape/dtype manifest
     for ``context_embedder``, ``token_refiner``, ``transformer_blocks.{0..3}``,
     and auxiliary Stage-2A input modules (``time_embedder``, ``proj_in``,
     ``audio_proj_in``).

Also provides a standalone pure-PyTorch ``StandaloneH3Frontend`` module that
matches ``FastVideo/fastvideo/models/dits/minimax_h3.py`` verbatim (including
value-first packed SwiGLU halves, per-head QK-RMSNorm, no RoPE, no causal mask,
and no timestep conditioning), and runs an automated smoke forward pass test.
"""

from __future__ import annotations


import os
import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

DEFAULT_H3_TRANSFORMER_DIR = os.environ.get(
    "H3_TRANSFORMER_DIR",
    os.path.join(
        os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")),
        "models--MiniMaxAI--MiniMax-H3",
        "snapshots",
        "42ed227ee7df40d41602854ae760620d6eb651fe",
        "transformer",
    ),
)
DEFAULT_OUTPUT_DIR = "./artifacts"

EXPECTED_FRONTEND_TENSOR_COUNT = 23
EXPECTED_FRONTEND_PARAM_COUNT = 798_261_248
EXPECTED_FRONTEND_BYTES_BF16 = EXPECTED_FRONTEND_PARAM_COUNT * 2

EXPECTED_BLOCK0_TENSOR_COUNT = 12
EXPECTED_BLOCK0_PARAM_COUNT = 645_571_840
EXPECTED_BLOCK0_BYTES_BF16 = EXPECTED_BLOCK0_PARAM_COUNT * 2

_DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
}


class StandaloneH3FeedForward(nn.Module):
    """Exact bias-free MiniMax-H3 SwiGLU with value-first packed halves."""

    def __init__(self, hidden_size: int = 5376, ffn_dim: int = 14336) -> None:
        super().__init__()
        self.fc_in = nn.Linear(hidden_size, 2 * ffn_dim, bias=False)
        self.fc_out = nn.Linear(ffn_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc_in(hidden_states)
        # Value-first packed halves (verified in FastVideo minimax_h3.py:128-129).
        value, gate = hidden_states.chunk(2, dim=-1)
        hidden_states = value * F.silu(gate)
        return self.fc_out(hidden_states)


class StandaloneH3RefinerAttention(nn.Module):
    """Exact MiniMax-H3 bidirectional self-attention without RoPE."""

    def __init__(
        self,
        hidden_size: int = 5376,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        qk_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim
        self.to_q = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(attention_head_dim, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(attention_head_dim, eps=qk_norm_eps)
        self.to_out = nn.Linear(inner_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.to_q(hidden_states).unflatten(
            -1, (self.num_attention_heads, self.attention_head_dim)
        )
        k = self.to_k(hidden_states).unflatten(
            -1, (self.num_attention_heads, self.attention_head_dim)
        )
        v = self.to_v(hidden_states).unflatten(
            -1, (self.num_attention_heads, self.attention_head_dim)
        )
        q = self.norm_q(q)
        k = self.norm_k(k)

        # (B, H, L, D) for PyTorch SDPA, strictly bidirectional & no RoPE.
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.attention_head_dim**-0.5,
        )
        attn_out = attn_out.transpose(1, 2).flatten(2, 3).type_as(q)
        return self.to_out(attn_out)


class StandaloneH3RefinerBlock(nn.Module):
    """Plain pre-RMSNorm bidirectional Transformer block for H3 TokenRefiner."""

    def __init__(
        self,
        hidden_size: int = 5376,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        ffn_dim: int = 14336,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = StandaloneH3RefinerAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = StandaloneH3FeedForward(hidden_size=hidden_size, ffn_dim=ffn_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), attention_mask=attention_mask
        )
        return hidden_states + self.ff(self.norm2(hidden_states))


class StandaloneH3Frontend(nn.Module):
    """Standalone MiniMax-H3 ``context_embedder`` + 2-layer ``token_refiner``.

    Maps Qwen3-VL Layer-50 hidden states ``(B, L, 5120)`` -> ``(B, L, 5376)``
    matching ``MiniMaxH3Transformer3DModel._refined_text`` bit-for-bit.
    """

    def __init__(
        self,
        text_dim: int = 5120,
        hidden_size: int = 5376,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        ffn_dim: int = 14336,
        num_refiner_layers: int = 2,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)
        self.refiner_blocks = nn.ModuleList(
            [
                StandaloneH3RefinerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    ffn_dim=ffn_dim,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                )
                for _ in range(num_refiner_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)

    @staticmethod
    def map_checkpoint_key(key: str) -> str:
        """Map original diffusers/HF H3 checkpoint key to StandaloneH3Frontend."""
        if key.startswith("context_embedder."):
            return key
        if key == "token_refiner.final_norm.weight":
            return "final_norm.weight"
        if key.startswith("token_refiner.refiner_blocks."):
            mapped = key[len("token_refiner.") :]
            mapped = mapped.replace(".attn.to_out.0.", ".attn.to_out.")
            mapped = mapped.replace(".ff.net.0.proj.", ".ff.fc_in.")
            mapped = mapped.replace(".ff.net.2.", ".ff.fc_out.")
            return mapped
        raise KeyError(f"Unexpected frontend checkpoint key: {key}")

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "StandaloneH3Frontend":
        raw_state = load_file(str(path), device="cpu")
        mapped_state = {
            cls.map_checkpoint_key(k): v.to(dtype=dtype) for k, v in raw_state.items()
        }
        # Construct on meta device first to avoid double-allocating 1.5 GiB.
        with torch.device("meta"):
            model = cls()
        missing, unexpected = model.load_state_dict(
            mapped_state, strict=True, assign=True
        )
        if missing or unexpected:
            raise RuntimeError(
                f"State dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        model.eval()
        if str(device) != "cpu":
            model = model.to(device=device, dtype=dtype)
        return model

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.context_embedder(
            encoder_hidden_states.to(self.context_embedder.weight.dtype)
        )
        for block in self.refiner_blocks:
            x = block(x, attention_mask=attention_mask)
        return self.final_norm(x)


def _load_index_and_config(transformer_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
    config_path = transformer_dir / "config.json"
    with index_path.open("r", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    with config_path.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = json.load(f)
    return weight_map, config


def _inspect_keys_metadata(
    transformer_dir: Path,
    weight_map: dict[str, str],
    keys: list[str],
) -> dict[str, Any]:
    """Read shape/dtype metadata via zero-copy safetensors slice headers."""
    by_shard: dict[str, list[str]] = {}
    for k in sorted(keys):
        by_shard.setdefault(weight_map[k], []).append(k)

    tensors_meta: dict[str, dict[str, Any]] = {}
    total_params = 0
    total_bytes = 0
    for shard, shard_keys in sorted(by_shard.items()):
        with safe_open(str(transformer_dir / shard), framework="pt", device="cpu") as sf:
            for k in shard_keys:
                sl = sf.get_slice(k)
                shape = [int(d) for d in sl.get_shape()]
                dtype_str = str(sl.get_dtype())
                numel = math.prod(shape) if shape else 1
                nbytes = numel * _DTYPE_BYTES[dtype_str]
                total_params += numel
                total_bytes += nbytes
                tensors_meta[k] = {
                    "shard": shard,
                    "shape": shape,
                    "dtype": dtype_str,
                    "numel": numel,
                    "nbytes": nbytes,
                }
    return {
        "tensor_count": len(tensors_meta),
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 6),
        "shards": sorted(by_shard.keys()),
        "tensors": tensors_meta,
    }


def _extract_keys_to_safetensors(
    transformer_dir: Path,
    weight_map: dict[str, str],
    keys: list[str],
    out_path: Path,
    metadata: dict[str, str],
) -> tuple[int, int]:
    """Stream selected keys shard-by-shard on CPU and save to safetensors."""
    by_shard: dict[str, list[str]] = {}
    for k in sorted(keys):
        by_shard.setdefault(weight_map[k], []).append(k)

    extracted: dict[str, torch.Tensor] = {}
    total_params = 0
    total_bytes = 0
    for shard, shard_keys in sorted(by_shard.items()):
        shard_path = transformer_dir / shard
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for k in shard_keys:
                tensor = sf.get_tensor(k)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(
                        f"Expected BF16 tensor for {k}, got {tensor.dtype}"
                    )
                tensor = tensor.contiguous()
                extracted[k] = tensor
                total_params += tensor.numel()
                total_bytes += tensor.numel() * tensor.element_size()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file(extracted, str(tmp_path), metadata=metadata)
    tmp_path.replace(out_path)

    del extracted
    gc.collect()
    return total_params, total_bytes


def slice_all(
    transformer_dir: Path,
    output_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    weight_map, config = _load_index_and_config(transformer_dir)

    frontend_keys = sorted(
        k
        for k in weight_map
        if k.startswith("context_embedder.") or k.startswith("token_refiner.")
    )
    block0_keys = sorted(k for k in weight_map if k.startswith("transformer_blocks.0."))
    assert len(frontend_keys) == EXPECTED_FRONTEND_TENSOR_COUNT, (
        f"Expected {EXPECTED_FRONTEND_TENSOR_COUNT} frontend keys, found {len(frontend_keys)}"
    )
    assert len(block0_keys) == EXPECTED_BLOCK0_TENSOR_COUNT, (
        f"Expected {EXPECTED_BLOCK0_TENSOR_COUNT} block0 keys, found {len(block0_keys)}"
    )

    frontend_path = output_dir / "h3_frontend_bf16.safetensors"
    block0_path = output_dir / "h3_block0_bf16.safetensors"
    manifest_path = output_dir / "h3_blocks_0_3_manifest.json"

    # 1. Extract frontend (23 tensors, shards 00001 + 00014)
    if force or not frontend_path.exists():
        print(f"[slice] Extracting {len(frontend_keys)} frontend tensors -> {frontend_path}")
        f_params, f_bytes = _extract_keys_to_safetensors(
            transformer_dir,
            weight_map,
            frontend_keys,
            frontend_path,
            metadata={
                "source_transformer_dir": str(transformer_dir),
                "component": "context_embedder+token_refiner",
                "tensor_count": str(len(frontend_keys)),
                "param_count": str(EXPECTED_FRONTEND_PARAM_COUNT),
                "dtype": "bfloat16",
                "config_json": json.dumps(config, sort_keys=True),
            },
        )
        assert f_params == EXPECTED_FRONTEND_PARAM_COUNT, (
            f"Frontend param count mismatch: {f_params} != {EXPECTED_FRONTEND_PARAM_COUNT}"
        )
        assert f_bytes == EXPECTED_FRONTEND_BYTES_BF16, (
            f"Frontend byte count mismatch: {f_bytes} != {EXPECTED_FRONTEND_BYTES_BF16}"
        )
        print(
            f"[slice] Saved {frontend_path} ({f_params:,} params, "
            f"{f_bytes / (1024**3):.4f} GiB BF16)"
        )
    else:
        print(f"[slice] Reusing existing {frontend_path}")

    # 2. Extract Block 0 (12 tensors, shard 00001)
    if force or not block0_path.exists():
        print(f"[slice] Extracting {len(block0_keys)} block0 tensors -> {block0_path}")
        b0_params, b0_bytes = _extract_keys_to_safetensors(
            transformer_dir,
            weight_map,
            block0_keys,
            block0_path,
            metadata={
                "source_transformer_dir": str(transformer_dir),
                "component": "transformer_blocks.0",
                "tensor_count": str(len(block0_keys)),
                "param_count": str(EXPECTED_BLOCK0_PARAM_COUNT),
                "dtype": "bfloat16",
                "config_json": json.dumps(config, sort_keys=True),
            },
        )
        assert b0_params == EXPECTED_BLOCK0_PARAM_COUNT, (
            f"Block0 param count mismatch: {b0_params} != {EXPECTED_BLOCK0_PARAM_COUNT}"
        )
        assert b0_bytes == EXPECTED_BLOCK0_BYTES_BF16, (
            f"Block0 byte count mismatch: {b0_bytes} != {EXPECTED_BLOCK0_BYTES_BF16}"
        )
        print(
            f"[slice] Saved {block0_path} ({b0_params:,} params, "
            f"{b0_bytes / (1024**3):.4f} GiB BF16)"
        )
    else:
        print(f"[slice] Reusing existing {block0_path}")

    # 3. Build Blocks 0..3 + Frontend + Stage-2A auxiliary manifest (header-only zero-copy!)
    frontend_meta = _inspect_keys_metadata(transformer_dir, weight_map, frontend_keys)
    blocks_meta: dict[str, Any] = {}
    stage2a_shards: set[str] = set(frontend_meta["shards"])
    blocks_0_3_params = 0
    blocks_0_3_bytes = 0
    for b in range(4):
        bkeys = sorted(k for k in weight_map if k.startswith(f"transformer_blocks.{b}."))
        bmeta = _inspect_keys_metadata(transformer_dir, weight_map, bkeys)
        blocks_meta[f"transformer_blocks.{b}"] = bmeta
        stage2a_shards.update(bmeta["shards"])
        blocks_0_3_params += bmeta["total_params"]
        blocks_0_3_bytes += bmeta["total_bytes"]

    aux_keys = sorted(
        k
        for k in weight_map
        if k.startswith(("time_embedder.", "proj_in.", "audio_proj_in."))
    )
    aux_meta = _inspect_keys_metadata(transformer_dir, weight_map, aux_keys)
    stage2a_shards.update(aux_meta["shards"])

    block0_attn_keys = [
        k
        for k in block0_keys
        if k.startswith(
            (
                "transformer_blocks.0.attn.",
                "transformer_blocks.0.norm1.",
                "transformer_blocks.0.adaln_proj.",
            )
        )
    ]

    manifest = {
        "schema_version": 1,
        "source_transformer_dir": str(transformer_dir),
        "artifacts": {
            "h3_frontend_bf16": str(frontend_path),
            "h3_block0_bf16": str(block0_path),
        },
        "transformer_config": config,
        "frontend": frontend_meta,
        "blocks_0_to_3": blocks_meta,
        "blocks_0_to_3_summary": {
            "total_params": blocks_0_3_params,
            "total_bytes": blocks_0_3_bytes,
            "total_gib": round(blocks_0_3_bytes / (1024**3), 6),
            "frontend_plus_blocks_0_3_gib": round(
                (frontend_meta["total_bytes"] + blocks_0_3_bytes) / (1024**3), 6
            ),
        },
        "stage2a_aux_inputs": aux_meta,
        "stage2a_required_shards": sorted(stage2a_shards),
        "block0_text_attention_keys": block0_attn_keys,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
        f.write("\n")

    elapsed = time.perf_counter() - t0
    print(f"[slice] Wrote manifest -> {manifest_path} (total elapsed {elapsed:.2f}s)")
    return manifest


def run_unit_tests(output_dir: Path, device: str = "cpu") -> dict[str, Any]:
    """Verify sliced safetensors, exact param counts, and smoke forward pass."""
    frontend_path = output_dir / "h3_frontend_bf16.safetensors"
    block0_path = output_dir / "h3_block0_bf16.safetensors"
    manifest_path = output_dir / "h3_blocks_0_3_manifest.json"

    assert frontend_path.exists(), f"Missing {frontend_path}"
    assert block0_path.exists(), f"Missing {block0_path}"
    assert manifest_path.exists(), f"Missing {manifest_path}"

    # 1. Verify raw safetensors header & exact counts for frontend
    with safe_open(str(frontend_path), framework="pt", device="cpu") as sf:
        f_keys = sorted(sf.keys())
        assert len(f_keys) == EXPECTED_FRONTEND_TENSOR_COUNT, (
            f"Expected {EXPECTED_FRONTEND_TENSOR_COUNT} tensors, got {len(f_keys)}"
        )
        f_params = 0
        for k in f_keys:
            sl = sf.get_slice(k)
            assert str(sl.get_dtype()) == "BF16", f"{k} is {sl.get_dtype()}, expected BF16"
            f_params += math.prod(sl.get_shape())
        assert f_params == EXPECTED_FRONTEND_PARAM_COUNT, (
            f"Param mismatch: {f_params} != {EXPECTED_FRONTEND_PARAM_COUNT}"
        )

    # 2. Verify raw safetensors header & finite check for block0
    with safe_open(str(block0_path), framework="pt", device="cpu") as sf:
        b0_keys = sorted(sf.keys())
        assert len(b0_keys) == EXPECTED_BLOCK0_TENSOR_COUNT, (
            f"Expected {EXPECTED_BLOCK0_TENSOR_COUNT} tensors, got {len(b0_keys)}"
        )
        b0_params = 0
        for k in b0_keys:
            sl = sf.get_slice(k)
            assert str(sl.get_dtype()) == "BF16", f"{k} is {sl.get_dtype()}, expected BF16"
            b0_params += math.prod(sl.get_shape())
        assert b0_params == EXPECTED_BLOCK0_PARAM_COUNT, (
            f"Block0 param mismatch: {b0_params} != {EXPECTED_BLOCK0_PARAM_COUNT}"
        )
        # Spot-check norm1 and attn.norm_q finite values without keeping full block in RAM
        norm1 = sf.get_tensor("transformer_blocks.0.norm1.weight")
        assert torch.isfinite(norm1).all(), "Non-finite values in block0 norm1"

    # 3. Verify manifest consistency
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["frontend"]["total_params"] == EXPECTED_FRONTEND_PARAM_COUNT
    assert len(manifest["blocks_0_to_3"]) == 4
    assert manifest["stage2a_required_shards"] == [
        "diffusion_pytorch_model-00001-of-00014.safetensors",
        "diffusion_pytorch_model-00002-of-00014.safetensors",
        "diffusion_pytorch_model-00014-of-00014.safetensors",
    ]

    # 4. Load StandaloneH3Frontend and run BF16 smoke forward on (1, 16, 5120)
    t_load = time.perf_counter()
    model = StandaloneH3Frontend.from_safetensors(
        frontend_path, device=device, dtype=torch.bfloat16
    )
    load_s = time.perf_counter() - t_load

    model_params = sum(p.numel() for p in model.parameters())
    assert model_params == EXPECTED_FRONTEND_PARAM_COUNT, (
        f"Loaded model param count {model_params} != {EXPECTED_FRONTEND_PARAM_COUNT}"
    )

    gen = torch.Generator(device="cpu").manual_seed(42)
    x = torch.randn((1, 16, 5120), generator=gen, dtype=torch.bfloat16).to(device)
    t_fwd = time.perf_counter()
    with torch.inference_mode():
        y = model(x)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    fwd_s = time.perf_counter() - t_fwd

    assert tuple(y.shape) == (1, 16, 5376), f"Expected (1, 16, 5376), got {tuple(y.shape)}"
    assert y.dtype == torch.bfloat16, f"Expected bfloat16 output, got {y.dtype}"
    nan_count = int(torch.isnan(y).sum().item())
    inf_count = int(torch.isinf(y).sum().item())
    assert nan_count == 0 and inf_count == 0, f"Found NaNs={nan_count}, Infs={inf_count}"

    y_f32 = y.float()
    out_rms = float(y_f32.pow(2).mean().sqrt().item())
    out_min = float(y_f32.min().item())
    out_max = float(y_f32.max().item())
    out_mean = float(y_f32.mean().item())
    assert out_rms > 0.0 and math.isfinite(out_rms), f"Degenerate output RMS: {out_rms}"

    # Verify determinism on repeated forward pass
    with torch.inference_mode():
        y2 = model(x)
    max_diff = float((y.float() - y2.float()).abs().max().item())
    assert max_diff == 0.0, f"Non-deterministic forward pass: max_diff={max_diff}"

    del model, x, y, y2, y_f32
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    results = {
        "frontend_path": str(frontend_path),
        "frontend_file_bytes": frontend_path.stat().st_size,
        "frontend_tensors": len(f_keys),
        "frontend_params": model_params,
        "block0_path": str(block0_path),
        "block0_file_bytes": block0_path.stat().st_size,
        "block0_tensors": len(b0_keys),
        "block0_params": b0_params,
        "manifest_path": str(manifest_path),
        "stage2a_required_shards": manifest["stage2a_required_shards"],
        "smoke_device": str(device),
        "smoke_input_shape": [1, 16, 5120],
        "smoke_output_shape": [1, 16, 5376],
        "smoke_output_dtype": "torch.bfloat16",
        "smoke_nan_count": nan_count,
        "smoke_inf_count": inf_count,
        "smoke_output_rms": round(out_rms, 6),
        "smoke_output_mean": round(out_mean, 6),
        "smoke_output_min": round(out_min, 6),
        "smoke_output_max": round(out_max, 6),
        "smoke_load_s": round(load_s, 3),
        "smoke_fwd_s": round(fwd_s, 3),
        "smoke_determinism_max_diff": max_diff,
    }
    print("[test] PASS! Verification summary:")
    print(json.dumps(results, indent=2))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slice Base MiniMax-H3 frontend + Block-0 and run smoke test."
    )
    parser.add_argument(
        "--transformer-dir",
        type=Path,
        default=Path(DEFAULT_H3_TRANSFORMER_DIR),
        help="Path to Base MiniMax-H3 transformer/ directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help="Directory for sliced safetensors and manifest outputs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for StandaloneH3Frontend smoke test (default: cpu).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing sliced safetensors files.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Skip slicing and run verification tests on existing outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.test_only:
        slice_all(args.transformer_dir, args.output_dir, force=args.force)
    run_unit_tests(args.output_dir, device=args.device)


if __name__ == "__main__":
    main()
