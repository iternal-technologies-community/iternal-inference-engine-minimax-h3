"""Exact standalone PyTorch implementation of MiniMax-H3's conditioning frontend,
Block-0 attention probe, and Early-Block (Blocks 0..K-1) DiT prefix.

Numerically verified 1-to-1 against FastVideo's `MiniMaxH3Transformer3DModel`
(`fastvideo/models/dits/minimax_h3.py`):
  - `context_embedder`: Linear(5120 -> 5376, bias=True)
  - `token_refiner`: 2-layer bidirectional pre-RMSNorm Transformer
      * 56 heads x 128 head_dim (inner_dim = 7168)
      * QK-RMSNorm (eps=1e-5), pre/final RMSNorm (eps=1e-5)
      * Value-first bias-free SwiGLU (`ffn_dim=14336`, `fc_in: 5376 -> 28672`,
        `val, gate = x.chunk(2, dim=-1); val * silu(gate)`)
      * Strictly NO RoPE, NO causal mask, NO timestep conditioning
  - `MiniMaxH3Block0Attn`: Block-0 text/probe attention module (`norm1`,
    `to_q/k/v/out`, `norm_q/k`, optional 3D partial RoPE & AdaLN) for
    length-agnostic Attention-Output Invariance supervision.
  - `MiniMaxH3EarlyBlocks`: Standalone `frontend + proj_in + audio_proj_in +
    time_embedder + transformer_blocks[0..K-1]` (~6.4 GiB BF16 for K=4) for
    Stage 2A 3-hop early-block alignment without loading the full 61.73 GiB DiT.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
H3_DEFAULT_MODEL_DIR = os.environ.get(
    "H3_MODEL_DIR",
    str(_HF_CACHE / "models--MiniMaxAI--MiniMax-H3" / "snapshots" / "42ed227ee7df40d41602854ae760620d6eb651fe"),
)
H3_DEFAULT_FRONTEND_ARTIFACT = str(_REPO_ROOT / "artifacts" / "h3_frontend_bf16.safetensors")
H3_DEFAULT_BLOCK0_ARTIFACT = str(_REPO_ROOT / "artifacts" / "h3_block0_bf16.safetensors")

MINIMAX_H3_MODALITY_NUM = 3

H3_FRONTEND_TENSOR_KEYS: tuple[str, ...] = (
    "context_embedder.weight",
    "context_embedder.bias",
    "token_refiner.final_norm.weight",
    "token_refiner.refiner_blocks.0.norm1.weight",
    "token_refiner.refiner_blocks.0.norm2.weight",
    "token_refiner.refiner_blocks.0.attn.norm_q.weight",
    "token_refiner.refiner_blocks.0.attn.norm_k.weight",
    "token_refiner.refiner_blocks.0.attn.to_q.weight",
    "token_refiner.refiner_blocks.0.attn.to_k.weight",
    "token_refiner.refiner_blocks.0.attn.to_v.weight",
    "token_refiner.refiner_blocks.0.attn.to_out.0.weight",
    "token_refiner.refiner_blocks.0.ff.net.0.proj.weight",
    "token_refiner.refiner_blocks.0.ff.net.2.weight",
    "token_refiner.refiner_blocks.1.norm1.weight",
    "token_refiner.refiner_blocks.1.norm2.weight",
    "token_refiner.refiner_blocks.1.attn.norm_q.weight",
    "token_refiner.refiner_blocks.1.attn.norm_k.weight",
    "token_refiner.refiner_blocks.1.attn.to_q.weight",
    "token_refiner.refiner_blocks.1.attn.to_k.weight",
    "token_refiner.refiner_blocks.1.attn.to_v.weight",
    "token_refiner.refiner_blocks.1.attn.to_out.0.weight",
    "token_refiner.refiner_blocks.1.ff.net.0.proj.weight",
    "token_refiner.refiner_blocks.1.ff.net.2.weight",
)


@dataclass(frozen=True)
class MiniMaxH3FrontendConfig:
    """Exact architectural hyperparameters of Base MiniMax-H3 transformer."""

    text_dim: int = 5120
    hidden_size: int = 5376
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    num_refiner_layers: int = 2
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0

    @classmethod
    def from_json(cls, path: str | Path) -> "MiniMaxH3FrontendConfig":
        raw = json.loads(Path(path).read_text())
        return cls(
            text_dim=int(raw.get("text_dim", 5120)),
            hidden_size=int(raw.get("hidden_size", 5376)),
            num_attention_heads=int(raw.get("num_attention_heads", 56)),
            attention_head_dim=int(raw.get("attention_head_dim", 128)),
            ffn_dim=int(raw.get("ffn_dim", 14336)),
            num_refiner_layers=int(raw.get("num_refiner_layers", 2)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            qk_norm_eps=float(raw.get("qk_norm_eps", 1e-5)),
            final_norm_eps=float(raw.get("final_norm_eps", 1e-5)),
            in_channels=int(raw.get("in_channels", 24)),
            audio_in_channels=int(raw.get("audio_in_channels", 32)),
            patch_size=tuple(int(v) for v in raw.get("patch_size", (1, 2, 2))),
            freq_dim=int(raw.get("freq_dim", 256)),
            time_embed_hidden_dim=int(raw.get("time_embed_hidden_dim", 5376)),
            time_embed_dim=int(raw.get("time_embed_dim", 2688)),
            rope_freq_dim=int(raw.get("rope_freq_dim", 16)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
        )


def _normalize_h3_key(key: str) -> str:
    """Normalize both diffusers/checkpoint keys and FastVideo keys into our canonical form."""
    if key.startswith("transformer."):
        key = key[len("transformer.") :]
    key = re.sub(r"^time_embedder\.linear_1\.", "time_embedder.fc_in.", key)
    key = re.sub(r"^time_embedder\.linear_2\.", "time_embedder.fc_out.", key)
    key = re.sub(r"\.attn\.to_out\.0\.", ".attn.to_out.", key)
    key = re.sub(r"\.ff\.net\.0\.proj\.", ".ff.fc_in.", key)
    key = re.sub(r"\.ff\.net\.2\.", ".ff.fc_out.", key)
    return key


def _denormalize_h3_key_to_diffusers(key: str) -> str:
    """Convert canonical internal keys back to exact Base MiniMax-H3 safetensors naming."""
    key = re.sub(r"^time_embedder\.fc_in\.", "time_embedder.linear_1.", key)
    key = re.sub(r"^time_embedder\.fc_out\.", "time_embedder.linear_2.", key)
    key = re.sub(r"\.attn\.to_out\.", ".attn.to_out.0.", key)
    key = re.sub(r"\.ff\.fc_in\.", ".ff.net.0.proj.", key)
    key = re.sub(r"\.ff\.fc_out\.", ".ff.net.2.", key)
    return key


def _stream_tensors_from_path(
    path_or_dir: str | Path,
    prefixes: tuple[str, ...],
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Stream only matching tensors from either a single safetensors file or sharded dir.

    Never materializes unrelated DiT shards.
    """
    p = Path(path_or_dir)
    if p.is_file():
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(p), framework="pt", device=str(device)) as f:
            for k in f.keys():
                nk = _normalize_h3_key(k)
                if not prefixes or nk.startswith(prefixes):
                    t = f.get_tensor(k)
                    if dtype is not None:
                        t = t.to(dtype=dtype)
                    out[nk] = t
        return out

    # Directory: support either model root (`transformer/` subdir) or transformer dir directly.
    if (p / "transformer").is_dir() and not (p / "diffusion_pytorch_model.safetensors.index.json").is_file():
        p = p / "transformer"

    index_file = p / "diffusion_pytorch_model.safetensors.index.json"
    if index_file.is_file():
        weight_map: dict[str, str] = json.loads(index_file.read_text())["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for orig_key, shard_name in weight_map.items():
            nk = _normalize_h3_key(orig_key)
            if not prefixes or nk.startswith(prefixes):
                shard_to_keys.setdefault(shard_name, []).append(orig_key)
        out = {}
        for shard_name, orig_keys in sorted(shard_to_keys.items()):
            shard_path = p / shard_name
            with safe_open(str(shard_path), framework="pt", device=str(device)) as f:
                for orig_key in orig_keys:
                    nk = _normalize_h3_key(orig_key)
                    t = f.get_tensor(orig_key)
                    if dtype is not None:
                        t = t.to(dtype=dtype)
                    out[nk] = t
        return out

    single_file = p / "diffusion_pytorch_model.safetensors"
    if single_file.is_file():
        return _stream_tensors_from_path(single_file, prefixes=prefixes, device=device, dtype=dtype)

    raise FileNotFoundError(
        f"Could not find safetensors checkpoint or index JSON under {path_or_dir}"
    )


class MiniMaxH3RotaryPosEmbed(nn.Module):
    """Exact 3-axis partial RoPE over packed `(t, h, w)` coordinates (96/128 head dims)."""

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(torch.float32)
        inv_freq = self.inv_freq.to(position_ids.device)
        freqs = position_ids.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


def apply_minimax_h3_rope(
    hidden_states: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Rotate the 96-dim RoPE prefix of `(B, L, H, D)` while preserving remaining channels."""
    cos, sin = rotary_emb
    rotary_dim = cos.shape[-1]
    x_rot = hidden_states[..., :rotary_dim]
    x_pass = hidden_states[..., rotary_dim:]
    if cos.ndim == 2:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    elif cos.ndim == 3:
        cos = cos[:, :, None, :]
        sin = sin[:, :, None, :]
    cos = cos.to(hidden_states.dtype)
    sin = sin.to(hidden_states.dtype)
    first_half, second_half = x_rot.chunk(2, dim=-1)
    x_rotated = torch.cat((-second_half, first_half), dim=-1)
    x_rot = x_rot * cos + x_rotated * sin
    return torch.cat((x_rot, x_pass), dim=-1).contiguous()


class MiniMaxH3SwiGLU(nn.Module):
    """Exact bias-free value-first H3 SwiGLU (`val, gate = fc_in(x).chunk(2, -1)`)."""

    def __init__(self, hidden_size: int = 5376, ffn_dim: int = 14336) -> None:
        super().__init__()
        self.fc_in = nn.Linear(hidden_size, 2 * ffn_dim, bias=False)
        self.fc_out = nn.Linear(ffn_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        packed = self.fc_in(hidden_states)
        value, gate = packed.chunk(2, dim=-1)
        return self.fc_out(value * F.silu(gate))


class MiniMaxH3SelfAttention(nn.Module):
    """Exact dense SDPA self-attention matching `MiniMaxH3Attention`."""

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
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.to_q(hidden_states).unflatten(-1, (self.num_attention_heads, self.attention_head_dim))
        k = self.to_k(hidden_states).unflatten(-1, (self.num_attention_heads, self.attention_head_dim))
        v = self.to_v(hidden_states).unflatten(-1, (self.num_attention_heads, self.attention_head_dim))
        q = self.norm_q(q)
        k = self.norm_k(k)
        if rotary_emb is not None:
            q = apply_minimax_h3_rope(q, rotary_emb)
            k = apply_minimax_h3_rope(k, rotary_emb)

        # (B, L, H, D) -> (B, H, L, D)
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).flatten(2, 3).type_as(q)
        return self.to_out(out)


class MiniMaxH3TokenRefinerBlock(nn.Module):
    """Plain bidirectional pre-RMSNorm Transformer block (no RoPE, no timestep)."""

    def __init__(self, cfg: MiniMaxH3FrontendConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.attn = MiniMaxH3SelfAttention(
            hidden_size=cfg.hidden_size,
            num_attention_heads=cfg.num_attention_heads,
            attention_head_dim=cfg.attention_head_dim,
            qk_norm_eps=cfg.qk_norm_eps,
        )
        self.norm2 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ff = MiniMaxH3SwiGLU(hidden_size=cfg.hidden_size, ffn_dim=cfg.ffn_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), rotary_emb=None, attn_mask=attn_mask)
        return hidden_states + self.ff(self.norm2(hidden_states))


class MiniMaxH3TokenRefiner(nn.Module):
    """Exact 2-layer bidirectional text refiner (`770.73M` params)."""

    def __init__(self, cfg: MiniMaxH3FrontendConfig) -> None:
        super().__init__()
        self.refiner_blocks = nn.ModuleList([MiniMaxH3TokenRefinerBlock(cfg) for _ in range(cfg.num_refiner_layers)])
        self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.final_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states, attn_mask=attn_mask)
        return self.final_norm(hidden_states)


class MiniMaxH3Frontend(nn.Module):
    """Exact standalone MiniMax-H3 conditioning frontend (`context_embedder + token_refiner`).

    Total size: 798,261,248 params = 1.487 GiB in BF16 across 23 tensors.
    Matches `MiniMaxH3Transformer3DModel._refined_text()` verbatim.
    """

    def __init__(self, cfg: MiniMaxH3FrontendConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MiniMaxH3FrontendConfig()
        self.context_embedder = nn.Linear(self.cfg.text_dim, self.cfg.hidden_size, bias=True)
        self.token_refiner = MiniMaxH3TokenRefiner(self.cfg)

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        return_pre_refiner: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run `context_embedder` followed by 2-layer bidirectional `token_refiner`.

        Accepts `[B, L, 5120]` or `[L, 5120]`. Preserves input batch rank.
        """
        squeeze = encoder_hidden_states.ndim == 2
        if squeeze:
            encoder_hidden_states = encoder_hidden_states.unsqueeze(0)

        x = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        pre_refiner = x
        refined = self.token_refiner(x, attn_mask=attn_mask)

        if squeeze:
            refined = refined.squeeze(0)
            pre_refiner = pre_refiner.squeeze(0)
        if return_pre_refiner:
            return refined, pre_refiner
        return refined

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | Path = H3_DEFAULT_FRONTEND_ARTIFACT,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = torch.bfloat16,
        cfg: MiniMaxH3FrontendConfig | None = None,
    ) -> "MiniMaxH3Frontend":
        p = Path(path_or_dir)
        if cfg is None and p.is_dir():
            cfg_path = p / "transformer" / "config.json" if (p / "transformer" / "config.json").is_file() else p / "config.json"
            if cfg_path.is_file():
                cfg = MiniMaxH3FrontendConfig.from_json(cfg_path)
        model = cls(cfg=cfg)
        state = _stream_tensors_from_path(
            path_or_dir,
            prefixes=("context_embedder.", "token_refiner."),
            device=device,
            dtype=dtype,
        )
        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"MiniMaxH3Frontend load mismatch: missing={missing}, unexpected={unexpected}")
        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)
        return model

    def export_diffusers_state_dict(self) -> dict[str, torch.Tensor]:
        """Return state_dict using exact Base MiniMax-H3 safetensors key names."""
        return {_denormalize_h3_key_to_diffusers(k): v.detach().cpu() for k, v in self.state_dict().items()}


class MiniMaxH3Block0Attn(nn.Module):
    """Standalone Block-0 DiT attention (`norm1`, `to_q/k/v/out`, `norm_q/k`, optional AdaLN & RoPE).

    Used for length-agnostic Block-0 Attention-Output Invariance:
        || Attn(Q_probe, K(c_hat), V(c_hat)) - Attn(Q_probe, K(c_tgt), V(c_tgt)) ||_F^2
    where `c_hat` (length L_src) and `c_tgt` (length L_tgt) can have completely
    different tokenizer sequence lengths!
    """

    def __init__(
        self,
        cfg: MiniMaxH3FrontendConfig | None = None,
        include_adaln: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg or MiniMaxH3FrontendConfig()
        self.norm1 = nn.RMSNorm(self.cfg.hidden_size, eps=self.cfg.norm_eps)
        self.attn = MiniMaxH3SelfAttention(
            hidden_size=self.cfg.hidden_size,
            num_attention_heads=self.cfg.num_attention_heads,
            attention_head_dim=self.cfg.attention_head_dim,
            qk_norm_eps=self.cfg.qk_norm_eps,
        )
        self.rope = MiniMaxH3RotaryPosEmbed(self.cfg.rope_freq_dim, self.cfg.rope_theta)
        self.include_adaln = include_adaln
        if include_adaln:
            self.adaln_proj = nn.Linear(
                self.cfg.time_embed_dim,
                6 * self.cfg.hidden_size * MINIMAX_H3_MODALITY_NUM,
                bias=True,
            )
        else:
            self.adaln_proj = None

    def make_text_rotary(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Build exact MiniMax-H3 text 1D RoPE coordinates `position_ids = [0..L-1, 0, 0]`."""
        pos = torch.zeros((seq_len, 3), device=device, dtype=torch.float32)
        pos[:, 0] = torch.arange(seq_len, device=device, dtype=torch.float32)
        cos, sin = self.rope(pos)
        return cos.to(dtype), sin.to(dtype)

    def project_text_kv(
        self,
        refined_text: torch.Tensor,
        use_rope: bool = True,
        position_ids: torch.Tensor | None = None,
        scale_msa: torch.Tensor | None = None,
        shift_msa: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project refined text embeddings `[B, L, 5376]` into Block-0 `(K, V)` of shape `[B, H, L, D]`."""
        squeeze = refined_text.ndim == 2
        if squeeze:
            refined_text = refined_text.unsqueeze(0)
        h = self.norm1(refined_text.to(self.norm1.weight.dtype))
        if scale_msa is not None and shift_msa is not None:
            h = h * (1.0 + scale_msa.to(h.dtype)) + shift_msa.to(h.dtype)

        num_h = self.attn.num_attention_heads
        head_d = self.attn.attention_head_dim
        k = self.attn.to_k(h).unflatten(-1, (num_h, head_d))
        v = self.attn.to_v(h).unflatten(-1, (num_h, head_d))
        k = self.attn.norm_k(k)
        if use_rope:
            if position_ids is not None:
                cos, sin = self.rope(position_ids)
                rotary = (cos.to(k.dtype), sin.to(k.dtype))
            else:
                rotary = self.make_text_rotary(h.shape[1], h.device, k.dtype)
            k = apply_minimax_h3_rope(k, rotary)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        if squeeze:
            return k_t, v_t
        return k_t, v_t

    def project_probe_queries(
        self,
        probe_hidden: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project probe states `[B, N_q, 5376]` into normalized Block-0 queries `[B, H, N_q, D]`."""
        if probe_hidden.ndim == 2:
            probe_hidden = probe_hidden.unsqueeze(0)
        h = self.norm1(probe_hidden.to(self.norm1.weight.dtype))
        q = self.attn.to_q(h).unflatten(-1, (self.attn.num_attention_heads, self.attn.attention_head_dim))
        q = self.attn.norm_q(q)
        if position_ids is not None:
            cos, sin = self.rope(position_ids)
            q = apply_minimax_h3_rope(q, (cos.to(q.dtype), sin.to(q.dtype)))
        return q.transpose(1, 2)

    def attend_probes(
        self,
        q_probes: torch.Tensor,
        refined_text: torch.Tensor,
        use_rope: bool = True,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        apply_to_out: bool = True,
    ) -> torch.Tensor:
        """Compute length-agnostic Block-0 cross-attention readout `Attn(Q_probe, K(c), V(c))`.

        Args:
            q_probes: `[B, H, N_q, D]` normalized query probes.
            refined_text: `[B, L, 5376]` post-TokenRefiner conditioning sequence.
        Returns:
            `[B, N_q, 5376]` if `apply_to_out=True` else `[B, N_q, 7168]`.
        """
        k_t, v_t = self.project_text_kv(refined_text, use_rope=use_rope, position_ids=position_ids)
        q_t = q_probes.to(k_t.dtype)
        if q_t.shape[0] == 1 and k_t.shape[0] > 1:
            q_t = q_t.expand(k_t.shape[0], -1, -1, -1)
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).type_as(k_t)
        if apply_to_out:
            out = self.attn.to_out(out)
        return out

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | Path = H3_DEFAULT_BLOCK0_ARTIFACT,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = torch.bfloat16,
        cfg: MiniMaxH3FrontendConfig | None = None,
        include_adaln: bool = False,
    ) -> "MiniMaxH3Block0Attn":
        p = Path(path_or_dir)
        if cfg is None and p.is_dir():
            cfg_path = p / "transformer" / "config.json" if (p / "transformer" / "config.json").is_file() else p / "config.json"
            if cfg_path.is_file():
                cfg = MiniMaxH3FrontendConfig.from_json(cfg_path)
        model = cls(cfg=cfg, include_adaln=include_adaln)
        raw = _stream_tensors_from_path(path_or_dir, prefixes=(), device=device, dtype=dtype)
        mapped: dict[str, torch.Tensor] = {}
        wanted = set(model.state_dict().keys())
        for k, v in raw.items():
            # Strip `transformer_blocks.0.` prefix if loaded directly from Base H3 shard 00001
            ck = k[len("transformer_blocks.0.") :] if k.startswith("transformer_blocks.0.") else k
            if ck == "adaln_proj.linear.weight":
                ck = "adaln_proj.weight"
            elif ck == "adaln_proj.linear.bias":
                ck = "adaln_proj.bias"
            if ck in wanted:
                mapped[ck] = v
        missing, unexpected = model.load_state_dict(mapped, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"MiniMaxH3Block0Attn load mismatch: missing={missing}, unexpected={unexpected}")
        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)
        return model


def get_sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int = 256,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """Exact diffusers/FastVideo sinusoidal `Timesteps` embedding."""
    if timesteps.ndim != 1:
        timesteps = timesteps.reshape(-1)
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class MiniMaxH3TimeEmbedder(nn.Module):
    """Exact H3 timestep MLP (`256 -> 5376 -> silu -> 2688`)."""

    def __init__(self, cfg: MiniMaxH3FrontendConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(cfg.freq_dim, cfg.time_embed_hidden_dim, bias=True)
        self.fc_out = nn.Linear(cfg.time_embed_hidden_dim, cfg.time_embed_dim, bias=True)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.silu(self.fc_in(temb.to(self.fc_in.weight.dtype))))


class MiniMaxH3AdaLNModulation(nn.Module):
    """Exact per-block 3-modality AdaLN projection (`2688 -> 6 * 5376 * 3`)."""

    def __init__(self, cfg: MiniMaxH3FrontendConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.linear = nn.Linear(
            cfg.time_embed_dim,
            6 * cfg.hidden_size * MINIMAX_H3_MODALITY_NUM,
            bias=True,
        )

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = F.silu(temb)
        out = self.linear(temb.to(self.linear.weight.dtype))
        return out.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class MiniMaxH3TransformerBlock(nn.Module):
    """Exact packed single-stream H3 DiT block with row-indexed 3-modality AdaLN."""

    def __init__(self, cfg: MiniMaxH3FrontendConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.attn = MiniMaxH3SelfAttention(
            hidden_size=cfg.hidden_size,
            num_attention_heads=cfg.num_attention_heads,
            attention_head_dim=cfg.attention_head_dim,
            qk_norm_eps=cfg.qk_norm_eps,
        )
        self.norm2 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ff = MiniMaxH3SwiGLU(hidden_size=cfg.hidden_size, ffn_dim=cfg.ffn_dim)
        self.adaln_proj = MiniMaxH3AdaLNModulation(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            t.to(hidden_states.dtype) for t in self.adaln_proj(temb)
        )
        norm_h = self.norm1(hidden_states)
        norm_h = norm_h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attn_out = self.attn(norm_h, rotary_emb=rotary_emb)
        hidden_states = hidden_states + gate_msa.index_select(0, adaln_indices) * attn_out
        norm_h = self.norm2(hidden_states)
        norm_h = norm_h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        ff_out = self.ff(norm_h)
        return hidden_states + gate_mlp.index_select(0, adaln_indices) * ff_out


class MiniMaxH3EarlyBlocks(nn.Module):
    """Standalone Stage-2A H3 prefix: `frontend + proj_in + audio_proj_in + time_embedder + Blocks 0..K-1`.

    For K=4, consumes only ~6.4 GiB BF16 (loading strictly shards 00001, 00002, 00014
    from Base MiniMax-H3) instead of 61.73 GiB for all 50 blocks!
    """

    def __init__(
        self,
        cfg: MiniMaxH3FrontendConfig | None = None,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.cfg = cfg or MiniMaxH3FrontendConfig()
        self.num_blocks = int(num_blocks)
        video_patch_dim = self.cfg.in_channels * math.prod(self.cfg.patch_size)
        self.proj_in = nn.Linear(video_patch_dim, self.cfg.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(self.cfg.audio_in_channels, self.cfg.hidden_size, bias=True)
        self.context_embedder = nn.Linear(self.cfg.text_dim, self.cfg.hidden_size, bias=True)
        self.time_embedder = MiniMaxH3TimeEmbedder(self.cfg)
        self.rope = MiniMaxH3RotaryPosEmbed(self.cfg.rope_freq_dim, self.cfg.rope_theta)
        self.token_refiner = MiniMaxH3TokenRefiner(self.cfg)
        self.transformer_blocks = nn.ModuleList(
            [MiniMaxH3TransformerBlock(self.cfg) for _ in range(self.num_blocks)]
        )

    def forward_blocks(
        self,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        *,
        already_refined: bool = False,
        return_all_blocks: bool = True,
        use_checkpointing: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run Blocks `0..K-1` and return per-block `(video_hiddens, audio_hiddens)`."""
        video_embeds = self.proj_in(video_rows.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_rows.to(self.audio_proj_in.weight.dtype))
        if already_refined:
            text_embeds = encoder_hidden_states.to(self.context_embedder.weight.dtype)
        else:
            x_txt = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
            text_embeds = self.token_refiner(x_txt)

        seq_len = int(position_ids.shape[0])
        packed = text_embeds.new_empty((text_embeds.shape[0], seq_len, text_embeds.shape[-1]))
        packed.index_copy_(1, text_indices, text_embeds)
        packed.index_copy_(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed.index_copy_(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        cos, sin = self.rope(position_ids)
        rotary_emb = (cos.to(text_embeds.dtype), sin.to(text_embeds.dtype))
        temb = get_sinusoidal_timestep_embedding(timestep, self.cfg.freq_dim, flip_sin_to_cos=True)
        temb = self.time_embedder(temb)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        vid_outs: list[torch.Tensor] = []
        aud_outs: list[torch.Tensor] = []
        for block in self.transformer_blocks:
            if use_checkpointing and packed.requires_grad:
                packed = torch.utils.checkpoint.checkpoint(
                    block, packed, temb, adaln_indices, rotary_emb, use_reentrant=False
                )
            else:
                packed = block(packed, temb, adaln_indices, rotary_emb)
            if return_all_blocks:
                vid_outs.append(packed.index_select(1, video_indices))
                aud_outs.append(packed.index_select(1, audio_indices))
        if not return_all_blocks:
            vid_outs.append(packed.index_select(1, video_indices))
            aud_outs.append(packed.index_select(1, audio_indices))
        return vid_outs, aud_outs

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path = H3_DEFAULT_MODEL_DIR,
        num_blocks: int = 4,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        keep_boundary_fp32: bool = True,
    ) -> "MiniMaxH3EarlyBlocks":
        p = Path(model_dir)
        t_dir = p / "transformer" if (p / "transformer").is_dir() else p
        cfg = MiniMaxH3FrontendConfig.from_json(t_dir / "config.json") if (t_dir / "config.json").is_file() else MiniMaxH3FrontendConfig()
        model = cls(cfg=cfg, num_blocks=num_blocks)
        prefixes = (
            "proj_in.",
            "audio_proj_in.",
            "context_embedder.",
            "time_embedder.",
            "token_refiner.",
            *tuple(f"transformer_blocks.{i}." for i in range(num_blocks)),
        )
        state = _stream_tensors_from_path(t_dir, prefixes=prefixes, device=device, dtype=None)
        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"MiniMaxH3EarlyBlocks load mismatch: missing={missing}, unexpected={unexpected}")
        model = model.to(device=device, dtype=dtype)
        if keep_boundary_fp32:
            model.proj_in.float()
            model.audio_proj_in.float()
            model.time_embedder.float()
        return model

    def freeze_backbone_unfreeze_refiner(self, unfreeze_refiner: bool = True) -> list[nn.Parameter]:
        """Freeze DiT blocks + projections; optionally unfreeze `token_refiner`."""
        for p in self.parameters():
            p.requires_grad_(False)
        trainable: list[nn.Parameter] = []
        if unfreeze_refiner:
            for p in self.token_refiner.parameters():
                p.requires_grad_(True)
                trainable.append(p)
        return trainable


def build_minimal_t2va_layout(
    num_text_tokens: int,
    num_video_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> dict[str, torch.Tensor]:
    """Build exact MiniMax-H3 T2VA packed sequence layout without importing FastVideo.

    Matches `fastvideo.pipelines.basic.minimax_h3.packing.build_packed_sequence`
    for pure T2VA (no condition keyframes).
    """
    import numpy as np

    patch_t, patch_h, patch_w = patch_size
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_audio_rows = num_audio_latents * 2
    num_video_rows = (num_video_latent_frames // patch_t) * rows_per_frame
    seq_len = num_text_tokens + num_audio_rows + num_video_rows

    audio_start = num_text_tokens
    video_start = audio_start + num_audio_rows
    position_ids = torch.zeros((seq_len, 3), dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)

    sqrt_area = math.sqrt(latent_height * latent_width)
    h_ratio = latent_height / sqrt_area
    w_ratio = latent_width / sqrt_area
    h_grid = torch.from_numpy(
        np.linspace((1.0 - h_ratio) / 2.0, (1.0 + h_ratio) / 2.0, latent_height // patch_h, endpoint=False) * 32.0
    ).to(torch.float64)
    w_grid = torch.from_numpy(
        np.linspace((1.0 - w_ratio) / 2.0, (1.0 + w_ratio) / 2.0, latent_width // patch_w, endpoint=False) * 32.0
    ).to(torch.float64)
    hh, ww = torch.meshgrid(h_grid, w_grid, indexing="ij")
    frame_grid = torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)

    # Audio positions (stereo ch0/ch1, t = origin + [0..num_audio_latents-1], h=0, w=w_grid[0] or [end])
    t_origin = float(num_text_tokens)
    aud_t = t_origin + torch.arange(num_audio_latents, dtype=torch.float64)
    position_ids[audio_start : audio_start + num_audio_latents, 0] = aud_t
    position_ids[audio_start + num_audio_latents : video_start, 0] = aud_t
    position_ids[audio_start : audio_start + num_audio_latents, 2] = w_grid[0]
    position_ids[audio_start + num_audio_latents : video_start, 2] = w_grid[-1]

    # Video temporal grid: (1, 4, 4, 4, 4) * (5/3)
    rope_rescale = 5.0 / 3.0
    frames_per_latent = (1, 4, 4, 4, 4)
    spans = torch.tensor(
        [rope_rescale * frames_per_latent[i % 5] for i in range(num_video_latent_frames)],
        dtype=torch.float64,
    )
    frame_time = t_origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
    video_pos = torch.empty((num_video_latent_frames, rows_per_frame, 3), dtype=torch.float64)
    video_pos[:, :, 0] = frame_time[:, None]
    video_pos[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video_pos.reshape(-1, 3)

    text_indices = torch.arange(num_text_tokens, dtype=torch.long)
    audio_indices = torch.arange(audio_start, video_start, dtype=torch.long)
    video_indices = torch.arange(video_start, seq_len, dtype=torch.long)

    # Tags: 0=video, 1=text, 2=audio
    token_tags = torch.empty(seq_len, dtype=torch.long)
    token_tags[text_indices] = 1
    token_tags[audio_indices] = 2
    token_tags[video_indices] = 0

    return {
        "sequence_length": torch.tensor(seq_len, dtype=torch.long),
        "position_ids": position_ids,
        "token_tags": token_tags,
        "text_indices": text_indices,
        "audio_indices": audio_indices,
        "video_indices": video_indices,
    }


def build_t2va_row_timesteps(
    seq_len: int,
    audio_indices: torch.Tensor,
    video_timestep: float,
    audio_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `build_row_timesteps` for T2VA: text + video rows use `video_timestep`, audio uses `audio_timestep`."""
    row_t = torch.full((seq_len,), float(video_timestep), dtype=torch.float32)
    row_t[audio_indices] = float(audio_timestep)
    return torch.unique(row_t, sorted=True, return_inverse=True)
