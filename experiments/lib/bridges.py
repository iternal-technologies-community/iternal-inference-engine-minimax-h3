"""Five Selectable Cross-Architecture Bridge Architectures for HyperBridge-AV (Paper Table 4).

Architectures:
  1. `procrustes` (`ProcrustesBridge`):
     Closed-form Orthogonal Procrustes + exact target Frobenius/radial scale
     (`Plato's Key` / `Kielian et al., arXiv:2611.36942`).
  2. `ridge_spread` (`RidgeSpreadBridge`):
     Closed-form standardized Ridge regression with variance-restored spread scale
     (`TE-PK` baseline).
  3. `collapsed_mlp` (`CollapsedMLPBridge`):
     Multi-layer collapsed 2,048-d representation + Residual SwiGLU MLP
     (`TE-PK` input baseline).
  4. `hyperstream_journey` (`HyperStreamJourneyBridge` — OUR HERO ARCHITECTURE):
     Per-layer, per-stream LayerNorm + static learnable convex layer weights
     (with `.freeze_layer_weights()` after Stage 1 per `GRAN-TED` `arXiv:2512.15560`)
     over Qwen4's post-`full_attention` 4-stream 8,192-dim Hyper-Connection states
     (`L in {3, 11, 19, 23, 27, 31, 35, 39}`) + LTX-2 orthogonal low-rank depth
     residual + learned 4-stream gated mixer (`8192 -> 5120`) + Procrustes-warm-started
     4-layer Residual SwiGLU `ContextAdapter` (~180M params) + exact Token-0 Attention
     Sink substitution + optional `K=64` unmasked learnable Subtext reasoning slots
     for Stage 3!
  5. `qformer_neg` (`QFormerNegBridge` — Negative Control):
     Fixed-length 64-query Q-Former / Perceiver Resampler verifying `TRACE-Edit`
     (`arXiv:2605.20795`) effective-rank collapse.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


QWEN4_POST_FULL_ATTN_LAYERS: tuple[int, ...] = (3, 11, 19, 23, 27, 31, 35, 39)


class _ResidualSwiGLUBlock(nn.Module):
    """Pre-RMSNorm Residual SwiGLU block with zero/small-initialized residual gate."""

    def __init__(
        self,
        hidden_dim: int = 5120,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
        init_res_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_dim, eps=1e-5)
        self.gate_up = nn.Linear(hidden_dim, 2 * ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.res_scale = nn.Parameter(torch.full((hidden_dim,), float(init_res_scale)))
        # Small init on down_proj keeps step-0 close to Procrustes warm-start
        nn.init.normal_(self.down.weight, mean=0.0, std=0.01 / math.sqrt(ffn_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        val, gate = self.gate_up(h).chunk(2, dim=-1)
        h = self.down(self.dropout(val * F.silu(gate)))
        return x + h * self.res_scale.to(h.dtype)


class _Token0SinkMixin(nn.Module):
    """Exact Token-0 Attention Sink substitution (`norm ~ 16,527` vs `291`)."""

    def _init_sink_buffers(self, out_dim: int, use_token0_sink: bool = True) -> None:
        self.use_token0_sink = bool(use_token0_sink)
        self.register_buffer("token0_sink", torch.zeros(out_dim, dtype=torch.float32))
        self.register_buffer("has_token0_sink", torch.tensor(False, dtype=torch.bool))
        self.sink_delta = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))

    @torch.no_grad()
    def set_token0_sink(self, sink_vector: torch.Tensor) -> None:
        self.token0_sink.copy_(sink_vector.detach().to(device=self.token0_sink.device, dtype=torch.float32))
        self.has_token0_sink.fill_(True)

    def _apply_token0_sink(self, out: torch.Tensor, apply_sink: bool | None = None) -> torch.Tensor:
        do_sink = self.use_token0_sink if apply_sink is None else apply_sink
        if not do_sink or not bool(self.has_token0_sink.item()) or out.shape[-2] == 0:
            return out
        sink = (self.token0_sink + self.sink_delta).to(device=out.device, dtype=out.dtype)
        # Out-of-place update preserves autograd cleanly
        if out.ndim == 2:
            return torch.cat([sink.unsqueeze(0), out[1:]], dim=0)
        batch = out.shape[0]
        sink_b = sink.view(1, 1, -1).expand(batch, 1, -1)
        return torch.cat([sink_b, out[:, 1:, :]], dim=1)


def _collapse_or_select_input(x: torch.Tensor, expected_dim: int) -> tuple[torch.Tensor, bool]:
    """Normalize `[L, D]`, `[L, N_L, D]`, `[B, L, D]`, or `[B, L, N_L, D]` -> `([B, L, expected_dim], squeeze)`."""
    squeeze = False
    if x.ndim == 2:
        squeeze = True
        x = x.unsqueeze(0)
    elif x.ndim == 3:
        # Distinguish unbatched [L, N_L, D] from batched [B, L, D]
        if x.shape[-1] == expected_dim and x.shape[1] <= 40 and x.shape[0] > 1 and x.shape[1] != x.shape[0]:
            # Ambiguous only if B > 1 with short L; callers passing unbatched multi-layer
            # tensors with batch dim should use 4D [B, L, N_L, D]. Keep standard 3D = [B, L, D].
            pass
    elif x.ndim == 4:
        if x.shape[-1] == expected_dim:
            x = x.mean(dim=-2)
        elif x.shape[-2] * x.shape[-1] == expected_dim:
            x = x.flatten(-2, -1)
        else:
            x = x[:, :, -1, :]
    return x, squeeze


class ProcrustesBridge(_Token0SinkMixin):
    """Closed-form Orthogonal Procrustes + exact target Frobenius scale (`arXiv:2611.36942`).

    Fits semi-orthogonal `Q in R^{d_in x d_out}` maximizing `tr(Q^T X_c^T Y_c)`
    via thin SVD, then restores exact target Frobenius norm (or target radial norm).
    """

    def __init__(
        self,
        in_dim: int = 8192,
        out_dim: int = 5120,
        use_token0_sink: bool = True,
        target_radius_mode: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.target_radius_mode = bool(target_radius_mode)
        self.register_buffer("mu_x", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("mu_y", torch.zeros(out_dim, dtype=torch.float32))
        self.register_buffer("Q", torch.eye(in_dim, out_dim, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("target_radius", torch.tensor(1.0, dtype=torch.float32))
        self._init_sink_buffers(out_dim, use_token0_sink=use_token0_sink)

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        weights: torch.Tensor | None = None,
        token0_sink: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Solve closed-form Orthogonal Procrustes on paired token matrix `(X [N, d_in], Y [N, d_out])`."""
        dev = self.Q.device
        solve_dtype = torch.float32 if dev.type == "cuda" else torch.float64
        X64 = X.detach().to(dtype=solve_dtype, device=dev)
        Y64 = Y.detach().to(dtype=solve_dtype, device=dev)
        if weights is not None:
            w = weights.detach().to(dtype=solve_dtype, device=dev).clamp_min(0.0)
            w_sum = w.sum().clamp_min(1e-8)
            w_norm = w / w_sum
            mu_x = (w_norm[:, None] * X64).sum(dim=0)
            mu_y = (w_norm[:, None] * Y64).sum(dim=0)
            sqrt_w = torch.sqrt(w_norm)[:, None]
            Xc = (X64 - mu_x) * sqrt_w
            Yc = (Y64 - mu_y) * sqrt_w
        else:
            mu_x = X64.mean(dim=0)
            mu_y = Y64.mean(dim=0)
            Xc = X64 - mu_x
            Yc = Y64 - mu_y

        cross = Xc.T @ Yc  # [d_in, d_out]
        U, _, Vh = torch.linalg.svd(cross, full_matrices=False)
        Q = U @ Vh  # [d_in, d_out], semi-orthogonal

        proj = Xc @ Q
        frob_y = torch.linalg.norm(Yc)
        frob_proj = torch.linalg.norm(proj).clamp_min(1e-8)
        scale = (frob_y / frob_proj).item()
        mean_radius = Y64.norm(dim=-1).mean().item()

        self.mu_x.copy_(mu_x.to(device=dev, dtype=torch.float32))
        self.mu_y.copy_(mu_y.to(device=dev, dtype=torch.float32))
        self.Q.copy_(Q.to(device=dev, dtype=torch.float32))
        self.scale.fill_(float(scale))
        self.target_radius.fill_(float(mean_radius))
        if token0_sink is not None:
            self.set_token0_sink(token0_sink)

        pred = scale * ((X64 - mu_x) @ Q) + mu_y
        cos = F.cosine_similarity(pred - mu_y, Y64 - mu_y, dim=-1).mean().item()
        del X64, Y64, Xc, Yc, cross, U, Vh, Q, proj, pred
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {"procrustes_scale": scale, "target_radius": mean_radius, "train_centered_cos": cos}

    def forward(self, x: torch.Tensor, apply_sink: bool | None = None) -> torch.Tensor:
        x, squeeze = _collapse_or_select_input(x, self.in_dim)
        in_dtype = x.dtype
        xf = x.float()
        out = self.scale * ((xf - self.mu_x) @ self.Q) + self.mu_y
        if self.target_radius_mode:
            out = self.target_radius * F.normalize(out, dim=-1, eps=1e-6)
        out = out.to(in_dtype)
        out = self._apply_token0_sink(out, apply_sink=apply_sink)
        return out.squeeze(0) if squeeze else out


class RidgeSpreadBridge(_Token0SinkMixin):
    """Closed-form standardized Ridge regression with variance-restored spread scale (`TE-PK` baseline)."""

    def __init__(
        self,
        in_dim: int = 8192,
        out_dim: int = 5120,
        ridge_alpha: float = 1e-2,
        per_channel_spread: bool = True,
        max_spread_gain: float = 4.0,
        use_token0_sink: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.ridge_alpha = float(ridge_alpha)
        self.per_channel_spread = bool(per_channel_spread)
        self.max_spread_gain = float(max_spread_gain)
        self.register_buffer("mu_x", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("std_x", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("mu_y", torch.zeros(out_dim, dtype=torch.float32))
        self.register_buffer("W", torch.zeros(in_dim, out_dim, dtype=torch.float32))
        self.register_buffer("spread_scale", torch.ones(out_dim, dtype=torch.float32))
        self._init_sink_buffers(out_dim, use_token0_sink=use_token0_sink)

    @torch.no_grad()
    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        ridge_alpha: float | None = None,
        weights: torch.Tensor | None = None,
        token0_sink: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Solve closed-form standardized Ridge `(Z^T Z + alpha I)^{-1} Z^T Y_c` + spread restoration."""
        alpha = self.ridge_alpha if ridge_alpha is None else float(ridge_alpha)
        dev = self.W.device
        solve_dtype = torch.float32 if dev.type == "cuda" else torch.float64
        X64 = X.detach().to(dtype=solve_dtype, device=dev)
        Y64 = Y.detach().to(dtype=solve_dtype, device=dev)

        mu_x = X64.mean(dim=0)
        std_x = X64.std(dim=0).clamp_min(1e-5)
        Z = (X64 - mu_x) / std_x
        mu_y = Y64.mean(dim=0)
        Yc = Y64 - mu_y

        if weights is not None:
            w = weights.detach().to(dtype=solve_dtype, device=dev).clamp_min(0.0)
            w = w / w.mean().clamp_min(1e-8)
            sw = torch.sqrt(w)[:, None]
            Zw = Z * sw
            Yw = Yc * sw
        else:
            Zw = Z
            Yw = Yc

        n_samples = float(Zw.shape[0])
        # Scale regularization by sample count so alpha is dataset-size invariant
        reg = alpha * n_samples
        gram = Zw.T @ Zw
        gram.diagonal().add_(reg)
        rhs = Zw.T @ Yw
        W = torch.linalg.solve(gram, rhs)  # [d_in, d_out]

        pred_c = Z @ W
        if self.per_channel_spread:
            std_y = Yc.std(dim=0).clamp_min(1e-6)
            std_pred = pred_c.std(dim=0).clamp_min(1e-6)
            spread = (std_y / std_pred).clamp(min=0.25, max=self.max_spread_gain)
        else:
            ratio = (torch.linalg.norm(Yc) / torch.linalg.norm(pred_c).clamp_min(1e-6)).clamp(
                min=0.25, max=self.max_spread_gain
            )
            spread = torch.full((self.out_dim,), float(ratio), dtype=solve_dtype, device=dev)

        self.mu_x.copy_(mu_x.to(device=dev, dtype=torch.float32))
        self.std_x.copy_(std_x.to(device=dev, dtype=torch.float32))
        self.mu_y.copy_(mu_y.to(device=dev, dtype=torch.float32))
        self.W.copy_(W.to(device=dev, dtype=torch.float32))
        self.spread_scale.copy_(spread.to(device=dev, dtype=torch.float32))
        if token0_sink is not None:
            self.set_token0_sink(token0_sink)

        pred_restored = pred_c * spread + mu_y
        cos = F.cosine_similarity(pred_restored - mu_y, Yc, dim=-1).mean().item()
        mean_sp = float(spread.mean().item())
        del X64, Y64, Z, Yc, Zw, Yw, gram, rhs, W, pred_c, pred_restored
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "ridge_alpha": alpha,
            "mean_spread_scale": mean_sp,
            "train_centered_cos": cos,
        }

    def forward(self, x: torch.Tensor, apply_sink: bool | None = None) -> torch.Tensor:
        x, squeeze = _collapse_or_select_input(x, self.in_dim)
        in_dtype = x.dtype
        z = (x.float() - self.mu_x) / self.std_x
        out = (z @ self.W) * self.spread_scale + self.mu_y
        out = out.to(in_dtype)
        out = self._apply_token0_sink(out, apply_sink=apply_sink)
        return out.squeeze(0) if squeeze else out


class CollapsedMLPBridge(_Token0SinkMixin):
    """Multi-layer collapsed 2,048-d concatenation + Residual SwiGLU MLP (`TE-PK` input baseline)."""

    def __init__(
        self,
        num_layers: int = 8,
        in_dim: int = 2048,
        out_dim: int = 5120,
        num_blocks: int = 4,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
        use_token0_sink: bool = True,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(in_dim, eps=1e-5) for _ in range(num_layers)])
        self.in_proj = nn.Linear(num_layers * in_dim, out_dim, bias=True)
        self.blocks = nn.ModuleList(
            [_ResidualSwiGLUBlock(out_dim, ffn_dim=ffn_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.out_norm = nn.RMSNorm(out_dim, eps=1e-5)
        self.out_scale = nn.Parameter(torch.ones(out_dim))
        self.out_bias = nn.Parameter(torch.zeros(out_dim))
        self._init_sink_buffers(out_dim, use_token0_sink=use_token0_sink)

    @torch.no_grad()
    def init_output_calibration(self, teacher_mean: torch.Tensor, teacher_std: torch.Tensor) -> None:
        self.out_bias.copy_(teacher_mean.to(device=self.out_bias.device, dtype=self.out_bias.dtype))
        self.out_scale.copy_(teacher_std.to(device=self.out_scale.device, dtype=self.out_scale.dtype))

    def forward(self, x: torch.Tensor, apply_sink: bool | None = None) -> torch.Tensor:
        """Accepts `[B, L, num_layers, 2048]` (or `[B, L, 2048]` repeated) -> `[B, L, 5120]`."""
        squeeze = x.ndim == 2 or (x.ndim == 3 and x.shape[-2] == self.num_layers and x.shape[-1] == self.in_dim)
        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(2).expand(1, x.shape[0], self.num_layers, self.in_dim)
        elif x.ndim == 3:
            if x.shape[-2] == self.num_layers and x.shape[-1] == self.in_dim:
                x = x.unsqueeze(0)
            else:
                x = x.unsqueeze(2).expand(x.shape[0], x.shape[1], self.num_layers, x.shape[2])

        # If fed 8192-d 4-stream HC by mistake, collapse 4 streams by mean -> 2048-d
        if x.shape[-1] == 4 * self.in_dim:
            x = x.unflatten(-1, (4, self.in_dim)).mean(dim=-2)

        parts = [self.layer_norms[i](x[:, :, i, :]) for i in range(self.num_layers)]
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        out = self.out_norm(h) * self.out_scale.to(h.dtype) + self.out_bias.to(h.dtype)
        out = self._apply_token0_sink(out, apply_sink=apply_sink)
        return out.squeeze(0) if squeeze else out


class _SubtextSlotHead(nn.Module):
    """K=64 unmasked learnable Subtext reasoning slots cross-attending over Qwen4's prompt journey."""

    def __init__(
        self,
        num_slots: int = 64,
        kv_dim: int = 8192,
        slot_dim: int = 1024,
        out_dim: int = 5120,
        num_heads: int = 16,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.num_heads = int(num_heads)
        self.head_dim = slot_dim // num_heads
        if slot_dim % num_heads != 0:
            raise ValueError(f"slot_dim={slot_dim} must be divisible by num_heads={num_heads}")

        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.02)
        self.kv_proj = nn.Linear(kv_dim, slot_dim, bias=False)
        self.kv_norm = nn.RMSNorm(slot_dim, eps=1e-5)

        self.cross_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.cross_layers.append(
                nn.ModuleDict(
                    {
                        "q_norm": nn.RMSNorm(slot_dim, eps=1e-5),
                        "to_q": nn.Linear(slot_dim, slot_dim, bias=False),
                        "to_k": nn.Linear(slot_dim, slot_dim, bias=False),
                        "to_v": nn.Linear(slot_dim, slot_dim, bias=False),
                        "to_out": nn.Linear(slot_dim, slot_dim, bias=False),
                        "sa_norm": nn.RMSNorm(slot_dim, eps=1e-5),
                        "sa_qkv": nn.Linear(slot_dim, 3 * slot_dim, bias=False),
                        "sa_out": nn.Linear(slot_dim, slot_dim, bias=False),
                        "ff_norm": nn.RMSNorm(slot_dim, eps=1e-5),
                        "ff_in": nn.Linear(slot_dim, 4 * slot_dim, bias=False),
                        "ff_out": nn.Linear(2 * slot_dim, slot_dim, bias=False),
                    }
                )
            )
        self.out_norm = nn.RMSNorm(slot_dim, eps=1e-5)
        self.out_proj = nn.Linear(slot_dim, out_dim, bias=True)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, prompt_kv: torch.Tensor, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Produce `[B, K, out_dim]` prompt-conditioned Subtext reasoning slots."""
        B, L, _ = prompt_kv.shape
        kv = self.kv_norm(self.kv_proj(prompt_kv))
        slots = self.slot_queries.to(device=kv.device, dtype=kv.dtype).expand(B, -1, -1)

        attn_mask = None
        if kv_mask is not None:
            # kv_mask: [B, L] bool (True = valid) -> [B, 1, 1, L]
            attn_mask = kv_mask[:, None, None, :].to(dtype=torch.bool)

        for layer in self.cross_layers:
            # Cross-attention: slots attend to Qwen4 8192-d prompt journey
            qh = layer["q_norm"](slots)
            q = layer["to_q"](qh).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            k = layer["to_k"](kv).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            v = layer["to_v"](kv).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            ca = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            slots = slots + layer["to_out"](ca.transpose(1, 2).flatten(2, 3))

            # Bidirectional self-attention among the K slots (for deduplication / diversity!)
            sh = layer["sa_norm"](slots)
            sq, sk, sv = layer["sa_qkv"](sh).chunk(3, dim=-1)
            sq = sq.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            sk = sk.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            sv = sv.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            sa = F.scaled_dot_product_attention(sq, sk, sv, is_causal=False)
            slots = slots + layer["sa_out"](sa.transpose(1, 2).flatten(2, 3))

            # SwiGLU FFN
            fh = layer["ff_norm"](slots)
            fval, fgate = layer["ff_in"](fh).chunk(2, dim=-1)
            slots = slots + layer["ff_out"](fval * F.silu(fgate))

        return self.out_proj(self.out_norm(slots))


class HyperStreamJourneyBridge(_Token0SinkMixin):
    """OUR HERO ARCHITECTURE: HyperStream-Journey Bridge (~180M params) + optional K=64 Subtext slots.

    Architectural pillars:
      1. Per-layer, per-stream LayerNorm across Qwen4's post-`full_attention` 4-stream
         8,192-d Hyper-Connection states (`L in {3, 11, 19, 23, 27, 31, 35, 39}`).
      2. Static learnable convex layer weights `alpha = softmax(layer_logits)` (Semantic Routing
         `2602.03510`), with `.freeze_layer_weights()` after Stage 1 per `GRAN-TED` (`2512.15560`).
      3. Optional LTX-2 (`2601.03233`) orthogonal low-rank depth residual (`rank=128`) so early
         post-PLE Layer 3 phonetics stay orthogonal to late Layer 35/39 compositional semantics.
      4. Learned per-token 4-stream gated mixer (`8192 -> 5120`) supporting exact closed-form
         Procrustes warm-start initialization (`warm_start_from_procrustes`).
      5. 4-layer Residual SwiGLU `ContextAdapter` (~180M total params, near-zero residual init).
      6. Exact Token-0 Attention Sink substitution (`norm ~ 16,527`) + optional `K=64` unmasked
         learnable Subtext reasoning slots appended for Stage 3 ceiling-breaking!
    """

    def __init__(
        self,
        num_layers: int = 8,
        hc_count: int = 4,
        stream_dim: int = 2048,
        out_dim: int = 5120,
        num_blocks: int = 4,
        ffn_dim: int = 2048,
        depth_residual_rank: int = 128,
        gate_hidden_dim: int = 256,
        dropout: float = 0.0,
        use_token0_sink: bool = True,
        num_subtext_slots: int = 0,
        subtext_slot_dim: int = 1024,
        layer_ids: tuple[int, ...] = QWEN4_POST_FULL_ATTN_LAYERS,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.hc_count = int(hc_count)
        self.stream_dim = int(stream_dim)
        self.hc_dim = self.hc_count * self.stream_dim  # 8192
        self.out_dim = int(out_dim)
        self.layer_ids = tuple(layer_ids)
        self.num_subtext_slots = int(num_subtext_slots)
        self.depth_residual_rank = int(depth_residual_rank)

        # 1. Per-layer, per-stream LayerNorm (preserves independent scale of all 4 HC depth-memory registers)
        self.stream_norms = nn.ModuleList(
            [nn.ModuleList([nn.LayerNorm(self.stream_dim, eps=1e-5) for _ in range(self.hc_count)]) for _ in range(self.num_layers)]
        )
        # Static learnable convex layer weights (freezable after Stage 1 per GRAN-TED 2512.15560)
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers, dtype=torch.float32))

        # 2. LTX-2 orthogonal multi-depth low-rank residual branch (zero-init out -> exact convex start)
        if depth_residual_rank > 0:
            self.depth_down = nn.ModuleList(
                [nn.Linear(self.hc_dim, depth_residual_rank, bias=False) for _ in range(self.num_layers)]
            )
            self.depth_up = nn.ModuleList(
                [nn.Linear(depth_residual_rank, self.hc_dim, bias=False) for _ in range(self.num_layers)]
            )
            for up in self.depth_up:
                nn.init.zeros_(up.weight)
        else:
            self.depth_down = None
            self.depth_up = None

        # 3. Learned 4-stream gated mixer (`8192 -> 5120`)
        self.stream_gate_fc1 = nn.Linear(self.hc_dim, gate_hidden_dim, bias=True)
        self.stream_gate_fc2 = nn.Linear(gate_hidden_dim, self.hc_count, bias=True)
        # Initialize gate bias to 0 -> 2*sigmoid(0) = 1.0 (exact identity at step 0!)
        nn.init.zeros_(self.stream_gate_fc2.weight)
        nn.init.zeros_(self.stream_gate_fc2.bias)

        self.in_proj = nn.Linear(self.hc_dim, self.out_dim, bias=True)

        # 4. 4-layer Residual SwiGLU ContextAdapter
        self.blocks = nn.ModuleList(
            [
                _ResidualSwiGLUBlock(
                    hidden_dim=self.out_dim,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    init_res_scale=1e-3,
                )
                for _ in range(num_blocks)
            ]
        )

        # Target-space residual affine calibration (initialized to identity; warm-startable)
        self.register_buffer("teacher_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("teacher_std", torch.ones(self.out_dim, dtype=torch.float32))
        self.out_gain = nn.Parameter(torch.ones(self.out_dim, dtype=torch.float32))
        self.out_shift = nn.Parameter(torch.zeros(self.out_dim, dtype=torch.float32))

        # 5. Exact Token-0 Attention Sink substitution
        self._init_sink_buffers(self.out_dim, use_token0_sink=use_token0_sink)

        # 6. Optional K=64 unmasked learnable Subtext reasoning slots (Stage 3)
        if self.num_subtext_slots > 0:
            self.subtext_head: _SubtextSlotHead | None = _SubtextSlotHead(
                num_slots=self.num_subtext_slots,
                kv_dim=self.hc_dim,
                slot_dim=subtext_slot_dim,
                out_dim=self.out_dim,
                num_heads=max(4, subtext_slot_dim // 64),
                num_layers=2,
            )
        else:
            self.subtext_head = None

    def freeze_layer_weights(self, freeze: bool = True) -> None:
        """Freeze static convex layer weights after Stage 1 (per `GRAN-TED` `arXiv:2512.15560`)."""
        self.layer_logits.requires_grad_(not freeze)

    def get_layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits.float(), dim=0)

    def enable_subtext_slots(self, num_slots: int = 64, subtext_slot_dim: int = 1024) -> None:
        """Attach K unmasked Subtext slots to a pretrained Stage 1/2 bridge for Stage 3."""
        self.num_subtext_slots = int(num_slots)
        dev = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        self.subtext_head = _SubtextSlotHead(
            num_slots=self.num_subtext_slots,
            kv_dim=self.hc_dim,
            slot_dim=subtext_slot_dim,
            out_dim=self.out_dim,
            num_heads=max(4, subtext_slot_dim // 64),
            num_layers=2,
        ).to(device=dev, dtype=dtype)
        # Initialize slot output bias to teacher_mean so slots start inside teacher manifold!
        with torch.no_grad():
            self.subtext_head.out_proj.bias.copy_(self.teacher_mean.to(device=dev, dtype=dtype))

    def _aggregate_layers(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate `[B, L, num_layers, 8192]` -> `[B, L, 8192]` via per-stream LN + convex + LTX-2 depth branch."""
        B, L, N_L, D = x.shape
        if N_L != self.num_layers:
            raise ValueError(f"Expected num_layers={self.num_layers}, got {N_L}")
        if D != self.hc_dim:
            raise ValueError(f"Expected hc_dim={self.hc_dim} (4x{self.stream_dim}), got {D}")

        alpha = torch.softmax(self.layer_logits, dim=0).to(x.dtype)
        agg = x.new_zeros((B, L, self.hc_dim))
        depth_res = x.new_zeros((B, L, self.hc_dim)) if self.depth_down is not None else None

        for li in range(self.num_layers):
            streams = x[:, :, li, :].unflatten(-1, (self.hc_count, self.stream_dim))
            normed_streams = [self.stream_norms[li][s](streams[:, :, s, :]) for s in range(self.hc_count)]
            h_l = torch.cat(normed_streams, dim=-1)  # [B, L, 8192]
            agg = agg + alpha[li] * h_l
            if depth_res is not None and self.depth_down is not None and self.depth_up is not None:
                depth_res = depth_res + self.depth_up[li](self.depth_down[li](h_l))

        if depth_res is not None:
            agg = agg + depth_res
        return agg

    def _mix_streams(self, agg: torch.Tensor) -> torch.Tensor:
        """Apply learned per-token 4-stream sigmoid gating (`2 * sigmoid(0) = 1.0` at init)."""
        gates = 2.0 * torch.sigmoid(self.stream_gate_fc2(F.silu(self.stream_gate_fc1(agg))))  # [B, L, 4]
        streams = agg.unflatten(-1, (self.hc_count, self.stream_dim))
        gated = (streams * gates.unsqueeze(-1)).flatten(-2, -1)
        return gated

    @torch.no_grad()
    def warm_start_from_procrustes(
        self,
        X_layers: torch.Tensor,
        Y_target: torch.Tensor,
        teacher_mean: torch.Tensor | None = None,
        teacher_std: torch.Tensor | None = None,
        token0_sink: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Initialize `in_proj` via exact closed-form Orthogonal Procrustes + Frobenius scale!

        Args:
            X_layers: `[N, num_layers, 8192]` (or `[N, 8192]`) aligned student samples.
            Y_target: `[N, 5120]` aligned teacher Layer-50 samples (excluding Token-0 sink).
        """
        dev = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        if X_layers.ndim == 2:
            X_layers = X_layers.unsqueeze(1).expand(-1, self.num_layers, -1)
        # Pass through current per-stream norms + convex aggregator in batches (solve on GPU FP32!)
        solve_dtype = torch.float32 if dev.type == "cuda" else torch.float64
        chunks = []
        bs = 2048
        for start in range(0, X_layers.shape[0], bs):
            xb = X_layers[start : start + bs].unsqueeze(0).to(device=dev, dtype=dtype)
            agg = self._mix_streams(self._aggregate_layers(xb)).squeeze(0)
            chunks.append(agg.to(device=dev, dtype=solve_dtype))
        H_in = torch.cat(chunks, dim=0)  # [N, 8192]
        Y64 = Y_target.detach().to(device=dev, dtype=solve_dtype)

        mu_x = H_in.mean(dim=0)
        mu_y = Y64.mean(dim=0)
        Xc = H_in - mu_x
        Yc = Y64 - mu_y

        U, _, Vh = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
        Q = U @ Vh  # [8192, 5120]
        scale = (torch.linalg.norm(Yc) / torch.linalg.norm(Xc @ Q).clamp_min(1e-8)).item()

        W = (scale * Q).T  # [5120, 8192] for nn.Linear
        b = mu_y - (mu_x @ (scale * Q))
        self.in_proj.weight.copy_(W.to(device=dev, dtype=dtype))
        self.in_proj.bias.copy_(b.to(device=dev, dtype=dtype))

        if teacher_mean is not None:
            self.teacher_mean.copy_(teacher_mean.detach().to(device=dev, dtype=torch.float32))
        else:
            self.teacher_mean.copy_(mu_y.to(device=dev, dtype=torch.float32))
        if teacher_std is not None:
            self.teacher_std.copy_(teacher_std.detach().to(device=dev, dtype=torch.float32))
        else:
            self.teacher_std.copy_(Y64.std(dim=0).clamp_min(1e-5).to(device=dev, dtype=torch.float32))
        if token0_sink is not None:
            self.set_token0_sink(token0_sink)
        if self.subtext_head is not None:
            self.subtext_head.out_proj.bias.copy_(self.teacher_mean.to(device=dev, dtype=dtype))

        pred = (H_in @ (scale * Q)) + b
        cos = F.cosine_similarity(pred - mu_y, Yc, dim=-1).mean().item()
        del chunks, H_in, Y64, Xc, Yc, U, Vh, Q, W, b, pred
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {"warm_start_scale": scale, "warm_start_centered_cos": cos}

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_mask: torch.Tensor | None = None,
        apply_sink: bool | None = None,
        return_parts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            x: `[B, L, num_layers, 8192]` or `[L, num_layers, 8192]` (also accepts
               single-layer `[B, L, 8192]` by broadcasting across layers).
            return_parts: If True, returns `(prompt_out [B, L, 5120], subtext_slots [B, K, 5120] | None)`.
               If False and `num_subtext_slots > 0`, concatenates `[prompt_out, subtext_slots]`.
        """
        squeeze = False
        if x.ndim == 2:
            squeeze = True
            x = x.unsqueeze(0).unsqueeze(2).expand(1, x.shape[0], self.num_layers, x.shape[1])
        elif x.ndim == 3:
            if x.shape[1] == self.num_layers and x.shape[2] == self.hc_dim:
                squeeze = True
                x = x.unsqueeze(0)
            else:
                x = x.unsqueeze(2).expand(x.shape[0], x.shape[1], self.num_layers, x.shape[2])

        agg = self._aggregate_layers(x)
        mixed = self._mix_streams(agg)
        h = self.in_proj(mixed)
        for blk in self.blocks:
            h = blk(h)

        prompt_out = h * self.out_gain.to(h.dtype) + self.out_shift.to(h.dtype)
        prompt_out = self._apply_token0_sink(prompt_out, apply_sink=apply_sink)

        slots: torch.Tensor | None = None
        if self.subtext_head is not None:
            slots = self.subtext_head(agg, kv_mask=kv_mask)

        if return_parts:
            if squeeze:
                return prompt_out.squeeze(0), (slots.squeeze(0) if slots is not None else None)
            return prompt_out, slots

        full_out = torch.cat([prompt_out, slots], dim=1) if slots is not None else prompt_out
        return full_out.squeeze(0) if squeeze else full_out


class HyperStreamMultiDepthBridge(HyperStreamJourneyBridge):
    """HyperStream-MultiDepth (v2): Full 4-stream 8,192-d HC + Per-Layer Multi-Depth Fusion.

    Combines:
      1. Procrustes warm-started convex 4-stream gated backbone (`in_proj: 8192 -> 5120`)
      2. Unbottlenecked per-layer 4-stream projections (`8 x (8192 -> per_layer_dim)` ->
         concat `5120` -> `RMSNorm` -> `concat_proj: 5120 -> 5120`), giving every tapped
         layer `[3, 11, 19, 23, 27, 31, 35, 39]` its own independent cross-stream readout
         without collapsing Qwen4's 4 Hyper-Connection streams!
      3. Full 4-block Residual SwiGLU ContextAdapter (`init_res_scale=0.05`) + Token-0 Sink
         + optional `K=64` Subtext reasoning slots.
    """

    def __init__(
        self,
        num_layers: int = 8,
        hc_count: int = 4,
        stream_dim: int = 2048,
        out_dim: int = 5120,
        per_layer_dim: int = 640,
        num_blocks: int = 4,
        ffn_dim: int = 2048,
        gate_hidden_dim: int = 256,
        dropout: float = 0.0,
        use_token0_sink: bool = True,
        num_subtext_slots: int = 0,
        subtext_slot_dim: int = 1024,
        use_visual_deepstack: bool = False,
        visual_deepstack_dim: int = 3456,
    ) -> None:
        super().__init__(
            num_layers=num_layers,
            hc_count=hc_count,
            stream_dim=stream_dim,
            out_dim=out_dim,
            num_blocks=num_blocks,
            ffn_dim=ffn_dim,
            depth_residual_rank=0,  # Replaced by full per-layer multi-depth projection!
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            use_token0_sink=use_token0_sink,
            num_subtext_slots=num_subtext_slots,
            subtext_slot_dim=subtext_slot_dim,
        )
        self.per_layer_dim = int(per_layer_dim)
        concat_dim = self.num_layers * self.per_layer_dim
        self.per_layer_projs = nn.ModuleList(
            [nn.Linear(self.hc_dim, self.per_layer_dim, bias=False) for _ in range(self.num_layers)]
        )
        self.concat_norm = nn.RMSNorm(concat_dim, eps=1e-5)
        self.concat_proj = nn.Linear(concat_dim, self.out_dim, bias=False)
        self.concat_scale = nn.Parameter(torch.full((self.out_dim,), 0.1))
        nn.init.normal_(self.concat_proj.weight, mean=0.0, std=0.02 / math.sqrt(concat_dim))

        # Optional zero-init DeepStack [8, 16, 24] visual residual branch:
        # Bridges Qwen3-VL-32B's deepstack_visual_indexes=[8,16,24] vs Qwen4's []
        # while staying 100% no-op on pure-text prompts!
        self.use_visual_deepstack = bool(use_visual_deepstack)
        self.visual_deepstack_dim = int(visual_deepstack_dim)
        if self.use_visual_deepstack:
            self.ds_norm = nn.RMSNorm(self.visual_deepstack_dim, eps=1e-5)
            self.ds_proj = nn.Linear(self.visual_deepstack_dim, self.out_dim, bias=False)
            self.ds_scale = nn.Parameter(torch.zeros(self.out_dim))
            nn.init.normal_(self.ds_proj.weight, mean=0.0, std=0.02 / math.sqrt(self.visual_deepstack_dim))
        else:
            self.ds_norm = None
            self.ds_proj = None
            self.ds_scale = None

        # Wake up SwiGLU residual blocks faster while preserving step-0 Procrustes alignment
        with torch.no_grad():
            for blk in self.blocks:
                blk.res_scale.fill_(0.05)

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_mask: torch.Tensor | None = None,
        apply_sink: bool | None = None,
        return_parts: bool = False,
        visual_deepstack: torch.Tensor | None = None,
        visual_slice: tuple[int, int] | None = None,
        visual_items: list[tuple[tuple[int, int], torch.Tensor]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        squeeze = False
        if x.ndim == 2:
            squeeze = True
            x = x.unsqueeze(0).unsqueeze(2).expand(1, x.shape[0], self.num_layers, x.shape[1])
        elif x.ndim == 3:
            if x.shape[-2] == self.num_layers and x.shape[-1] == self.hc_dim:
                squeeze = True
                x = x.unsqueeze(0)
            else:
                x = x.unsqueeze(2).expand(x.shape[0], x.shape[1], self.num_layers, x.shape[2])

        B, L, N_L, D = x.shape
        if N_L != self.num_layers or D != self.hc_dim:
            raise ValueError(f"Expected (*, *, {self.num_layers}, {self.hc_dim}), got {tuple(x.shape)}")

        alpha = torch.softmax(self.layer_logits, dim=0).to(x.dtype)
        agg = x.new_zeros((B, L, self.hc_dim))
        layer_outs: list[torch.Tensor] = []

        for li in range(self.num_layers):
            streams = x[:, :, li, :].unflatten(-1, (self.hc_count, self.stream_dim))
            normed_streams = [self.stream_norms[li][s](streams[:, :, s, :]) for s in range(self.hc_count)]
            h_l = torch.cat(normed_streams, dim=-1)  # [B, L, 8192]
            agg = agg + alpha[li] * h_l
            layer_outs.append(self.per_layer_projs[li](h_l))  # [B, L, per_layer_dim]

        gated = self._mix_streams(agg)
        h_base = self.in_proj(gated)
        h_md = self.concat_proj(self.concat_norm(torch.cat(layer_outs, dim=-1)))
        h = h_base + h_md * self.concat_scale.to(h_md.dtype)
        if self.use_visual_deepstack and self.ds_proj is not None:
            ds_pairs: list[tuple[tuple[int, int], torch.Tensor]] = list(visual_items) if visual_items else []
            if visual_deepstack is not None and visual_slice is not None and visual_slice[1] > visual_slice[0]:
                ds_pairs.append((visual_slice, visual_deepstack))
            if ds_pairs:
                h = h.clone()
                for (s0, s1), ds_raw in ds_pairs:
                    if int(s1) <= int(s0):
                        continue
                    ds = ds_raw.to(device=h.device, dtype=h.dtype)
                    if ds.ndim == 3 and ds.shape[-2] * ds.shape[-1] == self.visual_deepstack_dim:
                        ds = ds.reshape(ds.shape[0], self.visual_deepstack_dim).unsqueeze(0)
                    elif ds.ndim == 2:
                        ds = ds.unsqueeze(0)
                    elif ds.ndim == 4:
                        ds = ds.reshape(ds.shape[0], ds.shape[1], self.visual_deepstack_dim)
                    ds_delta = self.ds_proj(self.ds_norm(ds)) * self.ds_scale.to(h.dtype)
                    h[:, int(s0) : int(s1), :] = h[:, int(s0) : int(s1), :] + ds_delta
        for blk in self.blocks:
            h = blk(h)

        prompt_out = h * self.out_gain.to(h.dtype) + self.out_shift.to(h.dtype)
        prompt_out = self._apply_token0_sink(prompt_out, apply_sink=apply_sink)

        slots: torch.Tensor | None = None
        if self.subtext_head is not None:
            slots = self.subtext_head(agg, kv_mask=kv_mask)

        if return_parts:
            if squeeze:
                return prompt_out.squeeze(0), (slots.squeeze(0) if slots is not None else None)
            return prompt_out, slots

        full_out = torch.cat([prompt_out, slots], dim=1) if slots is not None else prompt_out
        return full_out.squeeze(0) if squeeze else full_out


class QFormerNegBridge(_Token0SinkMixin):
    """Negative Control: Fixed-length 64-query Q-Former Resampler (`TRACE-Edit` `arXiv:2605.20795`).

    Compresses arbitrary-length Qwen4 sequences into `K=64` fixed learned queries
    via cross-attention + self-attention, demonstrating effective-rank collapse
    vs variable-length `HyperStreamJourneyBridge` in Paper Table 4!
    """

    def __init__(
        self,
        in_dim: int = 8192,
        out_dim: int = 5120,
        num_queries: int = 64,
        d_model: int = 1024,
        num_heads: int = 16,
        num_layers: int = 2,
        use_token0_sink: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_queries = int(num_queries)
        self.head = _SubtextSlotHead(
            num_slots=num_queries,
            kv_dim=in_dim,
            slot_dim=d_model,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
        )
        self._init_sink_buffers(out_dim, use_token0_sink=use_token0_sink)

    def forward(
        self,
        x: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
        apply_sink: bool | None = None,
    ) -> torch.Tensor:
        x, squeeze = _collapse_or_select_input(x, self.in_dim)
        out = self.head(x, kv_mask=kv_mask)
        out = self._apply_token0_sink(out, apply_sink=apply_sink)
        return out.squeeze(0) if squeeze else out


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def build_bridge(name: str, **kwargs: Any) -> nn.Module:
    """Factory for all 5 Table-4 bridge architectures."""
    key = name.strip().lower()
    if key == "procrustes":
        return ProcrustesBridge(**kwargs)
    if key == "ridge_spread":
        return RidgeSpreadBridge(**kwargs)
    if key == "collapsed_mlp":
        return CollapsedMLPBridge(**kwargs)
    if key == "hyperstream_journey":
        return HyperStreamJourneyBridge(**kwargs)
    if key == "hyperstream_multidepth":
        return HyperStreamMultiDepthBridge(**kwargs)
    if key == "qformer_neg":
        return QFormerNegBridge(**kwargs)
    raise ValueError(
        f"Unknown bridge '{name}'. Expected one of: "
        "procrustes, ridge_spread, collapsed_mlp, hyperstream_journey, hyperstream_multidepth, qformer_neg."
    )
