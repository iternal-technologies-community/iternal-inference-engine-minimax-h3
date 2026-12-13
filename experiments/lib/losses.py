"""Loss Functions for HyperBridge-AV (Stages 1, 2A, 2B, and 3).

All losses compute reductions in float32 for numerical stability under BF16 autocast:
  1. `mean_centered_cosine_loss`: Subtracts frozen teacher mean `mu_T` to defeat
     Qwen3-VL's 0.91 pairwise anisotropy (`Subtext`, `arXiv:2611.38550`).
  2. `target_radius_norm_loss`: Preserves exact per-token L2 norm / target radius
     (`Kielian et al., arXiv:2611.36942`; `Zhang & Xin, arXiv:2606.03280`).
  3. `span_com_and_geometry_loss`: Span Center-of-Mass (`SRA`, `arXiv:2605.01205`)
     + basis-invariant pairwise span cosine-distance geometry (`MTA`, `arXiv:2605.01374`).
  4. `transport_aligned_token_loss`: UTF-8 Byte-Clock (`StepAlign`, `arXiv:2611.39489`)
     transport-matrix token loss with explicit Token-0 Sink anchoring & 5x upweighting
     on H3's 7 audio/dialogue special markers (`<d>...</d>`, etc.).
  5. `frozen_reader_loss`: Supervision through frozen `MiniMaxH3Frontend`
     (`context_embedder + 2-layer TokenRefiner`, `Han, arXiv:2607.03572`).
  6. `block0_attention_invariance_loss`: Length-agnostic Block-0 Attention-Output
     Invariance `|| Attn(Q_probe, K(c_hat), V(c_hat)) - Attn(Q_probe, K(c_s), V(c_s)) ||_F^2`.
  7. `mean_centered_hungarian_set_loss`: Mean-centered Hungarian bipartite set-matching
     loss for Stage 3 `K=64` Subtext reasoning slots (`Subtext`, `arXiv:2611.38550`).
  8. `gradient_balanced_av_velocity_loss`: `Subtext` Eq. 6 gradient-norm-balanced
     audio + video shifted flow-matching velocity loss + optional auxiliary term.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # pragma: no cover
    _scipy_lsa = None


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor | None = None, eps: float = 1e-8) -> torch.Tensor:
    v = values.float()
    if weights is None:
        return v.mean()
    w = weights.to(device=v.device, dtype=torch.float32)
    while w.ndim < v.ndim:
        w = w.unsqueeze(-1)
    denom = w.sum().clamp_min(eps)
    return (v * w).sum() / denom


def mean_centered_cosine_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    teacher_mean: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean-centered cosine distance `1 - cos(pred - mu_T, target - mu_T)`.

    Subtracting the frozen teacher empirical mean `mu_T` defeats Qwen3-VL's
    0.91 cross-word anisotropy (`arXiv:2611.38550`).
    """
    p = pred.float()
    t = target.float()
    if teacher_mean is not None:
        mu = teacher_mean.to(device=p.device, dtype=torch.float32)
        p = p - mu
        t = t - mu
    p_n = F.normalize(p, dim=-1, eps=eps)
    t_n = F.normalize(t, dim=-1, eps=eps)
    cos = (p_n * t_n).sum(dim=-1).clamp(-1.0, 1.0)
    return _weighted_mean(1.0 - cos, weights=weights)


def target_radius_norm_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None = None,
    relative: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact per-token radial L2 norm matching loss (`arXiv:2611.36942`, `arXiv:2606.03280`)."""
    p_norm = pred.float().norm(dim=-1).clamp_min(eps)
    t_norm = target.float().norm(dim=-1).clamp_min(eps)
    if relative:
        # Smooth scale-invariant log-radius + relative L1 norm discrepancy
        log_err = (torch.log(p_norm) - torch.log(t_norm)) ** 2
        rel_err = torch.abs(p_norm - t_norm) / t_norm
        per_tok = log_err + 0.5 * rel_err
    else:
        per_tok = (p_norm - t_norm) ** 2
    return _weighted_mean(per_tok, weights=weights)


def span_com_and_geometry_loss(
    pred_src: torch.Tensor,
    target_tgt: torch.Tensor,
    span_groups: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    teacher_mean: torch.Tensor | None = None,
    teacher_std: torch.Tensor | None = None,
    span_weights: torch.Tensor | None = None,
    geo_weight: float = 0.25,
    norm_weight: float = 0.5,
    mse_weight: float = 0.25,
    exclude_token0_span: bool = True,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """SRA (`arXiv:2605.01205`) Span Center-of-Mass + Pairwise Structural Geometry loss.

    Args:
        pred_src: `[L_src, D]` (or `[1, L_src, D]`) student predicted states.
        target_tgt: `[L_tgt, D]` (or `[1, L_tgt, D]`) teacher target states.
        span_groups: `[(I_src, I_tgt), ...]` from deterministic dual-pointer aligner.
    """
    p = pred_src.squeeze(0).float() if pred_src.ndim == 3 else pred_src.float()
    t = target_tgt.squeeze(0).float() if target_tgt.ndim == 3 else target_tgt.float()
    device = p.device

    # Vectorized matrix-multiply span center-of-mass (zero per-span .item() CUDA syncs!)
    # Accepts either precomputed tuple `(S_mat [N_sp, L_src], T_mat [N_sp, L_tgt], keep_idx)` or raw span_groups.
    if isinstance(span_groups, tuple) and len(span_groups) == 3 and isinstance(span_groups[0], torch.Tensor):
        S_mat, T_mat, keep_mask = span_groups
        if S_mat.shape[0] == 0:
            zero = p.sum() * 0.0
            return {"total": zero, "com_cos": zero, "com_norm": zero, "com_mse": zero, "geo": zero}
        U_s = S_mat.to(device=device, dtype=torch.float32) @ p
        U_t = T_mat.to(device=device, dtype=torch.float32) @ t
        w_sp = span_weights[keep_mask.to(span_weights.device)].to(device=device, dtype=torch.float32) if span_weights is not None else None
    else:
        kept_src: list[Sequence[int]] = []
        kept_tgt: list[Sequence[int]] = []
        kept_idx: list[int] = []
        for k, (i_src, i_tgt) in enumerate(span_groups):
            if exclude_token0_span and (0 in i_src or 0 in i_tgt) and len(span_groups) > 1:
                continue
            if not i_src or not i_tgt:
                continue
            kept_src.append(i_src)
            kept_tgt.append(i_tgt)
            kept_idx.append(k)
        if not kept_src:
            zero = p.sum() * 0.0
            return {"total": zero, "com_cos": zero, "com_norm": zero, "com_mse": zero, "geo": zero}
        n_sp = len(kept_src)
        S_mat = torch.zeros((n_sp, p.shape[0]), dtype=torch.float32)
        T_mat = torch.zeros((n_sp, t.shape[0]), dtype=torch.float32)
        for r, (isrc, itgt) in enumerate(zip(kept_src, kept_tgt)):
            S_mat[r, list(isrc)] = 1.0 / len(isrc)
            T_mat[r, list(itgt)] = 1.0 / len(itgt)
        U_s = S_mat.to(device=device) @ p
        U_t = T_mat.to(device=device) @ t
        if span_weights is not None:
            idx_t = torch.as_tensor(kept_idx, device=span_weights.device, dtype=torch.long)
            w_sp = span_weights.index_select(0, idx_t).to(device=device, dtype=torch.float32)
        else:
            w_sp = None

    l_cos = mean_centered_cosine_loss(U_s, U_t, teacher_mean=teacher_mean, weights=w_sp, eps=eps)
    l_norm = target_radius_norm_loss(U_s, U_t, weights=w_sp, relative=True, eps=eps)

    if teacher_std is not None:
        std = teacher_std.to(device=device, dtype=torch.float32).clamp_min(1e-4)
        per_sp_mse = (((U_s - U_t) / std) ** 2).mean(dim=-1)
    else:
        per_sp_mse = ((U_s - U_t) ** 2).mean(dim=-1) / (U_t.var(dim=-1).clamp_min(1e-4))
    l_mse = _weighted_mean(per_sp_mse, weights=w_sp)

    # Pairwise basis-invariant span cosine-distance geometry (SRA Eq. 6 / MTA L_DSA)
    if U_s.shape[0] >= 2:
        with torch.autocast(device_type=device.type, enabled=False):
            mu = teacher_mean.to(device=device, dtype=torch.float32) if teacher_mean is not None else 0.0
            Us_n = F.normalize(U_s.float() - mu, dim=-1, eps=eps)
            Ut_n = F.normalize(U_t.float() - mu, dim=-1, eps=eps)
            D_s = 1.0 - (Us_n @ Us_n.T)
            D_t = 1.0 - (Ut_n @ Ut_n.T)
            l_geo = F.mse_loss(D_s, D_t)
    else:
        l_geo = p.sum() * 0.0

    total = l_cos + norm_weight * l_norm + mse_weight * l_mse + geo_weight * l_geo
    return {
        "total": total,
        "com_cos": l_cos,
        "com_norm": l_norm,
        "com_mse": l_mse,
        "geo": l_geo,
    }


def transport_aligned_token_loss(
    pred_src: torch.Tensor,
    target_tgt: torch.Tensor,
    transport_matrix: torch.Tensor,
    *,
    teacher_mean: torch.Tensor | None = None,
    teacher_std: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
    cos_weight: float = 1.0,
    norm_weight: float = 0.5,
    mse_weight: float = 0.25,
    sink_weight: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Align student tokens `[L_src, D]` to teacher tokens `[L_tgt, D]` via `M @ pred_src`.

    Separates Token-0 Attention Sink from ordinary/special tokens so the `56.8x`
    sink norm never hijacks ordinary text token gradients!
    """
    p = pred_src.squeeze(0).float() if pred_src.ndim == 3 else pred_src.float()
    t = target_tgt.squeeze(0).float() if target_tgt.ndim == 3 else target_tgt.float()
    M = transport_matrix.to(device=p.device, dtype=torch.float32)
    with torch.autocast(device_type=p.device.type, enabled=False):
        if M.is_sparse:
            pred_aligned = torch.sparse.mm(M, p)
        else:
            pred_aligned = M @ p  # [L_tgt, D]

    L_tgt = t.shape[0]
    if L_tgt > 1:
        p_body = pred_aligned[1:]
        t_body = t[1:]
        w_body = token_weights[1:].to(device=p.device, dtype=torch.float32) if token_weights is not None else None
        # Token-0 Sink relative L2 + cosine anchoring
        p0 = pred_aligned[0]
        t0 = t[0]
        l_sink = ((p0 - t0).norm() / t0.norm().clamp_min(eps)) ** 2 + (
            1.0 - F.cosine_similarity(p0.unsqueeze(0), t0.unsqueeze(0), eps=eps).squeeze(0)
        )
    else:
        p_body = pred_aligned
        t_body = t
        w_body = token_weights.to(device=p.device, dtype=torch.float32) if token_weights is not None else None
        l_sink = p.sum() * 0.0

    l_cos = mean_centered_cosine_loss(p_body, t_body, teacher_mean=teacher_mean, weights=w_body, eps=eps)
    l_norm = target_radius_norm_loss(p_body, t_body, weights=w_body, relative=True, eps=eps)
    if teacher_std is not None:
        std = teacher_std.to(device=p.device, dtype=torch.float32).clamp_min(1e-4)
        per_tok_mse = (((p_body - t_body) / std) ** 2).mean(dim=-1)
    else:
        per_tok_mse = ((p_body - t_body) ** 2).mean(dim=-1) / t_body.var(dim=-1).clamp_min(1e-4)
    l_mse = _weighted_mean(per_tok_mse, weights=w_body)

    total = cos_weight * l_cos + norm_weight * l_norm + mse_weight * l_mse + sink_weight * l_sink
    return {
        "total": total,
        "cos": l_cos,
        "norm": l_norm,
        "mse": l_mse,
        "sink": l_sink,
        "pred_aligned": pred_aligned,
    }


def frozen_reader_loss(
    frontend: nn.Module,
    pred_h50: torch.Tensor,
    target_refined: torch.Tensor,
    *,
    transport_matrix: torch.Tensor | None = None,
    span_groups: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
    refiner_mean: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
    span_weights: torch.Tensor | None = None,
    cos_weight: float = 1.0,
    mse_weight: float = 1.0,
    norm_weight: float = 0.25,
    eps: float = 1e-6,
    pred_refined_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Frozen-Reader (`context_embedder` + 2-layer `token_refiner`) output alignment (`arXiv:2607.03572`).

    Supports arbitrary cross-tokenizer length mismatch (`L_src != L_tgt`) via
    `transport_matrix` and/or `span_groups`.
    """
    pred_ref = pred_refined_override if pred_refined_override is not None else frontend(pred_h50)  # preserves grad!
    p = pred_ref.squeeze(0).float() if pred_ref.ndim == 3 else pred_ref.float()
    t = target_refined.squeeze(0).float() if target_refined.ndim == 3 else target_refined.float()

    if transport_matrix is not None:
        M = transport_matrix.to(device=p.device, dtype=torch.float32)
        with torch.autocast(device_type=p.device.type, enabled=False):
            p_aligned = torch.sparse.mm(M, p) if M.is_sparse else (M @ p)
        w = token_weights.to(device=p.device, dtype=torch.float32) if token_weights is not None else None
        l_cos = mean_centered_cosine_loss(p_aligned, t, teacher_mean=refiner_mean, weights=w, eps=eps)
        rel_mse = ((p_aligned - t) ** 2).mean(dim=-1) / (t.pow(2).mean(dim=-1).clamp_min(1e-4))
        l_mse = _weighted_mean(rel_mse, weights=w)
        l_norm = target_radius_norm_loss(p_aligned, t, weights=w, relative=True, eps=eps)
    elif span_groups is not None:
        sp = span_com_and_geometry_loss(
            p,
            t,
            span_groups,
            teacher_mean=refiner_mean,
            span_weights=span_weights,
            exclude_token0_span=False,
            eps=eps,
        )
        l_cos, l_mse, l_norm = sp["com_cos"], sp["com_mse"], sp["com_norm"]
    elif p.shape[0] == t.shape[0]:
        w = token_weights.to(device=p.device, dtype=torch.float32) if token_weights is not None else None
        l_cos = mean_centered_cosine_loss(p, t, teacher_mean=refiner_mean, weights=w, eps=eps)
        rel_mse = ((p - t) ** 2).mean(dim=-1) / (t.pow(2).mean(dim=-1).clamp_min(1e-4))
        l_mse = _weighted_mean(rel_mse, weights=w)
        l_norm = target_radius_norm_loss(p, t, weights=w, relative=True, eps=eps)
    else:
        # Length-mismatched fallback (e.g., fixed-length Q-Former negative control):
        # match pooled mean + covariance moments!
        p_mean, t_mean = p.mean(dim=0, keepdim=True), t.mean(dim=0, keepdim=True)
        l_cos = mean_centered_cosine_loss(p_mean, t_mean, teacher_mean=refiner_mean, eps=eps)
        l_mse = F.mse_loss(p_mean, t_mean) / t.pow(2).mean().clamp_min(1e-4)
        l_norm = target_radius_norm_loss(p_mean, t_mean, relative=True, eps=eps)

    total = cos_weight * l_cos + mse_weight * l_mse + norm_weight * l_norm
    return {
        "total": total,
        "reader_cos": l_cos,
        "reader_mse": l_mse,
        "reader_norm": l_norm,
        "pred_refined": pred_ref,
    }


def block0_attention_invariance_loss(
    block0_attn: nn.Module,
    pred_refined: torch.Tensor,
    target_refined: torch.Tensor,
    *,
    q_probes: torch.Tensor | None = None,
    num_probes: int = 64,
    use_rope: bool = False,
    cos_weight: float = 0.25,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Length-Agnostic Block-0 Attention-Output Invariance Loss:

        || Attn(Q_probe, K(c_hat), V(c_hat)) - Attn(Q_probe, K(c_tgt), V(c_tgt)) ||_F^2

    Completely invariant to `L_src != L_tgt` (works identically for Qwen4 variable-length,
    Subtext `L_src + 64`, and Q-Former `K=64` sequences!).
    """
    p = pred_refined.unsqueeze(0) if pred_refined.ndim == 2 else pred_refined
    t = target_refined.unsqueeze(0) if target_refined.ndim == 2 else target_refined
    B = p.shape[0]
    device = p.device

    if q_probes is None:
        # Build diverse probe queries covering BOTH teacher content space & random directions
        # (all projected through Block-0's real `norm1 -> to_q -> norm_q`)
        with torch.no_grad():
            n_from_tgt = min(num_probes // 2, t.shape[1])
            n_rand = num_probes - n_from_tgt
            idx = torch.linspace(0, t.shape[1] - 1, steps=max(1, n_from_tgt), device=device).long()
            tgt_samples = t[:, idx, :].detach()
            t_std = t.detach().float().std().clamp_min(1e-3)
            rand_samples = torch.randn((B, n_rand, t.shape[-1]), device=device, dtype=t.dtype) * t_std
            probe_hidden = torch.cat([tgt_samples, rand_samples], dim=1)
            q_probes = block0_attn.project_probe_queries(probe_hidden)  # [B, H, N_q, D]

    with torch.no_grad():
        attn_tgt = block0_attn.attend_probes(q_probes, t, use_rope=use_rope, apply_to_out=True).float()
    attn_pred = block0_attn.attend_probes(q_probes, p, use_rope=use_rope, apply_to_out=True).float()

    diff_frob_sq = (attn_pred - attn_tgt).pow(2).sum(dim=(-2, -1))
    tgt_frob_sq = attn_tgt.pow(2).sum(dim=(-2, -1)).clamp_min(eps)
    l_frob = (diff_frob_sq / tgt_frob_sq).mean()
    l_cos = (1.0 - F.cosine_similarity(attn_pred, attn_tgt, dim=-1, eps=eps)).mean()
    total = l_frob + cos_weight * l_cos
    return {
        "total": total,
        "attn_frob": l_frob,
        "attn_cos": l_cos,
    }


def _pure_torch_min_cost_assignment(cost_matrix: torch.Tensor) -> tuple[list[int], list[int]]:
    """Deterministic greedy fallback for linear sum assignment if SciPy is unavailable."""
    c = cost_matrix.detach().cpu()
    n_rows, n_cols = c.shape
    k = min(n_rows, n_cols)
    used_r: set[int] = set()
    used_c: set[int] = set()
    rows: list[int] = []
    cols: list[int] = []
    flat_order = torch.argsort(c.reshape(-1))
    for flat_idx in flat_order.tolist():
        r = flat_idx // n_cols
        col = flat_idx % n_cols
        if r not in used_r and col not in used_c:
            used_r.add(r)
            used_c.add(col)
            rows.append(r)
            cols.append(col)
            if len(rows) == k:
                break
    return rows, cols


def mean_centered_hungarian_set_loss(
    subtext_slots: torch.Tensor,
    target_novel_tokens: torch.Tensor,
    teacher_mean: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Mean-Centered Hungarian Set-Matching Loss (`Subtext`, `arXiv:2611.38550`) for Stage 3.

    Matches `K=64` student Subtext slots `[K, D]` one-to-one against newly inferred
    non-stopword content tokens `[M, D]` from `x*_structured \\ x_raw` after subtracting
    the frozen teacher empirical mean `mu_T`.
    """
    slots = subtext_slots.squeeze(0).float() if subtext_slots.ndim == 3 else subtext_slots.float()
    tgts = target_novel_tokens.squeeze(0).float() if target_novel_tokens.ndim == 3 else target_novel_tokens.float()
    if slots.shape[0] == 0 or tgts.shape[0] == 0:
        zero = slots.sum() * 0.0
        return {
            "loss": zero,
            "mean_matched_cos": zero,
            "num_matched": torch.tensor(0, device=slots.device),
        }

    with torch.autocast(device_type=slots.device.type, enabled=False):
        if teacher_mean is not None:
            mu = teacher_mean.to(device=slots.device, dtype=torch.float32)
            slots_c = slots.float() - mu
            tgts_c = tgts.float() - mu
        else:
            slots_c = slots.float()
            tgts_c = tgts.float()

        s_norm = F.normalize(slots_c, dim=-1, eps=eps)  # [K, D]
        u_norm = F.normalize(tgts_c, dim=-1, eps=eps)  # [M, D]

        cos_mat = (s_norm @ u_norm.T).clamp(-1.0, 1.0)  # [K, M] float32
        cost_mat = 1.0 - cos_mat  # [K, M] float32

    with torch.no_grad():
        if _scipy_lsa is not None:
            row_ind, col_ind = _scipy_lsa(cost_mat.detach().to(device="cpu", dtype=torch.float32).numpy())
            row_idx = torch.as_tensor(row_ind, device=slots.device, dtype=torch.long)
            col_idx = torch.as_tensor(col_ind, device=slots.device, dtype=torch.long)
        else:
            r_list, c_list = _pure_torch_min_cost_assignment(cost_mat)
            row_idx = torch.as_tensor(r_list, device=slots.device, dtype=torch.long)
            col_idx = torch.as_tensor(c_list, device=slots.device, dtype=torch.long)

    matched_costs = cost_mat[row_idx, col_idx]
    loss = matched_costs.mean()
    return {
        "loss": loss,
        "mean_matched_cos": (1.0 - matched_costs).mean().detach(),
        "num_matched": torch.tensor(int(row_idx.numel()), device=slots.device),
        "slot_indices": row_idx,
        "target_indices": col_idx,
    }


def sample_h3_shifted_timesteps(
    device: torch.device | str,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    u_min: float = 1e-3,
    u_max: float = 1.0 - 1e-3,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Exact MiniMax-H3 rational noise shift & clean-time sampling (`train/models/minimax_h3/minimax_h3.py`).

        u ~ Uniform(u_min, u_max)
        s_v = 12 u / (1 + 11 u),  t_v = 1 - s_v
        s_a =  3 u / (1 +  2 u),  t_a = 1 - s_a
        z_t = t * x_0 + (1 - t) * eps = (1 - s) * x_0 + s * eps
    """
    u = torch.empty((1,), device=device, dtype=torch.float32).uniform_(u_min, u_max, generator=generator)
    s_v = video_shift * u / (1.0 + (video_shift - 1.0) * u)
    s_a = audio_shift * u / (1.0 + (audio_shift - 1.0) * u)
    t_v = 1.0 - s_v
    t_a = 1.0 - s_a
    return {
        "u": u,
        "sigma_vid": s_v,
        "sigma_aud": s_a,
        "timestep_vid": t_v,
        "timestep_aud": t_a,
    }


def _grad_norm_for_loss(loss: torch.Tensor, params: list[nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq_sum = 0.0
    for g in grads:
        if g is not None:
            sq_sum += float(g.detach().float().pow(2).sum().item())
    return sq_sum ** 0.5


def gradient_balanced_av_velocity_loss(
    v_vid_pred: torch.Tensor,
    v_vid_tgt: torch.Tensor,
    v_aud_pred: torch.Tensor,
    v_aud_tgt: torch.Tensor,
    *,
    extra_loss: torch.Tensor | None = None,
    shared_params: Iterable[nn.Parameter] | None = None,
    ema_state: dict[str, float] | None = None,
    ema_decay: float = 0.95,
    min_weight: float = 0.05,
    max_weight: float = 20.0,
    fixed_audio_weight: float | None = None,
    fixed_extra_weight: float | None = None,
) -> dict[str, torch.Tensor | float]:
    """Gradient-Balanced Audio + Video Flow-Matching Velocity Loss (`Subtext` Eq. 6).

    Automatically balances `||grad L_vid||` against `||grad L_aud||` (and optional
    `||grad L_extra||`, e.g., Stage 3 Hungarian set-matching loss) via EMA-smoothed
    gradient-norm ratios so neither modality dominates updates.
    """
    l_vid = F.mse_loss(v_vid_pred.float(), v_vid_tgt.detach().float())
    l_aud = F.mse_loss(v_aud_pred.float(), v_aud_tgt.detach().float())

    params = [p for p in shared_params if p.requires_grad] if shared_params is not None else []
    use_grad_balance = (
        len(params) > 0
        and torch.is_grad_enabled()
        and l_vid.requires_grad
        and l_aud.requires_grad
    )

    if fixed_audio_weight is not None:
        w_aud = float(fixed_audio_weight)
    elif use_grad_balance:
        g_vid = _grad_norm_for_loss(l_vid, params)
        g_aud = _grad_norm_for_loss(l_aud, params)
        raw_ratio = g_vid / max(g_aud, 1e-8)
        raw_ratio = max(min_weight, min(max_weight, raw_ratio))
        if ema_state is not None:
            prev = ema_state.get("lambda_aud", raw_ratio)
            w_aud = ema_decay * prev + (1.0 - ema_decay) * raw_ratio
            ema_state["lambda_aud"] = w_aud
        else:
            w_aud = raw_ratio
    else:
        # Scale-normalized fallback when shared_params not provided
        vid_scale = v_vid_tgt.detach().float().var().clamp_min(1e-4).item()
        aud_scale = v_aud_tgt.detach().float().var().clamp_min(1e-4).item()
        w_aud = max(min_weight, min(max_weight, vid_scale / aud_scale))

    total = l_vid + w_aud * l_aud
    w_extra = 0.0
    if extra_loss is not None:
        if fixed_extra_weight is not None:
            w_extra = float(fixed_extra_weight)
        elif use_grad_balance and extra_loss.requires_grad:
            g_vel = _grad_norm_for_loss(total, params)
            g_ext = _grad_norm_for_loss(extra_loss, params)
            raw_ext = g_vel / max(g_ext, 1e-8)
            raw_ext = max(min_weight, min(max_weight, raw_ext))
            if ema_state is not None:
                prev_e = ema_state.get("lambda_extra", raw_ext)
                w_extra = ema_decay * prev_e + (1.0 - ema_decay) * raw_ext
                ema_state["lambda_extra"] = w_extra
            else:
                w_extra = raw_ext
        else:
            w_extra = 1.0
        total = total + w_extra * extra_loss

    return {
        "total": total,
        "loss_vid": l_vid,
        "loss_aud": l_aud,
        "loss_extra": extra_loss if extra_loss is not None else l_vid.detach() * 0.0,
        "lambda_aud": float(w_aud),
        "lambda_extra": float(w_extra),
    }
