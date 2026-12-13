#!/usr/bin/env python3
"""03_train_stage1_bridge.py — Zero-DiT-VRAM Stage 1 Bridge Trainer & Table-4 Ablation Runner.

Runs cleanly in <12 GiB GPU/RAM (even concurrently with live `qwen4-35b-a3b.service`!)
using cached teacher/student representations + standalone 1.487 GiB `MiniMaxH3Frontend`
+ standalone ~300 MiB `MiniMaxH3Block0Attn`.

Supports:
  - All 5 Paper Table-4 bridge architectures:
      `procrustes`, `ridge_spread`, `collapsed_mlp`, `hyperstream_journey` (HERO), `qformer_neg`
  - Closed-form Procrustes warm-start for `hyperstream_journey`
  - Full Hero loss & clean ablations:
      `full_hero`, `raw_mse_only`, `mean_centered_only`, `plus_frozen_reader`,
      `no_token0_sink`, `no_special_upweight`
  - Automated `--run-ablations` runner producing `ablation_table4.json` + Markdown table
  - Cosine LR schedule with warmup, BF16 autocast, JSONL + optional TensorBoard logging
  - `--synthetic` mode for <500 MiB end-to-end smoke testing!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import (
    CollapsedMLPBridge,
    HyperStreamJourneyBridge,
    ProcrustesBridge,
    QFormerNegBridge,
    RidgeSpreadBridge,
    build_bridge,
    count_trainable_parameters,
)
from lib.h3_frontend import (
    H3_DEFAULT_BLOCK0_ARTIFACT,
    H3_DEFAULT_FRONTEND_ARTIFACT,
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3Block0Attn,
    MiniMaxH3Frontend,
    MiniMaxH3FrontendConfig,
)
from lib.losses import (
    block0_attention_invariance_loss,
    frozen_reader_loss,
    mean_centered_cosine_loss,
    span_com_and_geometry_loss,
    target_radius_norm_loss,
    transport_aligned_token_loss,
)
from lib.token_alignment import (
    H3_DEFAULT_TOKENIZER_DIR,
    QWEN4_DEFAULT_TOKENIZER_DIR,
    align_prompt_tokens,
    load_h3_and_qwen4_tokenizers,
)


@dataclass
class Stage1Sample:
    """One paired prompt record (student multi-layer HC + teacher L50 & post-refiner + alignment)."""

    sample_id: str
    student_hc: torch.Tensor  # [L_src, N_L, hc_dim]
    student_collapsed: torch.Tensor  # [L_src, N_L, stream_dim]
    teacher_h50: torch.Tensor  # [L_tgt, out_dim]
    teacher_ref: torch.Tensor | None  # [L_tgt, ref_dim]
    transport_M: torch.Tensor  # [L_tgt, L_src]
    span_groups: Any  # precomputed (S_mat, T_mat, keep_mask) or list of (i_src, i_tgt)
    tgt_weights: torch.Tensor  # [L_tgt]
    span_weights: torch.Tensor  # [N_spans]
    tgt_is_special: torch.Tensor  # [L_tgt] bool


def _precompute_span_mats(
    span_groups: list[tuple[list[int], list[int]]],
    L_src: int,
    L_tgt: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kept_src, kept_tgt, kept_idx = [], [], []
    for k, (i_src, i_tgt) in enumerate(span_groups):
        if (0 in i_src or 0 in i_tgt) and len(span_groups) > 1:
            continue
        if not i_src or not i_tgt:
            continue
        kept_src.append(i_src)
        kept_tgt.append(i_tgt)
        kept_idx.append(k)
    n_sp = len(kept_src)
    S_mat = torch.zeros((n_sp, L_src), dtype=torch.float32)
    T_mat = torch.zeros((n_sp, L_tgt), dtype=torch.float32)
    for r, (isrc, itgt) in enumerate(zip(kept_src, kept_tgt)):
        S_mat[r, isrc] = 1.0 / len(isrc)
        T_mat[r, itgt] = 1.0 / len(itgt)
    keep_mask = torch.as_tensor(kept_idx, dtype=torch.long)
    return (S_mat, T_mat, keep_mask)


def _effective_rank_tokens(x: torch.Tensor) -> float:
    """Roy & Vetterli / TRACE-Edit effective rank over `[N, D]` tokens."""
    m = x.detach().float().cpu()
    if m.shape[0] < 2:
        return 1.0
    m = m - m.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(m)
    s = s[s > 1e-7]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(math.exp(-(p * torch.log(p)).sum().item()))


def _build_synthetic_stage1_data(
    num_train: int = 48,
    num_val: int = 12,
    num_layers: int = 8,
    stream_dim: int = 128,
    out_dim: int = 256,
    ref_dim: int = 256,
    seed: int = 42,
) -> tuple[
    list[Stage1Sample],
    list[Stage1Sample],
    dict[str, torch.Tensor],
    MiniMaxH3Frontend,
    MiniMaxH3Block0Attn,
]:
    """Create a realistic cross-tokenizer synthetic dataset + tiny H3 frontend & Block0."""
    g = torch.Generator().manual_seed(seed)
    hc_dim = 4 * stream_dim

    cfg = MiniMaxH3FrontendConfig(
        text_dim=out_dim,
        hidden_size=ref_dim,
        num_attention_heads=4,
        attention_head_dim=ref_dim // 4,
        ffn_dim=ref_dim * 2,
        num_refiner_layers=2,
        rope_freq_dim=8,
    )
    frontend = MiniMaxH3Frontend(cfg=cfg).eval()
    block0 = MiniMaxH3Block0Attn(cfg=cfg).eval()

    # Ground-truth structured projection from 4-stream HC -> teacher L50 (with anisotropy + Token-0 sink!)
    W_true = torch.randn((hc_dim, out_dim), generator=g) / math.sqrt(hc_dim)
    layer_w = torch.softmax(torch.linspace(-1.0, 1.5, num_layers), dim=0)
    mu_t = F.normalize(torch.randn(out_dim, generator=g), dim=0) * 180.0
    sink_vec = F.normalize(torch.randn(out_dim, generator=g), dim=0) * 2500.0

    all_samples: list[Stage1Sample] = []
    body_vecs = []
    ref_vecs = []

    for idx in range(num_train + num_val):
        L_src = int(torch.randint(10, 22, (1,), generator=g).item())
        L_tgt = max(8, L_src + int(torch.randint(-3, 4, (1,), generator=g).item()))

        # Monotonic smooth byte-overlap transport matrix [L_tgt, L_src]
        M = torch.zeros((L_tgt, L_src), dtype=torch.float32)
        spans: list[tuple[list[int], list[int]]] = []
        for j in range(L_tgt):
            pos = j * (L_src - 1) / max(1, L_tgt - 1)
            lo = int(math.floor(pos))
            hi = min(L_src - 1, lo + 1)
            frac = pos - lo
            if lo == hi:
                M[j, lo] = 1.0
                spans.append(([lo], [j]))
            else:
                M[j, lo] = 1.0 - frac
                M[j, hi] = frac
                spans.append(([lo, hi], [j]))

        # Build 4-stream HC states with layer progression
        base_hc = torch.randn((L_src, hc_dim), generator=g)
        layers_hc = []
        for li in range(num_layers):
            depth = (li + 1) / num_layers
            h_l = depth * base_hc + (1.0 - depth) * 0.35 * torch.randn((L_src, hc_dim), generator=g)
            layers_hc.append(h_l)
        student_hc = torch.stack(layers_hc, dim=1)  # [L_src, N_L, hc_dim]
        student_col = student_hc.unflatten(-1, (4, stream_dim)).mean(dim=-2)  # [L_src, N_L, stream_dim]

        # Teacher Layer-50 derived from aligned multi-layer HC + anisotropy + Token-0 Sink
        agg_hc = torch.einsum("lnd,n->ld", student_hc, layer_w)
        aligned_hc = M @ agg_hc  # [L_tgt, hc_dim]
        h50 = mu_t[None, :] + (aligned_hc @ W_true) * 45.0 + torch.randn((L_tgt, out_dim), generator=g) * 1.5
        h50[0] = sink_vec + torch.randn(out_dim, generator=g) * 0.5

        with torch.no_grad():
            ref = frontend(h50)

        is_special = torch.zeros(L_tgt, dtype=torch.bool)
        tgt_weights = torch.ones(L_tgt, dtype=torch.float32)
        if L_tgt > 4:
            is_special[2] = True
            is_special[L_tgt - 2] = True
            tgt_weights[is_special] = 5.0
        span_weights = torch.tensor(
            [5.0 if any(is_special[j].item() for j in it) else 1.0 for _, it in spans],
            dtype=torch.float32,
        )

        all_samples.append(
            Stage1Sample(
                sample_id=f"syn_{idx:04d}",
                student_hc=student_hc,
                student_collapsed=student_col,
                teacher_h50=h50,
                teacher_ref=ref,
                transport_M=M,
                span_groups=spans,
                tgt_weights=tgt_weights,
                span_weights=span_weights,
                tgt_is_special=is_special,
            )
        )
        body_vecs.append(h50[1:])
        ref_vecs.append(ref[1:])

    body_cat = torch.cat(body_vecs, dim=0)
    ref_cat = torch.cat(ref_vecs, dim=0)
    stats = {
        "h50_mean": body_cat.mean(dim=0),
        "h50_std": body_cat.std(dim=0).clamp_min(1e-4),
        "token0_sink": sink_vec,
        "ref_mean": ref_cat.mean(dim=0),
        "ref_std": ref_cat.std(dim=0).clamp_min(1e-4),
    }
    return all_samples[:num_train], all_samples[num_train:], stats, frontend, block0


class _ShardedFeatureStore:
    """LRU-cached streaming reader for sharded `.safetensors` teacher/student feature caches."""

    def __init__(self, root_dir: Path, max_open_shards: int = 4) -> None:
        self.root_dir = Path(root_dir)
        self.max_open = max_open_shards
        self._cache: dict[str, dict[str, torch.Tensor]] = {}
        self._order: list[str] = []

    def get(self, shard_rel: str, key: str) -> torch.Tensor:
        if shard_rel not in self._cache:
            if len(self._order) >= self.max_open:
                evict = self._order.pop(0)
                self._cache.pop(evict, None)
            data: dict[str, torch.Tensor] = {}
            with safe_open(str(self.root_dir / shard_rel), framework="pt", device="cpu") as f:
                for k in f.keys():
                    data[k] = f.get_tensor(k)
            self._cache[shard_rel] = data
            self._order.append(shard_rel)
        return self._cache[shard_rel][key]


def _load_real_stage1_dataset(
    teacher_dir: Path,
    student_dir: Path,
    h3_tok_dir: Path,
    q4_tok_dir: Path,
    *,
    max_samples: int | None = None,
    special_weight: float = 5.0,
) -> tuple[list[Stage1Sample], list[Stage1Sample], dict[str, torch.Tensor]]:
    """Load paired cached teacher (01_extract_h3_teacher) and student (Qwen4 HC) features."""
    t_manifest_path = teacher_dir / "manifest.jsonl"
    s_manifest_path = student_dir / "manifest.jsonl"
    t_rows = [json.loads(line) for line in t_manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    s_rows_by_id = {
        row["id"]: row
        for row in (json.loads(line) for line in s_manifest_path.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    h3_tok, q4_tok = load_h3_and_qwen4_tokenizers(h3_tok_dir, q4_tok_dir)
    t_store = _ShardedFeatureStore(teacher_dir)
    s_store = _ShardedFeatureStore(student_dir)

    stats: dict[str, torch.Tensor] = {}
    with safe_open(str(teacher_dir / "teacher_stats.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            stats[k] = f.get_tensor(k).float()

    train_samples: list[Stage1Sample] = []
    val_samples: list[Stage1Sample] = []

    count = 0
    for row in t_rows:
        rid = row["id"]
        if rid not in s_rows_by_id:
            continue
        srow = s_rows_by_id[rid]
        h50 = t_store.get(row["shard"], row["key_h50"])
        ref = t_store.get(row["shard"], row["key_ref"]) if row.get("key_ref") else None
        s_hc = s_store.get(srow["shard"], srow.get("key_hc", f"{rid}__hc"))
        # Derive collapsed 2,048-d on the fly during forward/eval to save ~7 GiB host RAM!
        s_col = torch.empty((0,), dtype=torch.bfloat16)

        aln = align_prompt_tokens(
            row["prompt_raw"],
            src_tokenizer=q4_tok,
            tgt_tokenizer=h3_tok,
            special_weight=special_weight,
            dialogue_weight=special_weight,
        )
        # Ensure exact alignment dimensions match cached tensor sequence lengths (handles rare 1-tok tokenizer edge diffs)
        L_src = int(s_hc.shape[0])
        L_tgt = int(h50.shape[0])
        M_raw = aln.transport_matrix
        if M_raw.shape[0] != L_tgt or M_raw.shape[1] != L_src:
            M = F.interpolate(
                M_raw.unsqueeze(0).unsqueeze(0).float(),
                size=(L_tgt, L_src),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
        else:
            M = M_raw.float()
        row_sums = M.sum(dim=-1, keepdim=True)
        empty_rows = row_sums.squeeze(-1) <= 1e-8
        if bool(empty_rows.any()):
            for r_i in torch.nonzero(empty_rows, as_tuple=False).flatten().tolist():
                c_i = min(L_src - 1, int(round(r_i * (L_src - 1) / max(1, L_tgt - 1))))
                M[r_i, c_i] = 1.0
            row_sums = M.sum(dim=-1, keepdim=True)
        M = M / row_sums.clamp_min(1e-8)

        tgt_w = aln.tgt_weights
        if tgt_w.shape[0] < L_tgt:
            tgt_w = torch.cat([tgt_w, torch.ones(L_tgt - tgt_w.shape[0], dtype=tgt_w.dtype)])
        else:
            tgt_w = tgt_w[:L_tgt]

        tgt_sp = aln.tgt_is_special
        if tgt_sp.shape[0] < L_tgt:
            tgt_sp = torch.cat([tgt_sp, torch.zeros(L_tgt - tgt_sp.shape[0], dtype=torch.bool)])
        else:
            tgt_sp = tgt_sp[:L_tgt]

        valid_spans = [
            ([i for i in isrc if i < L_src], [j for j in itgt if j < L_tgt])
            for isrc, itgt in aln.span_groups
        ]
        valid_spans = [(a, b) for a, b in valid_spans if a and b]
        sp_w = aln.span_weights
        if sp_w.shape[0] < len(valid_spans):
            sp_w = torch.cat([sp_w, torch.ones(len(valid_spans) - sp_w.shape[0], dtype=sp_w.dtype)])
        else:
            sp_w = sp_w[: len(valid_spans)]

        sample = Stage1Sample(
            sample_id=rid,
            student_hc=s_hc,
            student_collapsed=s_col,
            teacher_h50=h50,
            teacher_ref=ref,
            transport_M=M,
            span_groups=_precompute_span_mats(valid_spans, L_src, L_tgt),
            tgt_weights=tgt_w,
            span_weights=sp_w,
            tgt_is_special=tgt_sp,
        )
        if "eval" in row.get("split", "").lower() or "val" in row.get("split", "").lower():
            val_samples.append(sample)
        else:
            train_samples.append(sample)
        count += 1
        if max_samples is not None and count >= max_samples:
            break

    if not val_samples and len(train_samples) >= 5:
        n_val = max(1, len(train_samples) // 10)
        val_samples = train_samples[-n_val:]
        train_samples = train_samples[:-n_val]
    return train_samples, val_samples, stats


def _select_bridge_input(bridge_name: str, sample: Stage1Sample, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if bridge_name == "collapsed_mlp":
        if sample.student_collapsed.ndim == 3 and sample.student_collapsed.numel() > 0:
            return sample.student_collapsed.unsqueeze(0).to(device=device, dtype=dtype)
        hc = sample.student_hc.to(device=device, dtype=dtype)
        return hc.unflatten(-1, (4, hc.shape[-1] // 4)).mean(dim=-2).unsqueeze(0)
    if bridge_name in ("procrustes", "ridge_spread"):
        return sample.student_hc.mean(dim=1).unsqueeze(0).to(device=device, dtype=dtype)
    return sample.student_hc.unsqueeze(0).to(device=device, dtype=dtype)


def _gather_aligned_token_pairs(
    samples: list[Stage1Sample],
    bridge_name: str,
    max_tokens: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect token-aligned `(X_src_aligned, Y_tgt, weights)` excluding Token-0 for Procrustes/Ridge fit."""
    xs, ys, ws = [], [], []
    total = 0
    if bridge_name in ("hyperstream_journey", "hyperstream_multidepth"):
        # Align each layer independently: [L_tgt, N_L, hc_dim]
        for s in samples:
            M = s.transport_M
            X_aln = torch.einsum("ts,snd->tnd", M.float(), s.student_hc.float())
            Y = s.teacher_h50.float()
            W = s.tgt_weights.float()
            if Y.shape[0] > 1:
                X_aln, Y, W = X_aln[1:], Y[1:], W[1:]
            xs.append(X_aln); ys.append(Y); ws.append(W)
            total += int(Y.shape[0])
            if total >= max_tokens:
                break
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)
    for s in samples:
        M = s.transport_M  # [L_tgt, L_src]
        X_mean = s.student_hc.float().mean(dim=1)  # [L_src, hc_dim]
        X_aln = M.float() @ X_mean  # [L_tgt, hc_dim]
        Y = s.teacher_h50.float()
        W = s.tgt_weights.float()
        if Y.shape[0] > 1:
            X_aln, Y, W = X_aln[1:], Y[1:], W[1:]
        xs.append(X_aln)
        ys.append(Y)
        ws.append(W)
        total += int(Y.shape[0])
        if total >= max_tokens:
            break
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)


@torch.no_grad()
def evaluate_bridge(
    bridge: nn.Module,
    bridge_name: str,
    val_samples: list[Stage1Sample],
    stats: dict[str, torch.Tensor],
    frontend: MiniMaxH3Frontend | None,
    block0: MiniMaxH3Block0Attn | None,
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> dict[str, float]:
    """Comprehensive Stage-1 evaluation matching Paper Table 4 metrics."""
    bridge.eval()
    h50_mean = stats["h50_mean"].to(device)
    ref_mean = stats.get("ref_mean")
    if ref_mean is not None:
        ref_mean = ref_mean.to(device)

    raw_cos_list, ctr_cos_list, rad_err_list, sp_cos_list = [], [], [], []
    reader_cos_list, reader_mse_list, blk0_frob_list, blk0_cos_list = [], [], [], []
    pooled_preds: list[torch.Tensor] = []

    for s in val_samples:
        x_in = _select_bridge_input(bridge_name, s, device, autocast_dtype)
        y_h50 = s.teacher_h50.to(device=device, dtype=torch.float32)
        M = s.transport_M.to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
            pred = bridge(x_in).squeeze(0)  # [L_out, D]
        pred_f = pred.float()
        pooled_preds.append(pred_f[1:] if pred_f.shape[0] > 1 else pred_f)

        is_fixed_len = isinstance(bridge, QFormerNegBridge)
        if not is_fixed_len:
            p_aln = M @ pred_f
            p_body = p_aln[1:] if p_aln.shape[0] > 1 else p_aln
            t_body = y_h50[1:] if y_h50.shape[0] > 1 else y_h50
            raw_cos_list.append(float(F.cosine_similarity(p_body, t_body, dim=-1, eps=1e-6).mean().item()))
            ctr_cos_list.append(float(1.0 - mean_centered_cosine_loss(p_body, t_body, teacher_mean=h50_mean).item()))
            rad_err_list.append(float(target_radius_norm_loss(p_body, t_body, relative=True).item()))
            if bool(s.tgt_is_special.any()):
                sp_mask = s.tgt_is_special.to(device)
                sp_cos = 1.0 - mean_centered_cosine_loss(p_aln[sp_mask], y_h50[sp_mask], teacher_mean=h50_mean).item()
                sp_cos_list.append(float(sp_cos))
        else:
            # Fixed-length Q-Former negative control: compare sequence means
            p_m = pred_f.mean(dim=0, keepdim=True)
            t_m = y_h50[1:].mean(dim=0, keepdim=True) if y_h50.shape[0] > 1 else y_h50
            raw_cos_list.append(float(F.cosine_similarity(p_m, t_m, dim=-1, eps=1e-6).item()))
            ctr_cos_list.append(float(1.0 - mean_centered_cosine_loss(p_m, t_m, teacher_mean=h50_mean).item()))
            rad_err_list.append(float(target_radius_norm_loss(p_m, t_m, relative=True).item()))

        if frontend is not None:
            t_ref = s.teacher_ref.to(device=device) if s.teacher_ref is not None else frontend(y_h50)
            fr = frozen_reader_loss(
                frontend,
                pred,
                t_ref,
                transport_matrix=None if is_fixed_len else M,
                refiner_mean=ref_mean,
            )
            reader_cos_list.append(float(1.0 - fr["reader_cos"].item()))
            reader_mse_list.append(float(fr["reader_mse"].item()))
            if block0 is not None:
                b0 = block0_attention_invariance_loss(block0, fr["pred_refined"], t_ref, num_probes=32)
                blk0_frob_list.append(float(b0["attn_frob"].item()))
                blk0_cos_list.append(float(1.0 - b0["attn_cos"].item()))

    all_pred_cat = torch.cat(pooled_preds, dim=0)
    eff_rank = _effective_rank_tokens(all_pred_cat[:2048])

    def _avg(lst: list[float]) -> float:
        return float(sum(lst) / max(1, len(lst))) if lst else 0.0

    return {
        "val_raw_cos": _avg(raw_cos_list),
        "val_centered_cos": _avg(ctr_cos_list),
        "val_radius_err": _avg(rad_err_list),
        "val_special_centered_cos": _avg(sp_cos_list),
        "val_reader_centered_cos": _avg(reader_cos_list),
        "val_reader_rel_mse": _avg(reader_mse_list),
        "val_block0_attn_frob": _avg(blk0_frob_list),
        "val_block0_attn_cos": _avg(blk0_cos_list),
        "val_effective_rank": eff_rank,
    }


def train_single_run(
    *,
    bridge_name: str,
    loss_mode: str,
    train_samples: list[Stage1Sample],
    val_samples: list[Stage1Sample],
    stats: dict[str, torch.Tensor],
    frontend: MiniMaxH3Frontend | None,
    block0: MiniMaxH3Block0Attn | None,
    out_dir: Path,
    device: torch.device,
    epochs: int = 5,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    grad_accum: int = 4,
    ffn_dim: int = 2048,
    num_blocks: int = 4,
    seed: int = 42,
    use_procrustes_warm_start: bool = True,
) -> dict[str, Any]:
    """Train (or closed-form fit) one bridge + loss configuration and save checkpoint & metrics."""
    torch.manual_seed(seed)
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sample0 = train_samples[0]
    num_layers = int(sample0.student_hc.shape[1])
    hc_dim = int(sample0.student_hc.shape[2])
    stream_dim = int(sample0.student_collapsed.shape[2]) if sample0.student_collapsed.ndim == 3 else (hc_dim // 4)
    out_dim = int(sample0.teacher_h50.shape[1])

    use_token0_sink = loss_mode != "no_token0_sink"
    use_special_weights = loss_mode != "no_special_upweight"

    kwargs: dict[str, Any] = {"out_dim": out_dim, "use_token0_sink": use_token0_sink}
    if bridge_name in ("procrustes", "ridge_spread"):
        kwargs["in_dim"] = hc_dim
    elif bridge_name == "collapsed_mlp":
        kwargs.update(
            {"num_layers": num_layers, "in_dim": stream_dim, "num_blocks": num_blocks, "ffn_dim": min(ffn_dim, out_dim)}
        )
    elif bridge_name == "hyperstream_journey":
        kwargs.update(
            {
                "num_layers": num_layers,
                "hc_count": 4,
                "stream_dim": stream_dim,
                "num_blocks": num_blocks,
                "ffn_dim": min(ffn_dim, out_dim),
                "depth_residual_rank": min(128, hc_dim // 4),
            }
        )
    elif bridge_name == "hyperstream_multidepth":
        kwargs.update(
            {
                "num_layers": num_layers,
                "hc_count": 4,
                "stream_dim": stream_dim,
                "per_layer_dim": max(128, out_dim // num_layers),
                "num_blocks": num_blocks,
                "ffn_dim": min(ffn_dim, out_dim),
            }
        )
    elif bridge_name == "qformer_neg":
        kwargs.update({"in_dim": hc_dim, "num_queries": 64, "d_model": min(1024, out_dim), "num_heads": 4 if out_dim < 1024 else 16})

    bridge = build_bridge(bridge_name, **kwargs).to(device=device)
    if use_token0_sink and "token0_sink" in stats:
        bridge.set_token0_sink(stats["token0_sink"])

    # Closed-form bridges: exact fit with zero gradient steps!
    if isinstance(bridge, (ProcrustesBridge, RidgeSpreadBridge)):
        X_fit, Y_fit, W_fit = _gather_aligned_token_pairs(train_samples, bridge_name)
        fit_info = bridge.fit(
            X_fit,
            Y_fit,
            weights=W_fit if use_special_weights else None,
            token0_sink=stats["token0_sink"] if use_token0_sink else None,
        )
        metrics = evaluate_bridge(bridge, bridge_name, val_samples, stats, frontend, block0, device, autocast_dtype)
        result = {
            "bridge": bridge_name,
            "loss_mode": loss_mode,
            "trainable_params": count_trainable_parameters(bridge),
            **fit_info,
            **metrics,
        }
        torch.save({"bridge_name": bridge_name, "kwargs": kwargs, "state_dict": bridge.state_dict(), "metrics": result}, out_dir / "bridge_best.pt")
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
        return result

    # Neural bridge warm-start (Procrustes init for Hero architecture!)
    warm_info: dict[str, float] = {}
    if isinstance(bridge, HyperStreamJourneyBridge) and use_procrustes_warm_start:
        X_fit, Y_fit, _ = _gather_aligned_token_pairs(train_samples, bridge_name, max_tokens=16384)
        warm_info = bridge.warm_start_from_procrustes(
            X_fit,
            Y_fit,
            teacher_mean=stats["h50_mean"],
            teacher_std=stats["h50_std"],
            token0_sink=stats["token0_sink"] if use_token0_sink else None,
        )
    elif isinstance(bridge, CollapsedMLPBridge):
        bridge.init_output_calibration(stats["h50_mean"], stats["h50_std"])

    # Freeze reader & block0 weights (gradients still flow cleanly THROUGH them into bridge!)
    if frontend is not None:
        frontend.eval()
        for p in frontend.parameters():
            p.requires_grad_(False)
    if block0 is not None:
        block0.eval()
        for p in block0.parameters():
            p.requires_grad_(False)

    h50_mean = stats["h50_mean"].to(device)
    h50_std = stats["h50_std"].to(device)
    ref_mean = stats.get("ref_mean")
    if ref_mean is not None:
        ref_mean = ref_mean.to(device)

    optimizer = torch.optim.AdamW([p for p in bridge.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    total_opt_steps = max(1, math.ceil(len(train_samples) * epochs / max(1, grad_accum)))
    warmup_steps = max(1, total_opt_steps // 10)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # Optional TensorBoard
    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    except Exception:
        tb_writer = None

    jsonl_log = (out_dir / "train_log.jsonl").open("w", encoding="utf-8")
    best_score = -1e9
    best_metrics: dict[str, float] = {}
    global_step = 0
    is_fixed_len = isinstance(bridge, QFormerNegBridge)

    use_reader = frontend is not None and loss_mode in ("plus_frozen_reader", "full_hero", "no_token0_sink", "no_special_upweight")
    use_block0 = block0 is not None and frontend is not None and loss_mode in ("full_hero", "no_token0_sink", "no_special_upweight")
    use_span_sra = (not is_fixed_len) and loss_mode in ("mean_centered_only", "plus_frozen_reader", "full_hero", "no_token0_sink", "no_special_upweight")

    try:
        for epoch in range(epochs):
            bridge.train()
            order = list(range(len(train_samples)))
            random.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0

            pack_size = max(1, grad_accum)
            for start_i in range(0, len(order), pack_size):
                batch_idxs = order[start_i : start_i + pack_size]
                batch_samples = [train_samples[s_idx] for s_idx in batch_idxs]
                bsz = len(batch_samples)

                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                    preds = [
                        bridge(_select_bridge_input(bridge_name, s, device, autocast_dtype)).squeeze(0)
                        for s in batch_samples
                    ]

                    # Exact block-diagonal packed TokenRefiner forward: 1 weight read per `pack_size` prompts!
                    refined_list: list[torch.Tensor | None] = [None] * bsz
                    if use_reader and frontend is not None:
                        lengths = [int(p.shape[0]) for p in preds]
                        if bsz == 1:
                            refined_list[0] = frontend(preds[0])
                        else:
                            preds_cat = torch.cat(preds, dim=0).unsqueeze(0)  # [1, sum(L), D]
                            seg_ids = torch.cat(
                                [torch.full((ln,), i, device=device, dtype=torch.int32) for i, ln in enumerate(lengths)]
                            )
                            bmask = (seg_ids.unsqueeze(0) == seg_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
                            ref_cat = frontend(preds_cat, attn_mask=bmask).squeeze(0)
                            refined_list = list(ref_cat.split(lengths, dim=0))

                    batch_loss_sum = preds[0].sum() * 0.0
                    for s, pred, pred_ref in zip(batch_samples, preds, refined_list):
                        y_h50 = s.teacher_h50.to(device=device, dtype=torch.float32)
                        M = s.transport_M.to(device=device, dtype=torch.float32)
                        tok_w = s.tgt_weights.to(device=device) if use_special_weights else None
                        sp_w = s.span_weights.to(device=device) if use_special_weights else None

                        if loss_mode == "raw_mse_only":
                            if is_fixed_len:
                                loss = F.mse_loss(pred.float().mean(dim=0), y_h50.mean(dim=0))
                            else:
                                loss = F.mse_loss(M @ pred.float(), y_h50)
                        else:
                            if is_fixed_len:
                                p_mean = pred.float().mean(dim=0, keepdim=True)
                                t_mean = y_h50[1:].mean(dim=0, keepdim=True) if y_h50.shape[0] > 1 else y_h50
                                loss = mean_centered_cosine_loss(p_mean, t_mean, teacher_mean=h50_mean) + 0.5 * target_radius_norm_loss(p_mean, t_mean)
                            else:
                                tok_res = transport_aligned_token_loss(
                                    pred,
                                    y_h50,
                                    M,
                                    teacher_mean=h50_mean,
                                    teacher_std=h50_std,
                                    token_weights=tok_w,
                                    sink_weight=0.5 if use_token0_sink else 0.0,
                                )
                                loss = tok_res["total"]
                                if use_span_sra:
                                    sra_res = span_com_and_geometry_loss(
                                        pred,
                                        y_h50,
                                        s.span_groups,
                                        teacher_mean=h50_mean,
                                        teacher_std=h50_std,
                                        span_weights=sp_w,
                                    )
                                    loss = loss + 0.35 * sra_res["total"]

                            if use_reader and frontend is not None:
                                t_ref = s.teacher_ref.to(device=device) if s.teacher_ref is not None else frontend(y_h50).detach()
                                fr = frozen_reader_loss(
                                    frontend,
                                    pred,
                                    t_ref,
                                    transport_matrix=None if is_fixed_len else M,
                                    refiner_mean=ref_mean,
                                    token_weights=tok_w,
                                    pred_refined_override=pred_ref,
                                )
                                loss = loss + 1.0 * fr["total"]
                                if use_block0 and block0 is not None:
                                    b0 = block0_attention_invariance_loss(block0, fr["pred_refined"], t_ref, num_probes=32)
                                    loss = loss + 0.5 * b0["total"]

                        batch_loss_sum = batch_loss_sum + loss
                        running_loss += float(loss.detach().item())

                (batch_loss_sum / float(bsz)).backward()
                torch.nn.utils.clip_grad_norm_(bridge.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            val_m = evaluate_bridge(bridge, bridge_name, val_samples, stats, frontend, block0, device, autocast_dtype)
            avg_train_loss = running_loss / max(1, len(order))
            rec = {
                "epoch": epoch + 1,
                "step": global_step,
                "lr": float(scheduler.get_last_lr()[0]),
                "train_loss": avg_train_loss,
                **val_m,
            }
            jsonl_log.write(json.dumps(rec) + "\n")
            jsonl_log.flush()
            print(
                f"    [ep {epoch + 1}/{epochs}] loss={avg_train_loss:.4f} "
                f"ctr_cos={val_m['val_centered_cos']:.4f} sp_cos={val_m['val_special_centered_cos']:.4f} "
                f"reader_cos={val_m['val_reader_centered_cos']:.4f} blk0_frob={val_m['val_block0_attn_frob']:.4f}",
                flush=True,
            )
            if tb_writer is not None:
                for k, v in rec.items():
                    if isinstance(v, (int, float)):
                        tb_writer.add_scalar(f"stage1/{k}", v, epoch + 1)

            score = val_m["val_reader_centered_cos"] if frontend is not None else val_m["val_centered_cos"]
            if score > best_score:
                best_score = score
                best_metrics = dict(val_m)
                torch.save(
                    {
                        "bridge_name": bridge_name,
                        "loss_mode": loss_mode,
                        "kwargs": kwargs,
                        "state_dict": bridge.state_dict(),
                        "metrics": rec,
                    },
                    out_dir / "bridge_best.pt",
                )
    finally:
        jsonl_log.close()
        if tb_writer is not None:
            tb_writer.close()

    torch.save(
        {"bridge_name": bridge_name, "loss_mode": loss_mode, "kwargs": kwargs, "state_dict": bridge.state_dict()},
        out_dir / "bridge_final.pt",
    )

    result = {
        "bridge": bridge_name,
        "loss_mode": loss_mode,
        "trainable_params": count_trainable_parameters(bridge),
        **warm_info,
        **best_metrics,
    }
    if isinstance(bridge, HyperStreamJourneyBridge):
        result["learned_layer_weights"] = [round(float(x), 4) for x in bridge.get_layer_weights().detach().cpu().tolist()]
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    parser.add_argument("--student-dir", type=Path, default=Path("./artifacts/student_cache"))
    parser.add_argument("--frontend-path", type=Path, default=Path(H3_DEFAULT_FRONTEND_ARTIFACT))
    parser.add_argument("--block0-path", type=Path, default=Path(H3_DEFAULT_BLOCK0_ARTIFACT))
    parser.add_argument("--h3-tokenizer-dir", type=Path, default=Path(H3_DEFAULT_TOKENIZER_DIR))
    parser.add_argument("--qwen4-tokenizer-dir", type=Path, default=Path(QWEN4_DEFAULT_TOKENIZER_DIR))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/stage1_bridge"))
    parser.add_argument(
        "--bridge",
        choices=("procrustes", "ridge_spread", "collapsed_mlp", "hyperstream_journey", "hyperstream_multidepth", "qformer_neg"),
        default="hyperstream_journey",
    )
    parser.add_argument(
        "--loss-mode",
        choices=("full_hero", "raw_mse_only", "mean_centered_only", "plus_frozen_reader", "no_token0_sink", "no_special_upweight"),
        default="full_hero",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=2048)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-ablations", action="store_true", help="Run full Paper Table 4 bridge + loss ablation sweep.")
    parser.add_argument("--synthetic", action="store_true", help="Run fast <500 MiB synthetic smoke training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        train_samples, val_samples, stats, frontend, block0 = _build_synthetic_stage1_data()
        frontend = frontend.to(device=device)
        block0 = block0.to(device=device)
    else:
        train_samples, val_samples, stats = _load_real_stage1_dataset(
            args.teacher_dir,
            args.student_dir,
            args.h3_tokenizer_dir,
            args.qwen4_tokenizer_dir,
            max_samples=args.max_samples,
        )
        fe_src = args.frontend_path if args.frontend_path.exists() else Path(H3_DEFAULT_MODEL_DIR)
        b0_src = args.block0_path if args.block0_path.exists() else Path(H3_DEFAULT_MODEL_DIR)
        frontend = MiniMaxH3Frontend.from_pretrained(fe_src, device=device, dtype=torch.bfloat16).eval()
        block0 = MiniMaxH3Block0Attn.from_pretrained(b0_src, device=device, dtype=torch.bfloat16).eval()

    print(
        f"[03_train_stage1_bridge] device={device} train={len(train_samples)} val={len(val_samples)} "
        f"synthetic={args.synthetic} run_ablations={args.run_ablations}"
    )

    if args.run_ablations:
        sweep = [
            ("procrustes", "full_hero"),
            ("ridge_spread", "full_hero"),
            ("hyperstream_journey", "full_hero"),
            ("hyperstream_multidepth", "full_hero"),
            ("collapsed_mlp", "full_hero"),
            ("qformer_neg", "full_hero"),
            ("hyperstream_journey", "raw_mse_only"),
            ("hyperstream_journey", "mean_centered_only"),
            ("hyperstream_journey", "plus_frozen_reader"),
            ("hyperstream_journey", "no_token0_sink"),
            ("hyperstream_journey", "no_special_upweight"),
        ]
        rows: list[dict[str, Any]] = []
        for b_name, l_mode in sweep:
            run_name = f"{b_name}__{l_mode}"
            run_dir = args.output_dir / run_name
            if (run_dir / "metrics.json").is_file() and (run_dir / "bridge_best.pt").is_file():
                res = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                print(f"  -> Reusing completed ablation: {run_name}", flush=True)
            else:
                print(f"  -> Running ablation: {run_name}", flush=True)
                res = train_single_run(
                    bridge_name=b_name,
                    loss_mode=l_mode,
                    train_samples=train_samples,
                    val_samples=val_samples,
                    stats=stats,
                    frontend=frontend,
                    block0=block0,
                    out_dir=run_dir,
                    device=device,
                    epochs=args.epochs,
                    lr=args.lr,
                    grad_accum=args.grad_accum,
                    ffn_dim=args.ffn_dim,
                    num_blocks=args.num_blocks,
                    seed=args.seed,
                )
            rows.append(res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"     ctr_cos={res.get('val_centered_cos', 0):.4f} "
                f"reader_cos={res.get('val_reader_centered_cos', 0):.4f} "
                f"blk0_frob={res.get('val_block0_attn_frob', 0):.4f} "
                f"eRank={res.get('val_effective_rank', 0):.2f}"
            )
        (args.output_dir / "ablation_table4.json").write_text(json.dumps(rows, indent=2))
        md_lines = [
            "| Bridge | Loss Mode | Params | L50 Ctr Cos | Reader Cos | Block0 Frob | EffRank |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md_lines.append(
                f"| `{r['bridge']}` | `{r['loss_mode']}` | {r['trainable_params']:,} | "
                f"{r.get('val_centered_cos', 0):.4f} | {r.get('val_reader_centered_cos', 0):.4f} | "
                f"{r.get('val_block0_attn_frob', 0):.4f} | {r.get('val_effective_rank', 0):.2f} |"
            )
        (args.output_dir / "ablation_table4.md").write_text("\n".join(md_lines) + "\n")
        print(f"[03_train_stage1_bridge] Ablation sweep finished in {time.time() - t0:.1f}s -> {args.output_dir / 'ablation_table4.md'}")
    else:
        res = train_single_run(
            bridge_name=args.bridge,
            loss_mode=args.loss_mode,
            train_samples=train_samples,
            val_samples=val_samples,
            stats=stats,
            frontend=frontend,
            block0=block0,
            out_dir=args.output_dir / f"{args.bridge}__{args.loss_mode}",
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            ffn_dim=args.ffn_dim,
            num_blocks=args.num_blocks,
            seed=args.seed,
        )
        print(f"[03_train_stage1_bridge] Done in {time.time() - t0:.1f}s: {json.dumps(res, indent=2)}")


if __name__ == "__main__":
    main()
