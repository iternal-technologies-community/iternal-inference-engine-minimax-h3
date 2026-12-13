#!/usr/bin/env python3
"""02_geometry_probe.py — Paper Fig. 2 & Kill-Gate #0 Prompt-Journey Geometry Diagnostics.

Quantifies cross-architecture representational geometry between Teacher `Qwen3-VL-32B`
(L in {8, 16, 24, 32, 40, 46, 50}) and Student `Qwen4-35B-A3B` (all 40 layers L0..L39,
explicitly comparing 8,192-dim 4-stream Hyper-Connections vs. 2,048-dim collapsed states,
and post-`full_attention` layers {3, 7, 11, 15, 19, 23, 27, 31, 35, 39} vs. recurrent
Gated DeltaNet `linear_attention` layers!):

  1. Permutation-Calibrated Mutual k-NN (`mKNN`, `Gröger et al., arXiv:2602.14486`)
     computed on non-BOS mean-pooled vectors (defeating CKA width inflation & BOS sinks!).
  2. Effective Rank (`TRACE-Edit`, `arXiv:2605.20795` / Roy & Vetterli spectral entropy).
  3. Cross-Word Anisotropy (`Subtext`, `arXiv:2611.38550`) — raw vs. mean-centered!
  4. Held-out Ridge R^2 & Top-1 Retrieval (`8,192`-d HC vs `2,048`-d collapsed).
  5. Prompt-Journey Trajectory Dynamics (`Pandey et al., arXiv:2606.09287`):
     layerwise cosine `SIM(l)` and turning curvature `kappa(l)`.
  6. Generates machine-readable JSON + publication-quality PNG figures for Paper Fig. 2
     (uses `matplotlib` if installed, with crisp high-DPI Pillow fallback when absent!).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

QWEN4_FULL_ATTN_LAYERS: frozenset[int] = frozenset({3, 7, 11, 15, 19, 23, 27, 31, 35, 39})


def compute_effective_rank(X: torch.Tensor, center: bool = True, eps: float = 1e-12) -> float:
    """Roy & Vetterli / `TRACE-Edit` (`arXiv:2605.20795`) effective rank `exp(H(singular_values))`."""
    M = X.detach().to(dtype=torch.float64, device="cpu")
    if center and M.shape[0] > 1:
        M = M - M.mean(dim=0, keepdim=True)
    # Use Gram eigenvalues when D >> N for O(N^2 D) speed
    if M.shape[1] > M.shape[0]:
        gram = M @ M.T
        eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        s = torch.sqrt(eigvals)
    else:
        s = torch.linalg.svdvals(M)
    s = s[s > eps]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum().item()
    return float(math.exp(entropy))


def compute_anisotropy(
    X: torch.Tensor,
    max_samples: int = 512,
    center: bool = False,
    seed: int = 0,
) -> float:
    """Mean off-diagonal pairwise cosine similarity (`Subtext`, `arXiv:2611.38550`)."""
    M = X.detach().to(dtype=torch.float32, device="cpu")
    if M.shape[0] < 2:
        return 0.0
    if M.shape[0] > max_samples:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(M.shape[0], generator=g)[:max_samples]
        M = M[perm]
    if center:
        M = M - M.mean(dim=0, keepdim=True)
    M_n = F.normalize(M, dim=-1, eps=1e-8)
    sim = M_n @ M_n.T
    n = sim.shape[0]
    off_diag_sum = sim.sum().item() - sim.diagonal().sum().item()
    return float(off_diag_sum / (n * (n - 1)))


def compute_permutation_calibrated_mknn(
    X: torch.Tensor,
    Y: torch.Tensor,
    k: int = 10,
    num_permutations: int = 200,
    center: bool = True,
    seed: int = 42,
) -> dict[str, float]:
    """Permutation-Calibrated Mutual k-NN (`Gröger et al., arXiv:2602.14486`).

    Eliminates CKA's width confounder (`d -> inf => CKA -> 1`) and provides an exact
    finite-sample permutation null calibration `mKNN_cal = (raw - null) / (1 - null)`.
    """
    Xf = X.detach().to(dtype=torch.float32, device="cpu")
    Yf = Y.detach().to(dtype=torch.float32, device="cpu")
    n = int(min(Xf.shape[0], Yf.shape[0]))
    if n <= 2:
        return {"mknn_raw": 0.0, "mknn_null_mean": 0.0, "mknn_null_std": 0.0, "mknn_cal": 0.0, "p_value": 1.0}
    Xf = Xf[:n]
    Yf = Yf[:n]
    k_eff = max(1, min(int(k), n - 1))

    if center:
        Xf = Xf - Xf.mean(dim=0, keepdim=True)
        Yf = Yf - Yf.mean(dim=0, keepdim=True)

    Xn = F.normalize(Xf, dim=-1, eps=1e-8)
    Yn = F.normalize(Yf, dim=-1, eps=1e-8)

    sim_x = Xn @ Xn.T
    sim_y = Yn @ Yn.T
    sim_x.fill_diagonal_(-1e9)
    sim_y.fill_diagonal_(-1e9)

    nn_x = torch.topk(sim_x, k=k_eff, dim=-1).indices  # [n, k]
    nn_y = torch.topk(sim_y, k=k_eff, dim=-1).indices  # [n, k]

    # Binary adjacency masks A_x, A_y in {0, 1}^{n x n}
    A_x = torch.zeros((n, n), dtype=torch.float32)
    A_y = torch.zeros((n, n), dtype=torch.float32)
    row_idx = torch.arange(n).unsqueeze(1)
    A_x[row_idx, nn_x] = 1.0
    A_y[row_idx, nn_y] = 1.0

    raw_mknn = float((A_x * A_y).sum().item() / (n * k_eff))

    g = torch.Generator().manual_seed(seed)
    null_vals = np.empty(num_permutations, dtype=np.float64)
    for p in range(num_permutations):
        perm = torch.randperm(n, generator=g)
        A_y_perm = A_y.index_select(0, perm).index_select(1, perm)
        null_vals[p] = (A_x * A_y_perm).sum().item() / (n * k_eff)

    null_mean = float(null_vals.mean())
    null_std = float(null_vals.std())
    cal = float((raw_mknn - null_mean) / max(1.0 - null_mean, 1e-8))
    p_val = float((np.sum(null_vals >= raw_mknn) + 1.0) / (num_permutations + 1.0))

    return {
        "mknn_raw": raw_mknn,
        "mknn_null_mean": null_mean,
        "mknn_null_std": null_std,
        "mknn_cal": cal,
        "p_value": p_val,
    }


def compute_heldout_ridge_probe(
    X: torch.Tensor,
    Y: torch.Tensor,
    train_frac: float = 0.75,
    ridge_alpha: float = 1e-1,
    seed: int = 42,
) -> dict[str, float]:
    """Held-out closed-form Ridge R^2, mean-centered cosine, and top-1 retrieval accuracy."""
    Xf = X.detach().to(dtype=torch.float64, device="cpu")
    Yf = Y.detach().to(dtype=torch.float64, device="cpu")
    n = int(min(Xf.shape[0], Yf.shape[0]))
    if n < 8:
        return {"val_r2": 0.0, "val_centered_cos": 0.0, "val_top1_retrieval": 0.0}

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_tr = max(4, min(n - 2, int(round(n * train_frac))))
    tr_idx = perm[:n_tr]
    va_idx = perm[n_tr:]

    X_tr, Y_tr = Xf[tr_idx], Yf[tr_idx]
    X_va, Y_va = Xf[va_idx], Yf[va_idx]

    mu_x = X_tr.mean(dim=0, keepdim=True)
    std_x = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    mu_y = Y_tr.mean(dim=0, keepdim=True)

    Z_tr = (X_tr - mu_x) / std_x
    Z_va = (X_va - mu_x) / std_x
    Yc_tr = Y_tr - mu_y
    Yc_va = Y_va - mu_y

    # Dual Ridge (Woodbury) when D > N_tr -> instant even for D=8192!
    if Z_tr.shape[1] > Z_tr.shape[0]:
        K = Z_tr @ Z_tr.T
        K.diagonal().add_(ridge_alpha * float(Z_tr.shape[1]))
        dual_alpha = torch.linalg.solve(K, Yc_tr)
        pred_c = (Z_va @ Z_tr.T) @ dual_alpha
    else:
        gram = Z_tr.T @ Z_tr
        gram.diagonal().add_(ridge_alpha * float(Z_tr.shape[0]))
        W = torch.linalg.solve(gram, Z_tr.T @ Yc_tr)
        pred_c = Z_va @ W

    ss_res = (pred_c - Yc_va).pow(2).sum().item()
    ss_tot = Yc_va.pow(2).sum().clamp_min(1e-8).item()
    r2 = float(1.0 - ss_res / ss_tot)
    cos = float(F.cosine_similarity(pred_c, Yc_va, dim=-1, eps=1e-8).mean().item())

    # Top-1 retrieval on held-out validation prompts
    pn = F.normalize(pred_c, dim=-1, eps=1e-8)
    tn = F.normalize(Yc_va, dim=-1, eps=1e-8)
    sim = pn @ tn.T
    top1 = float((sim.argmax(dim=-1) == torch.arange(sim.shape[0])).float().mean().item())

    return {
        "val_r2": r2,
        "val_centered_cos": cos,
        "val_top1_retrieval": top1,
    }


def compute_trajectory_dynamics(layer_tensors: list[torch.Tensor]) -> dict[str, list[float]]:
    """Pandey et al. (`arXiv:2606.09287`) layerwise cosine `SIM(l)` and turning curvature `kappa(l)`."""
    if len(layer_tensors) < 2:
        return {"sim": [], "step_norm": [], "curvature_rad": []}
    hs = [t.detach().float() for t in layer_tensors]
    sims = []
    step_norms = []
    vels = []
    for i in range(len(hs) - 1):
        sims.append(float(F.cosine_similarity(hs[i], hs[i + 1], dim=-1, eps=1e-8).mean().item()))
        v = hs[i + 1] - hs[i]
        vels.append(v)
        step_norms.append(float(v.norm(dim=-1).mean().item()))
    curvatures = []
    for i in range(len(vels) - 1):
        c = F.cosine_similarity(vels[i], vels[i + 1], dim=-1, eps=1e-8).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        curvatures.append(float(torch.acos(c).mean().item()))
    return {"sim": sims, "step_norm": step_norms, "curvature_rad": curvatures}


def _load_trajectory_dict(path: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def _generate_synthetic_trajectories(
    num_prompts: int = 128,
    teacher_layers: tuple[int, ...] = (8, 16, 24, 32, 40, 46, 50),
    num_student_layers: int = 40,
    seed: int = 0,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Generate realistic synthetic teacher + Qwen4 (8192 HC vs 2048 collapsed) trajectories.

    Exhibits Qwen3-VL high anisotropy (~0.91 raw), sawtooth post-full_attention peaks at
    {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}, and strictly richer 8192 HC vs 2048 collapsed signal!
    """
    g = torch.Generator().manual_seed(seed)
    latent_dim = 96
    Z = torch.randn((num_prompts, latent_dim), generator=g)

    # Teacher dominant mean direction -> raw anisotropy ~ 0.90
    W_t = torch.randn((latent_dim, 5120), generator=g) / math.sqrt(latent_dim)
    mu_t = F.normalize(torch.randn((1, 5120), generator=g), dim=-1) * 280.0
    teacher: dict[int, torch.Tensor] = {}
    for l_id in teacher_layers:
        depth = l_id / 50.0
        noise_scale = 0.6 * (1.0 - 0.65 * depth)
        h = mu_t + (Z @ W_t) * 18.0 + torch.randn((num_prompts, 5120), generator=g) * (noise_scale * 6.0)
        teacher[l_id] = h.to(torch.float32)

    # Qwen4 4-stream HC (8192-d): 4 distinct orthogonal subspace projections of Z!
    W_streams = [torch.randn((latent_dim, 2048), generator=g) / math.sqrt(latent_dim) for _ in range(4)]
    student_hc: dict[int, torch.Tensor] = {}
    student_col: dict[int, torch.Tensor] = {}
    for l_id in range(num_student_layers):
        depth = (l_id + 1) / float(num_student_layers)
        is_full = l_id in QWEN4_FULL_ATTN_LAYERS
        # Sawtooth: post-full_attention syncs recurrent state into residual stream!
        snr = 0.35 + 0.55 * math.exp(-((depth - 0.78) ** 2) / 0.14) + (0.14 if is_full else -0.06)
        snr = max(0.15, min(0.96, snr))
        streams = []
        for s in range(4):
            # Stream s specializes in different latent dimensions -> collapsing destroys 75% rank!
            mask = torch.zeros(latent_dim)
            mask[s::4] = 1.0
            sig = (Z * mask[None, :]) @ W_streams[s]
            noise = torch.randn((num_prompts, 2048), generator=g) * (1.0 - snr) * 0.85
            streams.append(snr * sig + noise)
        hc = torch.cat(streams, dim=-1)  # [N, 8192]
        col = torch.stack(streams, dim=1).mean(dim=1)  # [N, 2048]
        student_hc[l_id] = hc.to(torch.float32)
        student_col[l_id] = col.to(torch.float32)

    return teacher, student_hc, student_col


def _render_figures_matplotlib(results: dict[str, Any], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[Path] = []

    # Figure 2A: Layer-by-Layer Qwen4 (L0..L39) vs Qwen3-VL L50 — 8192 HC vs 2048 Collapsed
    layers = results["student_layers"]
    mknn_hc = [results["qwen4_vs_h3_l50"]["hc_8192"][str(l)]["mknn_cal"] for l in layers]
    mknn_col = [results["qwen4_vs_h3_l50"]["collapsed_2048"][str(l)]["mknn_cal"] for l in layers]
    r2_hc = [results["qwen4_vs_h3_l50"]["hc_8192"][str(l)]["val_r2"] for l in layers]
    r2_col = [results["qwen4_vs_h3_l50"]["collapsed_2048"][str(l)]["val_r2"] for l in layers]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, dpi=180)
    for fa in sorted(QWEN4_FULL_ATTN_LAYERS):
        if fa in layers:
            ax1.axvline(fa, color="#d97706", alpha=0.22, linestyle="--", linewidth=1.1)
            ax2.axvline(fa, color="#d97706", alpha=0.22, linestyle="--", linewidth=1.1)

    ax1.plot(layers, mknn_hc, "-o", color="#0f766e", linewidth=2.0, markersize=4, label="Qwen4 4-Stream HC (8,192-d)")
    ax1.plot(layers, mknn_col, "-s", color="#64748b", linewidth=1.6, markersize=3.5, label="Qwen4 Collapsed (2,048-d)")
    ax1.set_ylabel("Calibrated mKNN (k=10)")
    ax1.set_title("Prompt-Journey Geometry: Qwen4-35B-A3B (L0..L39) vs. MiniMax-H3 Qwen3-VL-32B (L50)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(alpha=0.25)

    ax2.plot(layers, r2_hc, "-o", color="#2563eb", linewidth=2.0, markersize=4, label="Held-out Ridge R² (8,192-d HC)")
    ax2.plot(layers, r2_col, "-s", color="#94a3b8", linewidth=1.6, markersize=3.5, label="Held-out Ridge R² (2,048-d Collapsed)")
    ax2.set_xlabel("Qwen4-35B-A3B Layer Index (orange dashed = post-full_attention QSA checkpoints)")
    ax2.set_ylabel("Held-Out Ridge R²")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "fig2a_qwen4_hc_vs_collapsed_sawtooth.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # Figure 2B: Teacher Layer x Student Layer calibrated mKNN Heatmap (8,192-d HC)
    t_layers = results["teacher_layers"]
    hm = np.array([[results["heatmap_mknn_cal_hc"][str(tl)][str(sl)] for sl in layers] for tl in t_layers], dtype=np.float32)
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=180)
    im = ax.imshow(hm, aspect="auto", origin="lower", cmap="viridis")
    ax.set_yticks(range(len(t_layers)))
    ax.set_yticklabels([f"H3 L{tl}" for tl in t_layers])
    ax.set_xticks(range(0, len(layers), 4))
    ax.set_xticklabels([f"L{layers[i]}" for i in range(0, len(layers), 4)])
    ax.set_xlabel("Qwen4-35B-A3B Layer (8,192-d 4-Stream HC)")
    ax.set_ylabel("Qwen3-VL-32B Layer")
    ax.set_title("Cross-Architecture Prompt-Journey Calibrated mKNN Heatmap")
    fig.colorbar(im, ax=ax, label="Calibrated mKNN")
    fig.tight_layout()
    p2 = out_dir / "fig2b_layer_x_layer_mknn_heatmap.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    return saved


def _render_figures_pillow(results: dict[str, Any], out_dir: Path) -> list[Path]:
    """Crisp high-DPI Pillow fallback renderer so PNG generation never fails without matplotlib."""
    from PIL import Image, ImageDraw

    saved: list[Path] = []
    layers = results["student_layers"]
    t_layers = results["teacher_layers"]

    # 1. Sawtooth curve PNG (8,192-d HC vs 2,048-d collapsed)
    W, H = 1200, 620
    img = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    pad_l, pad_r, pad_t, pad_b = 80, 40, 55, 65
    plot_w, plot_h = W - pad_l - pad_r, H - pad_t - pad_b

    mknn_hc = [results["qwen4_vs_h3_l50"]["hc_8192"][str(l)]["mknn_cal"] for l in layers]
    mknn_col = [results["qwen4_vs_h3_l50"]["collapsed_2048"][str(l)]["mknn_cal"] for l in layers]
    ymin = min(min(mknn_hc), min(mknn_col), 0.0) - 0.05
    ymax = max(max(mknn_hc), max(mknn_col), 0.1) + 0.05

    draw.rectangle([pad_l, pad_t, W - pad_r, H - pad_b], outline=(60, 65, 75), width=2)
    draw.text((pad_l, 16), "Fig 2A: Qwen4 (L0..L39) vs MiniMax-H3 Qwen3-VL L50 — Calibrated mKNN (Teal=8192 HC, Slate=2048 Collapsed)", fill=(20, 24, 31))

    def _xy(idx: int, val: float) -> tuple[int, int]:
        x = pad_l + int(plot_w * idx / max(1, len(layers) - 1))
        y = pad_t + int(plot_h * (1.0 - (val - ymin) / max(ymax - ymin, 1e-6)))
        return x, y

    for idx, l_id in enumerate(layers):
        if l_id in QWEN4_FULL_ATTN_LAYERS:
            x, _ = _xy(idx, ymin)
            draw.line([(x, pad_t), (x, H - pad_b)], fill=(245, 195, 130), width=2)

    pts_col = [_xy(i, v) for i, v in enumerate(mknn_col)]
    pts_hc = [_xy(i, v) for i, v in enumerate(mknn_hc)]
    if len(pts_col) >= 2:
        draw.line(pts_col, fill=(100, 116, 139), width=3)
        draw.line(pts_hc, fill=(15, 118, 110), width=4)
    for x, y in pts_col:
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(100, 116, 139))
    for x, y in pts_hc:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(15, 118, 110))

    draw.text((pad_l, H - 40), f"Layers L{layers[0]}..L{layers[-1]}  (amber lines = post-full_attention QSA checkpoints)  |  y=[{ymin:.2f}, {ymax:.2f}]", fill=(50, 55, 65))
    p1 = out_dir / "fig2a_qwen4_hc_vs_collapsed_sawtooth.png"
    img.save(p1)
    saved.append(p1)

    # 2. Layer x Layer Heatmap PNG
    hm = np.array([[results["heatmap_mknn_cal_hc"][str(tl)][str(sl)] for sl in layers] for tl in t_layers], dtype=np.float32)
    h_min, h_max = float(hm.min()), float(hm.max())
    hm_norm = (hm - h_min) / max(h_max - h_min, 1e-6)
    cell_w, cell_h = 24, 48
    hm_w = pad_l + len(layers) * cell_w + 40
    hm_h = pad_t + len(t_layers) * cell_h + 60
    img2 = Image.new("RGB", (hm_w, hm_h), (250, 250, 252))
    draw2 = ImageDraw.Draw(img2)
    draw2.text((pad_l, 16), f"Fig 2B: Teacher Layer x Qwen4 Layer (8192-d HC) Calibrated mKNN Heatmap  [{h_min:.3f} .. {h_max:.3f}]", fill=(20, 24, 31))

    for r, tl in enumerate(reversed(t_layers)):
        orig_r = len(t_layers) - 1 - r
        y0 = pad_t + r * cell_h
        draw2.text((14, y0 + cell_h // 3), f"H3 L{tl}", fill=(30, 35, 45))
        for c, sl in enumerate(layers):
            val = float(hm_norm[orig_r, c])
            # Viridis-inspired RGB ramp
            red = int(68 + 185 * (val**1.4))
            green = int(1 + 225 * (val**0.85))
            blue = int(84 + 100 * math.sin(val * math.pi) - 50 * val)
            rgb = (max(0, min(255, red)), max(0, min(255, green)), max(0, min(255, blue)))
            x0 = pad_l + c * cell_w
            draw2.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], fill=rgb)
    for c in range(0, len(layers), 4):
        draw2.text((pad_l + c * cell_w, pad_t + len(t_layers) * cell_h + 10), f"L{layers[c]}", fill=(40, 45, 55))

    p2 = out_dir / "fig2b_layer_x_layer_mknn_heatmap.png"
    img2.save(p2)
    saved.append(p2)
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-trajectories",
        type=Path,
        default=Path("./artifacts/teacher_h3_l50/trajectories_256.safetensors"),
    )
    parser.add_argument(
        "--student-trajectories",
        type=Path,
        default=Path("./artifacts/student_qwen4/trajectories_256.safetensors"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs/geometry_probe"),
    )
    parser.add_argument("--k", type=int, default=10, help="Neighborhood size k for Mutual k-NN.")
    parser.add_argument("--permutations", type=int, default=200, help="Permutations for null calibration.")
    parser.add_argument("--synthetic", action="store_true", help="Run full probe on realistic synthetic trajectories.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        teacher_map, student_hc_map, student_col_map = _generate_synthetic_trajectories()
    else:
        t_raw = _load_trajectory_dict(args.teacher_trajectories)
        s_raw = _load_trajectory_dict(args.student_trajectories)
        teacher_map = {}
        for k, v in t_raw.items():
            if k.startswith("L") and k.endswith("_mean"):
                layer_id = int(k[1 : -len("_mean")])
                teacher_map[layer_id] = v.float()
        student_hc_map = {}
        student_col_map = {}
        for k, v in s_raw.items():
            if k.startswith("L") and k.endswith("_hc_mean"):
                student_hc_map[int(k[1 : -len("_hc_mean")])] = v.float()
            elif k.startswith("L") and k.endswith("_collapsed_mean"):
                student_col_map[int(k[1 : -len("_collapsed_mean")])] = v.float()
        if not student_col_map and student_hc_map:
            # Automatically derive 2048-d stream-mean collapsed baseline from 8192-d HC!
            for lid, hc in student_hc_map.items():
                if hc.shape[-1] % 4 == 0:
                    student_col_map[lid] = hc.unflatten(-1, (4, hc.shape[-1] // 4)).mean(dim=-2)

    t_layers = sorted(teacher_map.keys())
    s_layers = sorted(student_hc_map.keys())
    target_l = 50 if 50 in teacher_map else t_layers[-1]
    Y_target = teacher_map[target_l]

    print(
        f"[02_geometry_probe] Probing {len(t_layers)} teacher layers vs {len(s_layers)} Qwen4 layers "
        f"(N={Y_target.shape[0]}, k={args.k}, perms={args.permutations})..."
    )

    teacher_profile: dict[str, Any] = {}
    for tl in t_layers:
        X = teacher_map[tl]
        teacher_profile[str(tl)] = {
            "effective_rank": compute_effective_rank(X, center=True),
            "anisotropy_raw": compute_anisotropy(X, center=False),
            "anisotropy_centered": compute_anisotropy(X, center=True),
            "mean_norm": float(X.norm(dim=-1).mean().item()),
        }

    qwen4_vs_l50: dict[str, dict[str, Any]] = {"hc_8192": {}, "collapsed_2048": {}}
    for sl in s_layers:
        X_hc = student_hc_map[sl]
        mknn_hc = compute_permutation_calibrated_mknn(X_hc, Y_target, k=args.k, num_permutations=args.permutations)
        ridge_hc = compute_heldout_ridge_probe(X_hc, Y_target)
        qwen4_vs_l50["hc_8192"][str(sl)] = {
            **mknn_hc,
            **ridge_hc,
            "effective_rank": compute_effective_rank(X_hc, center=True),
            "anisotropy_raw": compute_anisotropy(X_hc, center=False),
            "anisotropy_centered": compute_anisotropy(X_hc, center=True),
            "is_full_attention": sl in QWEN4_FULL_ATTN_LAYERS,
        }
        if sl in student_col_map:
            X_col = student_col_map[sl]
            mknn_col = compute_permutation_calibrated_mknn(X_col, Y_target, k=args.k, num_permutations=args.permutations)
            ridge_col = compute_heldout_ridge_probe(X_col, Y_target)
            qwen4_vs_l50["collapsed_2048"][str(sl)] = {
                **mknn_col,
                **ridge_col,
                "effective_rank": compute_effective_rank(X_col, center=True),
                "anisotropy_raw": compute_anisotropy(X_col, center=False),
                "anisotropy_centered": compute_anisotropy(X_col, center=True),
                "is_full_attention": sl in QWEN4_FULL_ATTN_LAYERS,
            }

    # Full Teacher Layer x Student Layer calibrated mKNN heatmap
    heatmap_hc: dict[str, dict[str, float]] = {}
    for tl in t_layers:
        heatmap_hc[str(tl)] = {}
        Yt = teacher_map[tl]
        for sl in s_layers:
            res = compute_permutation_calibrated_mknn(
                student_hc_map[sl], Yt, k=args.k, num_permutations=min(100, args.permutations)
            )
            heatmap_hc[str(tl)][str(sl)] = res["mknn_cal"]

    # Kill-Gate #0 Summary: does 8192-d HC beat 2048-d collapsed, and do full_attention layers beat GDN?
    fa_layers = [l for l in s_layers if l in QWEN4_FULL_ATTN_LAYERS]
    gdn_layers = [l for l in s_layers if l not in QWEN4_FULL_ATTN_LAYERS]
    mean_hc_mknn = float(np.mean([qwen4_vs_l50["hc_8192"][str(l)]["mknn_cal"] for l in fa_layers or s_layers]))
    mean_col_mknn = float(
        np.mean([qwen4_vs_l50["collapsed_2048"][str(l)]["mknn_cal"] for l in fa_layers or s_layers])
        if qwen4_vs_l50["collapsed_2048"]
        else 0.0
    )
    mean_fa_mknn = float(np.mean([qwen4_vs_l50["hc_8192"][str(l)]["mknn_cal"] for l in fa_layers])) if fa_layers else 0.0
    mean_gdn_mknn = float(np.mean([qwen4_vs_l50["hc_8192"][str(l)]["mknn_cal"] for l in gdn_layers])) if gdn_layers else 0.0
    best_layer_hc = max(s_layers, key=lambda l: qwen4_vs_l50["hc_8192"][str(l)]["mknn_cal"])

    results: dict[str, Any] = {
        "num_prompts": int(Y_target.shape[0]),
        "k": args.k,
        "permutations": args.permutations,
        "target_teacher_layer": target_l,
        "teacher_layers": t_layers,
        "student_layers": s_layers,
        "teacher_profile": teacher_profile,
        "teacher_dynamics": compute_trajectory_dynamics([teacher_map[l] for l in t_layers]),
        "student_hc_dynamics": compute_trajectory_dynamics([student_hc_map[l] for l in s_layers]),
        "qwen4_vs_h3_l50": qwen4_vs_l50,
        "heatmap_mknn_cal_hc": heatmap_hc,
        "kill_gate_0": {
            "hc_8192_mean_mknn_cal_on_full_attn": mean_hc_mknn,
            "collapsed_2048_mean_mknn_cal_on_full_attn": mean_col_mknn,
            "hc_beats_collapsed": mean_hc_mknn > mean_col_mknn,
            "full_attn_mean_mknn_cal": mean_fa_mknn,
            "gdn_mean_mknn_cal": mean_gdn_mknn,
            "full_attn_beats_gdn": mean_fa_mknn > mean_gdn_mknn,
            "best_qwen4_layer": best_layer_hc,
            "best_qwen4_mknn_cal": qwen4_vs_l50["hc_8192"][str(best_layer_hc)]["mknn_cal"],
            "best_qwen4_ridge_r2": qwen4_vs_l50["hc_8192"][str(best_layer_hc)]["val_r2"],
        },
    }

    json_path = args.output_dir / "geometry_probe_results.json"
    json_path.write_text(json.dumps(results, indent=2))

    try:
        fig_paths = _render_figures_matplotlib(results, args.output_dir)
        renderer = "matplotlib"
    except ImportError:
        fig_paths = _render_figures_pillow(results, args.output_dir)
        renderer = "pillow_fallback"

    kg = results["kill_gate_0"]
    print(
        f"[02_geometry_probe] Saved JSON -> {json_path}\n"
        f"  Figures ({renderer}): {[str(p) for p in fig_paths]}\n"
        f"  Kill-Gate #0: HC_8192 mKNN={kg['hc_8192_mean_mknn_cal_on_full_attn']:.4f} vs "
        f"Collapsed_2048={kg['collapsed_2048_mean_mknn_cal_on_full_attn']:.4f} (win={kg['hc_beats_collapsed']}) | "
        f"FullAttn={kg['full_attn_mean_mknn_cal']:.4f} vs GDN={kg['gdn_mean_mknn_cal']:.4f} "
        f"| Best Layer=L{kg['best_qwen4_layer']} (mKNN={kg['best_qwen4_mknn_cal']:.4f}, R²={kg['best_qwen4_ridge_r2']:.4f})"
    )


if __name__ == "__main__":
    main()
