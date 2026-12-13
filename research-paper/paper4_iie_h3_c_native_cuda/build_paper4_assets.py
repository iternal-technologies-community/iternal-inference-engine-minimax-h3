#!/usr/bin/env python3
"""Generate all 6 publication-grade full-width figures for Paper 4 (iie-h3-c Native CUDA sm_121 Engine)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
MEDIA = REPO / "documentation" / "reports" / "2026-12-12-iie-h3-c-native-engine" / "media"
OUT = REPO / "research-paper" / "paper4_iie_h3_c_native_cuda" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"


def lf(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="background:#ffffff;font-family:\'Helvetica Neue\',Helvetica,Arial,sans-serif;">'
    )


def build_fig1_sm121_roofline_and_traps() -> Path:
    """Fig. 1: Empirical sm_121 Ceilings, CUTLASS 3.x Sm120 1/4-Rate Trap vs Sm89 Pivot, and Exp 3.1 Thermal A/B/A."""
    W, H = 1060, 342
    p = [svg_header(W, H)]
    p.append(
        '<text x="530" y="19" text-anchor="middle" font-size="13.0" font-weight="700" fill="#0f172a">'
        'Measured Grace Blackwell GB10 (sm_121) Compute Ceilings &amp; Two Non-Obvious Hardware Traps</text>'
    )

    # ---- Panel A: Measured Compute Ceilings & Trap #1 (CUTLASS 3.x Sm120 vs 2.x Sm89) ----
    ax0, ay0, aw, ah = 196, 52, 316, 240
    p.append(
        f'<text x="{ax0 + aw/2 - 22:.1f}" y="39" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">'
        '(a) sm_121 Compute Roof &amp; Trap #1: CUTLASS 3.x 1/4-Rate Cliff</text>'
    )
    rows_a = [
        ("cuBLASLt FP8 best_idx=3 (8192³)", 227.55, "#0f766e", "227.55 TF (+6.99% vs idx=0)"),
        ("cuBLASLt FP8 H3 FC1 (best_idx=3)", 227.16, "#0d9488", "227.16 TF (+2.13% vs idx=0)"),
        ("CUTLASS 2.x Sm89 FC1+SwiGLU", 223.40, "#0284c7", "223.40 TF (98.2% roof · −13.3ms)"),
        ("cuBLASLt FP8 default idx=0 (8192³)", 211.65, "#64748b", "211.65 TF (heuristic idx=0)"),
        ("cuBLASLt BF16 Burst (4096³)", 101.60, "#475569", "101.60 TF (short burst)"),
        ("cuBLASLt BF16 Sustained (FC2)", 96.84, "#334155", "96.84 TF (S=50,688)"),
        ("cuDNN 9.20 BTHD SDPA (BF16)", 93.60, "#2563eb", "93.60 TF (96.7% BF16 roof)"),
        ("TRAP #1: CUTLASS 3.x Sm120 FP8", 54.40, "#dc2626", "54.40 TF (1/4 rate! REJECT)"),
    ]
    max_tf = 265.0
    rh = ah / len(rows_a)
    for g in [0, 50, 100, 150, 200, 250]:
        xg = ax0 + (g / max_tf) * aw
        p.append(f'<line x1="{xg:.1f}" y1="{ay0}" x2="{xg:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{xg:.1f}" y="{ay0+ah+13}" text-anchor="middle" font-size="8.4" fill="#475569">{g}</text>')

    for i, (lbl, val, col, note) in enumerate(rows_a):
        y = ay0 + i * rh + 3.5
        bh = rh - 7.0
        bw = (val / max_tf) * aw
        fw = "700" if col in ("#0f766e", "#0284c7", "#dc2626") else "500"
        lbl_col = "#b91c1c" if col == "#dc2626" else "#1e293b"
        p.append(f'<text x="{ax0-6}" y="{y+bh/2+3.1:.1f}" text-anchor="end" font-size="8.2" font-weight="{fw}" fill="{lbl_col}">{lbl}</text>')
        p.append(f'<rect x="{ax0}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        if val > 185:
            p.append(f'<text x="{ax0+bw-5:.1f}" y="{y+bh/2+3.1:.1f}" text-anchor="end" font-size="7.6" font-weight="700" fill="#ffffff">{note}</text>')
        else:
            p.append(f'<text x="{ax0+bw+5:.1f}" y="{y+bh/2+3.1:.1f}" font-size="7.6" font-weight="{fw}" fill="{col}">{note}</text>')

    p.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1"/>')
    p.append(
        f'<text x="{ax0+aw/2-10:.1f}" y="{ay0+ah+28}" text-anchor="middle" font-size="8.4" font-weight="600" fill="#0f172a">'
        'Sustained Throughput (TFLOPS) · LPDDR5X D2D Roof = 226.12 GB/s (82.8% of 273 GB/s)</text>'
    )

    # ---- Panel B: Trap #2 — Exp 3.1 Interleaved A/B/A Disproving M%128 Padding Cliff ----
    bx0, by0, bw, bh = 564, 52, 476, 152
    p.append(
        f'<text x="{bx0+bw/2:.1f}" y="39" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">'
        '(b) Trap #2: 100 W TDP Thermal Settling vs. Interleaved A/B/A Control</text>'
    )
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#fafbfc" stroke="#cbd5e1"/>')

    # Sub-chart inside Panel B: Sequential FC2 TFLOPS cliff vs Interleaved A/B/A Delta
    # Left half of Panel B: Sequential sweep illusion (86.04 vs 96.84 TF)
    # Right half of Panel B: Interleaved A/B/A delta_ms (+1.15, -3.20, +0.01 ms)
    div_x = bx0 + 236
    p.append(f'<line x1="{div_x}" y1="{by0+6}" x2="{div_x}" y2="{by0+bh-6}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')

    # Left sub-panel: Sequential FC2 BF16 TFLOPS
    p.append(f'<text x="{bx0+118}" y="{by0+16}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#991b1b">Naive Sequential Sweep (Confounded)</text>')
    seq_bars = [
        ("S=50,688\n(%128=0)", 96.84, "#0f766e", "96.84 TF\n(cool)"),
        ("S=28,000\n(%128=96)", 90.45, "#f59e0b", "90.45 TF\n(warming)"),
        ("S=57,744\n(%128=16)", 86.04, "#dc2626", "86.04 TF\n(−11.2%!)"),
    ]
    sy_base = by0 + bh - 26
    s_maxh = 84.0
    for idx, (lbl, val, col, note) in enumerate(seq_bars):
        x = bx0 + 22 + idx * 72
        h_bar = ((val - 70.0) / 35.0) * s_maxh
        y = sy_base - h_bar
        p.append(f'<rect x="{x}" y="{y:.1f}" width="46" height="{h_bar:.1f}" rx="2" fill="{col}"/>')
        for li, nt in enumerate(note.split("\n")):
            p.append(f'<text x="{x+23}" y="{y-12+li*9:.1f}" text-anchor="middle" font-size="7.3" font-weight="700" fill="{col}">{nt}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{x+23}" y="{sy_base+10+li*9:.1f}" text-anchor="middle" font-size="7.2" font-weight="600" fill="#334155">{ln}</text>')
    p.append(f'<line x1="{bx0+12}" y1="{sy_base}" x2="{div_x-10}" y2="{sy_base}" stroke="#64748b" stroke-width="0.9"/>')

    # Right sub-panel: Interleaved A/B/A delta_ms (M%128 pad vs M%16 tight)
    p.append(f'<text x="{div_x+120}" y="{by0+16}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f766e">Interleaved A/B/A Δ (M%128 vs M%16)</text>')
    y_zero = by0 + 86
    p.append(f'<line x1="{div_x+16}" y1="{y_zero}" x2="{bx0+bw-14}" y2="{y_zero}" stroke="#334155" stroke-width="1.0"/>')
    p.append(f'<text x="{div_x+13}" y="{y_zero+3}" text-anchor="end" font-size="7.4" fill="#475569">0</text>')
    for tick_v, tick_l in [(4, "+4ms"), (-4, "−4ms")]:
        yt = y_zero - tick_v * 9.5
        p.append(f'<line x1="{div_x+16}" y1="{yt:.1f}" x2="{bx0+bw-14}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        p.append(f'<text x="{div_x+13}" y="{yt+3:.1f}" text-anchor="end" font-size="7.0" fill="#64748b">{tick_l}</text>')

    aba_pts = [
        ("S=28,000", 1.15, "#f59e0b", "+1.15 ms"),
        ("S=50,688", -3.20, "#64748b", "−3.20 ms*"),
        ("S=57,740", 0.01, "#0f766e", "+0.01 ms!"),
    ]
    for idx, (lbl, dv, col, note) in enumerate(aba_pts):
        x = div_x + 36 + idx * 68
        h_d = abs(dv) * 9.5
        if dv >= 0:
            y = y_zero - max(h_d, 2.5)
            ty = y - 4
        else:
            y = y_zero
            ty = y + h_d + 10
        p.append(f'<rect x="{x}" y="{y:.1f}" width="38" height="{max(h_d, 2.5):.1f}" rx="2" fill="{col}"/>')
        p.append(f'<text x="{x+19}" y="{ty:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{col}">{note}</text>')
        p.append(f'<text x="{x+19}" y="{by0+bh-10}" text-anchor="middle" font-size="7.4" font-weight="600" fill="#334155">{lbl}</text>')

    # Bottom diagnosis callout under Panel B
    cy = by0 + bh + 12
    p.append(f'<rect x="{bx0}" y="{cy}" width="{bw}" height="104" rx="4" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>')
    p.append(f'<text x="{bx0+10}" y="{cy+15}" font-size="8.6" font-weight="700" fill="#92400e">Two Architectural Lessons for Consumer Blackwell (sm_121, 100 W TDP):</text>')
    p.append(f'<text x="{bx0+10}" y="{cy+31}" font-size="7.8" fill="#1e293b">1. <tspan font-weight="700" fill="#b91c1c">CUTLASS 3.x Sm120 FP8 Cliff:</tspan> OpClassTensorOp kind::f8f6f4 caps at 54.4 TF (1/4 rate).</text>')
    p.append(f'<text x="{bx0+18}" y="{cy+44}" font-size="7.8" fill="#1e293b">nsys showed cuBLASLt uses sm89_xmma m16n8k32 → CUTLASS 2.x Sm89 hits <tspan font-weight="700" fill="#0f766e">223.4 TF (98.2%)</tspan>.</text>')
    p.append(f'<text x="{bx0+10}" y="{cy+60}" font-size="7.8" fill="#1e293b">2. <tspan font-weight="700" fill="#92400e">Thermal Settling Illusion:</tspan> Sequential profiling mistook 100 W TDP clock droop (96.8→86 TF)</text>')
    p.append(f'<text x="{bx0+18}" y="{cy+73}" font-size="7.8" fill="#1e293b">for an 11.2% M%128 padding cliff. Interleaved A/B/A proved Δ=+0.01 ms @ S=57,740 → <tspan font-weight="700">REJECT</tspan>.</text>')
    p.append(f'<text x="{bx0+10}" y="{cy+92}" font-size="7.5" font-style="italic" fill="#475569">*At S=50,688, M%128 == M%16 (zero extra rows); −3.20 ms reflects run-to-run thermal noise only.</text>')

    p.append("</svg>")
    out = OUT / "fig1_sm121_roofline_and_traps.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig2_iie_architecture_and_uma_arena() -> Path:
    """Fig. 2: Unified-Memory Zero-Page-Cache .iie v1 Format, 6T O_DIRECT Loader, 30.59 GiB Arena & 50L CUDA Graph."""
    W, H = 1060, 326
    p = [svg_header(W, H)]
    p.append(
        '<defs>'
        '<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/></marker>'
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker>'
        '</defs>'
    )
    p.append(
        '<text x="530" y="19" text-anchor="middle" font-size="13.0" font-weight="700" fill="#0f172a">'
        'iie-h3-c Unified-Memory Architecture: Zero-Page-Cache O_DIRECT Loader, 30.59 GiB Arena &amp; Zero-Sync 50L CUDA Graphs</text>'
    )

    # Top row: 4-stage pipeline flow
    # Box 1: .iie v1 Binary on NVMe
    b1x, b1y, b1w, b1h = 16, 36, 214, 152
    p.append(f'<rect x="{b1x}" y="{b1y}" width="{b1w}" height="{b1h}" rx="5" fill="#f8fafc" stroke="#334155" stroke-width="1.3"/>')
    p.append(f'<rect x="{b1x}" y="{b1y}" width="{b1w}" height="24" rx="5" fill="#1e293b"/>')
    p.append(f'<rect x="{b1x}" y="{b1y+16}" width="{b1w}" height="8" fill="#1e293b"/>')
    p.append(f'<text x="{b1x+b1w/2:.1f}" y="{b1y+16}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#ffffff">1. Packed .iie v1 Binary (24.515 GiB)</text>')
    lines1 = [
        ("4 KB Fixed Header", "CRC32 + SHA-256"),
        ("Globals + 2L Refiner", "FP32 / BF16 · V₂₄ basis"),
        ("4 Boundary Blks {0,1,48,49}", "Pure BF16"),
        ("46 Middle Blks {2..47}", "FP8 qkv/out/fc1 + BF16 fc2"),
        ("Rank-24 FoldedAdaLN", "26.01 → 0.23 GiB"),
        ("Pre-merged LoRAs + E1", "679/679 Bit-Exact"),
    ]
    for i, (k, v) in enumerate(lines1):
        yy = b1y + 39 + i * 18.5
        p.append(f'<rect x="{b1x+7}" y="{yy-10}" width="{b1w-14}" height="15.5" rx="2" fill="#e2e8f0"/>')
        p.append(f'<text x="{b1x+11}" y="{yy+1}" font-size="7.3" font-weight="700" fill="#0f172a">{k}</text>')
        p.append(f'<text x="{b1x+b1w-11}" y="{yy+1}" text-anchor="end" font-size="7.1" fill="#334155">{v}</text>')

    # Arrow 1 -> 2
    p.append(f'<line x1="{b1x+b1w}" y1="{b1y+76}" x2="{b1x+b1w+30}" y2="{b1y+76}" stroke="#0f766e" stroke-width="2" marker-end="url(#arr-teal)"/>')
    p.append(f'<text x="{b1x+b1w+15}" y="{b1y+67}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#0f766e">NVMe</text>')

    # Box 2: 6-Thread O_DIRECT Loader
    b2x, b2y, b2w, b2h = 262, 36, 198, 152
    p.append(f'<rect x="{b2x}" y="{b2y}" width="{b2w}" height="{b2h}" rx="5" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.4"/>')
    p.append(f'<rect x="{b2x}" y="{b2y}" width="{b2w}" height="24" rx="5" fill="#0f766e"/>')
    p.append(f'<rect x="{b2x}" y="{b2y+16}" width="{b2w}" height="8" fill="#0f766e"/>')
    p.append(f'<text x="{b2x+b2w/2:.1f}" y="{b2y+16}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#ffffff">2. 6-Thread O_DIRECT Loader</text>')
    p.append(f'<text x="{b2x+10}" y="{b2y+41}" font-size="7.9" font-weight="700" fill="#0f766e">Zero Linux Page-Cache Bloat</text>')
    p.append(f'<text x="{b2x+10}" y="{b2y+54}" font-size="7.4" fill="#1e293b">• 6 POSIX pread(O_DIRECT) workers</text>')
    p.append(f'<text x="{b2x+10}" y="{b2y+66}" font-size="7.4" fill="#1e293b">• 2×16 MiB 4K-aligned pinned ring</text>')
    p.append(f'<text x="{b2x+10}" y="{b2y+78}" font-size="7.4" fill="#1e293b">• Overlapped cudaMemcpyAsync</text>')
    p.append(f'<text x="{b2x+10}" y="{b2y+90}" font-size="7.4" fill="#1e293b">• Reuses identical 24.52 GiB arena</text>')
    p.append(f'<rect x="{b2x+8}" y="{b2y+100}" width="{b2w-16}" height="44" rx="3" fill="#ffffff" stroke="#0f766e" stroke-width="0.9"/>')
    p.append(f'<text x="{b2x+b2w/2:.1f}" y="{b2y+114}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#0f766e">Cold: 5.54 s · Hot-Swap: 4.69 s</text>')
    p.append(f'<text x="{b2x+b2w/2:.1f}" y="{b2y+126}" text-anchor="middle" font-size="7.4" fill="#334155">5.61 GB/s (6–9× faster than Python)</text>')
    p.append(f'<text x="{b2x+b2w/2:.1f}" y="{b2y+138}" text-anchor="middle" font-size="7.1" fill="#475569">Avoids +24.5 GiB UMA double-count!</text>')

    # Arrow 2 -> 3
    p.append(f'<line x1="{b2x+b2w}" y1="{b2y+76}" x2="{b2x+b2w+28}" y2="{b2y+76}" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>')
    p.append(f'<text x="{b2x+b2w+14}" y="{b2y+67}" text-anchor="middle" font-size="7.1" font-weight="700" fill="#334155">H2D</text>')

    # Box 3: Strictly Bounded 30.59 GiB GPU Arena
    b3x, b3y, b3w, b3h = 490, 36, 262, 152
    p.append(f'<rect x="{b3x}" y="{b3y}" width="{b3w}" height="{b3h}" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.4"/>')
    p.append(f'<rect x="{b3x}" y="{b3y}" width="{b3w}" height="24" rx="5" fill="#1d4ed8"/>')
    p.append(f'<rect x="{b3x}" y="{b3y+16}" width="{b3w}" height="8" fill="#1d4ed8"/>')
    p.append(f'<text x="{b3x+b3w/2:.1f}" y="{b3y+16}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#ffffff">3. Fixed 30.59 GiB GPU Arena (max S=60k)</text>')

    # Sub-blocks inside Box 3
    p.append(f'<rect x="{b3x+8}" y="{b3y+31}" width="{b3w-16}" height="24" rx="3" fill="#1e40af"/>')
    p.append(f'<text x="{b3x+b3w/2:.1f}" y="{b3y+46}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#ffffff">Contiguous WeightArena: 24.52 GiB (in-place reload)</text>')

    p.append(f'<rect x="{b3x+8}" y="{b3y+60}" width="{b3w-16}" height="23" rx="3" fill="#0284c7"/>')
    p.append(f'<text x="{b3x+b3w/2:.1f}" y="{b3y+74}" text-anchor="middle" font-size="7.5" font-weight="700" fill="#ffffff">Permanent: d_x, RoPE, d_exact_mask, 3-Slot Solver</text>')

    # Slab A & Slab B side by side
    sw = (b3w - 22) / 2
    p.append(f'<rect x="{b3x+8}" y="{b3y+88}" width="{sw:.1f}" height="56" rx="3" fill="#ffffff" stroke="#1d4ed8" stroke-width="1"/>')
    p.append(f'<text x="{b3x+8+sw/2:.1f}" y="{b3y+100}" text-anchor="middle" font-size="7.6" font-weight="700" fill="#1d4ed8">Slab A (Aliased 2.58 GB)</text>')
    p.append(f'<text x="{b3x+8+sw/2:.1f}" y="{b3y+112}" text-anchor="middle" font-size="7.0" fill="#334155">d_qkv_out ↔ d_attn_out</text>')
    p.append(f'<text x="{b3x+8+sw/2:.1f}" y="{b3y+123}" text-anchor="middle" font-size="7.0" fill="#334155">↔ d_gate_bf16</text>')
    p.append(f'<text x="{b3x+8+sw/2:.1f}" y="{b3y+134}" text-anchor="middle" font-size="7.0" fill="#334155">↔ d_gather_f32</text>')

    sx2 = b3x + 14 + sw
    p.append(f'<rect x="{sx2:.1f}" y="{b3y+88}" width="{sw:.1f}" height="56" rx="3" fill="#ffffff" stroke="#0f766e" stroke-width="1"/>')
    p.append(f'<text x="{sx2+sw/2:.1f}" y="{b3y+100}" text-anchor="middle" font-size="7.6" font-weight="700" fill="#0f766e">Slab B (Aliased 3.01 GB)</text>')
    p.append(f'<text x="{sx2+sw/2:.1f}" y="{b3y+112}" text-anchor="middle" font-size="7.0" fill="#334155">View 1: Q+K+V+SolWS</text>')
    p.append(f'<text x="{sx2+sw/2:.1f}" y="{b3y+123}" text-anchor="middle" font-size="7.0" fill="#334155">View 2: branch+x_norm</text>')
    p.append(f'<text x="{sx2+sw/2:.1f}" y="{b3y+134}" text-anchor="middle" font-size="7.0" fill="#0f766e">+ swiglu (in-place!)</text>')

    # Arrow 3 -> 4
    p.append(f'<line x1="{b3x+b3w}" y1="{b3y+76}" x2="{b3x+b3w+28}" y2="{b3y+76}" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>')
    p.append(f'<text x="{b3x+b3w+14}" y="{b3y+67}" text-anchor="middle" font-size="7.0" font-weight="700" fill="#334155">Graph</text>')

    # Box 4: Zero-Host-Sync 50L CUDA Graph
    b4x, b4y, b4w, b4h = 782, 36, 262, 152
    p.append(f'<rect x="{b4x}" y="{b4y}" width="{b4w}" height="{b4h}" rx="5" fill="#f8fafc" stroke="#0f766e" stroke-width="1.4"/>')
    p.append(f'<rect x="{b4x}" y="{b4y}" width="{b4w}" height="24" rx="5" fill="#0f766e"/>')
    p.append(f'<rect x="{b4x}" y="{b4y+16}" width="{b4w}" height="8" fill="#0f766e"/>')
    p.append(f'<text x="{b4x+b4w/2:.1f}" y="{b4y+16}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#ffffff">4. Zero-Host-Sync 50L CUDA Graph</text>')
    g_steps = [
        ("Fixed M_t=4 Timetable + d_e1_alpha", "set_f32_{1,4} · 0 recapture"),
        ("Blocks {0,1,48,49}: Pure BF16", "cuDNN 9.20 SDPA (93.6 TF)"),
        ("Blocks {2..47}: Fused Norm+DynFP8", "atomicMax + auto-reset"),
        ("1-Warp QKV+QKNorm+RoPE+SolPre", "__shfl_sync(±12) · 0.0 err"),
        ("CuTe AOT Sol-Attn sm_120", "Exact-Prefix · −4.3 ms/call"),
        ("Sm89 FC1+SwiGLU → BF16 FC2", "223.4 TF · GPU Solver"),
    ]
    for i, (k, v) in enumerate(g_steps):
        yy = b4y + 39 + i * 18.5
        p.append(f'<text x="{b4x+8}" y="{yy}" font-size="7.4" font-weight="700" fill="#0f172a">{k}</text>')
        p.append(f'<text x="{b4x+b4w-8}" y="{yy}" text-anchor="end" font-size="7.0" fill="#0f766e">{v}</text>')

    # Bottom row: Unified Memory Map across the 121.63 GiB GB10 Pool (Before vs After Gate 5 v2)
    my = 204
    p.append(f'<rect x="16" y="{my}" width="1028" height="110" rx="5" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.1"/>')
    p.append(
        f'<text x="28" y="{my+17}" font-size="9.4" font-weight="700" fill="#0f172a">'
        'Unified-Memory Pool Accounting on Co-Resident Dell Pro Max GB10 (121.63 GiB Usable LPDDR5X): −38.0 GiB Peak Reduction</text>'
    )

    bar_x, bar_w = 198, 760
    max_g = 122.0

    # Bar 1: Before (PyTorch + FP32 Sol-VAE + 36L Decoder = 121.30 GiB OOM Wall!)
    y1 = my + 28
    p.append(f'<text x="{bar_x-8}" y="{y1+14}" text-anchor="end" font-size="8.2" font-weight="700" fill="#b91c1c">Before (1080p OOM Wall)</text>')
    segs1 = [
        (24.5, "#64748b", ":8080 iie+OS 24.5G"),
        (30.6, "#1d4ed8", "DiT Arena 30.6G"),
        (9.03, "#ef4444", "36L 9.0"),
        (6.03, "#f97316", "FP32 6.0"),
        (27.02, "#dc2626", "Unchunked VAE 27.0G"),
        (24.12, "#fca5a5", "PyTorch/Cache 24.1G"),
    ]
    xc = bar_x
    for g, col, lbl in segs1:
        sw_g = (g / max_g) * bar_w
        p.append(f'<rect x="{xc:.1f}" y="{y1}" width="{sw_g:.1f}" height="22" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
        tc = "#ffffff" if col != "#fca5a5" else "#7f1d1d"
        if sw_g > 36:
            p.append(f'<text x="{xc+sw_g/2:.1f}" y="{y1+14}" text-anchor="middle" font-size="7.1" font-weight="700" fill="{tc}">{lbl}</text>')
        xc += sw_g
    p.append(f'<text x="{xc+5:.1f}" y="{y1+14}" font-size="8.2" font-weight="700" fill="#b91c1c">121.30 GiB!</text>')

    # Bar 2: After Hard Gate 5 v2 (83.35 GiB Peak, 38.3 GiB Free Headroom!)
    y2 = my + 58
    p.append(f'<text x="{bar_x-8}" y="{y2+14}" text-anchor="end" font-size="8.2" font-weight="700" fill="#0f766e">After Optimization (Native C)</text>')
    segs2 = [
        (24.5, "#64748b", ":8080 iie-gb10 + OS 24.5G"),
        (30.59, "#0f766e", "iie-h3-c Fixed Arena 30.59G"),
        (7.09, "#0284c7", "7.1G"),
        (16.25, "#10b981", "BF16 Sol-VAE c=10 (16.3G)"),
        (4.92, "#93c5fd", "4.9"),
    ]
    xc = bar_x
    for g, col, lbl in segs2:
        sw_g = (g / max_g) * bar_w
        p.append(f'<rect x="{xc:.1f}" y="{y2}" width="{sw_g:.1f}" height="22" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
        tc = "#ffffff" if col != "#93c5fd" else "#1e3a8a"
        if sw_g > 28:
            p.append(f'<text x="{xc+sw_g/2:.1f}" y="{y2+14}" text-anchor="middle" font-size="7.1" font-weight="700" fill="{tc}">{lbl}</text>')
        xc += sw_g
    # Free headroom zone
    x_ceil = bar_x + (121.63 / max_g) * bar_w
    p.append(f'<rect x="{xc:.1f}" y="{y2}" width="{x_ceil-xc:.1f}" height="22" fill="#ecfdf5" stroke="#0f766e" stroke-dasharray="3,2"/>')
    p.append(f'<text x="{(xc+x_ceil)/2:.1f}" y="{y2+14}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#0f766e">38.28 GiB Free Headroom!</text>')
    p.append(f'<text x="{x_ceil+5:.1f}" y="{y2+14}" font-size="8.2" font-weight="700" fill="#0f766e">83.35 GiB</text>')

    # 121.63 GiB vertical line
    p.append(f'<line x1="{x_ceil:.1f}" y1="{y1-4}" x2="{x_ceil:.1f}" y2="{y2+26}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,2"/>')
    p.append(
        f'<text x="530" y="{my+99}" text-anchor="middle" font-size="7.7" fill="#334155">'
        'Dropped unused 9.03 GiB 36L vae.decoder + cast Sol-VAE blocks to BF16 (6.03→3.06 GiB, +13.3% faster, 53.48 dB) + chunk=10 1080p decode (45.26 dB) → 0.0 GiB drift J2–J6.</text>'
    )

    p.append("</svg>")
    out = OUT / "fig2_iie_architecture_and_uma_arena.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig3_kernel_fusion_and_e2e_speedups() -> Path:
    """Fig. 3: Phase 3 Interleaved A/B/A Per-Layer Fusion Savings + Full 50L Gate 4/5 End-to-End Speedups."""
    W, H = 1060, 330
    p = [svg_header(W, H)]
    p.append(
        '<text x="530" y="19" text-anchor="middle" font-size="13.0" font-weight="700" fill="#0f172a">'
        'Interleaved A/B/A Kernel Fusions (−28.99 ms/L) &amp; Full 50-Layer End-to-End Denoise Speedup (Up to 1.86×)</text>'
    )

    # ---- Panel A: Stacked Per-Layer Savings across S=28,000, S=50,688, S=57,740 ----
    ax0, ay0, aw, ah = 56, 52, 430, 224
    p.append(
        f'<text x="{ax0+aw/2:.1f}" y="39" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">'
        '(a) Interleaved A/B/A Per-Layer Kernel Savings (ms / layer)</text>'
    )
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_s = 40.0
    for tk in [0, 10, 20, 30, 40]:
        yt = ay0 + ah * (1.0 - tk / ymax_s)
        p.append(f'<line x1="{ax0}" y1="{yt:.1f}" x2="{ax0+aw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{ax0-6}" y="{yt+3:.1f}" text-anchor="end" font-size="8.4" fill="#475569">{tk}</text>')
    p.append(
        f'<text x="{ax0-34}" y="{ay0+ah/2:.1f}" text-anchor="middle" font-size="9.0" font-weight="600" fill="#0f172a" '
        f'transform="rotate(-90 {ax0-34} {ay0+ah/2:.1f})">Latency Saved (ms / layer) ↑</text>'
    )

    # Exact ledger.jsonl Exp 3.2, 3.3b, 3.4b values
    groups = [
        ("720p\nS = 28,000", [6.10, 5.56, 2.31], 13.97),
        ("1080p Ref\nS = 50,688", [10.64, 9.76, 3.79], 24.19),
        ("Real 1080p 90f\nS = 57,740", [13.27, 11.26, 4.46], 28.99),
    ]
    colors_a = ["#0f766e", "#0284c7", "#6366f1"]
    names_a = [
        "CUTLASS Sm89 FC1+SwiGLU (−2.91 GB)",
        "1-Warp uint2 QKV+RoPE+SolPre (0.0 err)",
        "Fused GateRes+Norm2+AdaLN+DynFP8",
    ]
    bw_a = 84
    gap_a = (aw - 3 * bw_a) / 4
    for gi, (lbl, vals, tot) in enumerate(groups):
        x = ax0 + gap_a + gi * (bw_a + gap_a)
        yc = ay0 + ah
        for v, col in zip(vals, colors_a):
            sh = (v / ymax_s) * ah
            yc -= sh
            p.append(f'<rect x="{x:.1f}" y="{yc:.1f}" width="{bw_a}" height="{sh:.1f}" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
            if sh > 14:
                p.append(f'<text x="{x+bw_a/2:.1f}" y="{yc+sh/2+3:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#ffffff">−{v:.2f}</text>')
        p.append(f'<text x="{x+bw_a/2:.1f}" y="{yc-5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#0f172a">−{tot:.2f} ms/L</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{x+bw_a/2:.1f}" y="{ay0+ah+13+li*10:.1f}" text-anchor="middle" font-size="8.1" font-weight="600" fill="#1e293b">{ln}</text>')

    # Legend inside top-left of Panel A (cleanly above all bar labels!)
    lx, ly = ax0 + 8, ay0 + 5
    p.append(f'<rect x="{lx}" y="{ly}" width="240" height="46" rx="3" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="0.8"/>')
    for oi, (nm, col) in enumerate(zip(names_a, colors_a)):
        p.append(f'<rect x="{lx+6}" y="{ly+5+oi*13.5:.1f}" width="9" height="7.5" rx="1" fill="{col}"/>')
        p.append(f'<text x="{lx+19}" y="{ly+11.5+oi*13.5:.1f}" font-size="7.3" font-weight="600" fill="#1e293b">{nm}</text>')

    # ---- Panel B: Full 50-Layer End-to-End Denoise Time (PyTorch Sprint-2 vs iie-h3-c) ----
    bx0, by0, bw, bh = 548, 52, 496, 224
    p.append(
        f'<text x="{bx0+bw/2:.1f}" y="39" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">'
        '(b) Full 50L End-to-End Denoise Time: Compiled PyTorch vs. iie-h3-c (s)</text>'
    )
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_e = 2550.0
    for tk in [0, 500, 1000, 1500, 2000, 2500]:
        yt = by0 + bh * (1.0 - tk / ymax_e)
        p.append(f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx0+bw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{bx0-6}" y="{yt+3:.1f}" text-anchor="end" font-size="8.2" fill="#475569">{tk}s</text>')

    e2e_groups = [
        ("720p Previs\n12 NFE · 31.4k", 291.23, 242.07, 222.40, "1.20×", "39.02 dB"),
        ("720p Cinema\n23 NFE · 31.4k", 571.19, 473.58, None, "1.21×", "41.76 dB"),
        ("1080p Previs\n12 NFE · 59.4k", 702.50, 617.98, 593.00, "1.14×", "30.88 dB*"),
        ("1080p Cinema\n23 NFE · 59.4k", 2271.04, 1270.19, 1218.14, "1.79× / 1.86×!", "−16.7 min"),
    ]
    g_w = bw / len(e2e_groups)
    for gi, (lbl, pt_s, c_s, live_s, sp_txt, note) in enumerate(e2e_groups):
        gx = bx0 + gi * g_w + 16
        bw_b = 27 if live_s is not None else 36
        # PyTorch bar
        h1 = (pt_s / ymax_e) * bh
        p.append(f'<rect x="{gx:.1f}" y="{by0+bh-h1:.1f}" width="{bw_b}" height="{h1:.1f}" rx="2" fill="#94a3b8"/>')
        p.append(f'<text x="{gx+bw_b/2:.1f}" y="{by0+bh-h1-4:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#475569">{pt_s:.0f}s</text>')
        # Gate 4 Native C bar (GB10 #2)
        x2 = gx + bw_b + 4
        h2 = (c_s / ymax_e) * bh
        p.append(f'<rect x="{x2:.1f}" y="{by0+bh-h2:.1f}" width="{bw_b}" height="{h2:.1f}" rx="2" fill="#0f766e"/>')
        p.append(f'<text x="{x2+bw_b/2:.1f}" y="{by0+bh-h2-4:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#0f766e">{c_s:.0f}s</text>')
        # Gate 5 Live bar (GB10 #1) if measured
        if live_s is not None:
            x3 = x2 + bw_b + 4
            h3 = (live_s / ymax_e) * bh
            p.append(f'<rect x="{x3:.1f}" y="{by0+bh-h3:.1f}" width="{bw_b}" height="{h3:.1f}" rx="2" fill="#0284c7"/>')
            p.append(f'<text x="{x3+bw_b/2:.1f}" y="{by0+bh-h3-4:.1f}" text-anchor="middle" font-size="7.0" font-weight="700" fill="#0284c7">{live_s:.0f}s</text>')
            cx = gx + (3 * bw_b + 8) / 2
        else:
            cx = gx + (2 * bw_b + 4) / 2

        # Speedup badge above the group
        y_badge = by0 + bh - max(h1, h2) - 24
        if gi == 3:
            # Position cleanly above the teal (1270s) and blue (1218s) bars, well clear of gray 2271s bar!
            bx_b = x2 + bw_b + 2
            by_b = by0 + bh - h2 - 44
            p.append(f'<rect x="{bx_b-33:.1f}" y="{by_b:.1f}" width="66" height="26" rx="3" fill="#ecfdf5" stroke="#0f766e" stroke-width="1"/>')
            p.append(f'<text x="{bx_b:.1f}" y="{by_b+11:.1f}" text-anchor="middle" font-size="7.3" font-weight="700" fill="#0f766e">1.79×/1.86×</text>')
            p.append(f'<text x="{bx_b:.1f}" y="{by_b+21:.1f}" text-anchor="middle" font-size="7.1" font-weight="600" fill="#0f766e">−16.7 min</text>')
        else:
            p.append(f'<text x="{cx:.1f}" y="{y_badge+3:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#0f766e">{sp_txt}</text>')
            p.append(f'<text x="{cx:.1f}" y="{y_badge+12:.1f}" text-anchor="middle" font-size="7.0" fill="#334155">{note}</text>')

        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{cx:.1f}" y="{by0+bh+13+li*10:.1f}" text-anchor="middle" font-size="7.6" font-weight="600" fill="#1e293b">{ln}</text>')

    # Legend in Panel B top-left
    lx2, ly2 = bx0 + 8, by0 + 7
    p.append(f'<rect x="{lx2}" y="{ly2}" width="215" height="44" rx="3" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="0.8"/>')
    leg_b = [
        ("#94a3b8", "Compiled PyTorch Baseline (Offline)"),
        ("#0f766e", "iie-h3-c Native CUDA Graph (Offline)"),
        ("#0284c7", "iie-h3-c Live HTTP Co-Resident Server"),
    ]
    for oi, (col, nm) in enumerate(leg_b):
        p.append(f'<rect x="{lx2+6}" y="{ly2+5+oi*13:.1f}" width="9" height="7.5" rx="1" fill="{col}"/>')
        p.append(f'<text x="{lx2+19}" y="{ly2+11.5+oi*13:.1f}" font-size="7.2" font-weight="600" fill="#1e293b">{nm}</text>')

    p.append(
        '<text x="530" y="320" text-anchor="middle" font-size="7.7" fill="#475569">'
        '*1080p previs_fast matches PT(fp32_inv_sa) to 30.88 dB (V_cos=0.9905, A_cos=0.99982), closer than PT self-control (29.03 dB); Graph vs Eager maxAbs=0.0.</text>'
    )
    p.append("</svg>")
    out = OUT / "fig3_kernel_fusion_and_e2e_speedups.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig4_dense_visual_parity_plate() -> Path:
    """Fig. 4: Visual Parity Plate featuring canonical 1080p Q2 Conference Room full-filter showcase + Gate 4 720p/1080p & Gate 5 Ref2VA."""
    W = 2160
    im_q2 = Image.open(MEDIA / "q2_conference_1080p_pt_vs_native_c.png").convert("RGB")
    im_720 = Image.open(MEDIA / "gate4_720p_final_cinema_pt_vs_c.png").convert("RGB")
    im_1080_pv = Image.open(MEDIA / "gate4_1080p_previs_fast_fp32invsa_vs_c.png").convert("RGB")
    im_ref3 = Image.open(MEDIA / "gate5_job5_720p_3ref_ref2va_strip.png").convert("RGB")

    r1_w = 2120
    r1_h = int(round(im_q2.height * (r1_w / im_q2.width)))       # 878 px
    cw = 1048
    gap = 24
    r2_h = int(round(im_720.height * (cw / im_720.width)))       # 288 px
    r3_w = 2120
    r3_h = int(round(im_ref3.height * (r3_w / im_ref3.width)))   # 194 px

    hdr_h = 34
    H = 48 + (hdr_h + r1_h) + 14 + (hdr_h + r2_h) + 14 + (hdr_h + r3_h) + 28
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fl = lf(FONT_BOLD, 17)
    fb = lf(FONT_BOLD, 15)
    fr = lf(FONT_REG, 14)

    d.text(
        (20, 11),
        "Native 1080p Full-Filter Cinema Parity (Q2 Conference Room), Lyapunov Control & Live 3-Ref Ref2VA",
        fill=(15, 23, 42),
        font=ft,
    )

    def draw_split_badges(x0: int, y0: int, w: int, h: int, left_txt: str, right_txt: str, right_col: tuple[int, int, int]) -> None:
        mx = x0 + w // 2
        d.line([(mx, y0), (mx, y0 + h)], fill=(250, 204, 21), width=3)
        lw = int(d.textlength(left_txt, font=fb)) + 16
        d.rectangle([x0 + 8, y0 + 8, x0 + 8 + lw, y0 + 32], fill=(15, 23, 42))
        d.text((x0 + 16, y0 + 11), left_txt, fill=(255, 255, 255), font=fb)
        rw = int(d.textlength(right_txt, font=fb)) + 16
        d.rectangle([mx + 8, y0 + 8, mx + 8 + rw, y0 + 32], fill=right_col)
        d.text((mx + 16, y0 + 11), right_txt, fill=(255, 255, 255), font=fb)

    # Row 1 (Hero): Canonical 1080p Q2 Conference Room 3-shot full-filter showcase
    y1 = 48
    d.rectangle([20, y1, 20 + r1_w, y1 + hdr_h + r1_h], outline=(15, 118, 110), width=3)
    d.rectangle([20, y1, 20 + r1_w, y1 + hdr_h], fill=(15, 23, 42))
    d.text(
        (32, y1 + 7),
        "(a) Canonical 1080p Q2 Conference Room (gold-04, 90f, seed=51281, ALL Filters): 1.20× Faster (1249.4 vs 1498.5 s) · −7.35 GiB · Shot-1 34.62 dB · cuts=[48,84]",
        fill=(255, 255, 255),
        font=fl,
    )
    canvas.paste(im_q2.resize((r1_w, r1_h), Image.Resampling.LANCZOS), (20, y1 + hdr_h))

    # Row 2: Two side-by-side Gate 4 cards (720p final_cinema + 1080p previs_fast Lyapunov control)
    y2 = y1 + hdr_h + r1_h + 14
    d.rectangle([20, y2, 20 + cw, y2 + hdr_h + r2_h], outline=(15, 118, 110), width=2)
    d.rectangle([20, y2, 20 + cw, y2 + hdr_h], fill=(15, 118, 110))
    d.text((32, y2 + 7), "(b) 720p final_cinema (23 NFE, S=31,416): 1.21× · PSNR 41.76 dB · SSIM 0.9844", fill=(255, 255, 255), font=fl)
    canvas.paste(im_720.resize((cw, r2_h), Image.Resampling.LANCZOS), (20, y2 + hdr_h))
    draw_split_badges(20, y2 + hdr_h, cw, r2_h, "Compiled PyTorch (571.19 s)", "iie-h3-c Native C (473.58 s)", (15, 118, 110))

    x2b = 20 + cw + gap
    d.rectangle([x2b, y2, x2b + cw, y2 + hdr_h + r2_h], outline=(29, 78, 216), width=2)
    d.rectangle([x2b, y2, x2b + cw, y2 + hdr_h], fill=(29, 78, 216))
    d.text((x2b + 12, y2 + 7), "(c) 1080p previs_fast Lyapunov Control (12 NFE): 30.88 dB · V_cos 0.9905 · A_cos 0.99982", fill=(255, 255, 255), font=fl)
    canvas.paste(im_1080_pv.resize((cw, r2_h), Image.Resampling.LANCZOS), (x2b, y2 + hdr_h))
    draw_split_badges(x2b, y2 + hdr_h, cw, r2_h, "PT(fp32_inv_sa) Control", "iie-h3-c Native C (617.98 s)", (29, 78, 216))

    # Row 3: Live 3-Ref Ref2VA strip
    y3 = y2 + hdr_h + r2_h + 14
    d.rectangle([20, y3, 20 + r3_w, y3 + hdr_h + r3_h], outline=(2, 132, 199), width=2)
    d.rectangle([20, y3, 20 + r3_w, y3 + hdr_h], fill=(2, 132, 199))
    d.text(
        (32, y3 + 7),
        "(d) Live Co-Resident HTTP 720p 3-Ref <Picture 1..3> Ref2VA via h3_ref_previs_fast_turbo12_duo055.iie (4.73 s In-Place Hot-Swap · 288.44 s Denoise)",
        fill=(255, 255, 255),
        font=fl,
    )
    canvas.paste(im_ref3.resize((r3_w, r3_h), Image.Resampling.LANCZOS), (20, y3 + hdr_h))

    d.text(
        (20, H - 21),
        "Panel (a) stacks Duo 0.55 + E1 (k=8, α=1.0) + BF16 chunk=10 Sol-VAE + ARRI v2 + −58 dBFS room air + CPU post_refine (5/5 YuNet faces, 1/1 AIRGAPAI binder lock; halo 5.445 vs PT 5.955).",
        fill=(71, 85, 105),
        font=fr,
    )

    out = OUT / "fig4_dense_visual_parity_plate.png"
    canvas.save(out, optimize=True)
    return out


def build_fig5_openvdn_online_lse_and_vram() -> Path:
    """Fig. 5: Zero-Copy Online-LSE cuDNN 9.20 WindowSDPA Architecture & Phase 6B / Gate 5 VRAM Savings."""
    W, H = 1060, 336
    p = [svg_header(W, H)]
    p.append(
        '<defs>'
        '<marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/></marker>'
        '<marker id="arr2-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker>'
        '</defs>'
    )
    p.append(
        '<text x="530" y="19" text-anchor="middle" font-size="13.0" font-weight="700" fill="#0f172a">'
        'Native CUDA OpenVDN (libiie_h3_openvdn.so): Zero-Copy Online-LSE WindowSDPA &amp; Long-Take Memory Collapse</text>'
    )

    # ---- Panel A: Zero-Copy Online-LSE cuDNN 9.20 WindowSDPA Dataflow ----
    ax0, ay0, aw, ah = 16, 40, 502, 282
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    p.append(
        f'<text x="{ax0+aw/2:.1f}" y="{ay0+17}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">'
        '(a) Zero-Copy Online-LSE cuDNN 9.20 WindowSDPA (Solving Missing FA4 on sm_121)</text>'
    )

    # Stock PyTorch problem strip
    p.append(f'<rect x="{ax0+10}" y="{ay0+26}" width="{aw-20}" height="32" rx="3" fill="#fef2f2" stroke="#dc2626" stroke-width="1"/>')
    p.append(f'<text x="{ax0+18}" y="{ay0+39}" font-size="7.9" font-weight="700" fill="#991b1b">Stock OpenVDN on sm_121 (No FA4):</text>')
    p.append(f'<text x="{ax0+18}" y="{ay0+52}" font-size="7.4" fill="#7f1d1d">Materializes concatenated KV copies per window → 1,051 ms/step &amp; +11.93 GiB/layer VRAM bloat!</text>')

    # Zero-copy layout box: KV_extra = [frame 0 | globals | frame F-1]
    p.append(f'<text x="{ax0+12}" y="{ay0+74}" font-size="8.0" font-weight="700" fill="#0f766e">Step 1 · Gather Shared KV_extra ONCE/layer (≤300 MB reusable scratch vs. 11.5–20 GiB):</text>')
    # Draw contiguous K, V bar + KV_extra bar
    kx, ky = ax0 + 14, ay0 + 81
    p.append(f'<rect x="{kx}" y="{ky}" width="248" height="22" rx="3" fill="#e2e8f0" stroke="#475569"/>')
    p.append(f'<rect x="{kx+66}" y="{ky+2}" width="112" height="18" rx="2" fill="#0284c7"/>')
    p.append(f'<text x="{kx+33}" y="{ky+14}" text-anchor="middle" font-size="7.0" fill="#334155">0 .. lo−1</text>')
    p.append(f'<text x="{kx+122}" y="{ky+14}" text-anchor="middle" font-size="7.3" font-weight="700" fill="#ffffff">Window [lo..hi] ZERO-COPY</text>')
    p.append(f'<text x="{kx+213}" y="{ky+14}" text-anchor="middle" font-size="7.0" fill="#334155">hi+1 .. F−1</text>')

    ex = kx + 266
    p.append(f'<rect x="{ex}" y="{ky}" width="208" height="22" rx="3" fill="#ffffff" stroke="#0f766e" stroke-width="1.2"/>')
    p.append(f'<rect x="{ex+2}" y="{ky+2}" width="62" height="18" rx="2" fill="#0f766e"/>')
    p.append(f'<rect x="{ex+66}" y="{ky+2}" width="74" height="18" rx="2" fill="#14b8a6"/>')
    p.append(f'<rect x="{ex+142}" y="{ky+2}" width="64" height="18" rx="2" fill="#0f766e"/>')
    p.append(f'<text x="{ex+33}" y="{ky+14}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#ffffff">Frame 0</text>')
    p.append(f'<text x="{ex+103}" y="{ky+14}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#ffffff">Globals</text>')
    p.append(f'<text x="{ex+174}" y="{ky+14}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#ffffff">Frame F−1</text>')

    # Two cuDNN 9.20 SDPA passes
    p1y = ay0 + 122
    p.append(f'<line x1="{kx+122}" y1="{ky+22}" x2="{kx+122}" y2="{p1y-2}" stroke="#0284c7" stroke-width="1.6" marker-end="url(#arr2)"/>')
    p.append(f'<line x1="{ex+104}" y1="{ky+22}" x2="{ex+104}" y2="{p1y-2}" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arr2-t)"/>')

    p.append(f'<rect x="{kx}" y="{p1y}" width="224" height="44" rx="4" fill="#eff6ff" stroke="#0284c7" stroke-width="1.2"/>')
    p.append(f'<text x="{kx+112}" y="{p1y+15}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#1d4ed8">Pass 1: cuDNN 9.20 BTHD SDPA</text>')
    p.append(f'<text x="{kx+112}" y="{p1y+27}" text-anchor="middle" font-size="7.3" fill="#1e293b">Q_chunk × K,V[win_lo..win_hi] (0-copy)</text>')
    p.append(f'<text x="{kx+112}" y="{p1y+39}" text-anchor="middle" font-size="7.3" font-weight="700" fill="#0284c7">→ (O₁ in-place, LSE₁)</text>')

    p.append(f'<rect x="{ex-16}" y="{p1y}" width="224" height="44" rx="4" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.2"/>')
    p.append(f'<text x="{ex+96}" y="{p1y+15}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#0f766e">Pass 2: cuDNN 9.20 BTHD SDPA</text>')
    p.append(f'<text x="{ex+96}" y="{p1y+27}" text-anchor="middle" font-size="7.3" fill="#1e293b">Q_chunk × contiguous KV_extra slice</text>')
    p.append(f'<text x="{ex+96}" y="{p1y+39}" text-anchor="middle" font-size="7.3" font-weight="700" fill="#0f766e">→ (O₂ tmp, LSE₂)</text>')

    # Online-LSE merge box
    my = p1y + 62
    p.append(f'<line x1="{kx+112}" y1="{p1y+44}" x2="{ax0+aw/2-35:.1f}" y2="{my-2}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr2)"/>')
    p.append(f'<line x1="{ex+96}" y1="{p1y+44}" x2="{ax0+aw/2+35:.1f}" y2="{my-2}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr2)"/>')

    p.append(f'<rect x="{ax0+14}" y="{my}" width="{aw-28}" height="42" rx="4" fill="#0f172a"/>')
    p.append(f'<text x="{ax0+aw/2:.1f}" y="{my+15}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#ffffff">Vectorized uint2 In-Place Online-LSE Merge (1 warp/(q,h), 256 B/warp)</text>')
    p.append(f'<text x="{ax0+aw/2:.1f}" y="{my+29}" text-anchor="middle" font-size="7.6" fill="#93c5fd">m = max(LSE₁, LSE₂)  ·  wₖ = e^(LSEₖ−m) / (e^(LSE₁−m) + e^(LSE₂−m))  ·  O_out = w₁O₁ + w₂O₂</text>')

    # Metric pills at bottom of Panel A
    py_bot = my + 50
    pills = [
        ("WindowSDPA: 1051→785 ms (1.34×)", "#0f766e"),
        ("−11.93 GiB/L · cos=0.999994", "#0284c7"),
        ("FrameStats: 134.9→68.2 ms (1.98×)", "#1d4ed8"),
    ]
    pw_p = (aw - 36) / 3
    for i, (txt, col) in enumerate(pills):
        px = ax0 + 14 + i * (pw_p + 4)
        p.append(f'<rect x="{px:.1f}" y="{py_bot}" width="{pw_p:.1f}" height="20" rx="3" fill="{col}"/>')
        p.append(f'<text x="{px+pw_p/2:.1f}" y="{py_bot+13}" text-anchor="middle" font-size="7.0" font-weight="700" fill="#ffffff">{txt}</text>')

    # ---- Panel B: Memory & Speed Comparison (14.38s Stock vs 6A vs 6B, and 25.00s Zero-Swap) ----
    bx0, by0, bw, bh = 532, 40, 512, 282
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    p.append(
        f'<text x="{bx0+bw/2:.1f}" y="{by0+17}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">'
        '(b) Peak CUDA VRAM &amp; Unified RAM Across Long-Take Regimes (GiB)</text>'
    )

    gx0, gy0, gw, gh = bx0 + 44, by0 + 36, bw - 60, 158
    p.append(f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1"/>')
    ymax_g = 122.0
    for tk in [0, 20, 40, 60, 80, 100, 120]:
        yt = gy0 + gh * (1.0 - tk / ymax_g)
        p.append(f'<line x1="{gx0}" y1="{yt:.1f}" x2="{gx0+gw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{gx0-5}" y="{yt+3:.1f}" text-anchor="end" font-size="8.0" fill="#475569">{tk}G</text>')

    # 80 GB H100 reference line
    y80 = gy0 + gh * (1.0 - 80.0 / ymax_g)
    p.append(f'<line x1="{gx0}" y1="{y80:.1f}" x2="{gx0+gw}" y2="{y80:.1f}" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4,2"/>')
    p.append(f'<text x="{gx0+gw-4}" y="{y80-4:.1f}" text-anchor="end" font-size="7.3" font-weight="700" fill="#dc2626">80 GiB H100 VRAM Limit</text>')

    vdn_bars = [
        ("14.38s Stock\n867.3s (1.00×)", 93.35, 71.90, "#94a3b8", "#dc2626"),
        ("14.38s Merged\n775.0s (1.12×)", 57.87, 38.61, "#60a5fa", "#0284c7"),
        ("14.38s Exact QKV\n734.8s (1.18×)", 59.55, 37.82, "#34d399", "#0f766e"),
        ("25.00s (600f)\n1393.5s (0-swap)", 72.99, 50.21, "#818cf8", "#4f46e5"),
    ]
    gstep = gw / len(vdn_bars)
    for gi, (lbl, ram_g, cuda_g, c_ram, c_cuda) in enumerate(vdn_bars):
        xc = gx0 + gi * gstep + 22
        bwb = 30
        h_ram = (ram_g / ymax_g) * gh
        h_cuda = (cuda_g / ymax_g) * gh
        p.append(f'<rect x="{xc:.1f}" y="{gy0+gh-h_ram:.1f}" width="{bwb}" height="{h_ram:.1f}" rx="2" fill="{c_ram}"/>')
        if 65.0 <= ram_g <= 84.0:
            p.append(f'<text x="{xc+bwb/2:.1f}" y="{gy0+gh-h_ram+11:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#ffffff">{ram_g:.1f}</text>')
        else:
            p.append(f'<text x="{xc+bwb/2:.1f}" y="{gy0+gh-h_ram-3:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#334155">{ram_g:.1f}</text>')
        p.append(f'<rect x="{xc+bwb+4:.1f}" y="{gy0+gh-h_cuda:.1f}" width="{bwb}" height="{h_cuda:.1f}" rx="2" fill="{c_cuda}"/>')
        if 65.0 <= cuda_g <= 84.0:
            p.append(f'<text x="{xc+bwb+4+bwb/2:.1f}" y="{gy0+gh-h_cuda+11:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#ffffff">{cuda_g:.1f}</text>')
        else:
            p.append(f'<text x="{xc+bwb+4+bwb/2:.1f}" y="{gy0+gh-h_cuda-3:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="{c_cuda}">{cuda_g:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{xc+bwb+2:.1f}" y="{gy0+gh+12+li*9.5:.1f}" text-anchor="middle" font-size="7.5" font-weight="600" fill="#1e293b">{ln}</text>')

    # Small legend cleanly at top-right open sky (zero overlap with 93.4 bar!)
    lx5 = gx0 + gw - 178
    p.append(f'<rect x="{lx5}" y="{gy0+5}" width="172" height="17" rx="2" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="0.7"/>')
    p.append(f'<rect x="{lx5+5}" y="{gy0+9.5}" width="8" height="8" fill="#34d399"/>')
    p.append(f'<text x="{lx5+16}" y="{gy0+16.5}" font-size="7.1" font-weight="600" fill="#1e293b">Peak Machine RAM</text>')
    p.append(f'<rect x="{lx5+95}" y="{gy0+9.5}" width="8" height="8" fill="#0f766e"/>')
    p.append(f'<text x="{lx5+106}" y="{gy0+16.5}" font-size="7.1" font-weight="600" fill="#1e293b">Peak CUDA</text>')

    # Bottom QKV Scale Ablation summary box in Panel B
    qby = gy0 + gh + 27
    p.append(f'<rect x="{bx0+12}" y="{qby}" width="{bw-24}" height="52" rx="4" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.1"/>')
    p.append(f'<text x="{bx0+20}" y="{qby+14}" font-size="8.0" font-weight="700" fill="#0f766e">QKV Scale Ablation &amp; Memory Breakdown (−34.1 GiB CUDA on 14.38 s):</text>')
    p.append(f'<text x="{bx0+20}" y="{qby+27}" font-size="7.4" fill="#1e293b">• Rank-24 FoldedAdaLN (−25.78 GiB) + Online-LSE WindowSDPA (−11.93 GiB) + SM89 FC1+SwiGLU (−6.2..10.6 GiB).</text>')
    p.append(f'<text x="{bx0+20}" y="{qby+40}" font-size="7.4" fill="#1e293b">• Reverting merged QKV FP8 scale → exact per-proj scales: <tspan font-weight="700" fill="#0f766e">V_cos 0.932→0.9520, A_cos 0.949→0.9925 (−4.6 GiB)</tspan>.</text>')

    p.append("</svg>")
    out = OUT / "fig5_openvdn_online_lse_and_vram.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig6_openvdn_visual_and_live_plate() -> Path:
    """Fig. 6: Phase 6B OpenVDN 14.38s Visual Parity (Stock vs Native CUDA) + Live Co-Resident HTTP Round-Trip Strip."""
    im_cmp = Image.open(MEDIA / "phase6b_14s_stock_vs_native.png").convert("RGB")
    im_live = Image.open(MEDIA / "live_http_long_take_14s_native_cuda_strip.png").convert("RGB")

    W = 2160
    pw = 2120
    h_cmp = int(round(im_cmp.height * (pw / im_cmp.width)))     # 606 px
    h_live = int(round(im_live.height * (pw / im_live.width)))  # 202 px
    hdr_h = 34
    H = 48 + (hdr_h + h_cmp) + 18 + (hdr_h + h_live) + 32

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fl = lf(FONT_BOLD, 17)
    fb = lf(FONT_BOLD, 15)
    fr = lf(FONT_REG, 14)

    d.text(
        (20, 11),
        "Native CUDA OpenVDN (libiie_h3_openvdn.so): 14.38 s Parity at Half VRAM & Live Co-Resident HTTP Round-Trip",
        fill=(15, 23, 42),
        font=ft,
    )

    # Panel (a): Stock vs Phase 6B Native CUDA 14.38s side-by-side
    y1 = 48
    d.rectangle([20, y1, 20 + pw, y1 + hdr_h + h_cmp], outline=(15, 118, 110), width=3)
    d.rectangle([20, y1, 20 + pw, y1 + hdr_h], fill=(15, 23, 42))
    d.text(
        (32, y1 + 7),
        "(a) 14.38 s OpenVDN (1344×768, 345f, T=108,040, 8 NFE): Stock PyTorch vs. Native CUDA (1.18× · −34.1 GiB CUDA · V_cos 0.9520 · A_cos 0.9925)",
        fill=(255, 255, 255),
        font=fl,
    )
    canvas.paste(im_cmp.resize((pw, h_cmp), Image.Resampling.LANCZOS), (20, y1 + hdr_h))
    mx = 20 + pw // 2
    d.line([(mx, y1 + hdr_h), (mx, y1 + hdr_h + h_cmp)], fill=(250, 204, 21), width=3)
    l_txt = "Stock OpenVDN · 867.26 s · 71.90 GiB CUDA · 93.35 GiB RAM"
    r_txt = "Native CUDA OpenVDN · 734.82 s · 37.82 GiB CUDA · 59.55 GiB RAM"
    lw = int(d.textlength(l_txt, font=fb)) + 18
    rw = int(d.textlength(r_txt, font=fb)) + 18
    d.rectangle([28, y1 + hdr_h + 10, 28 + lw, y1 + hdr_h + 36], fill=(15, 23, 42))
    d.text((37, y1 + hdr_h + 14), l_txt, fill=(255, 255, 255), font=fb)
    d.rectangle([mx + 10, y1 + hdr_h + 10, mx + 10 + rw, y1 + hdr_h + 36], fill=(15, 118, 110))
    d.text((mx + 19, y1 + hdr_h + 14), r_txt, fill=(255, 255, 255), font=fb)

    # Panel (b): Live HTTP 14.38s FL2VA -> native_c round-trip strip
    y2 = y1 + hdr_h + h_cmp + 18
    d.rectangle([20, y2, 20 + pw, y2 + hdr_h + h_live], outline=(2, 132, 199), width=2)
    d.rectangle([20, y2, 20 + pw, y2 + hdr_h], fill=(2, 132, 199))
    d.text(
        (32, y2 + 7),
        "(b) Live Co-Resident HTTP Round-Trip (Single Dell Pro Max GB10 + :8080): 14.38 s FL2VA (738.47 s) → Evict (112.5→45.5 GiB) → 5.71 s Reload → 41.01 s 640p",
        fill=(255, 255, 255),
        font=fl,
    )
    canvas.paste(im_live.resize((pw, h_live), Image.Resampling.LANCZOS), (20, y2 + hdr_h))

    d.text(
        (20, H - 22),
        "Exact per-projection FP8 Q/K/V scales preserve 1:1 rider identity, horse anatomy, and ice-cavern geometry at −34.1 GiB CUDA; live HTTP round-trip leaves :8080 iie-gb10 untouched.",
        fill=(71, 85, 105),
        font=fr,
    )

    out = OUT / "fig6_openvdn_visual_and_live_plate.png"
    canvas.save(out, optimize=True)
    return out


if __name__ == "__main__":
    outs = [
        build_fig1_sm121_roofline_and_traps(),
        build_fig2_iie_architecture_and_uma_arena(),
        build_fig3_kernel_fusion_and_e2e_speedups(),
        build_fig4_dense_visual_parity_plate(),
        build_fig5_openvdn_online_lse_and_vram(),
        build_fig6_openvdn_visual_and_live_plate(),
    ]
    for o in outs:
        print("Wrote & Validated:", o, f"({o.stat().st_size:,} bytes)")
