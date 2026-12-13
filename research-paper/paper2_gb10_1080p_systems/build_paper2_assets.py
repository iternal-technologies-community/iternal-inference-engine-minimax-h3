#!/usr/bin/env python3
"""Generate all 6 publication-grade full-width figures for Paper 2 (Dell Pro Max GB10 1080p Systems)."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OPT = REPO / "opt_h3_gb10"
STILLS = Path(os.environ.get("MINIMAX_H3_STILLS_DIR", str(REPO / "outputs" / "optimization_iterations" / "stills")))
OUT = REPO / "research-paper" / "paper2_gb10_1080p_systems" / "assets"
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


def build_fig1_roofline_waterfall() -> Path:
    """Fig. 1: Dell Pro Max GB10 sm_121 Primitives/Traps + Cumulative 1080p Wall-Clock Waterfall."""
    W, H = 1040, 345
    p = [svg_header(W, H)]
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Dell Pro Max GB10 (sm_121, 228.0 GB/s): Measured Kernel Primitives, Silent Fallback Traps &amp; 1080p Speedup Waterfall</text>')

    # Panel A: Horizontal TFLOPS bars
    ax0, ay0, aw, ah = 186, 56, 305, 240
    p.append(f'<text x="{ax0 + aw/2 - 20:.1f}" y="42" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(a) Measured sm_121 Compute Primitives &amp; Traps</text>')
    rows_a = [
        ("iie-h3-c cuBLASLt FP8 (FC1)", 222.2, "#0f766e", "222.2 TF (+13.5% vs PT)"),
        ("PyTorch FP8 Tensorwise (FFN)", 195.8, "#0284c7", "195.8 TF (1.97× BF16)"),
        ("PyTorch FP8 Tensorwise (QKV)", 194.3, "#0284c7", "194.3 TF (1.92× BF16)"),
        ("PyTorch BF16 GEMM (QKV)", 100.9, "#475569", "100.9 TF (Baseline)"),
        ("PyTorch BF16 GEMM (FFN)", 99.5, "#475569", "99.5 TF"),
        ("SDPA Flash Attn (S=14K)", 90.4, "#2563eb", "90.4 TF (46.6 ms)"),
        ("FP8 Rowwise Fallback TRAP", 53.4, "#dc2626", "53.4 TF (0.54× BF16!)"),
        ("SDPA Efficient Mask TRAP", 35.4, "#b91c1c", "35.4 TF (2.55× slower!)"),
    ]
    max_tf = 260.0
    rh = ah / len(rows_a)
    for g in [0, 50, 100, 150, 200, 250]:
        xg = ax0 + (g / max_tf) * aw
        p.append(f'<line x1="{xg:.1f}" y1="{ay0}" x2="{xg:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{xg:.1f}" y="{ay0+ah+14}" text-anchor="middle" font-size="8.6" fill="#475569">{g}</text>')

    for i, (lbl, val, col, note) in enumerate(rows_a):
        y = ay0 + i * rh + 4
        bh = rh - 8
        bw = (val / max_tf) * aw
        fw = "700" if col in ("#0f766e", "#dc2626", "#b91c1c") else "500"
        p.append(f'<text x="{ax0-6}" y="{y+bh/2+3.2:.1f}" text-anchor="end" font-size="8.5" font-weight="{fw}" fill="#1e293b">{lbl}</text>')
        p.append(f'<rect x="{ax0}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        if val > 180:
            p.append(f'<text x="{ax0+bw-5:.1f}" y="{y+bh/2+3.2:.1f}" text-anchor="end" font-size="7.9" font-weight="700" fill="#ffffff">{note}</text>')
        else:
            p.append(f'<text x="{ax0+bw+4:.1f}" y="{y+bh/2+3.2:.1f}" font-size="7.9" font-weight="{fw}" fill="{col}">{note}</text>')
    p.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1"/>')
    p.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+29}" text-anchor="middle" font-size="8.8" font-weight="600" fill="#0f172a">Sustained Throughput (TFLOPS) · 30×–400× Compute-Bound vs. 0.29 s Weight Stream</text>')

    # Panel B: Native 1080p Wall-Clock Waterfall
    bx0, by0, bw, bh = 556, 56, 464, 224
    p.append(f'<text x="{bx0 + bw/2:.1f}" y="42" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(b) Native 1920×1088 (90f) Denoise Wall-Clock Progression</text>')
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_m = 115.0
    for tk in [0, 20, 40, 60, 80, 100]:
        yt = by0 + bh * (1.0 - tk / ymax_m)
        p.append(f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx0+bw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{bx0-6}" y="{yt+3:.1f}" text-anchor="end" font-size="8.6" fill="#475569">{tk}m</text>')
    p.append(f'<text x="{bx0-35}" y="{by0+bh/2:.1f}" text-anchor="middle" font-size="9.4" font-weight="600" fill="#0f172a" transform="rotate(-90 {bx0-35} {by0+bh/2:.1f})">Denoise Time (min)</text>')

    w_bars = [
        ("50s Dense\nBF16 Eq.", 103.4, "#94a3b8", "103.4m\n(1.00×)", False),
        ("33s Dense\nAerial Ref", 68.2, "#64748b", "68.2m\n(1.52×)", False),
        ("Sprint-1\nTaylorN2 33f", 49.0, "#f59e0b", "49.0m\n(2.11×)", False),
        ("S2-3b\nMXFP8+LoSA", 29.7, "#0284c7", "29.7m\n(3.48×)", False),
        ("S2-6b Prod\nBoardroom", 23.4, "#1d4ed8", "23.4m\n(4.42×*)", False),
        ("Aerial Fast\nSol-Attn", 19.9, "#0f766e", "19.9m\n(5.19×!)", False),
        ("iie-h3-c\nCodex Proj.", 16.25, "#0d9488", "14–18.5m\n(Proj. 90f)", True),
    ]
    barw = 46
    gap = (bw - len(w_bars) * barw) / (len(w_bars) + 1)
    for i, (lbl, val, col, top, is_proj) in enumerate(w_bars):
        x = bx0 + gap + i * (barw + gap)
        hb = (val / ymax_m) * bh
        yb = by0 + bh - hb
        if is_proj:
            # Draw uncertainty band 14.0 to 18.5m
            y_lo = by0 + bh * (1.0 - 18.5 / ymax_m)
            y_hi = by0 + bh * (1.0 - 14.0 / ymax_m)
            p.append(f'<rect x="{x:.1f}" y="{yb:.1f}" width="{barw}" height="{hb:.1f}" rx="2.5" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.6" stroke-dasharray="4,2"/>')
            p.append(f'<line x1="{x+barw/2:.1f}" y1="{y_lo:.1f}" x2="{x+barw/2:.1f}" y2="{y_hi:.1f}" stroke="#0f766e" stroke-width="2"/>')
            p.append(f'<line x1="{x+14:.1f}" y1="{y_lo:.1f}" x2="{x+barw-14:.1f}" y2="{y_lo:.1f}" stroke="#0f766e" stroke-width="1.8"/>')
            p.append(f'<line x1="{x+14:.1f}" y1="{y_hi:.1f}" x2="{x+barw-14:.1f}" y2="{y_hi:.1f}" stroke="#0f766e" stroke-width="1.8"/>')
            y_txt = y_lo - 15
        else:
            p.append(f'<rect x="{x:.1f}" y="{yb:.1f}" width="{barw}" height="{hb:.1f}" rx="2.5" fill="{col}"/>')
            y_txt = yb - 15
        for li, tl in enumerate(top.split("\n")):
            p.append(f'<text x="{x+barw/2:.1f}" y="{y_txt+li*9.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{col}">{tl}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{x+barw/2:.1f}" y="{by0+bh+12+li*9.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="600" fill="#1e293b">{ln}</text>')

    p.append(f'<text x="{bx0+bw/2:.1f}" y="{by0+bh+37}" text-anchor="middle" font-size="8.0" fill="#475569">*Boardroom S2-6b is 3.21× vs. 50s BF16 equiv. &amp; 2.09× vs. Sprint-1; Aerial Fast is 3.43× measured vs. 33s Dense &amp; 5.19× vs. 50s Dense.</text>')

    p.append('</svg>')
    out = OUT / "fig1_sm121_roofline_waterfall.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig2_adaln_pareto() -> Path:
    """Fig. 2: Exact Rank-24 AdaLN Compression & Unified RAM + Controlled Speedup vs. PSNR Pareto Frontier."""
    W, H = 1040, 345
    p = [svg_header(W, H)]
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Exact Rank-24 AdaLN Subspace Folding (112×) &amp; Controlled Solver/Caching/Quantization Pareto Frontier</text>')

    # Panel A: Co-resident Unified Memory Budget & AdaLN Folding
    ax0, ay0, aw, ah = 54, 62, 412, 224
    p.append(f'<text x="{ax0+aw/2:.1f}" y="44" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(a) AdaLN Folding &amp; Co-Resident Dell Pro Max GB10 RAM</text>')
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_g = 130.0
    for tk in [0, 30, 60, 90, 120]:
        yt = ay0 + ah * (1.0 - tk / ymax_g)
        p.append(f'<line x1="{ax0}" y1="{yt:.1f}" x2="{ax0+aw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{ax0-5}" y="{yt+3:.1f}" text-anchor="end" font-size="8.6" fill="#475569">{tk}G</text>')

    # 121.63 GiB ceiling line
    yc = ay0 + ah * (1.0 - 121.63 / ymax_g)
    p.append(f'<line x1="{ax0}" y1="{yc:.1f}" x2="{ax0+aw}" y2="{yc:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,3"/>')
    p.append(f'<text x="{ax0+aw-5}" y="{yc-4:.1f}" text-anchor="end" font-size="8.2" font-weight="700" fill="#dc2626">121.63 GiB Usable LPDDR5X</text>')

    mem_cols = [
        ("Legacy BF16\n(Unfolded)", [(26.01, "#ef4444", "AdaLN\n26.0G"), (35.87, "#3b82f6", "Core\n35.9G"), (19.41, "#0f766e", "iie 19.4")], "81.3G\n(61.9G DiT)"),
        ("S1 FP8-AdaLN\n+ TaylorN2", [(13.0, "#f97316", "FP8A"), (36.81, "#3b82f6", "Core\n36.8G"), (19.41, "#0f766e", "iie 19.4")], "69.2G\n(49.8G DiT)"),
        ("BF16 Fold-24\n(0-Quant)", [(0.23, "#22c55e", ""), (37.68, "#2563eb", "BF16 Core\n37.7G"), (19.41, "#0f766e", "iie 19.4")], "57.3G\n(232M AdaLN!)"),
        ("S2 Champion\nno_fc2 FP8", [(0.23, "#22c55e", ""), (24.39, "#1d4ed8", "FP8+FC2\n24.4G"), (19.41, "#0f766e", "iie 19.4")], "44.0G*\n(49–55G Free!)"),
    ]
    cw = 68
    cgap = (aw - len(mem_cols) * cw) / (len(mem_cols) + 1)
    for ci, (lbl, segs, top) in enumerate(mem_cols):
        x = ax0 + cgap + ci * (cw + cgap)
        y_cur = ay0 + ah
        for g, col, txt in segs:
            sh = (g / ymax_g) * ah
            y_cur -= sh
            p.append(f'<rect x="{x:.1f}" y="{y_cur:.1f}" width="{cw}" height="{max(sh, 1.5):.1f}" fill="{col}" stroke="#ffffff" stroke-width="0.7"/>')
            if sh > 22 and txt:
                tlines = txt.split("\n")
                for li, tl in enumerate(tlines):
                    p.append(f'<text x="{x+cw/2:.1f}" y="{y_cur+sh/2 - (len(tlines)-1)*4 + li*9 + 3:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="#ffffff">{tl}</text>')
        for li, tl in enumerate(top.split("\n")):
            tc = "#0f766e" if ci >= 2 else "#334155"
            p.append(f'<text x="{x+cw/2:.1f}" y="{y_cur-14+li*9.5:.1f}" text-anchor="middle" font-size="7.7" font-weight="700" fill="{tc}">{tl}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{x+cw/2:.1f}" y="{ay0+ah+12+li*9.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="600" fill="#1e293b">{ln}</text>')

    p.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+36}" text-anchor="middle" font-size="7.8" fill="#475569">Rank-24 SVD: S[23]/S[0] = 2.06×10⁻⁸, rel_RMS = 1.40×10⁻⁴ · *Live :8092 = 37.65G incl. VAEs &amp; compile buf.</text>')

    # Panel B: Speedup vs PSNR Pareto Scatter (640x352 Controlled gold-04 Matrix)
    bx0, by0, bw, bh = 532, 62, 488, 224
    p.append(f'<text x="{bx0+bw/2:.1f}" y="44" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(b) 640×352 Controlled Speedup vs. PSNR Pareto Frontier (vs. 50s BF16 451.3s)</text>')
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#fafbfc" stroke="#cbd5e1"/>')
    xmin, xmax = 0.9, 3.35
    ymin, ymax = 18.0, 31.5
    def xp(v): return bx0 + ((v - xmin) / (xmax - xmin)) * bw
    def yp(v): return by0 + bh * (1.0 - (v - ymin) / (ymax - ymin))

    for tx in [1.0, 1.5, 2.0, 2.5, 3.0]:
        x = xp(tx)
        p.append(f'<line x1="{x:.1f}" y1="{by0}" x2="{x:.1f}" y2="{by0+bh}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{x:.1f}" y="{by0+bh+13}" text-anchor="middle" font-size="8.6" fill="#475569">{tx:.1f}×</text>')
    for ty in [19, 21, 23, 25, 27, 29, 31]:
        y = yp(ty)
        p.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0+bw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{bx0-6}" y="{y+3:.1f}" text-anchor="end" font-size="8.6" fill="#475569">{ty} dB</text>')
    p.append(f'<text x="{bx0-38}" y="{by0+bh/2:.1f}" text-anchor="middle" font-size="9.4" font-weight="600" fill="#0f172a" transform="rotate(-90 {bx0-38} {by0+bh/2:.1f})">PSNR vs. 50s BF16 GT (dB) ↑</text>')
    p.append(f'<text x="{bx0+bw/2:.1f}" y="{by0+bh+28}" text-anchor="middle" font-size="9.0" font-weight="600" fill="#0f172a">Warm Compute Speedup vs. 50-Step BF16 Eager (451.3 s) ↑</text>')

    # Pareto frontier dashed polyline connecting BF16 Fold24 -> GeoShrink 24f -> GeoShrink 22f -> nvlabs_fp8_no_fc2
    frontier = [(1.20, 29.73), (2.47, 29.45), (2.82, 26.65), (3.12, 24.82)]
    fpts = " ".join(f"{xp(x):.1f},{yp(y):.1f}" for x, y in frontier)
    p.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="4,3" points="{fpts}"/>')

    pts = [
        (1.20, 29.73, "#0f766e", "bf16_folded24 (50s, 29.73)", 6, -5, "start"),
        (1.67, 29.41, "#0284c7", "S1 TaylorN2 34f (29.41)", 0, 12, "middle"),
        (2.47, 29.45, "#0f766e", "GeoShrink+PoST 24f (2.47×, 29.45 dB!)", 0, -9, "middle"),
        (2.82, 26.65, "#14b8a6", "Geo 22f (26.65)", 7, -2, "start"),
        (3.12, 24.82, "#14b8a6", "Geo 20f (24.82)", -7, 11, "end"),
        (2.38, 25.07, "#f59e0b", "CAB-2 26s (25.07)", -6, 4, "end"),
        (2.19, 23.79, "#f59e0b", "res_2m 28s (23.79)", -6, 4, "end"),
        (2.57, 22.05, "#ea580c", "res_2m 24s (22.05)", -6, 11, "end"),
        (1.22, 22.12, "#dc2626", "fp8_tensorwise all (22.12)", 6, 3, "start"),
        (1.03, 20.35, "#b91c1c", "modality_split (20.35, REJ)", 6, 3, "start"),
        (2.76, 18.93, "#9333ea", "mxfp8 24f (18.93 @640p; 35.8dB @720p)", -6, 3, "end"),
        (3.04, 22.55, "#1d4ed8", "nvlabs_fp8_no_fc2+compile (3.04×, 24.6G)", -6, -9, "end"),
    ]
    for sx, sy, col, lbl, dx, dy, anc in pts:
        cx, cy = xp(sx), yp(sy)
        is_hero = col in ("#0f766e", "#1d4ed8") and ("24f" in lbl or "no_fc2" in lbl)
        r = 5.2 if is_hero else 3.8
        p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        fw = "700" if is_hero or col in ("#b91c1c", "#dc2626") else "500"
        p.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" font-size="7.6" font-weight="{fw}" fill="{col}">{lbl}</text>')

    p.append('</svg>')
    out = OUT / "fig2_adaln_pareto_frontier.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig3_solattn_solvae_plate() -> Path:
    """Fig. 3: Combined 1080p Sol-Attn cute_sm120 (4.04x) + Sol-H3-VAE 24L (4.26x, 40.02 dB) Plate."""
    W, H = 2160, 930
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 25)
    fh = lf(FONT_BOLD, 21)
    fl = lf(FONT_BOLD, 18)
    fr = lf(FONT_REG, 16)
    fs = lf(FONT_REG, 14)

    d.text((22, 12), "Phase B Kernel Breakthroughs on Dell Pro Max GB10 (sm_121): Sol-Attn cute_sm120 Patch (4.04×) & Sol-H3-VAE 24L (4.26×, 40.02 dB)", fill=(15, 23, 42), font=ft)

    # TOP LEFT: Sol-Attn Latency Bars
    d.rectangle([20, 52, 1060, 395], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((38, 64), "(a) 1080p Sparse Attention Latency (S=50,688, H=42, D=128, sink=1,536)", fill=(15, 23, 42), font=fh)

    attn_bars = [
        ("Dense Flash SDPA (BF16)", 640.07, (148, 163, 184), "640.07 ms/L  (32.0 s / 50L · 1.00×)"),
        ("Unpatched Sol-Attn Triton", 267.61, (245, 158, 11), "267.61 ms/L  (2.39× · cos=0.999968)"),
        ("Patched cute_sm120 on sm_121", 158.55, (15, 118, 110), "158.55 ms/L  (4.04× vs SDPA · 1.69× vs Triton!)"),
    ]
    bx0, bmax = 320, 680
    y = 108
    for lbl, ms, col, note in attn_bars:
        bw = int((ms / 660.0) * bmax)
        d.text((38, y + 12), lbl, fill=(15, 23, 42), font=fl)
        d.rectangle([bx0, y, bx0 + bw, y + 44], fill=col)
        if bw > 430:
            d.text((bx0 + 14, y + 13), note, fill=(255, 255, 255), font=fl)
        else:
            d.text((bx0 + bw + 12, y + 13), note, fill=col, font=fl)
        y += 62

    # Exact-Prefix Safety Contract Box inside Top Left
    d.rectangle([38, 300, 1042, 382], fill=(236, 253, 245), outline=(15, 118, 110), width=2)
    d.text((54, 308), "Exact-Prefix Safety Contract (1-Line Patch: _CUTE_BACKENDS[(12, 1)] = 'cute_sm120'):", fill=(15, 118, 110), font=fl)
    d.text((54, 333), "• Prefix [text | <Picture 1> | <Audio 1>] KV & Q 100% DENSE (prefix_maxerr = 0.00195, BF16-ULP exact!)", fill=(30, 41, 59), font=fr)
    d.text((54, 355), "• Blocks {0, 1, 48, 49} + Warmup Steps 0..9 kept 100% DENSE -> zero audio/text drift across 50-block DiT.", fill=(30, 41, 59), font=fr)

    # TOP RIGHT: 1080p VAE Decode Speedup
    d.rectangle([1085, 52, 2140, 395], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((1104, 64), "(b) 1080p (1920×1088, 90f) Video VAE Decode Time & Fidelity", fill=(15, 23, 42), font=fh)

    vae_bars = [
        ("Official 36L ViT (tb=1)", 106.70, (148, 163, 184), "106.70 s  (20.44 s/chunk · Ref)"),
        ("Batched 36L ViT (tb=12)", 69.43, (37, 99, 235), "69.43 s  (1.54× · 68.37 dB · 17.6G)"),
        ("Sol-H3-VAE 24L (ref)", 25.07, (15, 118, 110), "25.07 s warm  (4.26×! · 40.02 dB / 0.9895 SSIM)"),
    ]
    vx0, vmax = 1365, 720
    y = 108
    for lbl, sec, col, note in vae_bars:
        bw = int((sec / 112.0) * vmax)
        d.text((1104, y + 12), lbl, fill=(15, 23, 42), font=fl)
        d.rectangle([vx0, y, vx0 + bw, y + 44], fill=col)
        if bw > 450:
            d.text((vx0 + 14, y + 13), note, fill=(255, 255, 255), font=fl)
        else:
            d.text((vx0 + bw + 12, y + 13), note, fill=col, font=fl)
        y += 62

    d.rectangle([1104, 300, 2120, 382], fill=(239, 246, 255), outline=(37, 99, 235), width=2)
    d.text((1120, 308), "Sol-H3-VAE 24L Noncausal Windowed Deployment Strategy on Dell Pro Max GB10:", fill=(30, 64, 175), font=fl)
    d.text((1120, 333), "• Parked on CPU RAM when idle; streamed to CUDA during decode (42.52 GiB transient peak, 26.46s cold / 25.07s warm).", fill=(30, 41, 59), font=fr)
    d.text((1120, 355), "• Eliminates 81.6 s per 1080p clip while holding 40.02 dB PSNR vs. official 36L VAE (36.51 dB vs. source).", fill=(30, 41, 59), font=fr)

    # BOTTOM ROW: 3-Tile Visual Proof (Official 36L vs Sol-H3-VAE 24L vs 8x Amplified Difference)
    d.text((22, 412), "(c) 1080p Visual Reconstruction Parity (Frame 35): Official 36L ViT vs. Sol-H3-VAE 24L vs. 8× Amplified Error Map", fill=(15, 23, 42), font=fh)
    tiles = [
        ("Official 36L ViT VAE (106.7 s / 69.4 s b12)", OPT / "phase_b/sol_vae_cmp_official36L_f35.png", (71, 85, 105)),
        ("Sol-H3-VAE 24L (25.07 s · 4.26× · 40.02 dB)", OPT / "phase_b/sol_vae_cmp_sol24L_f35.png", (15, 118, 110)),
        ("8× Amplified Absolute Difference (SSIM 0.9895)", OPT / "phase_b/sol_vae_cmp_diff8x_f35.png", (37, 99, 235)),
    ]
    tw = 692
    th = 392
    gap = 22
    ty = 446
    for i, (tlbl, tpath, col) in enumerate(tiles):
        tx = 20 + i * (tw + gap)
        im = Image.open(tpath).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        d.rectangle([tx, ty, tx + tw, ty + th + 38], fill=(248, 250, 252), outline=col, width=2)
        d.rectangle([tx, ty, tx + tw, ty + 34], fill=col)
        d.text((tx + 12, ty + 7), tlbl, fill=(255, 255, 255), font=fl)
        canvas.paste(im, (tx, ty + 36))

    d.text((22, 892), "Bottom row downsampled from native 1920×1088 PNGs (f35). Even at 8× gain amplification, residual differences remain uniform sub-perceptual high-frequency noise with zero structural or facial distortion.", fill=(71, 85, 105), font=fs)

    out = OUT / "fig3_solattn_solvae_plate.png"
    canvas.save(out, optimize=True)
    return out


def build_fig4_native_1080p_plate() -> Path:
    """Fig. 4: Native 1080p Fidelity Showcase (S2-6b Boardroom + Aerial Extreme-Motion Canopy w/ 1:1 Zoom Insets)."""
    W, H = 2160, 1020
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fl = lf(FONT_BOLD, 18)
    fr = lf(FONT_REG, 15)

    d.text((20, 12), "Native 1920×1088 (90f) Fidelity Proof on Dell Pro Max GB10: S2-6b Champion (23.4m) & Extreme-Motion Aerial Canopy (19.9m, 5.19×)", fill=(15, 23, 42), font=ft)

    cards = [
        ("S2-6b Native 1080p Shot 1 — 23.40m (58.5 s/step · 24.6 GiB DiT)", OPT / "hd_s2/s26b_1080p_gold04_nvlabsfp8_compiled_solattn_cute_f01.png", (15, 118, 110), (360, 50, 680, 450)),
        ("S2-6b Native 1080p Shot 3 — Multi-Cut Stakeholder Group", OPT / "hd_s2/s26b_1080p_gold04_nvlabsfp8_compiled_solattn_cute_f03.png", (37, 99, 235), (620, 80, 1180, 640)),
        ("Aerial Helicopter Dense BF16 Ref — 68.22m (33s · 124.0 s/step)", STILLS / "aerial_1080p_dense_bf16_ref_f02.png", (71, 85, 105), (720, 320, 1280, 880)),
        ("Aerial Fast (FP8_no_fc2 + Sol-Attn) — 19.90m (3.43× / 5.19×!)", STILLS / "aerial_1080p_fast_nvlabsfp8_solattn_f02.png", (15, 118, 110), (720, 320, 1280, 880)),
    ]
    cw, ch = 1048, 434
    gapx, gapy = 24, 24
    for idx, (lbl, path, col, crop_box) in enumerate(cards):
        r, c = divmod(idx, 2)
        x0 = 20 + c * (cw + gapx)
        y0 = 54 + r * (ch + gapy + 38)
        src = Image.open(path).convert("RGB")
        # Left 70% full frame, right 30% 1:1 native detail crop!
        fw = 734
        fh = 416
        zw = cw - fw - 10
        zh = fh
        full_rs = src.resize((fw, fh), Image.Resampling.LANCZOS)
        # Scale crop box to square aspect matching zw x zh
        cx1, cy1, cx2, cy2 = crop_box
        # Compute 1:1 crop of size zw x zh centered on crop_box
        mx, my = (cx1 + cx2) // 2, (cy1 + cy2) // 2
        x1 = max(0, min(src.width - zw, mx - zw // 2))
        y1 = max(0, min(src.height - zh, my - zh // 2))
        zoom_1to1 = src.crop((x1, y1, x1 + zw, y1 + zh))

        d.rectangle([x0, y0, x0 + cw, y0 + fh + 36], fill=(248, 250, 252), outline=col, width=2)
        d.rectangle([x0, y0, x0 + cw, y0 + 34], fill=col)
        d.text((x0 + 12, y0 + 6), lbl, fill=(255, 255, 255), font=fl)
        canvas.paste(full_rs, (x0 + 2, y0 + 36))
        # Draw yellow box on full frame showing exact 1:1 region
        sx_r, sy_r = fw / src.width, fh / src.height
        d.rectangle([x0 + 2 + int(x1 * sx_r), y0 + 36 + int(y1 * sy_r), x0 + 2 + int((x1 + zw) * sx_r), y0 + 36 + int((y1 + zh) * sy_r)], outline=(250, 204, 21), width=3)
        canvas.paste(zoom_1to1, (x0 + fw + 8, y0 + 36))
        d.rectangle([x0 + fw + 8, y0 + 36, x0 + fw + 8 + zw, y0 + 36 + zh], outline=(250, 204, 21), width=3)
        d.rectangle([x0 + fw + 12, y0 + 40, x0 + fw + 148, y0 + 64], fill=(15, 23, 42))
        d.text((x0 + fw + 18, y0 + 43), "1:1 Native Crop", fill=(250, 204, 21), font=fr)

    out = OUT / "fig4_native_1080p_fidelity_plate.png"
    canvas.save(out, optimize=True)
    return out


def build_fig5_upscaler_failure_plate() -> Path:
    """Fig. 5: Instructive Negative Results — Native S2-6b vs S2-4b Hard-FFT Gibbs Ringing vs E8a Pink 16x16 Grid."""
    W, H = 2160, 860
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fl = lf(FONT_BOLD, 18)
    fr = lf(FONT_REG, 15)

    d.text((20, 12), "Instructive Negative Results: Why Native 1080p (S2-6b) Decisively Beats Naive Spatial Upscaling (S2-4b & E8a)", fill=(15, 23, 42), font=ft)

    cols = [
        (
            "Native 1080p S2-6b Champion (23.40m · PASS)",
            "Clean skin, crisp geometry, 0% saturation grid",
            OPT / "hd_s2/s26b_1080p_gold04_nvlabsfp8_compiled_solattn_cute_f01.png",
            (15, 118, 110),
        ),
        (
            "S2-4b Hard-FFT 540p→1080p (16.38m · REJECT, DP 1/10)",
            "Brick-wall cutoff → severe Gibbs ringing & doubled glyphs",
            OPT / "hd_s2/s24b_1080p_gold04_prores540_nvlabsfp8_solattn_cute_f01.png",
            (217, 119, 6),
        ),
        (
            "E8a Learned 2D Conv Upscaler (5.22m/12.3m · REJECT)",
            "Activation blowup (max 4,320) → pink 16×16 grid (43% HiClip!)",
            STILLS / "e8a_arm1_540p_to_1080p_upscaler_only_t2_f01.png",
            (220, 38, 38),
        ),
    ]
    cw = 692
    gap = 22
    fh = 388
    zh = 320
    # Crop exact 1:1 692x320 around face + shoulder/background boundary (x=120..812, y=60..380)
    cx1, cy1 = 120, 60

    for i, (title, sub, path, col) in enumerate(cols):
        x0 = 20 + i * (cw + gap)
        y0 = 54
        src = Image.open(path).convert("RGB")
        full_rs = src.resize((cw, fh), Image.Resampling.LANCZOS)
        zoom = src.crop((cx1, cy1, cx1 + cw, cy1 + zh))

        d.rectangle([x0, y0, x0 + cw, y0 + 58 + fh + 10 + zh], fill=(248, 250, 252), outline=col, width=3)
        d.rectangle([x0, y0, x0 + cw, y0 + 56], fill=col)
        d.text((x0 + 12, y0 + 6), title, fill=(255, 255, 255), font=fl)
        d.text((x0 + 12, y0 + 32), sub, fill=(241, 245, 249), font=fr)

        canvas.paste(full_rs, (x0, y0 + 58))
        sx_r, sy_r = cw / src.width, fh / src.height
        d.rectangle([x0 + int(cx1 * sx_r), y0 + 58 + int(cy1 * sy_r), x0 + int((cx1 + cw) * sx_r), y0 + 58 + int((cy1 + zh) * sy_r)], outline=(250, 204, 21), width=3)

        canvas.paste(zoom, (x0, y0 + 58 + fh + 8))
        d.rectangle([x0, y0 + 58 + fh + 8, x0 + cw, y0 + 58 + fh + 8 + zh], outline=(250, 204, 21), width=3)
        d.rectangle([x0 + 8, y0 + 58 + fh + 14, x0 + 236, y0 + 58 + fh + 38], fill=(15, 23, 42))
        d.text((x0 + 14, y0 + 58 + fh + 17), "1:1 Native 1080p Pixel Crop", fill=(250, 204, 21), font=fr)

    out = OUT / "fig5_upscaler_failure_plate.png"
    canvas.save(out, optimize=True)
    return out


def build_fig6_e5_baremetal() -> Path:
    """Fig. 6: Exp E5 iie-h3-c Bare-Metal sm_121 Block Profile + Honest Codex Warm 1080p Budget & FC1+SwiGLU Fusion ROI."""
    rows = [json.loads(line) for line in (OPT / "exp_overnight/exp_e5_baremetal_c_sm121.jsonl").read_text().splitlines() if line.strip()]

    W, H = 1040, 308
    p = [svg_header(W, H)]
    p.append('<text x="520" y="18" text-anchor="middle" font-size="12.6" font-weight="700" fill="#0f172a">Iternal Inference Engine Bare-Metal sm_121 Prototype (iie-h3-c): Per-Operator Profile &amp; Warm 1080p Audit</text>')

    # Panel A: Stacked per-operator ms/layer across 640p, 720p, 1080p
    ax0, ay0, aw, ah = 62, 54, 434, 198
    p.append(f'<text x="{ax0+aw/2:.1f}" y="39" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">(a) Measured Non-Attention Block Breakdown (ms / layer)</text>')
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_ms = 310.0
    for tk in [0, 50, 100, 150, 200, 250, 300]:
        yt = ay0 + ah * (1.0 - tk / ymax_ms)
        p.append(f'<line x1="{ax0}" y1="{yt:.1f}" x2="{ax0+aw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{ax0-6}" y="{yt+3:.1f}" text-anchor="end" font-size="8.4" fill="#475569">{tk}</text>')
    p.append(f'<text x="{ax0-38}" y="{ay0+ah/2:.1f}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#0f172a" transform="rotate(-90 {ax0-38} {ay0+ah/2:.1f})">Latency (ms / layer)</text>')

    ops = [
        ("ms_fc2_bf16", "FC2 BF16 (96.6 TF)", "#1d4ed8"),
        ("ms_fc1_fp8", "FC1 FP8 (222.2 TF)", "#0f766e"),
        ("ms_qkv_fp8", "QKV FP8 (221.0 TF)", "#0284c7"),
        ("ms_fused_swiglu", "Fused SwiGLU (18.1ms)", "#f59e0b"),
        ("ms_out_fp8", "Out Proj FP8 (17.6ms)", "#6366f1"),
        ("other", "Norm+AdaLN+Res", "#94a3b8"),
    ]
    bw_bar = 80
    gap = (aw - 3 * bw_bar) / 4
    labels_res = ["640×352 5s\n(S=7,680)", "720p 5s\n(S=28,000)", "1080p\n(S=50,688)"]
    for ri, row in enumerate(rows):
        x = ax0 + gap + ri * (bw_bar + gap)
        y_cur = ay0 + ah
        known = row["ms_fc2_bf16"] + row["ms_fc1_fp8"] + row["ms_qkv_fp8"] + row["ms_fused_swiglu"] + row["ms_out_fp8"]
        other_ms = max(0.0, row["ms_block_nonattn"] - known)
        vals = [row["ms_fc2_bf16"], row["ms_fc1_fp8"], row["ms_qkv_fp8"], row["ms_fused_swiglu"], row["ms_out_fp8"], other_ms]
        for (k, nm, col), v in zip(ops, vals):
            sh = (v / ymax_ms) * ah
            y_cur -= sh
            p.append(f'<rect x="{x:.1f}" y="{y_cur:.1f}" width="{bw_bar}" height="{sh:.1f}" fill="{col}" stroke="#ffffff" stroke-width="0.6"/>')
            if sh > 13:
                p.append(f'<text x="{x+bw_bar/2:.1f}" y="{y_cur+sh/2+3:.1f}" text-anchor="middle" font-size="7.5" font-weight="700" fill="#ffffff">{v:.1f}</text>')
        p.append(f'<text x="{x+bw_bar/2:.1f}" y="{y_cur-4:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f172a">{row["ms_block_nonattn"]:.2f} ms</text>')
        for li, ln in enumerate(labels_res[ri].split("\n")):
            p.append(f'<text x="{x+bw_bar/2:.1f}" y="{ay0+ah+12+li*9.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="600" fill="#1e293b">{ln}</text>')

    # Legend inside top-left of Panel A
    lx, ly = ax0 + 8, ay0 + 6
    p.append(f'<rect x="{lx}" y="{ly}" width="146" height="80" rx="3" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="0.8"/>')
    for oi, (_, nm, col) in enumerate(ops):
        p.append(f'<rect x="{lx+6}" y="{ly+5+oi*12:.1f}" width="9" height="7.5" fill="{col}"/>')
        p.append(f'<text x="{lx+19}" y="{ly+11.5+oi*12:.1f}" font-size="7.4" fill="#1e293b">{nm}</text>')

    # Panel B: Codex Honest Warm 1080p Budget & FC1+SwiGLU Epilogue ROI
    bx0, by0, bw, bh = 542, 54, 480, 198
    p.append(f'<text x="{bx0+bw/2:.1f}" y="39" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">(b) Honest Codex 1080p Budget &amp; #1 Kernel ROI (FC1+SwiGLU)</text>')
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#fafbfc" stroke="#cbd5e1"/>')

    b_rows = [
        ("Compiled PyTorch S2-6b", 23.40, 23.40, "#475569", "23.40m (Measured 90f)"),
        ("iie-h3-c Real 90f (Codex)", 14.0, 18.5, "#0f766e", "14.0–18.5m (1.3–1.65× PT)"),
        ("iie-h3-c @ S=50,688", 11.8, 15.3, "#0284c7", "11.8–15.3m (incl. dense+δ)"),
        ("E5 Synthetic Composite", 8.67, 8.67, "#94a3b8", "8.67m (Fixed 158ms, No Warmup)"),
        ("iie-h3-c + 12s Turbo-v4", 6.0, 7.5, "#15803d", "~6.0–7.5m (Paper 3 Synergy!)"),
    ]
    bmax_m = 36.0
    bl = bx0 + 136
    brw = bw - 144
    ry0 = by0 + 8
    rh2 = 22
    for i, (lbl, lo, hi, col, note) in enumerate(b_rows):
        y = ry0 + i * (rh2 + 3.5)
        p.append(f'<text x="{bl-6}" y="{y+rh2/2+3:.1f}" text-anchor="end" font-size="7.8" font-weight="600" fill="#1e293b">{lbl}</text>')
        w_lo = (lo / bmax_m) * brw
        w_hi = (hi / bmax_m) * brw
        p.append(f'<rect x="{bl}" y="{y+3:.1f}" width="{w_lo:.1f}" height="{rh2-6}" rx="2" fill="{col}"/>')
        if hi > lo:
            p.append(f'<rect x="{bl+w_lo:.1f}" y="{y+3:.1f}" width="{w_hi-w_lo:.1f}" height="{rh2-6}" rx="2" fill="{col}" fill-opacity="0.35" stroke="{col}" stroke-width="1"/>')
        p.append(f'<text x="{bl+w_hi+5:.1f}" y="{y+rh2/2+3:.1f}" font-size="7.4" font-weight="700" fill="{col}">{note}</text>')

    # Bottom callout inside Panel B: FC1+SwiGLU Epilogue Fusion ROI
    cy = by0 + 139
    p.append(f'<rect x="{bx0+8}" y="{cy}" width="{bw-16}" height="52" rx="4" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>')
    p.append(f'<text x="{bx0+16}" y="{cy+14}" font-size="8.4" font-weight="700" fill="#92400e">#1 Post-Parity Kernel ROI: Fused FC1 + SwiGLU Epilogue</text>')
    p.append(f'<text x="{bx0+16}" y="{cy+28}" font-size="7.7" fill="#78350f">• Current: FP8 FC1 (70.31ms) writes [S, 28672] BF16 (2.91 GB) → SwiGLU (18.14ms) rereads it.</text>')
    p.append(f'<text x="{bx0+16}" y="{cy+41}" font-size="7.7" font-weight="700" fill="#92400e">• Paired-tile epilogue eliminates -5.81 GB/layer logical traffic (target: beat 88.45 ms/layer)!</text>')

    p.append(f'<text x="{bx0+bw/2:.1f}" y="{by0+bh+17}" text-anchor="middle" font-size="7.8" fill="#475569">Real 90f 1080p FastVideo packing = 27×34×60 = 55,080 video + keyframe/audio = 57,420 + text tokens.</text>')

    p.append('</svg>')
    out = OUT / "fig6_e5_baremetal_cuda.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig_three_mode_crossover() -> Path:
    """Fig. 5: Three-Mode Single Dell Pro Max GB10 Operating Regime Crossover & 14.38s OpenVDN Long-Take Strip."""
    p3 = OPT / "phase3_explorations"
    im_vdn = Image.open(p3 / "t41_openvdn" / "p3_t41_b_vdn_8nfe_14s_fp8_strip.png").convert("RGB")

    W = 2160
    tw = 2120
    strip_h = int(round(im_vdn.height * (tw / im_vdn.width)))  # ~398 px
    top_h = 390
    H = 48 + top_h + 36 + strip_h + 20

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fh = lf(FONT_BOLD, 18)
    fl = lf(FONT_BOLD, 15)
    fr = lf(FONT_REG, 14)

    d.text((20, 12), "Three-Mode Single Dell Pro Max GB10 (sm_121) Operating Regimes: Short- vs. Long-Horizon Crossover & 14.38 s Single-Take Proof", fill=(15, 23, 42), font=ft)

    # Panel (a) Left: Total Denoise Minutes across all 6 verified regimes
    ax0, ay0, aw, ah = 20, 52, 1040, 355
    d.rectangle([ax0, ay0, ax0 + aw, ay0 + ah], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((ax0 + 16, ay0 + 10), "(a) Measured Denoise Wall-Clock Time (min) Across 6 Single-GB10 Regimes", fill=(15, 23, 42), font=fh)

    rows_a = [
        ("Mode B · 720p 90f 12-NFE Turbo+Duo", 3.66, (15, 118, 110), "3.66 m (24.8 GiB · Short-Clip Winner)"),
        ("Mode C · OpenVDN 124f 8-NFE (5.17 s)", 4.68, (2, 132, 199), "4.68 m (35.09 s/NFE · FP8)"),
        ("Mode A · Dense Sol-Attn 124f 24-NFE", 10.45, (37, 99, 235), "10.45 m (37.7 GiB Live :8092)"),
        ("Mode B · Native 1080p 90f 12-NFE Turbo", 11.59, (21, 128, 61), "11.59 m (24.8 GiB · 2.0× vs 24-NFE!)"),
        ("Mode C · OpenVDN 124f 24-NFE (5.17 s)", 14.11, (100, 116, 139), "14.11 m (35.28 s/NFE · Decomposed Attn)"),
        ("Mode C · OpenVDN 345f 8-NFE (14.38 s!)", 19.23, (124, 58, 237), "19.23 m (1.34 min/gen-s · Full 14.4s Take!)"),
    ]
    lbl_x = ax0 + 340
    bar_max_w = 390
    max_val = 21.0
    for i, (lbl, val, col, note) in enumerate(rows_a):
        ry = ay0 + 50 + i * 48
        d.text((ax0 + 14, ry + 8), lbl, fill=(30, 41, 59), font=fl)
        bw = int((val / max_val) * bar_max_w)
        d.rectangle([lbl_x, ry + 4, lbl_x + bw, ry + 32], fill=col)
        d.text((lbl_x + bw + 10, ry + 8), note, fill=col, font=fl)

    # Panel (b) Right: Cost per Generated Video Second (min/s) + Architectural Crossover Callout
    bx0, by0, bw_p, bh_p = 1080, 52, 1060, 355
    d.rectangle([bx0, by0, bx0 + bw_p, by0 + bh_p], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((bx0 + 16, by0 + 10), "(b) Compute Efficiency (min / generated video sec) & Unified-Memory Crossover", fill=(15, 23, 42), font=fh)

    rows_b = [
        ("Mode C · OpenVDN 8-NFE (5.17 s)", 0.91, (2, 132, 199), "0.91 min/s (1344×768)"),
        ("Mode B · 720p 12-NFE Turbo+Duo", 0.98, (15, 118, 110), "0.98 min/s (1280×704 · Fastest 5s/NFE)"),
        ("Mode C · OpenVDN 8-NFE (14.38 s!)", 1.34, (124, 58, 237), "1.34 min/s (345f Linear-Attn Scaling!)"),
        ("Mode A · Dense Sol-Attn 24-NFE", 2.09, (37, 99, 235), "2.09 min/s (1280×704 · Max Fidelity)"),
        ("Mode C · OpenVDN 24-NFE (5.17 s)", 2.73, (100, 116, 139), "2.73 min/s (Slower than Sol-Attn @ 5s)"),
        ("Mode B · Native 1080p 12-NFE Turbo", 3.09, (21, 128, 61), "3.09 min/s (Full 1920×1088 · 0% Clip)"),
    ]
    lbl_xb = bx0 + 320
    bar_max_wb = 380
    max_vb = 3.4
    for i, (lbl, val, col, note) in enumerate(rows_b):
        ry = by0 + 48 + i * 38
        d.text((bx0 + 14, ry + 5), lbl, fill=(30, 41, 59), font=fl)
        bw = int((val / max_vb) * bar_max_wb)
        d.rectangle([lbl_xb, ry + 3, lbl_xb + bw, ry + 26], fill=col)
        d.text((lbl_xb + bw + 10, ry + 5), note, fill=col, font=fl)

    # Crossover summary box inside Panel (b) bottom
    d.rectangle([bx0 + 14, by0 + 280, bx0 + bw_p - 14, by0 + bh_p - 10], fill=(236, 253, 245), outline=(15, 118, 110), width=2)
    d.text((bx0 + 26, by0 + 288), "Dell Pro Max GB10 Crossover Law: Short 4–5s clips -> Dense Sol-Attn cute_sm120 wins per-NFE (3.66m 720p / 11.59m 1080p).", fill=(15, 118, 110), font=fl)
    d.text((bx0 + 26, by0 + 312), "Long 14.4s (345f) takes -> OpenVDN linear attention + 128 GB unified RAM unlocks 19.23m single-take renders (0 offload stalls).", fill=(30, 41, 59), font=fr)

    # Bottom Panel (c): Visual proof strip of 14.38s OpenVDN render
    yc = 48 + top_h + 10
    d.text((20, yc), "(c) Mode C Long-Horizon Proof on Single Dell Pro Max GB10: Full 14.38 s (345f, 1344×768) OpenVDN 8-NFE FP8 Single-Take Render in 19.23 min (0.0000 Music Leak)", fill=(124, 58, 237), font=fh)
    im_vdn_r = im_vdn.resize((tw, strip_h), Image.Resampling.LANCZOS)
    canvas.paste(im_vdn_r, (20, yc + 26))
    d.rectangle([20, yc + 26, 20 + tw, yc + 26 + strip_h], outline=(124, 58, 237), width=3)

    pw_s = tw // 3
    for idx, btxt in enumerate(["Frame 0 (0.0 s) · Wide Anchor", "Mid-Take (~7.0 s) · Reaction Shot", "Frame 325/345 (13.5 s) · Long-Take Coherent"]):
        bx = 20 + idx * pw_s + 10
        by = yc + 34
        bw_t = int(d.textlength(btxt, font=fl)) + 16
        d.rectangle([bx, by, bx + bw_t, by + 25], fill=(15, 23, 42))
        d.text((bx + 8, by + 4), btxt, fill=(255, 255, 255), font=fl)

    out = OUT / "fig_p3_three_mode_crossover.png"
    canvas.save(out, optimize=True)
    return out


if __name__ == "__main__":
    outs = [
        build_fig1_roofline_waterfall(),
        build_fig2_adaln_pareto(),
        build_fig3_solattn_solvae_plate(),
        build_fig4_native_1080p_plate(),
        build_fig_three_mode_crossover(),
        build_fig5_upscaler_failure_plate(),
        build_fig6_e5_baremetal(),
    ]
    for o in outs:
        print("Wrote & Validated:", o, f"({o.stat().st_size:,} bytes)")
