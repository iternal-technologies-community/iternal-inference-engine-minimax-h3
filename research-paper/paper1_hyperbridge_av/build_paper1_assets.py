#!/usr/bin/env python3
"""Generate all 6 publication-grade full-width figures for Paper 1 (HyperBridge-AV & iie-gb10)."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xesc
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
CLIPS = Path(os.environ.get("MINIMAX_H3_CLIPS_DIR", str(REPO / "outputs" / "final_gold_and_paper" / "strips")))
OUT = REPO / "research-paper" / "paper1_hyperbridge_av" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_SERIF_BOLD = "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"
FONT_SERIF = "/System/Library/Fonts/Supplemental/Georgia.ttf"

FULL_ATTN = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
TAPPED = {3, 11, 19, 23, 27, 31, 35, 39}


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="background:#ffffff;font-family:\'Helvetica Neue\',Helvetica,Arial,sans-serif;">'
    )


def build_fig1_architecture() -> Path:
    """Fig. 1: Legacy 120.12 GiB Unified-Memory Wall vs. HyperBridge-AV + iie-gb10 on Dell Pro Max GB10."""
    W, H = 1040, 385
    p = [svg_header(W, H)]
    p.append(
        '<defs>'
        '<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/></marker>'
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker>'
        '<marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#b91c1c"/></marker>'
        '</defs>'
    )

    # Top bar
    p.append('<text x="520" y="22" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">Single-Node Dell Pro Max GB10 (121.63 GiB Usable LPDDR5X, sm_121): Legacy Memory Wall vs. HyperBridge-AV + iie-gb10</text>')

    # LEFT PANEL: Legacy Wall
    p.append('<rect x="14" y="34" width="276" height="338" rx="6" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.3"/>')
    p.append('<rect x="14" y="34" width="276" height="26" rx="6" fill="#dc2626"/>')
    p.append('<text x="152" y="51" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">(a) Legacy Native Stack: 120.12 GiB Wall</text>')

    # Stacked legacy blocks
    def lbox(x, y, w, h, fill, stroke, t1, t2, tc="#0f172a"):
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>')
        p.append(f'<text x="{x+w/2:.1f}" y="{y+16}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{tc}">{t1}</text>')
        p.append(f'<text x="{x+w/2:.1f}" y="{y+30}" text-anchor="middle" font-size="9.2" fill="#334155">{t2}</text>')

    lbox(28, 72, 248, 42, "#ffffff", "#dc2626", "Qwen3-VL-32B (L50 Truncated)", "47.98 GiB BF16 · ΔW ≡ 0 (SHA-256 identical)")
    p.append('<text x="152" y="128" text-anchor="middle" font-size="9.5" font-weight="700" fill="#991b1b">+ (Fixed 151K BPE, Dense GQA)</text>')
    lbox(28, 136, 248, 42, "#ffffff", "#dc2626", "Base MiniMax-H3 DiT (33.12B BF16)", "61.88 GiB CUDA · 50 blocks, d=5,376")
    lbox(28, 188, 248, 40, "#ffffff", "#dc2626", "Full FP32 Video + 32 kHz Audio VAEs", "10.26 GiB FP32 (Required for full fidelity)")

    # OOM Callout
    p.append('<rect x="28" y="240" width="248" height="58" rx="4" fill="#fee2e2" stroke="#b91c1c" stroke-width="1.2" stroke-dasharray="4,2"/>')
    p.append('<text x="152" y="257" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991b1b">Static Weights = 120.12 GiB</text>')
    p.append('<text x="152" y="272" text-anchor="middle" font-size="9.2" fill="#7f1d1d">&lt;1.5 GiB left before activations &amp; OS!</text>')
    p.append('<text x="152" y="286" text-anchor="middle" font-size="9.0" fill="#7f1d1d">vLLM FP8 Qwen4 (96 GiB) + H3 = 168 GiB OOM</text>')

    p.append('<rect x="28" y="308" width="248" height="52" rx="4" fill="#fff7ed" stroke="#ea580c" stroke-width="1"/>')
    p.append('<text x="152" y="324" text-anchor="middle" font-size="9.8" font-weight="700" fill="#9a3412">Why Weight Diffing Fails (7 Walls):</text>')
    p.append('<text x="152" y="338" text-anchor="middle" font-size="8.7" fill="#7c2d12">ΔW ≡ 0 · 0.19% BPE overlap · GDN+MoE</text>')
    p.append('<text x="152" y="351" text-anchor="middle" font-size="8.7" fill="#7c2d12">4-stream HC · 53.33× Token-0 Sink · Gauge</text>')

    # RIGHT PANEL: HyperBridge-AV + iie-gb10
    p.append('<rect x="304" y="34" width="722" height="338" rx="6" fill="#f8fafc" stroke="#0f766e" stroke-width="1.4"/>')
    p.append('<rect x="304" y="34" width="722" height="26" rx="6" fill="#0f766e"/>')
    p.append('<text x="665" y="51" text-anchor="middle" font-size="11.2" font-weight="700" fill="#ffffff">(b) HyperBridge-AV + Iternal Inference Engine (iie-gb10) on Dell Pro Max GB10 — 32.52 GiB Free Headroom</text>')

    # Stage A: Inputs + iie-gb10 + ViT
    p.append('<rect x="318" y="72" width="194" height="122" rx="5" fill="#ecfeff" stroke="#0891b2" stroke-width="1.2"/>')
    p.append('<text x="415" y="88" text-anchor="middle" font-size="9.5" font-weight="700" fill="#155e75">Iternal Inference Engine (iie-gb10)</text>')
    p.append('<text x="415" y="102" text-anchor="middle" font-size="9.2" font-weight="600" fill="#0e7490">Qwen4-35B-A3B · 18.46 GiB RAM</text>')
    p.append('<text x="415" y="117" text-anchor="middle" font-size="8.6" fill="#334155">• 3.38 GiB FP16 Dense (30 GDN+10 QSA)</text>')
    p.append('<text x="415" y="130" text-anchor="middle" font-size="8.6" fill="#334155">• 15.08 GiB QuaRot-RHT INT4 MoE</text>')
    p.append('<text x="415" y="143" text-anchor="middle" font-size="8.6" fill="#334155">• 8L 4-Stream HC [3,11,19,23,27,31,35,39]</text>')
    p.append('<text x="415" y="156" text-anchor="middle" font-size="8.6" fill="#334155">• Uncollapsed 8,192-d · 692 tok/s ext</text>')
    p.append('<rect x="328" y="164" width="174" height="22" rx="3" fill="#cffafe" stroke="#06b6d4"/>')
    p.append('<text x="415" y="178" text-anchor="middle" font-size="8.4" font-weight="700" fill="#155e75">NVMe Engram (20B FP8): 0 MB RAM!</text>')

    # ViT box below iie-gb10
    p.append('<rect x="318" y="206" width="194" height="68" rx="5" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2"/>')
    p.append('<text x="415" y="222" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1e40af">Exact-Symmetry 27L ViT</text>')
    p.append('<text x="415" y="236" text-anchor="middle" font-size="8.8" fill="#1e3a8a">0.87 GiB BF16 · 880 tokens @ 720p</text>')
    p.append('<text x="415" y="250" text-anchor="middle" font-size="8.5" fill="#334155">1:1 Identity Block in M_mm +</text>')
    p.append('<text x="415" y="263" text-anchor="middle" font-size="8.5" font-weight="600" fill="#1d4ed8">DeepStack [8, 16, 24] Visual Taps</text>')

    # Inputs badge at bottom left of right panel
    p.append('<rect x="318" y="286" width="194" height="74" rx="5" fill="#f1f5f9" stroke="#64748b" stroke-width="1"/>')
    p.append('<text x="415" y="302" text-anchor="middle" font-size="9.6" font-weight="700" fill="#0f172a">Multimodal Cinema Inputs</text>')
    p.append('<text x="415" y="317" text-anchor="middle" font-size="8.6" fill="#334155">• 4.5k–6.2k char scripts / terse prompts</text>')
    p.append('<text x="415" y="330" text-anchor="middle" font-size="8.6" fill="#334155">• &lt;Picture 1&gt; keyframe (FL2VA / Ref2VA)</text>')
    p.append('<text x="415" y="343" text-anchor="middle" font-size="8.6" fill="#334155">• &lt;Audio 1&gt; + 7 H3 tags (&lt;d&gt;...&lt;/d&gt;)</text>')
    p.append('<text x="415" y="355" text-anchor="middle" font-size="8.3" fill="#475569">UTF-8 Byte-Clock Alignment (0% err)</text>')

    # Arrows from Engine + ViT -> Bridge
    p.append('<line x1="512" y1="133" x2="544" y2="152" stroke="#0f766e" stroke-width="1.8" marker-end="url(#arr-teal)"/>')
    p.append('<line x1="512" y1="240" x2="544" y2="215" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr)"/>')

    # Stage B: HyperBridge-AV Module
    p.append('<rect x="548" y="72" width="222" height="214" rx="5" fill="#f0fdf4" stroke="#15803d" stroke-width="1.4"/>')
    p.append('<text x="659" y="89" text-anchor="middle" font-size="10.8" font-weight="700" fill="#166534">HyperBridge-AV (255.9M)</text>')
    p.append('<text x="659" y="103" text-anchor="middle" font-size="8.7" fill="#15803d">Zero-DiT-VRAM Trajectory Stitcher</text>')

    sub = [
        ("1. Per-Layer/Stream LN + Procrustes", "8×4 LN(2048) + 4-stream gate (0.7794 step-0)"),
        ("2. HyperStream-MultiDepth Fusion", "8× P_ℓ (8192→640) + DeepStack [8,16,24]"),
        ("3. 4-Block SwiGLU ContextAdapter", "Variable L_src (no Q-Former rank collapse!)"),
        ("4. Exact Token-0 Sink Substitution", "Pos-0 = s_0 + δ_0 (53.33× norm 15,982)"),
    ]
    yy = 113
    for t1, t2 in sub:
        p.append(f'<rect x="558" y="{yy}" width="202" height="36" rx="3.5" fill="#ffffff" stroke="#86efac"/>')
        p.append(f'<text x="659" y="{yy+14}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#14532d">{t1}</text>')
        p.append(f'<text x="659" y="{yy+28}" text-anchor="middle" font-size="8.0" fill="#334155">{t2}</text>')
        yy += 42

    # Dual checkpoint callout below Bridge
    p.append('<rect x="548" y="294" width="222" height="66" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.2"/>')
    p.append('<text x="659" y="309" text-anchor="middle" font-size="9.4" font-weight="700" fill="#854d0e">Strict Dual-Checkpoint Separation</text>')
    p.append('<text x="659" y="324" text-anchor="middle" font-size="8.3" fill="#713f12">• Faithful (K=0): 16.1× lower Gold-6 Frob</text>')
    p.append('<text x="659" y="337" text-anchor="middle" font-size="8.3" fill="#713f12">• Subtext (K=64): Breaks Qwen3-VL ceiling</text>')
    p.append('<text x="659" y="350" text-anchor="middle" font-size="8.2" font-weight="700" fill="#92400e">(+4.78 pp Vid / +13.79 pp Aud, 3/3 wins!)</text>')

    # Arrow Bridge -> Frozen DiT
    p.append('<line x1="770" y1="178" x2="800" y2="178" stroke="#0f766e" stroke-width="2.0" marker-end="url(#arr-teal)"/>')
    p.append('<text x="785" y="170" text-anchor="middle" font-size="8.0" font-weight="700" fill="#0f766e">Ĥ</text>')

    # Stage C: Frozen Base MiniMax-H3
    p.append('<rect x="804" y="72" width="210" height="214" rx="5" fill="#ffffff" stroke="#1e293b" stroke-width="1.4"/>')
    p.append('<text x="909" y="89" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">100% Frozen Base H3</text>')
    p.append('<text x="909" y="102" text-anchor="middle" font-size="8.6" font-weight="600" fill="#475569">0.00000 Native Weight Drift</text>')

    p.append('<rect x="814" y="112" width="190" height="44" rx="3.5" fill="#f1f5f9" stroke="#64748b"/>')
    p.append('<text x="909" y="127" text-anchor="middle" font-size="9.0" font-weight="700" fill="#0f172a">Frozen TokenRefiner (2L)</text>')
    p.append('<text x="909" y="140" text-anchor="middle" font-size="8.1" fill="#334155">798.3M · 1.487 GiB · 0.8610 Rdr Cos</text>')
    p.append('<text x="909" y="151" text-anchor="middle" font-size="7.9" fill="#0f766e">Protected from Stage-2 overfit (+36%)</text>')

    p.append('<rect x="814" y="164" width="190" height="58" rx="3.5" fill="#eff6ff" stroke="#1d4ed8"/>')
    p.append('<text x="909" y="180" text-anchor="middle" font-size="9.2" font-weight="700" fill="#1e3a8a">50-Block AV DiT (33.12B BF16)</text>')
    p.append('<text x="909" y="194" text-anchor="middle" font-size="8.2" fill="#334155">61.88 GiB CUDA (POSIX_FADV_DONTNEED)</text>')
    p.append('<text x="909" y="206" text-anchor="middle" font-size="8.2" fill="#334155">FL2VA + Ref2VA (&lt;Pic 1&gt;+&lt;Aud 1&gt;)</text>')
    p.append('<text x="909" y="217" text-anchor="middle" font-size="8.1" font-weight="700" fill="#1d4ed8">0.9938 vCos @ 1280×704 50-step</text>')

    p.append('<rect x="814" y="230" width="190" height="46" rx="3.5" fill="#f8fafc" stroke="#94a3b8"/>')
    p.append('<text x="909" y="245" text-anchor="middle" font-size="9.0" font-weight="700" fill="#0f172a">Full FP32 Video + Audio VAEs</text>')
    p.append('<text x="909" y="258" text-anchor="middle" font-size="8.1" fill="#334155">10.26 GiB · 32 kHz Stereo Audio</text>')
    p.append('<text x="909" y="269" text-anchor="middle" font-size="8.0" fill="#475569">Co-resident w/ zero swap thrash</text>')

    # Memory summary pill bottom right
    p.append('<rect x="804" y="294" width="210" height="66" rx="5" fill="#dcfce7" stroke="#15803d" stroke-width="1.3"/>')
    p.append('<text x="909" y="311" text-anchor="middle" font-size="10.0" font-weight="700" fill="#14532d">Verified Live Co-Residency</text>')
    p.append('<text x="909" y="326" text-anchor="middle" font-size="8.6" fill="#166534">87.4 GiB peak total · 0 swap growth</text>')
    p.append('<text x="909" y="340" text-anchor="middle" font-size="9.5" font-weight="700" fill="#15803d">32.52 GiB Free Headroom</text>')
    p.append('<text x="909" y="353" text-anchor="middle" font-size="8.0" fill="#166534">(26.91 tok/s LLM = 3.24× vLLM FP8)</text>')

    p.append('</svg>')
    out = OUT / "fig1_system_architecture.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


def build_fig2_geometry() -> Path:
    """Fig. 2: Compact Side-by-Side Dual Geometry (Ridge R^2 + Period-4 mKNN Sawtooth) directly from JSON."""
    gp = json.loads((REPO / "results/phase0_geometry/geometry_probe_results.json").read_text())
    layers = gp["student_layers"]
    r2_hc = [gp["qwen4_vs_h3_l50"]["hc_8192"][str(l)]["val_r2"] for l in layers]
    r2_col = [gp["qwen4_vs_h3_l50"]["collapsed_2048"][str(l)]["val_r2"] for l in layers]
    mk_hc = [gp["qwen4_vs_h3_l50"]["hc_8192"][str(l)]["mknn_cal"] for l in layers]
    mk_col = [gp["qwen4_vs_h3_l50"]["collapsed_2048"][str(l)]["mknn_cal"] for l in layers]

    W, H = 1040, 330
    p = [svg_header(W, H)]
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Phase-0 Prompt-Journey Geometry: Qwen4-35B-A3B (L0–L39) vs. MiniMax-H3 Qwen3-VL-32B (L50)</text>')
    p.append('<text x="520" y="36" text-anchor="middle" font-size="10.2" fill="#475569">N = 256 multilingual audiovisual prompts · Dashed amber = QSA full_attention checkpoints · Triangles = 8 tapped bridge layers [3,11,19,23,27,31,35,39]</text>')

    # Two side-by-side panels
    def draw_panel(x0, y0, pw, ph, ymin, ymax, yticks, ylabel, title, hc, col, color_hc, is_r2):
        def xp(i):
            return x0 + pw * (i / (len(layers) - 1))
        def yp(v):
            return y0 + ph * (1.0 - (v - ymin) / (ymax - ymin))

        p.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 8}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">{title}</text>')

        if is_r2:
            xl22, xl35 = xp(22), xp(35)
            p.append(f'<rect x="{xl22:.1f}" y="{y0}" width="{xl35-xl22:.1f}" height="{ph}" fill="#fef3c7" opacity="0.55"/>')
            p.append(f'<text x="{(xl22+xl35)/2:.1f}" y="{y0+ph-12}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#92400e">Deep Reasoning Band (L22–L35)</text>')

        p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')
        for tk in yticks:
            yt = yp(tk)
            p.append(f'<line x1="{x0}" y1="{yt:.1f}" x2="{x0+pw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
            p.append(f'<text x="{x0-6}" y="{yt+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{tk:.2f}</text>')

        for l in layers:
            if l in FULL_ATTN:
                xl = xp(l)
                p.append(f'<line x1="{xl:.1f}" y1="{y0}" x2="{xl:.1f}" y2="{y0+ph}" stroke="#d97706" stroke-width="0.9" stroke-dasharray="3,3" opacity="0.55"/>')

        if is_r2:
            top = " ".join(f"{xp(i):.1f},{yp(hc[i]):.1f}" for i in range(1, len(layers)))
            bot = " ".join(f"{xp(i):.1f},{yp(col[i]):.1f}" for i in reversed(range(1, len(layers))))
            p.append(f'<polygon points="{top} {bot}" fill="#0d9488" opacity="0.18"/>')

        pts_c = " ".join(f"{xp(i):.1f},{yp(v):.1f}" for i, v in enumerate(col))
        pts_h = " ".join(f"{xp(i):.1f},{yp(v):.1f}" for i, v in enumerate(hc))
        p.append(f'<polyline fill="none" stroke="#64748b" stroke-width="1.8" points="{pts_c}"/>')
        p.append(f'<polyline fill="none" stroke="{color_hc}" stroke-width="2.3" points="{pts_h}"/>')
        for i in range(len(layers)):
            p.append(f'<circle cx="{xp(i):.1f}" cy="{yp(hc[i]):.1f}" r="2.3" fill="{color_hc}"/>')
            p.append(f'<circle cx="{xp(i):.1f}" cy="{yp(col[i]):.1f}" r="1.9" fill="#64748b"/>')
            if i in TAPPED:
                xt = xp(i)
                p.append(f'<polygon points="{xt:.1f},{y0+ph+1} {xt-3.5:.1f},{y0+ph+7} {xt+3.5:.1f},{y0+ph+7}" fill="#0f172a"/>')

        if is_r2:
            x23, yh, yc = xp(23), yp(hc[23]), yp(col[23])
            p.append(f'<line x1="{x23:.1f}" y1="{yh+2:.1f}" x2="{x23:.1f}" y2="{yc-2:.1f}" stroke="#dc2626" stroke-width="2.2"/>')
            p.append(f'<text x="{x23+5:.1f}" y="{(yh+yc)/2+4:.1f}" font-size="9.5" font-weight="700" fill="#dc2626">+0.0413 R² (L23)</text>')
            p.append(f'<text x="{xp(25):.1f}" y="{yp(hc[25])-7:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f766e">Peak 0.6066 (L25)</text>')
        else:
            x35, y35, x36, y36 = xp(35), yp(hc[35]), xp(36), yp(hc[36])
            p.append(f'<line x1="{x35:.1f}" y1="{y35:.1f}" x2="{x36:.1f}" y2="{y36:.1f}" stroke="#dc2626" stroke-width="2.4"/>')
            p.append(f'<text x="{x36-5:.1f}" y="{y36-8:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="#dc2626">L35→36 sync (+0.0711)</text>')
            x23, y23, x24, y24 = xp(23), yp(hc[23]), xp(24), yp(hc[24])
            p.append(f'<text x="{x24+4:.1f}" y="{y24-5:.1f}" font-size="8.8" font-weight="700" fill="#1d4ed8">L23→24 (+0.060)</text>')

        for l in range(0, 40, 4):
            xl = xp(l)
            p.append(f'<text x="{xl:.1f}" y="{y0+ph+18}" text-anchor="middle" font-size="9.2" fill="#334155">L{l}</text>')
        p.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+33}" text-anchor="middle" font-size="10" font-weight="600" fill="#0f172a">Qwen4-35B-A3B Layer Index</text>')
        p.append(f'<text x="{x0-38}" y="{y0+ph/2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#0f172a" transform="rotate(-90 {x0-38} {y0+ph/2:.1f})">{ylabel}</text>')

        # Legend inside panel
        lx, ly = x0 + 8, y0 + ph - 34
        p.append(f'<rect x="{lx}" y="{ly}" width="215" height="28" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>')
        p.append(f'<line x1="{lx+7}" y1="{ly+10}" x2="{lx+24}" y2="{ly+10}" stroke="{color_hc}" stroke-width="2.3"/>')
        p.append(f'<text x="{lx+29}" y="{ly+13}" font-size="8.8" font-weight="600" fill="#0f172a">Uncollapsed 8,192-d 4-Stream HC</text>')
        p.append(f'<line x1="{lx+7}" y1="{ly+22}" x2="{lx+24}" y2="{ly+22}" stroke="#64748b" stroke-width="1.8"/>')
        p.append(f'<text x="{lx+29}" y="{ly+25}" font-size="8.8" fill="#475569">Collapsed 2,048-d Stream Mean</text>')

    draw_panel(58, 62, 442, 224, 0.45, 0.625, [0.46, 0.50, 0.54, 0.58, 0.62], "Held-Out Ridge R²", "(a) Linear Readout Recoverability (HC Wins 39/40 Layers)", r2_hc, r2_col, "#0f766e", True)
    draw_panel(576, 62, 442, 224, 0.45, 0.74, [0.48, 0.54, 0.60, 0.66, 0.72], "Calibrated mKNN (k=10)", "(b) Period-4 QSA Sync Sawtooth Across GDN / QSA Cadence", mk_hc, mk_col, "#1d4ed8", False)

    p.append('</svg>')
    out = OUT / "fig2_prompt_journey_dual.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


def build_fig3_ablations_multimodal_stage2() -> Path:
    """Fig. 3: 3-Panel Vector Chart — (a) Stage-1 11-Run Ablation, (b) Gold-6 Multimodal 16.1x Breakthrough, (c) Stage-2 Protection A/B."""
    W, H = 1040, 345
    p = [svg_header(W, H)]
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Stage-1 Alignment Ablations, Unseen Gold-6 Multimodal Breakthrough (16.1×), and Stage-2 TokenRefiner Protection</text>')

    # Panel A: Horizontal bars of Block-0 Frobenius Error (lower=better) with eRank annotations
    ax0, ay0, aw, ah = 144, 54, 185, 245
    p.append(f'<text x="{ax0 + aw/2 + 12:.1f}" y="42" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">(a) Stage-1 Block-0 Frob ↓ &amp; EffRank (eval_120)</text>')
    s1_rows = [
        ("qformer_neg (64Q)", 0.2479, "eRank 53.5", "#dc2626"),
        ("procrustes (0-step)", 0.1555, "eRank 1,346", "#94a3b8"),
        ("ridge_spread (0-step)", 0.0922, "eRank 1,127", "#94a3b8"),
        ("journey raw_mse", 0.0625, "eRank 916", "#64748b"),
        ("journey ctr_only", 0.0595, "eRank 866", "#64748b"),
        ("journey +reader", 0.0540, "eRank 1,012", "#475569"),
        ("journey full_hero", 0.0515, "eRank 1,033", "#0284c7"),
        ("collapsed_mlp (2K)", 0.0511, "eRank 721 (-27%)", "#d97706"),
        ("multidepth (HERO)", 0.0498, "eRank 983 · .9765", "#0f766e"),
    ]
    max_f = 0.26
    rh = ah / len(s1_rows)
    for i, (lbl, val, note, col) in enumerate(s1_rows):
        y = ay0 + i * rh + 4
        bh = rh - 8
        bw = (val / max_f) * aw
        fw = "700" if col in ("#0f766e", "#dc2626") else "500"
        p.append(f'<text x="{ax0-6}" y="{y+bh/2+3.5:.1f}" text-anchor="end" font-size="8.8" font-weight="{fw}" fill="#1e293b">{lbl}</text>')
        p.append(f'<rect x="{ax0}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        if i == 0:
            p.append(f'<text x="{ax0 + bw - 5:.1f}" y="{y+bh/2+3.2:.1f}" text-anchor="end" font-size="8.1" font-weight="700" fill="#ffffff">{val:.4f} ({note}, 19.3×↓)</text>')
        else:
            tx = ax0 + bw + 4
            p.append(f'<text x="{tx:.1f}" y="{y+bh/2+3.2:.1f}" font-size="8.0" font-weight="{fw}" fill="{col}">{val:.4f} ({note})</text>')
    p.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1"/>')
    p.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0+ah+18}" text-anchor="middle" font-size="9.0" fill="#475569">Block-0 Attention Frobenius Error ↓</text>')

    # Panel B: Gold-6 Unseen Multimodal Breakthrough (Grouped vertical bars)
    bx0, by0, bw_tot, bh_tot = 468, 56, 240, 232
    p.append(f'<text x="{bx0 + bw_tot/2:.1f}" y="42" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">(b) Unseen Gold-6 Multimodal (1280×720)</text>')
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw_tot}" height="{bh_tot}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_b = 1.12
    for tk in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yt = by0 + bh_tot * (1.0 - tk / ymax_b)
        p.append(f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx0+bw_tot}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{bx0-5}" y="{yt+3:.1f}" text-anchor="end" font-size="8.6" fill="#475569">{tk:.2f}</text>')

    metrics_b = [
        ("Vis Cos ↑", 0.3465, 0.6418, 0.6565),
        ("&lt;d&gt; Cos ↑", 0.6357, 0.9049, 0.9414),
        ("B0 Cos ↑", 0.7252, 0.9724, 0.9734),
        ("B0 Frob ↓", 0.9939, 0.0628, 0.0618),
    ]
    gw = bw_tot / len(metrics_b)
    cols_b = ["#94a3b8", "#d97706", "#0f766e"]
    for gi, (mlbl, v0, v1, v2) in enumerate(metrics_b):
        gx = bx0 + gi * gw + 8
        barw = (gw - 20) / 3
        for bi, (val, c) in enumerate(zip((v0, v1, v2), cols_b)):
            h_bar = (val / ymax_b) * bh_tot
            yb = by0 + bh_tot - h_bar
            p.append(f'<rect x="{gx + bi*(barw+2):.1f}" y="{yb:.1f}" width="{barw:.1f}" height="{h_bar:.1f}" rx="1.5" fill="{c}"/>')
            if bi == 2 or (gi == 3 and bi == 0):
                p.append(f'<text x="{gx + bi*(barw+2) + barw/2:.1f}" y="{yb-4:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{c}">{val:.3f}</text>')
        p.append(f'<text x="{gx + (gw-16)/2:.1f}" y="{by0+bh_tot+14}" text-anchor="middle" font-size="8.6" font-weight="600" fill="#1e293b">{mlbl}</text>')

    # Highlight 16.1x arrow
    p.append(f'<text x="{bx0+bw_tot-22:.1f}" y="{by0+130}" text-anchor="middle" font-size="9.0" font-weight="700" fill="#0f766e">16.1×↓</text>')
    # Legend Panel B
    p.append(f'<rect x="{bx0+4}" y="{by0+bh_tot+22}" width="9" height="8" fill="#94a3b8"/><text x="{bx0+16}" y="{by0+bh_tot+29}" font-size="8.0" fill="#334155">Zero-Shot Text</text>')
    p.append(f'<rect x="{bx0+82}" y="{by0+bh_tot+22}" width="9" height="8" fill="#d97706"/><text x="{bx0+94}" y="{by0+bh_tot+29}" font-size="8.0" fill="#334155">Col-2048 MM</text>')
    p.append(f'<rect x="{bx0+156}" y="{by0+bh_tot+22}" width="9" height="8" fill="#0f766e"/><text x="{bx0+168}" y="{by0+bh_tot+29}" font-size="8.0" font-weight="700" fill="#0f766e">Faithful HC</text>')

    # Panel C: Stage-2 TokenRefiner Protection A/B (Held-Out Val Vid MSE + Val Aud MSE stacked)
    cx0, cy0, cw, ch = 768, 56, 254, 232
    p.append(f'<text x="{cx0 + cw/2:.1f}" y="42" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(c) Stage-2 Protection A/B (Val AV MSE ↓)</text>')
    p.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_c = 0.025
    for tk in [0.000, 0.005, 0.010, 0.015, 0.020, 0.025]:
        yt = cy0 + ch * (1.0 - tk / ymax_c)
        p.append(f'<line x1="{cx0}" y1="{yt:.1f}" x2="{cx0+cw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{cx0-5}" y="{yt+3:.1f}" text-anchor="end" font-size="8.4" fill="#475569">{tk:.3f}</text>')

    s2_arms = [
        ("Stage-1\nFaithful\n(0 params)", 0.00163, 0.01573, "0.01736\nDrift 0", True),
        ("S2 Frozen\nRefiner\n(0 params)", 0.00138, 0.01771, "0.01910\nDrift 0", False),
        ("S2 LoRA\nr=16\n(3.33M)", 0.00127, 0.01929, "0.02056\n-22% Vid", False),
        ("S2 Unfrozen\nLow-LR\n(770.7M)", 0.00183, 0.02143, "0.02326*\n+36% Aud!", False),
    ]
    sw = cw / len(s2_arms)
    for si, (lbl, vmse, amse, top_txt, is_win) in enumerate(s2_arms):
        sx = cx0 + si * sw + 12
        sbw = sw - 24
        hv = (vmse / ymax_c) * ch
        ha = (amse / ymax_c) * ch
        yv = cy0 + ch - hv
        ya = yv - ha
        c_vid = "#1d4ed8" if si != 3 else "#b91c1c"
        c_aud = "#14b8a6" if si == 0 else ("#60a5fa" if si < 3 else "#f87171")
        p.append(f'<rect x="{sx:.1f}" y="{yv:.1f}" width="{sbw:.1f}" height="{hv:.1f}" fill="{c_vid}"/>')
        p.append(f'<rect x="{sx:.1f}" y="{ya:.1f}" width="{sbw:.1f}" height="{ha:.1f}" fill="{c_aud}"/>')
        if is_win:
            p.append(f'<rect x="{sx-2:.1f}" y="{ya-2:.1f}" width="{sbw+4:.1f}" height="{hv+ha+4:.1f}" fill="none" stroke="#0f766e" stroke-width="1.8" rx="2"/>')
        lines_t = top_txt.split("\n")
        for li, lt in enumerate(lines_t):
            tc = "#dc2626" if si == 3 else ("#0f766e" if is_win else "#334155")
            p.append(f'<text x="{sx+sbw/2:.1f}" y="{ya-14+li*10:.1f}" text-anchor="middle" font-size="7.7" font-weight="700" fill="{tc}">{lt}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{sx+sbw/2:.1f}" y="{cy0+ch+12+li*9.5:.1f}" text-anchor="middle" font-size="7.9" font-weight="{"700" if is_win else "500"}" fill="#1e293b">{ln}</text>')

    # Legend Panel C
    p.append(f'<rect x="{cx0+8}" y="{cy0+7}" width="9" height="8" fill="#1d4ed8"/><text x="{cx0+20}" y="{cy0+14}" font-size="7.8" fill="#1e293b">Val Vid MSE</text>')
    p.append(f'<rect x="{cx0+82}" y="{cy0+7}" width="9" height="8" fill="#14b8a6"/><text x="{cx0+94}" y="{cy0+14}" font-size="7.8" fill="#1e293b">Val Aud MSE (ep1 peak*)</text>')

    p.append('</svg>')
    out = OUT / "fig3_stage1_multimodal_stage2.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


def build_fig4_gold6_plate() -> Path:
    """Fig. 4: Sanitized 3-Scene × 2-Arm Full-Width 50-Step Base-H3 Gold-6 Visual Plate."""
    scenes = [
        (
            "gold-01: Medieval Ice-Fortress Epic — FL2VA 1280×704 5s (4,532 ch · Frame-0 Start Lock · vCos = 0.9938, aCos = 0.8402)",
            CLIPS / "gold-01-got-wall-single-5s__native_qwen3vl.png",
            CLIPS / "gold-01-got-wall-single-5s__hyperbridge_faithful.png",
        ),
        (
            "gold-04: Boardroom Strategy Multi-Cut — FL2VA 640×352 5s (5,375 ch · 3-Shot Edit · vCos = 0.7930, aCos = 0.7072)",
            CLIPS / "gold-04-boardroom-strategy-multicut-6s__native_qwen3vl.png",
            CLIPS / "gold-04-boardroom-strategy-multicut-6s__hyperbridge_faithful.png",
        ),
        (
            "gold-05: Night Intersection Police Multi-Cut — Ref2VA 640×352 5s (5,423 ch · <Pic 1>+<Aud 1> Shot-2 Reveal · vCos = 0.8778, aCos = 0.6661)",
            CLIPS / "gold-05-police-intersection-night-multicut-8s__native_qwen3vl.png",
            CLIPS / "gold-05-police-intersection-night-multicut-8s__hyperbridge_faithful.png",
        ),
    ]
    W = 2160
    left_w = 240
    strip_w = W - left_w - 20
    strip_h = 166
    hdr_h = 34
    row_gap = 6
    scene_gap = 18
    top_pad = 44
    total_h = top_pad + len(scenes) * (hdr_h + 2 * strip_h + row_gap + scene_gap)

    canvas = Image.new("RGB", (W, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(FONT_BOLD, 24)
    f_scene = load_font(FONT_BOLD, 20)
    f_lbl = load_font(FONT_BOLD, 18)
    f_sub = load_font(FONT_REG, 15)

    draw.text((20, 10), "50-Step Full-Precision BF16 Base MiniMax-H3 + Full VAEs: Native Qwen3-VL-32B (47.98 GiB) vs. HyperBridge-AV-Faithful (Qwen4, 18.46 GiB)", fill=(15, 23, 42), font=f_title)

    y = top_pad
    for title, nat_p, hb_p in scenes:
        draw.rectangle([16, y, W - 16, y + hdr_h - 4], fill=(241, 245, 249), outline=(203, 213, 225))
        draw.text((26, y + 4), title, fill=(15, 23, 42), font=f_scene)
        y += hdr_h

        for arm_lbl, arm_sub, img_p, badge_col in [
            ("Native Teacher", "Qwen3-VL-32B (48 GiB)", nat_p, (71, 85, 105)),
            ("HyperBridge-AV", "Qwen4-35B-A3B (18.5 GiB)", hb_p, (15, 118, 110)),
        ]:
            im = Image.open(img_p).convert("RGB").resize((strip_w, strip_h), Image.Resampling.LANCZOS)
            draw.rectangle([16, y, left_w - 8, y + strip_h], fill=(248, 250, 252), outline=badge_col, width=2)
            draw.rectangle([16, y, 24, y + strip_h], fill=badge_col)
            draw.text((34, y + 52), arm_lbl, fill=badge_col, font=f_lbl)
            draw.text((34, y + 78), arm_sub, fill=(71, 85, 105), font=f_sub)
            canvas.paste(im, (left_w, y))
            draw.rectangle([left_w, y, left_w + strip_w, y + strip_h], outline=(203, 213, 225), width=1)
            y += strip_h + row_gap
        y += scene_gap - row_gap

    out = OUT / "fig4_gold6_visual_plate.png"
    canvas.save(out, optimize=True)
    return out


def build_fig5_subtext_plate() -> Path:
    """Fig. 5: Stage-3 Subtext K=64 Ceiling-Breaking 3-Prompt × 4-Arm Visual Plate."""
    prompts = [
        (
            "eval_0005: \"Dip a glowing red-hot forged horseshoe into a wooden barrel of cold water.\"",
            [
                ("Native Qwen3-VL (x_raw)", "Vid 0.4196 · Aud 0.5943", CLIPS / "eval_0005__native_qwen3vl_raw.png", (100, 116, 139)),
                ("Stage-1 Faithful (K=0)", "Vid 0.4706 · Aud 0.7219", CLIPS / "eval_0005__stage1_faithful_raw.png", (2, 132, 199)),
                ("Stage-3 Subtext (K=64) [Ours]", "Vid 0.4590 (+3.9pp) · Aud 0.6968 (+10.3pp)", CLIPS / "eval_0005__stage3_subtext_raw.png", (15, 118, 110)),
                ("Oracle Qwen3-VL (x*)", "Structured Upper Bound (1.00 / 1.00)", CLIPS / "eval_0005__qwen3vl_structured_oracle.png", (109, 40, 217)),
            ],
        ),
        (
            "eval_0014: \"Cut the single taut anchor rope of a straining hot-air balloon at dawn.\"",
            [
                ("Native Qwen3-VL (x_raw)", "Vid 0.5741 · Aud 0.6282", CLIPS / "eval_0014__native_qwen3vl_raw.png", (100, 116, 139)),
                ("Stage-1 Faithful (K=0)", "Vid 0.6669 · Aud 0.3033", CLIPS / "eval_0014__stage1_faithful_raw.png", (2, 132, 199)),
                ("Stage-3 Subtext (K=64) [Ours]", "Vid 0.6591 (+8.5pp) · Aud 0.7473 (+11.9pp)", CLIPS / "eval_0014__stage3_subtext_raw.png", (15, 118, 110)),
                ("Oracle Qwen3-VL (x*)", "Structured Upper Bound (1.00 / 1.00)", CLIPS / "eval_0014__qwen3vl_structured_oracle.png", (109, 40, 217)),
            ],
        ),
        (
            "eval_0015: \"Pour cold heavy cream slowly into a clear glass mug of dark iced coffee.\"",
            [
                ("Native Qwen3-VL (x_raw)", "Vid 0.7561 · Aud 0.1783", CLIPS / "eval_0015__native_qwen3vl_raw.png", (100, 116, 139)),
                ("Stage-1 Faithful (K=0)", "Vid 0.7616 · Aud 0.1783", CLIPS / "eval_0015__stage1_faithful_raw.png", (2, 132, 199)),
                ("Stage-3 Subtext (K=64) [Ours]", "Vid 0.7751 (+1.9pp) · Aud 0.3704 (2.08×!)", CLIPS / "eval_0015__stage3_subtext_raw.png", (15, 118, 110)),
                ("Oracle Qwen3-VL (x*)", "Structured Upper Bound (1.00 / 1.00)", CLIPS / "eval_0015__qwen3vl_structured_oracle.png", (109, 40, 217)),
            ],
        ),
    ]

    # Each 6-frame strip is 1920x180 (6 frames of 320x180). Show 3 keyframes (f1, f3, f5) per arm across 4 columns!
    W = 2160
    pad = 16
    col_gap = 14
    col_w = (W - 2 * pad - 3 * col_gap) // 4  # 522 px each -> 3 frames of 174x98
    tile_h = 98
    sub_hdr_h = 46
    prompt_h = 34
    row_gap = 16
    top_pad = 44
    total_h = top_pad + len(prompts) * (prompt_h + sub_hdr_h + tile_h + row_gap)

    canvas = Image.new("RGB", (W, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(FONT_BOLD, 23)
    f_prompt = load_font(FONT_BOLD, 19)
    f_arm = load_font(FONT_BOLD, 16)
    f_metric = load_font(FONT_REG, 14)

    draw.text((pad, 10), "Breaking the Legacy Teacher Ceiling (Stage-3 Subtext K=64 on 100% Frozen Base H3): 3/3 Unseen Physics Wins (+4.78 pp Vid / +13.79 pp Aud)", fill=(15, 23, 42), font=f_title)

    y = top_pad
    for ptxt, arms in prompts:
        draw.rectangle([pad, y, W - pad, y + prompt_h - 4], fill=(241, 245, 249), outline=(203, 213, 225))
        draw.text((pad + 10, y + 5), ptxt, fill=(15, 23, 42), font=f_prompt)
        y += prompt_h

        for ci, (albl, mtxt, spath, col) in enumerate(arms):
            x = pad + ci * (col_w + col_gap)
            is_hero = ci == 2
            bg = (236, 253, 245) if is_hero else (248, 250, 252)
            draw.rectangle([x, y, x + col_w, y + sub_hdr_h + tile_h], fill=bg, outline=col, width=3 if is_hero else 1)
            draw.text((x + 8, y + 4), albl, fill=col, font=f_arm)
            draw.text((x + 8, y + 24), mtxt, fill=(30, 41, 59), font=f_metric)

            # Extract frames 0, 2, 5 from 6-frame strip (each 320x180)
            src = Image.open(spath).convert("RGB")
            fw = src.width // 6
            fh = src.height
            tw = col_w // 3
            for fi, fidx in enumerate([0, 2, 5]):
                crop = src.crop((fidx * fw, 0, (fidx + 1) * fw, fh)).resize((tw, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(crop, (x + fi * tw, y + sub_hdr_h))
        y += sub_hdr_h + tile_h + row_gap

    out = OUT / "fig5_stage3_subtext_plate.png"
    canvas.save(out, optimize=True)
    return out


def build_fig6_coresidency() -> Path:
    """Fig. 6: Single-Node Dell Pro Max GB10 Unified-Memory Co-Residency & iie-gb10 Speedup."""
    W, H = 1040, 320
    p = [svg_header(W, H)]
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Single-Node Dell Pro Max GB10 (121.63 GiB Unified LPDDR5X): Co-Residency Memory &amp; Bare-Metal Throughput</text>')

    # Panel A: Stacked Horizontal Memory Bars (Left)
    ax0, ay0, aw, ah = 185, 68, 415, 204
    p.append(f'<text x="{ax0 + aw/2 - 30:.1f}" y="42" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(a) Unified Memory Budget vs. 121.63 GiB Ceiling</text>')
    max_g = 175.0
    def xg(g): return ax0 + (g / max_g) * aw

    # Vertical grid + ceiling
    for g in [0, 40, 80, 120, 160]:
        x = xg(g)
        p.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{x:.1f}" y="{ay0+ah+15}" text-anchor="middle" font-size="9.0" fill="#475569">{g} GiB</text>')

    xc = xg(121.63)
    p.append(f'<line x1="{xc:.1f}" y1="{ay0-4}" x2="{xc:.1f}" y2="{ay0+ah+4}" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,3"/>')
    p.append(f'<text x="{xc:.1f}" y="{ay0-8}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#dc2626">121.63 GiB Limit</text>')

    bars = [
        ("vLLM FP8 + Base H3\n(OOM — Fails!)", [(96.0, "#ef4444", "vLLM 96G"), (61.88, "#3b82f6", "H3 61.9G"), (10.26, "#a855f7", "VAE")], "168.1 GiB (OOM)"),
        ("Native Qwen3-VL + H3\n(Memory Wall)", [(47.98, "#f97316", "Qwen3-VL 48.0G"), (61.88, "#3b82f6", "H3 61.9G"), (10.26, "#a855f7", "10.3G")], "120.1G (&lt;1.5G!)"),
        ("iie-gb10 + Base H3 BF16\n(Paper 1 Live Verified)", [(18.46, "#0f766e", "iie 18.5G"), (61.88, "#3b82f6", "Base H3 61.9G"), (7.06, "#94a3b8", "OS/Act")], "87.4G (32.5G Free!)"),
        ("iie-gb10 + Sprint-2 H3*\n(Paper 2 Live :8092)", [(19.41, "#0f766e", "iie 19.4G"), (37.65, "#2563eb", "Folded/FP8 37.7G"), (9.5, "#94a3b8", "OS")], "66.6G (55G Free!)"),
    ]
    rh = ah / len(bars)
    for i, (lbl, segs, note) in enumerate(bars):
        y = ay0 + i * rh + 8
        bh = rh - 16
        lns = lbl.split("\n")
        p.append(f'<text x="{ax0-8}" y="{y+bh/2-1:.1f}" text-anchor="end" font-size="8.9" font-weight="700" fill="#0f172a">{lns[0]}</text>')
        p.append(f'<text x="{ax0-8}" y="{y+bh/2+11:.1f}" text-anchor="end" font-size="8.0" fill="{"#dc2626" if i<2 else "#0f766e"}">{lns[1]}</text>')
        cx = ax0
        for g, col, txt in segs:
            sw = (g / max_g) * aw
            p.append(f'<rect x="{cx:.1f}" y="{y:.1f}" width="{sw:.1f}" height="{bh:.1f}" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
            if sw > 36:
                p.append(f'<text x="{cx+sw/2:.1f}" y="{y+bh/2+3.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#ffffff">{txt}</text>')
            cx += sw
        tc = "#dc2626" if i < 2 else "#0f766e"
        if cx + 82 < ax0 + aw + 30:
            p.append(f'<text x="{cx+5:.1f}" y="{y+bh/2+3.5:.1f}" font-size="8.3" font-weight="700" fill="{tc}">{note}</text>')
        else:
            p.append(f'<text x="{cx-4:.1f}" y="{y-3:.1f}" text-anchor="end" font-size="8.1" font-weight="700" fill="{tc}">{note}</text>')

    p.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+33}" text-anchor="middle" font-size="8.4" fill="#64748b">*Paper 2 companion stack folds AdaLN &amp; quantizes non-FC2 weights for 49–55 GiB free unified RAM.</text>')

    # Panel B: Decode Throughput Comparison (Right)
    bx0, by0, bw, bh = 684, 68, 336, 204
    p.append(f'<text x="{bx0 + bw/2:.1f}" y="42" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(b) Qwen4-35B-A3B Decode &amp; Engram Roofline</text>')
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#fafbfc" stroke="#cbd5e1"/>')
    ymax_t = 50.0
    for tk in [0, 10, 20, 30, 40, 50]:
        yt = by0 + bh * (1.0 - tk / ymax_t)
        p.append(f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx0+bw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{bx0-6}" y="{yt+3:.1f}" text-anchor="end" font-size="8.8" fill="#475569">{tk}</text>')
    p.append(f'<text x="{bx0-34}" y="{by0+bh/2:.1f}" text-anchor="middle" font-size="9.6" font-weight="600" fill="#0f172a" transform="rotate(-90 {bx0-34} {by0+bh/2:.1f})">Decode Speed (tok/s)</text>')

    # Roofline horizontal line at 44.0 tok/s
    yr = by0 + bh * (1.0 - 44.0 / ymax_t)
    p.append(f'<line x1="{bx0}" y1="{yr:.1f}" x2="{bx0+bw}" y2="{yr:.1f}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="5,3"/>')
    p.append(f'<text x="{bx0+bw-6}" y="{yr-5:.1f}" text-anchor="end" font-size="8.4" font-weight="700" fill="#0f172a">BW Ceiling: 44.0 tok/s (228 GB/s ÷ 5.18 GB/tok)</text>')

    t_bars = [
        ("vLLM FP8\n(Agg, 96 GiB)", 8.31, "#ef4444", "8.31\n(1.00×)"),
        ("vLLM FP8\n(Peak, 96 GiB)", 14.60, "#f97316", "14.6\n(1.76×)"),
        ("iie-gb10\n(Serving, 19.4 GiB)", 26.91, "#0f766e", "26.91\n(3.24×! · 61% BW)"),
    ]
    tbw = 66
    gap = (bw - len(t_bars) * tbw) / (len(t_bars) + 1)
    for i, (lbl, val, col, top) in enumerate(t_bars):
        x = bx0 + gap + i * (tbw + gap)
        hb = (val / ymax_t) * bh
        yb = by0 + bh - hb
        p.append(f'<rect x="{x:.1f}" y="{yb:.1f}" width="{tbw}" height="{hb:.1f}" rx="3" fill="{col}"/>')
        for li, tl in enumerate(top.split("\n")):
            p.append(f'<text x="{x+tbw/2:.1f}" y="{yb-16+li*10:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{col}">{tl}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            p.append(f'<text x="{x+tbw/2:.1f}" y="{by0+bh+13+li*10:.1f}" text-anchor="middle" font-size="8.3" font-weight="600" fill="#1e293b">{ln}</text>')

    p.append(f'<text x="{bx0+bw/2:.1f}" y="{by0+bh+35}" text-anchor="middle" font-size="8.4" font-weight="600" fill="#0f766e">12/12 Greedy Parity · 17.87 s Load · 0.09–0.77 ms NVMe Engram · 692 tok/s 8L Ext</text>')

    p.append('</svg>')
    out = OUT / "fig6_gb10_coresidency.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


def build_fig7_openvdn_and_live_ref2va() -> Path:
    """Fig. 6: Zero-Retrain OpenVDN Transfer (14.38s), Multi-Image DeepStack 25.00s (600f, 3-Ref) & Live :8092 Ref2VA."""
    p3 = REPO / "opt_h3_gb10" / "phase3_explorations"
    im_vdn = Image.open(p3 / "t41_openvdn" / "p3_t41_b_vdn_8nfe_14s_fp8_strip.png").convert("RGB")
    im_25s = Image.open(p3 / "t46_multiref_long_title" / "t46_b_spectre_void_25s_3ref_strip.png").convert("RGB")
    im_ref = Image.open(p3 / "t0_live_720p" / "live_clip01_720p_gold06_ref2va_strip.png").convert("RGB")

    W = 2160
    tw = 2120
    vdn_h = int(round(im_vdn.height * (tw / im_vdn.width)))  # ~398 px
    s25_h = int(round(im_25s.height * (tw / im_25s.width)))  # ~202 px
    ref_h = int(round(im_ref.height * (tw / im_ref.width)))  # ~195 px
    H = 48 + 28 + vdn_h + 16 + 28 + s25_h + 16 + 28 + ref_h + 16

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = load_font(FONT_BOLD, 23)
    fh = load_font(FONT_BOLD, 17)
    fb = load_font(FONT_BOLD, 15)

    d.text((20, 12), "Zero-Retrain OpenVDN Transfer (14.38 s), Multi-Image DeepStack 3-Ref Scaling (25.00 s / 600f) & Live :8092/:8080 Co-Residency", fill=(15, 23, 42), font=ft)

    # Panel (a): OpenVDN 14.38s strip
    y_a = 46
    d.text((20, y_a), "(a) Zero-Retrain HyperBridge-AV Transfer into OpenVDN/vdn-minimax-h3 (800 Video DeltaNet Tensors + 571 LoRA Pairs · 1344×768, 345f / 14.38 s, 0.0000 Leak)", fill=(15, 118, 110), font=fh)
    im_vdn_r = im_vdn.resize((tw, vdn_h), Image.Resampling.LANCZOS)
    canvas.paste(im_vdn_r, (20, y_a + 26))
    d.rectangle([20, y_a + 26, 20 + tw, y_a + 26 + vdn_h], outline=(15, 118, 110), width=3)

    panel_w = tw // 3
    badges = [
        "Frame 0 (0.0 s) · <Picture 1> Anchor",
        "Mid-Take (~7.0 s) · Multi-Actor Reaction Cut",
        "Frame 325/345 (13.5 s) · Identity, Hands & Lighting Held",
    ]
    for idx, btxt in enumerate(badges):
        bx = 20 + idx * panel_w + 10
        by = y_a + 34
        bw = int(d.textlength(btxt, font=fb)) + 18
        d.rectangle([bx, by, bx + bw, by + 26], fill=(15, 23, 42))
        d.text((bx + 9, by + 4), btxt, fill=(255, 255, 255), font=fb)

    # Panel (b): Hero 6-panel 25.00s 3-ref SPECTRE OF THE VOID strip
    y_b = y_a + 26 + vdn_h + 14
    d.text((20, y_b), "(b) Multi-Image DeepStack [8,16,24] Zero-Memorization 3-Ref Scaling ('SPECTRE OF THE VOID' · 25.00 s / 600f, 7 Shots · Zero Identity Drift at Frame 564/600 [23.5 s]!)", fill=(124, 58, 237), font=fh)
    im_25s_r = im_25s.resize((tw, s25_h), Image.Resampling.LANCZOS)
    canvas.paste(im_25s_r, (20, y_b + 26))
    d.rectangle([20, y_b + 26, 20 + tw, y_b + 26 + s25_h], outline=(124, 58, 237), width=3)

    # Panel (c): Live :8092 720p Ref2VA strip
    y_c = y_b + 26 + s25_h + 14
    d.text((20, y_c), "(c) Live :8092 Promoted 720p Ref2VA (gold-06 Thriller, 124f, 621.7 s denoise, 33.6 s hot-swap, 0.0000 Leak) Co-Resident w/ :8080 Iternal Inference Engine (335.3–358.2 ms Chat)", fill=(30, 64, 175), font=fh)
    im_ref_r = im_ref.resize((tw, ref_h), Image.Resampling.LANCZOS)
    canvas.paste(im_ref_r, (20, y_c + 26))
    d.rectangle([20, y_c + 26, 20 + tw, y_c + 26 + ref_h], outline=(30, 64, 175), width=2)

    out = OUT / "fig7_openvdn_transfer_and_live_ref2va.png"
    canvas.save(out, optimize=True)
    return out


if __name__ == "__main__":
    outs = [
        build_fig1_architecture(),
        build_fig2_geometry(),
        build_fig3_ablations_multimodal_stage2(),
        build_fig4_gold6_plate(),
        build_fig5_subtext_plate(),
        build_fig6_coresidency(),
        build_fig7_openvdn_and_live_ref2va(),
    ]
    for o in outs:
        if o.suffix == ".svg":
            ET.fromstring(o.read_text(encoding="utf-8"))
        print("Wrote & Validated:", o, f"({o.stat().st_size:,} bytes)")
