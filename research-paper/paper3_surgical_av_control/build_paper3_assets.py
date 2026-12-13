#!/usr/bin/env python3
"""Generate all 7 publication-grade full-width figures for Paper 3 (Surgical AV Control & Cinematic Finishing)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OPT = REPO / "opt_h3_gb10"
EXP = OPT / "exp_overnight"
P3 = OPT / "phase3_explorations"
OUT = REPO / "research-paper" / "paper3_surgical_av_control" / "assets"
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


def build_fig1_pipeline() -> Path:
    """Fig. 1: End-to-End Surgical Audio-Visual Control Pipeline on Dual Dell Pro Max GB10."""
    W, H = 1040, 325
    p = [svg_header(W, H)]
    p.append(
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker></defs>'
    )
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">End-to-End Zero-Retraining Surgical Audio-Visual Control &amp; Cinematic Finishing Pipeline on Dell Pro Max GB10</text>')

    stages = [
        (
            "STAGE 1 · Exp E3",
            "Official 320-Tok Grammar",
            "#eff6ff", "#1d4ed8", "#1e3a8a",
            [
                "• Compact H3-native JSON/YAML spec",
                "• 3.8× fewer tokens (1,344 → 353 tok)",
                "• 1.86× faster Qwen4 encode (2.08 s)",
                "• Explicit non_diegetic_music: N/A",
                "• Fixes Q2 STRATEGY REVIEW text",
                "Limitation: Fantasy (0.526) &amp; Sci-Fi",
                "(0.216) genre priors still leak drones!",
            ],
        ),
        (
            "STAGE 2 · Exp E4 &amp; T4.2",
            "Exact Pre-Quant FP32 LoRA",
            "#f0fdf4", "#15803d", "#14532d",
            [
                "• 4 ComfyUI→FastVideo layout fixes:",
                "  1) mlp.fc1 [gate,val]↔[val,gate]",
                "  2) token_refiner.blocks routing",
                "  3) FoldedAdaLN B@(A@V_24^T)",
                "  4) norm_out + 0-RAM unmerge",
                "• Merged in FP32 BEFORE FP8 pack",
                "• Dream Duo (0.35–0.55) + 12s Turbo",
            ],
        ),
        (
            "STAGE 3 · Exp E1",
            "8-D Audio Abliteration",
            "#ecfeff", "#0f766e", "#134e4a",
            [
                "• 8-D music subspace (80.3–85.2% var)",
                "• Gram-Schmidt orthogonalized vs.",
                "  speech &amp; Foley protection basis",
                "• torch.compile-safe residual hook on",
                "  gen audio rows {34,38,42,46,49}",
                "• Head bake W_o' = W_o − (W_oU_o)U_o^T",
                "• 0 ms overhead · 9/9 clips = 0.0000!",
            ],
        ),
        (
            "STAGE 4 · Finishing + T4.4",
            "Scene-Linear v2 &amp; Post-VAE",
            "#fefce8", "#b45309", "#78350f",
            [
                "• Inverse sRGB → scene-linear RGB",
                "• Halation (&gt;0.88) + −14% amber de-sat",
                "• C1 tanh shoulder (0.72) + toe (+0.003)",
                "• Tone-weighted 35mm midtone grain",
                "• Lifts blind DP 6.5 → 8.0/10 (+1.5)",
                "• Optional T4.4 CPU lab (42.9 s):",
                "  planar text lock &amp; DOF face refine",
            ],
        ),
    ]
    cw = 236
    gap = 20
    x0 = 18
    y0 = 38
    ch = 218
    for i, (st, title, bg, bd, tc, lines) in enumerate(stages):
        x = x0 + i * (cw + gap)
        p.append(f'<rect x="{x}" y="{y0}" width="{cw}" height="{ch}" rx="6" fill="{bg}" stroke="{bd}" stroke-width="1.4"/>')
        p.append(f'<rect x="{x}" y="{y0}" width="{cw}" height="38" rx="6" fill="{bd}"/>')
        p.append(f'<text x="{x+cw/2:.1f}" y="{y0+14}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#e2e8f0">{st}</text>')
        p.append(f'<text x="{x+cw/2:.1f}" y="{y0+30}" text-anchor="middle" font-size="10.6" font-weight="700" fill="#ffffff">{title}</text>')
        for li, ln in enumerate(lines):
            is_hi = li == len(lines) - 1
            p.append(f'<text x="{x+9}" y="{y0+56+li*22.5:.1f}" font-size="8.5" font-weight="{"700" if is_hi else "500"}" fill="{tc if is_hi else "#1e293b"}">{ln}</text>')
        if i < 3:
            ax = x + cw + 2
            p.append(f'<line x1="{ax}" y1="{y0+ch/2:.1f}" x2="{ax+gap-5}" y2="{y0+ch/2:.1f}" stroke="#0f766e" stroke-width="2.2" marker-end="url(#arr)"/>')

    # Bottom verified summary bar
    p.append('<rect x="18" y="268" width="1004" height="46" rx="5" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.1"/>')
    p.append('<text x="520" y="286" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">Verified Live on Dual Dell Pro Max GB10 (:8092 Promoted CLIP-01 + Sandbox Node): 0.0000 Music Leakage Across 9/9 E1-Protected Clips</text>')
    p.append('<text x="520" y="303" text-anchor="middle" font-size="8.8" fill="#334155">Presets: Cinema Master 1080p (24.98m BF16 · −70.8 dBFS · 8.0/10)  |  Fast Cinema 1080p T4.2D (11.59m FP8 12s Duo 0.35 · −62.5 dBFS · 0% Clip)  |  Talking-Head 8s (8.47m, 12.2×)</text>')

    p.append('</svg>')
    out = OUT / "fig1_surgical_av_pipeline.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig2_e1_subspace_and_spectrograms() -> Path:
    """Fig. 2: E1 8-D Music Subspace Variance & Speech/Foley Overlap (Left) + 5-Arm Mel-Spectrogram Plate (Right)."""
    data = json.loads((EXP / "exp_e1_audio_abliteration_summary.json").read_text())
    stats = data["dissection_stats"]

    W, H = 2160, 860
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fh = lf(FONT_BOLD, 20)
    fl = lf(FONT_BOLD, 16)
    fr = lf(FONT_REG, 15)
    fs = lf(FONT_REG, 13)

    d.text((20, 12), "Exp E1 Mechanistic Audio-Stream Dissection: 8-D Music Subspace Concentration (Left) & 5-Arm Mel-Spectrogram Proof (Right)", fill=(15, 23, 42), font=ft)

    # LEFT HALF: Grouped Variance Bars (x = 20..1040, y = 52..840)
    d.rectangle([20, 52, 1040, 842], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((38, 64), "(a) Pre-Orthogonalization Music Variance Fraction & Speech/Foley Overlap", fill=(15, 23, 42), font=fh)

    keys = ["blk_34", "blk_38", "blk_42", "blk_46", "blk_49", "audio_proj_out_in"]
    klbls = ["Block 34", "Block 38", "Block 42", "Block 46", "Block 49", "audio_proj_out"]
    # Legend ABOVE plot box so 95% bars never overlap legend!
    cols = [(59, 130, 246), (15, 118, 110), (14, 165, 233), (220, 38, 38)]
    leg = [("Top-1 Dim Var", cols[0]), ("Top-8 Dims (75–85%!)", cols[1]), ("Top-16 Dims (up to 95.2%)", cols[2]), ("Raw Speech/Foley Overlap", cols[3])]
    lx, ly = 42, 96
    d.rectangle([lx - 4, ly - 4, 1024, ly + 26], fill=(255, 255, 255), outline=(203, 213, 225))
    cx = lx + 6
    for nm, col in leg:
        d.rectangle([cx, ly + 3, cx + 16, ly + 17], fill=col)
        d.text((cx + 22, ly + 2), nm, fill=(15, 23, 42), font=fr)
        cx += 238 if "Top-16" in nm else (232 if "Top-8" in nm else (188 if "Top-1 " in nm else 240))

    px0, py0, pw, ph = 105, 136, 900, 492
    d.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(255, 255, 255), outline=(148, 163, 184), width=1)
    ymax_pct = 108.0

    for pct in [0, 20, 40, 60, 80, 100]:
        yy = py0 + ph - int((pct / ymax_pct) * ph)
        d.line([px0, yy, px0 + pw, yy], fill=(226, 232, 240), width=1)
        d.text((px0 - 52, yy - 9), f"{pct}%", fill=(71, 85, 105), font=fr)

    gw = pw // len(keys)
    bw = 30
    for gi, (k, kl) in enumerate(zip(keys, klbls)):
        st = stats[k]
        vals = [st["top1_var_frac"] * 100, st["top8_var_frac"] * 100, st["top16_var_frac"] * 100, st["raw_overlap_with_speech_foley"] * 100]
        gx = px0 + gi * gw + 14
        for bi, (v, col) in enumerate(zip(vals, cols)):
            bh = int((v / ymax_pct) * ph)
            bx = gx + bi * (bw + 3)
            by = py0 + ph - bh
            d.rectangle([bx, by, bx + bw, py0 + ph], fill=col)
            if bi in (1, 2, 3):
                d.text((bx - 2, by - 18), f"{v:.0f}%", fill=col, font=fs)
        d.text((gx + 10, py0 + ph + 10), kl, fill=(15, 23, 42), font=fl)
        d.text((gx + 14, py0 + ph + 30), f"L2={st['mean_diff_l2']:.0f}" if st["mean_diff_l2"] >= 10 else f"L2={st['mean_diff_l2']:.2f}", fill=(100, 116, 139), font=fs)

    # Key mechanistic insight box at bottom of Left Half
    d.rectangle([38, 696, 1020, 826], fill=(236, 253, 245), outline=(15, 118, 110), width=2)
    d.text((54, 706), "Why Speech/Foley Gram-Schmidt Orthogonalization & Multi-Layer Projection Are Essential:", fill=(15, 118, 110), font=fl)
    d.text((54, 732), "1. Top-8 music directions explain 80.3%–85.2% of score variance (blk_34,42,46,49 & proj_out), peaking at 95.2% in 16 dims (blk_49).", fill=(30, 41, 59), font=fr)
    d.text((54, 756), "2. Raw music subspace overlaps 39.5%–48.5% with speech/Foley -> orthogonalizing against silent-protect pairs preserves dialogue!", fill=(30, 41, 59), font=fr)
    d.text((54, 780), "3. Head-only bake (Arm 3) fails (30 ridges, 0.700 leak); projecting residual y' = P_l y across {34..49} + proj_out hits 0.0000 leak!", fill=(15, 118, 110), font=fl)

    # RIGHT HALF: Real 5-Arm Mel-Spectrograms sliced cleanly from exp_e1_spectrograms.png (640x1200 -> 5 strips of 640x240)
    d.rectangle([1062, 52, 2140, 842], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((1080, 64), "(b) 5-Arm Boardroom Mel-Spectrograms (Non-Speech Gap Highlighted Right)", fill=(15, 23, 42), font=fh)

    spec_src = Image.open(EXP / "exp_e1_spectrograms.png").convert("RGB")
    sh_src = spec_src.height // 5  # 240 px per arm (top 22px is built-in tiny dark label)
    arm_meta = [
        ("Arm 1 Control (Prompt Demands Music)", "Gap: −36.1 dBFS · 34 ridges · Leak 0.828 [MUSIC]", (220, 38, 38)),
        ("Arm 2 Control (non_diegetic_music: N/A)", "Gap: −64.5 dBFS · 1 ridge · Leak 0.000 [DRY REF]", (71, 85, 105)),
        ("Arm 3 audio_proj_out.weight Only (k=8)", "Gap: −39.4 dBFS · 30 ridges · Leak 0.700 [FAILS]", (217, 119, 6)),
        ("Arm 4 Multi-Layer {34..49}+Head (Asks Music!)", "Gap: −73.6 dBFS · 0 ridges · SNR 44.8 dB · 0.000 [HERO]", (15, 118, 110)),
        ("Arm 5 Aggressive (k=16, α=1.3 Raw)", "Gap: −71.3 dBFS · Stationary bands/smear [REJECT]", (153, 27, 27)),
    ]
    sx0 = 1080
    sw_dst = 1040
    sh_dst = 103
    sy = 98
    for i, (t1, t2, col) in enumerate(arm_meta):
        crop = spec_src.crop((0, i * sh_src + 24, spec_src.width, (i + 1) * sh_src)).resize((sw_dst, sh_dst), Image.Resampling.LANCZOS)
        is_hero = i == 3
        d.rectangle([sx0, sy, sx0 + sw_dst, sy + 28 + sh_dst], fill=(236, 253, 245) if is_hero else (255, 255, 255), outline=col, width=3 if is_hero else 1)
        d.rectangle([sx0, sy, sx0 + sw_dst, sy + 26], fill=col)
        d.text((sx0 + 10, sy + 4), t1, fill=(255, 255, 255), font=fl)
        d.text((sx0 + sw_dst - 470, sy + 4), t2, fill=(254, 249, 195) if is_hero else (241, 245, 249), font=fr)
        canvas.paste(crop, (sx0, sy + 27))
        gx1 = sx0 + int(sw_dst * 0.48)
        d.rectangle([gx1, sy + 29, sx0 + sw_dst - 4, sy + 25 + sh_dst], outline=(56, 189, 248) if not is_hero else (74, 222, 128), width=2)
        sy += 28 + sh_dst + 9

    d.text((1080, 814), "Cyan/green right box marks the Non-Speech Gap window: Arm 4 erases all 34 horizontal score harmonics even when the prompt demands music.", fill=(71, 85, 105), font=fs)

    out = OUT / "fig2_e1_subspace_spectrograms.png"
    canvas.save(out, optimize=True)
    return out


def build_fig3_cross_genre_gap_audit() -> Path:
    """Fig. 3: Cross-Genre 21-Clip Non-Speech Gap Music Leakage Audit directly from all 4 verified JSON files."""
    aud1 = json.loads((EXP / "audio_nonspeech_gap_audit.json").read_text())
    aud7 = json.loads((EXP / "e7_1080p_audio_gap_audit.json").read_text())
    aud_t0 = json.loads((P3 / "t0_live_720p/t0_live_720p_audio_audit.json").read_text())
    aud_t42 = json.loads((P3 / "t42_turbo_duo/t42_audio_gap_audit.json").read_text())

    by_name = {r["clip"]: r for r in aud1}
    for r in aud7:
        by_name[r["clip"]] = r
    for k, v in aud_t0.items():
        by_name[k] = v
    for k, v in aud_t42.items():
        by_name[k] = v

    # Ordered showcase of 18 distinct clips across 3 regimes (Controls, Prompt-Only E3, E1-Protected Champions)
    ordered = [
        # Regime 1: Controls & Insufficient Head-Only
        ("E3d Music Ctrl", "e3d_gold04_640p_h3native_music_control", "#dc2626"),
        ("E1-1 Asks Music", "e1_arm1_ctrl_asks_music", "#dc2626"),
        ("E1-3 Head-Only", "e1_arm3_projout_weight_ablit_k8", "#ea580c"),
        # Regime 2: Prompt-Tag Only (E3) — Genre-Prior Failure Exposed!
        ("E3h Fantasy (No E1!)", "e3h_gold01_720p_h3native_nomusic", "#b91c1c"),
        ("E3j Sci-Fi (No E1!)", "e3j_gold02_1080p_scifi_ref2va_nomusic", "#d97706"),
        ("E3a Verbose 1344t", "e3a_gold04_640p_verbose_1344tok", "#f59e0b"),
        ("E3g Police 720p", "e3g_gold05_720p_ref2va_h3native_nomusic", "#0284c7"),
        ("E3b Boardroom 640p", "e3b_gold04_640p_h3native_320tok_nomusic", "#0284c7"),
        ("E3f Boardroom 1080p", "e3f_gold04_1080p_h3native_320tok_nomusic", "#0284c7"),
        ("E3i Thriller 720p", "e3i_gold06_720p_thriller_ref2va_nomusic", "#0284c7"),
        # Regime 3: E1-Protected Stack (100% ZERO_MUSIC — 9/9 = 0.0000!)
        ("E1-4 Asks Music+E1", "e1_arm4_multilayer_ablit_k8_a100", "#0f766e"),
        ("E7-4 Ultimate 1080p", "e7_arm4_ultimate_1080p_cinema_nomusic", "#0f766e"),
        ("E7-5 12s Turbo 1080p", "e7_arm5_turbo_v4_1080p_12step_nomusic", "#0f766e"),
        ("E7-6 8s Duo 1080p", "e7_arm6_turbo_v4_cinema_1080p_8step_nomusic", "#0f766e"),
        ("Live :8092 FL2VA", "live_clip01_720p_gold04_fl2va", "#15803d"),
        ("Live :8092 Ref2VA", "live_clip01_720p_gold06_ref2va", "#15803d"),
        ("T4.2b 720p Duo0.35", "p3_t42_b_720p_turbo12_duo035", "#15803d"),
        ("T4.2d 1080p Duo0.35", "p3_t42_d_1080p_turbo12_duo035", "#15803d"),
    ]

    W, H = 1040, 345
    p = [svg_header(W, H)]
    p.append('<text x="520" y="20" text-anchor="middle" font-size="13.2" font-weight="700" fill="#0f172a">Cross-Genre Non-Speech Gap Music Leakage Audit (18 Representative Clips Across Controls, Prompt-Only E3, &amp; E1-Protected Stack)</text>')

    # Top panel: Gap Music Leakage Score (0..1.0)
    x0, y0, pw, ph = 58, 54, 962, 138
    p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#cbd5e1"/>')
    # Background regime shading
    slot = pw / len(ordered)
    p.append(f'<rect x="{x0}" y="{y0}" width="{slot*3:.1f}" height="{ph}" fill="#fee2e2" opacity="0.45"/>')
    p.append(f'<rect x="{x0+slot*3:.1f}" y="{y0}" width="{slot*7:.1f}" height="{ph}" fill="#fef3c7" opacity="0.45"/>')
    p.append(f'<rect x="{x0+slot*10:.1f}" y="{y0}" width="{slot*8:.1f}" height="{ph}" fill="#dcfce7" opacity="0.48"/>')
    p.append(f'<text x="{x0+slot*1.5:.1f}" y="{y0+13}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#991b1b">Music Ctrls / Head-Only</text>')
    p.append(f'<text x="{x0+slot*6.5:.1f}" y="{y0+13}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#92400e">Prompt-Only E3 (Breaks on Fantasy &amp; Sci-Fi!)</text>')
    p.append(f'<text x="{x0+slot*14.0:.1f}" y="{y0+13}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#166534">E1 Multi-Layer Protected Stack (100%: 0.0000 Leakage!)</text>')

    for tk in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yt = y0 + ph * (1.0 - tk)
        p.append(f'<line x1="{x0}" y1="{yt:.1f}" x2="{x0+pw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        p.append(f'<text x="{x0-5}" y="{yt+3:.1f}" text-anchor="end" font-size="8.2" fill="#475569">{tk:.2f}</text>')
    p.append(f'<text x="16" y="{y0+ph/2:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f172a" transform="rotate(-90 16 {y0+ph/2:.1f})">Gap Leak ↓</text>')

    # Bottom panel: Speech-to-Gap SNR (dB)
    y1, ph1 = 204, 82
    p.append(f'<rect x="{x0}" y="{y1}" width="{pw}" height="{ph1}" fill="#fafbfc" stroke="#cbd5e1"/>')
    for tk in [0, 20, 40, 60]:
        yt = y1 + ph1 * (1.0 - tk / 60.0)
        p.append(f'<line x1="{x0}" y1="{yt:.1f}" x2="{x0+pw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        p.append(f'<text x="{x0-5}" y="{yt+3:.1f}" text-anchor="end" font-size="8.0" fill="#475569">{tk}</text>')
    p.append(f'<text x="16" y="{y1+ph1/2:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f172a" transform="rotate(-90 16 {y1+ph1/2:.1f})">SNR (dB) ↑</text>')

    barw = slot - 12
    for i, (lbl, key, col) in enumerate(ordered):
        r = by_name[key]
        leak = r["gap_music_leakage_score"]
        ridges = int(round(r["max_sustained_harmonic_ridges"]))
        snr = r["speech_to_gap_snr_db"]
        bx = x0 + i * slot + 6

        # Top leakage bar
        lh = max(2.0, leak * (ph - 18))
        ly = y0 + ph - lh
        p.append(f'<rect x="{bx:.1f}" y="{ly:.1f}" width="{barw:.1f}" height="{lh:.1f}" rx="1.5" fill="{col}"/>')
        if leak > 0.01:
            p.append(f'<text x="{bx+barw/2:.1f}" y="{ly-3:.1f}" text-anchor="middle" font-size="7.3" font-weight="700" fill="{col}">{leak:.2f} ({ridges}r)</text>')
        else:
            p.append(f'<text x="{bx+barw/2:.1f}" y="{y0+ph-6:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="{col}">0.00</text>')

        # Bottom SNR bar
        sh = (min(snr, 58.0) / 60.0) * ph1
        sy = y1 + ph1 - sh
        p.append(f'<rect x="{bx:.1f}" y="{sy:.1f}" width="{barw:.1f}" height="{sh:.1f}" rx="1.5" fill="{col}" opacity="0.80"/>')
        p.append(f'<text x="{bx+barw/2:.1f}" y="{sy-2.5:.1f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="#1e293b">{snr:.0f}</text>')

        # Angled x-label
        lx = bx + barw / 2
        ly_lbl = y1 + ph1 + 7
        p.append(f'<text x="{lx:.1f}" y="{ly_lbl}" text-anchor="end" font-size="7.3" font-weight="{"700" if i>=10 or i in (3,4) else "500"}" fill="{col if i in (3,4) else "#1e293b"}" transform="rotate(-28 {lx:.1f} {ly_lbl})">{lbl}</text>')

    p.append('</svg>')
    out = OUT / "fig3_cross_genre_gap_audit.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig4_lora_parity_and_ablation() -> Path:
    """Fig. 4: 4-Bug ComfyUI->FastVideo LoRA Parity Schematic + 9-Arm 720p Visual Strip & Tradeoff Plate."""
    e4 = json.loads((EXP / "exp_e4_opensource_loras_summary.json").read_text())

    W, H = 2160, 1020
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fh = lf(FONT_BOLD, 20)
    fl = lf(FONT_BOLD, 16)
    fr = lf(FONT_REG, 15)
    fs = lf(FONT_REG, 13)

    d.text((20, 12), "Exp E4 Exact Cross-Framework LoRA Weight Surgery (0 Unmatched Tensors) & 9-Arm 720p Benchmark on Dell Pro Max GB10", fill=(15, 23, 42), font=ft)

    # TOP LEFT: 4 Silent Layout Bugs Fixed Box
    d.rectangle([20, 52, 1040, 388], fill=(248, 250, 252), outline=(15, 118, 110), width=2)
    d.rectangle([20, 52, 1040, 88], fill=(15, 118, 110))
    d.text((36, 60), "(a) Four Silent ComfyUI → FastVideo H3 LoRA Layout Bugs Fixed (259/259 Turbo-v4 Tensors!)", fill=(255, 255, 255), font=fh)
    bugs = [
        ("1. mlp.fc1 SwiGLU Half Swap:",
         "ComfyUI/Native H3 stores [gate, value] (silu(g)*v), whereas FastVideo ff.fc_in stores [value, gate] (v*silu(g)).",
         "Exact row-half permutation restores full LoRA convergence across every SwiGLU block."),
        ("2. token_refiner.blocks Routing:",
         "Routes token_refiner.blocks.0..1 cleanly to dit.token_refiner.refiner_blocks[0..1] (with _text_cache",
         "invalidation) instead of silently corrupting dit.transformer_blocks[0..1]."),
        ("3. FoldedAdaLN Subspace Merge:",
         "Projects full-rank AdaLN updates into Rank-24 folded space: w_folded += scale * B @ (A @ V_24^T)",
         "across all 51/51 AdaLN layers in FP32 strictly BEFORE FP8 packing."),
        ("4. norm_out & Zero-RAM Unmerge:",
         "Maps final_layer.adaln_proj.linear -> dit.norm_out.linear with invertible negative-strength unmerge",
         "(save_backup=False), slashing Dell Pro Max GB10 peak RAM from 125 GiB OOM down to 68 GiB."),
    ]
    yy = 100
    for b1, l1, l2 in bugs:
        d.rectangle([34, yy, 1026, yy + 64], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        d.text((46, yy + 7), b1, fill=(15, 118, 110), font=fl)
        d.text((46, yy + 28), l1, fill=(30, 41, 59), font=fs)
        d.text((46, yy + 45), l2, fill=(30, 41, 59), font=fs)
        yy += 70

    # TOP RIGHT: 8-Arm Quality Tradeoff Scatter (excluding extreme outlier Regen2K Lap=4726, annotated!)
    d.rectangle([1062, 52, 2140, 388], fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    d.text((1080, 62), "(b) E4 720p Oversharpening (Laplacian ↓) vs. Highlight Clipping (↓)", fill=(15, 23, 42), font=fh)
    px0, py0, pw, ph = 1150, 104, 960, 238
    d.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(255, 255, 255), outline=(148, 163, 184))
    xmin, xmax = 152.0, 234.0
    ymin, ymax = 0.0, 0.23
    def xp(v): return px0 + int(((v - xmin) / (xmax - xmin)) * pw)
    def yp(v): return py0 + ph - int(((v - ymin) / (ymax - ymin)) * ph)

    for tx in [160, 175, 190, 205, 220]:
        x = xp(tx)
        d.line([x, py0, x, py0 + ph], fill=(226, 232, 240))
        d.text((x - 14, py0 + ph + 6), str(tx), fill=(71, 85, 105), font=fs)
    for ty in [0.00, 0.05, 0.10, 0.15, 0.20]:
        y = yp(ty)
        d.line([px0, y, px0 + pw, y], fill=(226, 232, 240))
        d.text((px0 - 54, y - 8), f"{ty:.2f}%", fill=(71, 85, 105), font=fs)
    d.text((px0 + pw // 2 - 140, py0 + ph + 24), "Laplacian Oversharpening Energy (lower = more filmic)", fill=(15, 23, 42), font=fr)

    pts_e4 = [
        ("Arm 1 Base BF16 (203.1, 0.201%)", 203.14, 0.201, (100, 116, 139), -278, -6),
        ("Arm 2 Realism (164.1, 0.124%)", 164.11, 0.124, (2, 132, 199), 14, -9),
        ("Arm 3 Anti-Burn (181.4, 0.171%)", 181.37, 0.171, (100, 116, 139), 14, -9),
        ("Arm 4 Nat-Face (180.6, 0.139%)", 180.56, 0.139, (100, 116, 139), 14, -8),
        ("Arm 5 CinemaGrade (177.8, 0.020%)", 177.80, 0.020, (37, 99, 235), 14, -44),
        ("Arm 6 Dream Cinema Duo (164.0, 0.014%, 14.4×↓!)", 163.97, 0.014, (15, 118, 110), 16, -9),
        ("Arm 7 Turbo-v4 8s (2.85m)", 199.31, 0.116, (124, 58, 237), 14, -12),
        ("Arm 8 Turbo-v4 12s (4.12m, SSIM .791)", 221.83, 0.100, (124, 58, 237), -260, 12),
    ]
    for lbl, lx, ly, col, dx, dy in pts_e4:
        cx, cy = xp(lx), yp(ly)
        r = 10 if "Dream Cinema" in lbl else 7
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(255, 255, 255), width=2)
        if "CinemaGrade" in lbl:
            d.line([cx, cy - 8, cx + 14, cy - 30], fill=col, width=2)
        d.text((cx + dx, cy + dy), lbl, fill=col, font=fl if r == 10 else fs)
    d.rectangle([px0 + 530, py0 + 8, px0 + pw - 8, py0 + 40], fill=(254, 242, 242), outline=(220, 38, 38))
    d.text((px0 + 540, py0 + 16), "Off-Chart Reject: Arm 9 Regen2K (Lap 4,725.8 · SSIM 0.095!)", fill=(185, 28, 28), font=fs)

    # BOTTOM HALF: 4 Real Storyboard Strips (e4_arm1, e4_arm6, e4_arm8, e4_arm9)
    d.text((20, 402), "(c) 720p Visual Strip Proof: Base BF16 vs. Dream Cinema Duo vs. Exact 12-Step Turbo-v4 vs. Domain-Mismatched Regen2K", fill=(15, 23, 42), font=fh)
    strips = [
        ("Arm 1: Base BF16", "514.0s (24f) · Lap 203.1", "HiClip 0.201% · Reference", EXP / "e4_arm1_base_bf16_720p_strip.png", (71, 85, 105)),
        ("Arm 6: Dream Duo", "512.2s · Lap 164.0 (−19.3%)", "HiClip 0.014% (14.4×↓!)", EXP / "e4_arm6_combo_realism_cinemagrade_strip.png", (15, 118, 110)),
        ("Arm 8: Turbo-v4 12s", "247.3s (4.12m!) · SSIM 0.791", "Exact 259/259 tensors", EXP / "e4_arm8_turbo_v4_12step_exact_strip.png", (124, 58, 237)),
        ("Arm 9: Regen2K [REJ]", "Lap 4,725.8 (23.3×!) · SSIM .095", "Domain-mismatched refiner", EXP / "e4_arm9_open_regen2k_refiner_s08_strip.png", (220, 38, 38)),
    ]
    left_w = 340
    sw = W - left_w - 24
    sh = 136
    y = 436
    for t1, l1, l2, sp, col in strips:
        im = Image.open(sp).convert("RGB").resize((sw, sh), Image.Resampling.LANCZOS)
        d.rectangle([20, y, left_w - 8, y + sh], fill=(248, 250, 252), outline=col, width=2)
        d.rectangle([20, y, 30, y + sh], fill=col)
        d.text((40, y + 34), t1, fill=col, font=fl)
        d.text((40, y + 62), l1, fill=(51, 65, 85), font=fs)
        d.text((40, y + 82), l2, fill=(51, 65, 85), font=fs)
        canvas.paste(im, (left_w, y))
        d.rectangle([left_w, y, left_w + sw, y + sh], outline=(203, 213, 225), width=1)
        y += sh + 10

    out = OUT / "fig4_lora_parity_and_720p_ablation.png"
    canvas.save(out, optimize=True)
    return out


def build_fig5_photoreal_progression() -> Path:
    """Fig. 5: Native 1080p Photorealism Progression Plate (Blind DP 6.5 -> 7.0 -> 7.5 -> 8.0/10) with 1:1 Face Crops."""
    W, H = 2160, 790
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fl = lf(FONT_BOLD, 17)
    fr = lf(FONT_REG, 14)

    d.text((20, 12), "Native 1920×1088 Photorealism Progression (Blind Cinematographer Audit: 6.5 → 7.0 → 7.5 → 8.0 / 10)", fill=(15, 23, 42), font=ft)

    cols = [
        ("1. S2-6b Baseline — DP 6.5/10", "23.40m FP8 · Verbose prompt, digital edge", OPT / "hd_s2/s26b_1080p_gold04_nvlabsfp8_compiled_solattn_cute_f01.png", (100, 116, 139)),
        ("2. E3f 320-Tok — DP 7.0/10", "22.74m · Fixed Q2 title, −46.8 dBFS gap", EXP / "e3f_gold04_1080p_h3native_320tok_nomusic_f01.png", (2, 132, 199)),
        ("3. E7 Arm 4 Raw — DP 7.5/10", "24.98m · Dream Duo + E1 (−70.8 dBFS)", EXP / "e7_arm4_ultimate_1080p_cinema_nomusic_f01.png", (37, 99, 235)),
        ("4. E7 Arm 4 + Grade — DP 8.0/10", "Scene-Linear Finishing (HiClip 0.009%!)", EXP / "e7_arm4_ultimate_1080p_cinema_nomusic_f01_arri_grade.png", (15, 118, 110)),
    ]
    cw = 516
    gap = 18
    fh = 290
    zh = 340
    # 1:1 crop centered tightly on foreground speaker's face & window shoulder (516x340 from 1920x1088)
    cx1, cy1 = 230, 50

    for i, (t1, t2, sp, col) in enumerate(cols):
        x0 = 20 + i * (cw + gap)
        y0 = 54
        src = Image.open(sp).convert("RGB")
        full_rs = src.resize((cw, fh), Image.Resampling.LANCZOS)
        zoom = src.crop((cx1, cy1, cx1 + cw, cy1 + zh))

        d.rectangle([x0, y0, x0 + cw, y0 + 54 + fh + 10 + zh], fill=(248, 250, 252), outline=col, width=3 if i == 3 else 2)
        d.rectangle([x0, y0, x0 + cw, y0 + 52], fill=col)
        d.text((x0 + 10, y0 + 6), t1, fill=(255, 255, 255), font=fl)
        d.text((x0 + 10, y0 + 29), t2, fill=(241, 245, 249), font=fr)

        canvas.paste(full_rs, (x0, y0 + 54))
        sx_r, sy_r = cw / src.width, fh / src.height
        d.rectangle([x0 + int(cx1 * sx_r), y0 + 54 + int(cy1 * sy_r), x0 + int((cx1 + cw) * sx_r), y0 + 54 + int((cy1 + zh) * sy_r)], outline=(250, 204, 21), width=3)

        canvas.paste(zoom, (x0, y0 + 54 + fh + 8))
        d.rectangle([x0, y0 + 54 + fh + 8, x0 + cw, y0 + 54 + fh + 8 + zh], outline=(250, 204, 21), width=3)
        d.rectangle([x0 + 8, y0 + 54 + fh + 14, x0 + 204, y0 + 54 + fh + 36], fill=(15, 23, 42))
        d.text((x0 + 14, y0 + 54 + fh + 16), "1:1 Native 1080p Crop", fill=(250, 204, 21), font=fr)

    d.text((20, 766), "Notice progressive de-edging of skin/hair micro-contrast, orange cast removal separating face from mahogany table, and C1 shoulder highlight roll-off (0.009% HiClip).", fill=(71, 85, 105), font=fr)

    out = OUT / "fig5_1080p_photoreal_progression.png"
    canvas.save(out, optimize=True)
    return out


def build_fig6_motion_cliff_and_t42() -> Path:
    """Fig. 6: Native 1080p 8-Step vs 12-Step Motion Cliff & Track 4.2D 12-Step + Duo 0.35 FP8 Solution."""
    W, H = 2160, 760
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fl = lf(FONT_BOLD, 17)
    fr = lf(FONT_REG, 14)

    d.text((20, 12), "Native 1920×1088 Motion Boundary: 8-Step Cliff (DP 4.0) vs. 12-Step Turbo-v4 & Track 4.2D 12-Step + Duo 0.35 FP8 Solution (11.59m)", fill=(15, 23, 42), font=ft)

    cols = [
        (
            "E7 Arm 4: 24f Master + Grade",
            "24.98m BF16 · Sh1 8.0 / Sh2 5.0",
            EXP / "e7_arm4_ultimate_1080p_cinema_nomusic_f01_arri_grade.png",
            EXP / "e7_arm4_ultimate_1080p_cinema_nomusic_f03.png",
            (37, 99, 235),
            "Static overhead (off-center framing)",
        ),
        (
            "E7 Arm 6: 8s Turbo+Duo 0.45",
            "8.47m (12.2×) · Sh1 8.0 / Sh2 4.0 FAIL!",
            EXP / "e7_arm6_turbo_v4_cinema_1080p_8step_nomusic_f01_arri_grade.png",
            EXP / "e7_arm6_turbo_v4_cinema_1080p_8step_nomusic_f03.png",
            (220, 38, 38),
            "FAIL: Ghosted semi-transparent page!",
        ),
        (
            "E7 Arm 5: 12s Turbo (No Duo)",
            "11.88m BF16 · Sh1 7.0 / Sh2 7.0 (#1)",
            EXP / "e7_arm5_turbo_v4_1080p_12step_nomusic_f01.png",
            EXP / "e7_arm5_turbo_v4_1080p_12step_nomusic_f03.png",
            (2, 132, 199),
            "Crisp insert & caustics; crunchier Sh1",
        ),
        (
            "Track 4.2D: 12s + Duo 0.35 FP8",
            "11.59m FP8 · 0% Clip · 39.8 dB SNR [HERO]",
            P3 / "t42_turbo_duo/p3_t42_d_1080p_turbo12_duo035_f01.png",
            P3 / "t42_turbo_duo/p3_t42_d_1080p_turbo12_duo035_f03.png",
            (15, 118, 110),
            "SOLVED: Calm Sh1 + crisp Q2 STRATEGY!",
        ),
    ]
    cw = 516
    gap = 18
    fh = 290

    for i, (t1, t2, f1p, f3p, col, bot_note) in enumerate(cols):
        x0 = 20 + i * (cw + gap)
        y0 = 54
        im1 = Image.open(f1p).convert("RGB").resize((cw, fh), Image.Resampling.LANCZOS)
        im3 = Image.open(f3p).convert("RGB").resize((cw, fh), Image.Resampling.LANCZOS)

        d.rectangle([x0, y0, x0 + cw, y0 + 52 + fh + 26 + fh + 28], fill=(248, 250, 252), outline=col, width=3 if i in (1, 3) else 2)
        d.rectangle([x0, y0, x0 + cw, y0 + 50], fill=col)
        d.text((x0 + 10, y0 + 5), t1, fill=(255, 255, 255), font=fl)
        d.text((x0 + 10, y0 + 27), t2, fill=(241, 245, 249), font=fr)

        canvas.paste(im1, (x0, y0 + 52))
        d.rectangle([x0 + 6, y0 + 56, x0 + 188, y0 + 78], fill=(15, 23, 42))
        d.text((x0 + 12, y0 + 58), "Row 1: Shot 1 (Dialogue)", fill=(255, 255, 255), font=fr)

        y2 = y0 + 52 + fh + 24
        d.text((x0 + 8, y0 + 52 + fh + 4), "Row 2: Shot 2 Overhead Motion Insert (f03)", fill=(51, 65, 85), font=fr)
        canvas.paste(im3, (x0, y2))
        d.rectangle([x0, y2 + fh, x0 + cw, y2 + fh + 28], fill=(254, 242, 242) if i == 1 else ((236, 253, 245) if i == 3 else (241, 245, 249)))
        d.text((x0 + 10, y2 + fh + 5), bot_note, fill=col, font=fr)

    out = OUT / "fig6_motion_cliff_and_t42_solution.png"
    canvas.save(out, optimize=True)
    return out


def build_fig_t43_stress_gate() -> Path:
    """Fig. 7: Track 4.3 20-Clip Stress Gate — Adversarial Score Annihilation, Multi-Step AV Coupling & Organic Room-Tone."""
    W, H = 1040, 315
    p = [svg_header(W, H)]
    p.append('<text x="520" y="19" text-anchor="middle" font-size="12.6" font-weight="700" fill="#0f172a">Phase 3 Track 4.3 Zero-Music Stress Gate: Adversarial Score Annihilation, Multi-Step AV Coupling &amp; Room Tone</text>')

    # PANEL A (Left): Adversarial Score-Attack Annihilation (Adv-1 Orchestral & Adv-2 Synth)
    ax0, ay0, aw, ah = 52, 48, 456, 200
    p.append(f'<text x="{ax0+aw/2:.1f}" y="37" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">(a) Adversarial Score-Attack Annihilation (Part B · Explicit Music Prompts)</text>')
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#fafbfc" stroke="#cbd5e1"/>')

    # Y-axis: Gap Music Leakage (0.0 to 1.0)
    for tk in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yt = ay0 + ah * (1.0 - tk)
        p.append(f'<line x1="{ax0}" y1="{yt:.1f}" x2="{ax0+aw}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        p.append(f'<text x="{ax0-6}" y="{yt+3:.1f}" text-anchor="end" font-size="8.2" fill="#475569">{tk:.2f}</text>')
    p.append(f'<text x="15" y="{ay0+ah/2:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f172a" transform="rotate(-90 15 {ay0+ah/2:.1f})">Gap Music Leakage (↓)</text>')

    # Group separator
    p.append(f'<line x1="{ax0+275}" y1="{ay0+4}" x2="{ax0+275}" y2="{ay0+ah-4}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')
    p.append(f'<text x="{ax0+137}" y="{ay0+15}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#334155">Adv-1: Explicit Epic Orchestral Score</text>')
    p.append(f'<text x="{ax0+365}" y="{ay0+15}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#334155">Adv-2: Explicit Analog Synth</text>')

    bars = [
        (ax0 + 22,  0.8920, "#dc2626", "No-E1 Ctrl",  "0.892 (34r)", "-17.2 dB"),
        (ax0 + 106, 0.4079, "#d97706", "E1 α=1.00",   "0.408 (13r)", "-46.5 dB"),
        (ax0 + 190, 0.0000, "#0f766e", "E1 α=1.25!",  "0.000 (0r!)", "-58.4 dB (-41.2dB)"),
        (ax0 + 296, 0.8760, "#dc2626", "No-E1 Ctrl",  "0.876 (23r)", "-18.6 dB"),
        (ax0 + 380, 0.0485, "#0f766e", "E1 α=1.00!",  "0.049 (2r)",  "-52.2 dB (-33.6dB)"),
    ]
    bw = 62
    for bx, val, col, lbl, top1, top2 in bars:
        bh = max(4.0, val * (ah - 38))
        by = ay0 + ah - bh
        p.append(f'<rect x="{bx}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        p.append(f'<text x="{bx+bw/2:.1f}" y="{by-13:.1f}" text-anchor="middle" font-size="7.7" font-weight="700" fill="{col}">{top1}</text>')
        p.append(f'<text x="{bx+bw/2:.1f}" y="{by-3:.1f}" text-anchor="middle" font-size="7.1" font-weight="600" fill="#334155">{top2}</text>')
        p.append(f'<text x="{bx+bw/2:.1f}" y="{ay0+ah+13}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#1e293b">{lbl}</text>')

    p.append(f'<rect x="{ax0}" y="{ay0+ah+22}" width="{aw}" height="28" rx="4" fill="#ecfdf5" stroke="#0f766e" stroke-width="1"/>')
    p.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+34}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#0f766e">Native 320-tok Protected Gate (T0, T4.1, T4.2, T4.3C): 11/11 (100%) ZERO_MUSIC (0.0000 Leak)</text>')
    p.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+45}" text-anchor="middle" font-size="7.3" fill="#334155">Legacy 1,300-tok Verbose Stress (Part A): 6/12 ZERO · 3/12 TRACE · 3/12 MUSIC (diegetic turbine/wind hums)</text>')

    # PANEL B (Right): Top = Multi-Step Joint AV Coupling (Part C); Bottom = Organic Room-Tone (Part D)
    bx0, by0, bw_p, bh_p = 534, 48, 488, 250
    p.append(f'<text x="{bx0+bw_p/2:.1f}" y="37" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">(b) Multi-Step AV Coupling (Part C) &amp; Organic Room Tone (Part D)</text>')

    # Top sub-box: Part C Coupling & Speech Audit
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="122" rx="4" fill="#f8fafc" stroke="#2563eb" stroke-width="1.2"/>')
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="22" rx="4" fill="#1e40af"/>')
    p.append(f'<text x="{bx0+10}" y="{by0+14}" font-size="8.5" font-weight="700" fill="#ffffff">Part C: Same-Seed Video Isolation &amp; Vocal Spectral Audit (seed 42004)</text>')

    c_rows = [
        ("Dry No-E1 Control",       "0.00 px / ∞ dB",    "-59.6 dB", "37.9 dB", "Ref (903.8 Hz)", "#475569"),
        ("out_u-Only (post proj)",  "7.94 px / 22.07 dB","-62.3 dB", "32.8 dB", "+14.8 Hz · LSD 9.5", "#d97706"),
        ("Full 5-Blk E1 + out_u",   "7.30 px / 22.76 dB","-66.6 dB", "39.5 dB", "+29.1 Hz (3.2%) · 13.3", "#0f766e"),
    ]
    headers_c = [("Arm", 10), ("Vid MAE / PSNR", 136), ("Gap Floor", 248), ("SNR ↑", 312), ("Vocal Centroid / LSD", 368)]
    for ht, hx in headers_c:
        p.append(f'<text x="{bx0+hx}" y="{by0+36}" font-size="7.6" font-weight="700" fill="#334155">{ht}</text>')
    p.append(f'<line x1="{bx0+8}" y1="{by0+41}" x2="{bx0+bw_p-8}" y2="{by0+41}" stroke="#cbd5e1" stroke-width="0.9"/>')
    for idx, (arm, vid, flr, snr, voc, col) in enumerate(c_rows):
        ry = by0 + 55 + idx * 18
        if idx == 2:
            p.append(f'<rect x="{bx0+6}" y="{ry-11}" width="{bw_p-12}" height="16" rx="2" fill="#ecfdf5"/>')
        p.append(f'<text x="{bx0+10}" y="{ry}" font-size="7.7" font-weight="700" fill="{col}">{arm}</text>')
        p.append(f'<text x="{bx0+136}" y="{ry}" font-size="7.7" fill="#1e293b">{vid}</text>')
        p.append(f'<text x="{bx0+248}" y="{ry}" font-size="7.7" font-weight="600" fill="{col}">{flr}</text>')
        p.append(f'<text x="{bx0+312}" y="{ry}" font-size="7.7" font-weight="700" fill="{col}">{snr}</text>')
        p.append(f'<text x="{bx0+368}" y="{ry}" font-size="7.4" fill="#334155">{voc}</text>')
    p.append(f'<text x="{bx0+10}" y="{by0+114}" font-size="7.6" font-weight="700" fill="#1e40af">Finding: out_u-only still drifts 7.94 px → stepped audio latents couple into video at step t+1!</text>')

    # Bottom sub-box: Part D Organic Room-Tone Floor
    dy0 = by0 + 132
    p.append(f'<rect x="{bx0}" y="{dy0}" width="{bw_p}" height="118" rx="4" fill="#f8fafc" stroke="#0f766e" stroke-width="1.2"/>')
    p.append(f'<rect x="{bx0}" y="{dy0}" width="{bw_p}" height="22" rx="4" fill="#0f766e"/>')
    p.append(f'<text x="{bx0+10}" y="{dy0+14}" font-size="8.5" font-weight="700" fill="#ffffff">Part D: Perceptual Organic Room-Tone Floor (Stereo-Decorrelated 1/f Pink Air)</text>')

    d_rows = [
        ("Raw E1 (Digital Silence)", -66.62, 0.6245, 39.48, "#64748b", "Gap -66.6 dB · Flatness 0.625 · Leak 0.000"),
        ("+ Pink Air -58 dBFS [Rec]", -63.02, 0.7000, 35.89, "#0f766e", "Gap -63.0 dB · Flatness 0.700 · Leak 0.000!"),
        ("+ Pink Air -54 dBFS",       -59.85, 0.7075, 32.73, "#0284c7", "Gap -59.9 dB · Flatness 0.708 · Leak 0.000!"),
    ]
    for idx, (lbl, flr, flat, snr, col, note) in enumerate(d_rows):
        ry = dy0 + 36 + idx * 24
        p.append(f'<text x="{bx0+10}" y="{ry+9}" font-size="7.8" font-weight="700" fill="{col}">{lbl}</text>')
        # Flatness bar (0 to 1.0 -> width 100 px)
        fx = bx0 + 162
        fw = int(flat * 115)
        p.append(f'<rect x="{fx}" y="{ry}" width="115" height="12" rx="2" fill="#e2e8f0"/>')
        p.append(f'<rect x="{fx}" y="{ry}" width="{fw}" height="12" rx="2" fill="{col}"/>')
        p.append(f'<text x="{fx+122}" y="{ry+9}" font-size="7.5" font-weight="600" fill="#1e293b">{note}</text>')
    p.append(f'<text x="{bx0+10}" y="{dy0+110}" font-size="7.6" font-weight="700" fill="#0f766e">Eliminates digital gated-silence perception while holding 0.0000 harmonic leakage &amp; 35.9 dB SNR.</text>')

    p.append('</svg>')
    out = OUT / "fig_t43_zero_music_stress.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    ET.fromstring(out.read_text(encoding="utf-8"))
    return out


def build_fig7_track44_lab() -> Path:
    """Fig. 8: Track 4.4 Post-VAE Shot-Gated Rigid Hero-Text Lock (Shot 1 + Shot 2) & DOF-Aware Distant-Face Lab (53.7s CPU)."""
    W = 2160
    tw = 2120
    im_s1 = Image.open(P3 / "t44_face_text_lab/p3_t44_binder_shot1_zoom_compare.png").convert("RGB")
    im_s2 = Image.open(P3 / "t44_face_text_lab/p3_t44_binder_shot2_zoom_compare.png").convert("RGB")
    im_face = Image.open(P3 / "t44_face_text_lab/p3_t44_distant_faces_zoom_compare.png").convert("RGB")

    th1 = int(round(im_s1.height * (tw / im_s1.width)))      # ~248 px
    th2_target = int(round(im_s2.height * (tw / im_s2.width)))
    tw2 = tw
    th3 = int(round(im_face.height * (tw / im_face.width)))  # ~220 px

    H = 48 + 28 + th1 + 16 + 28 + th2_target + 16 + 28 + th3 + 18
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    ft = lf(FONT_BOLD, 24)
    fh = lf(FONT_BOLD, 18)

    d.text((20, 12), "Phase 3 Track 4.4 Post-VAE Finishing Lab (53.7 s CPU, Zero GPU, 0.0000 Shot-3 Bleed): Shot-Gated Hero-Text Lock & DOF-Aware Faces", fill=(15, 23, 42), font=ft)

    # (a) Shot 1 Planar Lock
    y1 = 48
    d.text((20, y1), "(a) Shot 1 Hero-Prop Planar Lock (48/48f SIFT+RANSAC, median 52 inliers · Ink Transmittance + Hand Mask · Lap 444.8 → 279.0)", fill=(15, 118, 110), font=fh)
    im_s1_r = im_s1.resize((tw, th1), Image.Resampling.LANCZOS)
    canvas.paste(im_s1_r, (20, y1 + 26))
    d.rectangle([20, y1 + 26, 20 + tw, y1 + 26 + th1], outline=(15, 118, 110), width=2)

    # (b) Shot 2 Rigid Parallelogram Completion + Hand-Masked Similarity Flow
    y2 = y1 + 26 + th1 + 14
    d.text((20, y2), "(b) Shot 2 Overhead Rigid Lock (36/36f [48,84) · 3-Corner TL = TR + (BL − BR) + Hand-Masked Similarity Flow · Edge-to-Edge AIRGAPAI / Q2 STRATEGY REVIEW)", fill=(124, 58, 237), font=fh)
    im_s2_r = im_s2.resize((tw2, th2_target), Image.Resampling.LANCZOS)
    x2 = (W - tw2) // 2
    canvas.paste(im_s2_r, (x2, y2 + 26))
    d.rectangle([x2, y2 + 26, x2 + tw2, y2 + 26 + th2_target], outline=(124, 58, 237), width=3)

    # (c) Distant Background Faces (<110 px)
    y3 = y2 + 26 + th2_target + 14
    d.text((20, y3), "(c) Distant Background Faces (<110 px): Raw CLIP-01 vs. Naive Sharpen Anti-Pattern (Lap 95–139 Halo!) vs. DOF-Aware Ref-Lock (−2.6% to −10.8% Drift, Lap 13–19)", fill=(37, 99, 235), font=fh)
    im_face_r = im_face.resize((tw, th3), Image.Resampling.LANCZOS)
    canvas.paste(im_face_r, (20, y3 + 26))
    d.rectangle([20, y3 + 26, 20 + tw, y3 + 26 + th3], outline=(37, 99, 235), width=2)

    out = OUT / "fig7_track44_text_and_distant_faces.png"
    canvas.save(out, optimize=True)
    return out


if __name__ == "__main__":
    outs = [
        build_fig1_pipeline(),
        build_fig2_e1_subspace_and_spectrograms(),
        build_fig3_cross_genre_gap_audit(),
        build_fig4_lora_parity_and_ablation(),
        build_fig5_photoreal_progression(),
        build_fig6_motion_cliff_and_t42(),
        build_fig_t43_stress_gate(),
        build_fig7_track44_lab(),
    ]
    for o in outs:
        print("Wrote & Validated:", o, f"({o.stat().st_size:,} bytes)")
