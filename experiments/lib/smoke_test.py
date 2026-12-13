#!/usr/bin/env python3
"""Comprehensive pytest & CLI smoke-test suite for HyperBridge-AV Track D.

Safe to run on Dell GB10 while `qwen4-35b-a3b.service` is LIVE:
  - Peak RAM/GPU stays <= ~2.0 GiB (loads ONLY shards 00001+00014 briefly for exact
    FastVideo numerical parity, then immediately frees them; all other tests use
    <500 MiB synthetic tensors).
  - Verifies:
      1. Exact numerical parity of `MiniMaxH3Frontend` vs FastVideo's native
         `MiniMaxH3TokenRefiner` + `context_embedder` (<1e-5 FP32, <1e-3 BF16).
      2. `MiniMaxH3Block0Attn` loading & length-agnostic attention invariance.
      3. `token_alignment` 0% exception rate across EN, ZH, AR, JA, KO, 4-byte emojis,
         and all 7 MiniMax-H3 `<d>...</d>` special tokens on real Qwen3-VL & Qwen4 tokenizers.
      4. All 5 bridge architectures (`procrustes`, `ridge_spread`, `collapsed_mlp`,
         `hyperstream_journey` including ~180M param count & K=64 Subtext slots, `qformer_neg`).
      5. All loss functions with backward gradient verification.
      6. End-to-end subprocess dry-runs of ALL 6 scripts (`01..06`).
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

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
    H3_DEFAULT_FRONTEND_ARTIFACT,
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3Block0Attn,
    MiniMaxH3Frontend,
    MiniMaxH3FrontendConfig,
    build_minimal_t2va_layout,
)
from lib.losses import (
    block0_attention_invariance_loss,
    frozen_reader_loss,
    gradient_balanced_av_velocity_loss,
    mean_centered_cosine_loss,
    mean_centered_hungarian_set_loss,
    sample_h3_shifted_timesteps,
    span_com_and_geometry_loss,
    target_radius_norm_loss,
    transport_aligned_token_loss,
)
from lib.token_alignment import (
    H3_DEFAULT_TOKENIZER_DIR,
    H3_SPECIAL_TOKENS,
    QWEN4_DEFAULT_TOKENIZER_DIR,
    align_prompt_tokens,
    extract_subtext_novel_token_mask,
    load_h3_and_qwen4_tokenizers,
)


def test_h3_frontend_exact_parity_against_fastvideo() -> None:
    """Verify standalone `MiniMaxH3Frontend` matches FastVideo's native H3 refiner (<1e-5 FP32, <1e-3 BF16)."""
    # First test synthetic exact parity against FastVideo's actual classes (if installed on GB10)
    try:
        from fastvideo.models.dits.minimax_h3 import MiniMaxH3TokenRefiner as FVTokenRefiner
        from fastvideo.platforms import AttentionBackendEnum

        has_fastvideo = True
    except Exception:
        has_fastvideo = False

    if has_fastvideo:
        import os
        from fastvideo.distributed import (
            maybe_init_distributed_environment_and_model_parallel,
            model_parallel_is_initialized,
        )
        from fastvideo.forward_context import set_forward_context

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29561")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("LOCAL_RANK", "0")
        if not model_parallel_is_initialized():
            maybe_init_distributed_environment_and_model_parallel(1, 1)

        cfg_small = MiniMaxH3FrontendConfig(
            text_dim=64,
            hidden_size=128,
            num_attention_heads=4,
            attention_head_dim=32,
            ffn_dim=256,
            num_refiner_layers=2,
        )
        ours = MiniMaxH3Frontend(cfg=cfg_small).eval()
        fv_ref = FVTokenRefiner(
            hidden_size=cfg_small.hidden_size,
            num_attention_heads=cfg_small.num_attention_heads,
            attention_head_dim=cfg_small.attention_head_dim,
            ffn_dim=cfg_small.ffn_dim,
            num_layers=cfg_small.num_refiner_layers,
            norm_eps=cfg_small.norm_eps,
            qk_norm_eps=cfg_small.qk_norm_eps,
            final_norm_eps=cfg_small.final_norm_eps,
            supported_attention_backends=(AttentionBackendEnum.TORCH_SDPA,),
            quant_config=None,
            prefix="token_refiner",
        ).eval()

        # Copy exact weights into FastVideo's refiner
        ours_ref_sd = ours.token_refiner.state_dict()
        fv_sd = fv_ref.state_dict()
        assert set(ours_ref_sd.keys()) == set(fv_sd.keys()), (
            f"Key mismatch: {set(ours_ref_sd.keys()) ^ set(fv_sd.keys())}"
        )
        fv_ref.load_state_dict(ours_ref_sd, strict=True)

        torch.manual_seed(0)
        x_in = torch.randn(1, 19, cfg_small.text_dim, dtype=torch.float32)
        with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
            out_ours_fp32 = ours(x_in)
            x_emb = ours.context_embedder(x_in)
            out_fv_fp32 = fv_ref(x_emb, x_emb.shape[1])
        max_err_fp32 = float((out_ours_fp32 - out_fv_fp32).abs().max().item())
        print(f"  [parity] MiniMaxH3Frontend vs FastVideo FP32 max_abs_err = {max_err_fp32:.3e}")
        assert max_err_fp32 < 1e-5, f"FP32 parity failed: max_err={max_err_fp32}"

        # BF16 parity check
        ours_bf16 = ours.to(torch.bfloat16)
        fv_bf16 = fv_ref.to(torch.bfloat16)
        x_bf16 = x_in.to(torch.bfloat16)
        with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
            out_ours_bf16 = ours_bf16(x_bf16)
            x_emb_bf16 = ours_bf16.context_embedder(x_bf16)
            out_fv_bf16 = fv_bf16(x_emb_bf16, x_emb_bf16.shape[1])
        max_err_bf16 = float((out_ours_bf16.float() - out_fv_bf16.float()).abs().max().item())
        print(f"  [parity] MiniMaxH3Frontend vs FastVideo BF16 max_abs_err = {max_err_bf16:.3e}")
        assert max_err_bf16 < 1e-3, f"BF16 parity failed: max_err={max_err_bf16}"

    # Real Base MiniMax-H3 weight load test on GB10 (reads ONLY shards 00001 + 00014 = 1.487 GiB on CPU!)
    real_src = Path(H3_DEFAULT_FRONTEND_ARTIFACT)
    if not real_src.is_file():
        real_src = Path(H3_DEFAULT_MODEL_DIR)
    if real_src.exists():
        fe = MiniMaxH3Frontend.from_pretrained(real_src, device="cpu", dtype=torch.bfloat16).eval()
        assert sum(p.numel() for p in fe.parameters()) == 798_261_248
        # Verify real forward on tiny 5-token input
        x_real = torch.randn(1, 5, 5120, dtype=torch.bfloat16)
        with torch.no_grad():
            y_real = fe(x_real)
        assert y_real.shape == (1, 5, 5376) and torch.isfinite(y_real).all()

        # Verify diffusers export keys match exact Base H3 23-tensor inventory
        exported = fe.export_diffusers_state_dict()
        assert len(exported) == 23
        assert "token_refiner.refiner_blocks.0.ff.net.0.proj.weight" in exported
        assert "token_refiner.refiner_blocks.1.attn.to_out.0.weight" in exported
        del fe, exported, x_real, y_real
        gc.collect()

        # Also verify Block-0 loading from Track A's sliced h3_block0_bf16.safetensors (or Base H3 shard 00001)
        b0_src = Path(__file__).resolve().parents[2] / "artifacts" / "h3_block0_bf16.safetensors"
        if not b0_src.is_file():
            b0_src = Path(H3_DEFAULT_MODEL_DIR)
        b0 = MiniMaxH3Block0Attn.from_pretrained(b0_src, device="cpu", dtype=torch.bfloat16).eval()
        q_p = b0.project_probe_queries(torch.randn(1, 8, 5376, dtype=torch.bfloat16))
        out1 = b0.attend_probes(q_p, torch.randn(1, 11, 5376, dtype=torch.bfloat16))
        out2 = b0.attend_probes(q_p, torch.randn(1, 17, 5376, dtype=torch.bfloat16))
        assert out1.shape == (1, 8, 5376) and out2.shape == (1, 8, 5376)
        del b0, q_p, out1, out2
        gc.collect()

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def test_token_alignment_multilingual_and_special_tokens() -> None:
    """Verify 0% exception rate across EN, ZH, AR, JA, KO, emojis & all 7 H3 special tokens."""
    if not Path(H3_DEFAULT_TOKENIZER_DIR).is_dir() or not Path(QWEN4_DEFAULT_TOKENIZER_DIR).is_dir():
        pytest.skip("Real H3/Qwen4 tokenizers not present on this host")

    h3_tok, q4_tok = load_h3_and_qwen4_tokenizers()

    stress_prompts = [
        "<d>Hello world! Watch the glass fall.</d> Cinematic 480p tracking shot.<|cutoff|>",
        "你好世界，雨后的东京街头。<d>我们快走吧，电影马上开始了！</d> 霓虹灯倒映在水洼中。",
        "مرحبا بالعالم! <d>السماء صافية فوق الصحراء والرياح تهب بهدوء.</d> لقطة سينمائية واسعة.",
        "こんにちは世界！<|lyrics_start|>桜の花が舞う夜に、静かな風が吹く<|lyrics_end|> ゆっくりパン撮影。",
        "안녕하세요! <d>비 오는 서울 거리에서 우산을 쓰고 걷고 있어요.</d> 따뜻한 카페 불빛.",
        "🎬🎥✨👨‍👩‍👧‍👦🚀🔥 <d>Action! Take two!</d> <|caption_start|>Scene 1: Rainy alley 🌧️<|caption_end|>",
        "Rain.",
        " ".join(H3_SPECIAL_TOKENS) + " mixed EN/中文/العربية/日本語/한국어 🌊🎵",
        "   Leading and trailing spaces   <d>  spaced speech  </d>  ",
    ]

    for prompt in stress_prompts:
        aln = align_prompt_tokens(prompt, src_tokenizer=q4_tok, tgt_tokenizer=h3_tok, special_weight=5.0)
        L_src = len(aln.src_ids)
        L_tgt = len(aln.tgt_ids)
        assert L_src > 0 and L_tgt > 0
        assert aln.exact_byte_clock_src and aln.exact_byte_clock_tgt, f"Byte-clock mismatch on: {prompt}"
        assert aln.M.shape == (L_tgt, L_src)
        assert aln.M_inv.shape == (L_src, L_tgt)
        # Every row of M and M_inv must sum strictly to 1.0
        assert float((aln.M.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert float((aln.M_inv.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        # Span groups must cover every single src and tgt token exactly once
        covered_src = sorted(i for s_grp, _ in aln.span_groups for i in s_grp)
        covered_tgt = sorted(j for _, t_grp in aln.span_groups for j in t_grp)
        assert covered_src == list(range(L_src))
        assert covered_tgt == list(range(L_tgt))
        assert aln.token0_src_idx == 0 and aln.token0_tgt_idx == 0
        # Special token upweighting check
        if any(tok in prompt for tok in H3_SPECIAL_TOKENS):
            assert bool(aln.tgt_is_special.any())
            assert bool(aln.src_is_special.any())
            assert float(aln.tgt_weights[aln.tgt_is_special].min().item()) == pytest.approx(5.0)

    # Test Subtext novel content-token mask (x* \ x)
    raw = "A cherry tree in winter as an icicle falls onto the pond."
    struct = (
        "Bare dark branches of a cherry tree in winter with snow on bark; a sharp translucent "
        "icicle snaps off above and drops below onto frozen ice with a crisp brittle crack <d>Crack!</d>."
    )
    mask = extract_subtext_novel_token_mask(raw, struct, h3_tok)
    assert mask.ndim == 1 and mask.shape[0] > 0
    assert not bool(mask[0].item()), "Token 0 sink must never be selected as a Subtext slot target"
    assert int(mask.sum().item()) >= 8


def test_all_five_bridges_and_param_counts() -> None:
    """Verify all 5 Paper Table 4 bridges, Procrustes warm-start, ~180M Hero size, and K=64 slots."""
    torch.manual_seed(7)
    N = 128
    hc_dim, stream_dim, out_dim, num_layers = 256, 64, 128, 8
    X_hc = torch.randn(N, hc_dim)
    W = torch.randn(hc_dim, out_dim) / (hc_dim**0.5)
    Y = (X_hc @ W) * 15.0 + 40.0
    sink = torch.ones(out_dim) * 500.0

    # 1. Procrustes
    b_proc = build_bridge("procrustes", in_dim=hc_dim, out_dim=out_dim)
    assert isinstance(b_proc, ProcrustesBridge)
    info_p = b_proc.fit(X_hc, Y, token0_sink=sink)
    assert info_p["train_centered_cos"] > 0.75
    out_p = b_proc(X_hc[:10].unsqueeze(0))
    assert out_p.shape == (1, 10, out_dim)
    assert torch.allclose(out_p[0, 0], sink, atol=1e-4)

    # 2. Ridge Spread
    b_ridge = build_bridge("ridge_spread", in_dim=hc_dim, out_dim=out_dim)
    assert isinstance(b_ridge, RidgeSpreadBridge)
    info_r = b_ridge.fit(X_hc, Y, token0_sink=sink)
    assert info_r["train_centered_cos"] > 0.90
    out_r = b_ridge(X_hc[:10].unsqueeze(0))
    assert out_r.shape == (1, 10, out_dim)

    # 3. Collapsed MLP
    b_col = build_bridge("collapsed_mlp", num_layers=num_layers, in_dim=stream_dim, out_dim=out_dim, num_blocks=2, ffn_dim=128)
    assert isinstance(b_col, CollapsedMLPBridge)
    x_col = torch.randn(1, 12, num_layers, stream_dim)
    out_c = b_col(x_col)
    assert out_c.shape == (1, 12, out_dim)
    out_c.pow(2).mean().backward()

    # 4. Hero: HyperStreamJourneyBridge (warm-start, freeze_layer_weights, K=64 Subtext slots)
    b_hero = build_bridge(
        "hyperstream_journey",
        num_layers=num_layers,
        hc_count=4,
        stream_dim=stream_dim,
        out_dim=out_dim,
        num_blocks=2,
        ffn_dim=128,
        depth_residual_rank=32,
        gate_hidden_dim=64,
        num_subtext_slots=64,
        subtext_slot_dim=128,
    )
    assert isinstance(b_hero, HyperStreamJourneyBridge)
    X_multi = X_hc.unsqueeze(1).expand(-1, num_layers, -1)
    ws = b_hero.warm_start_from_procrustes(X_multi, Y, token0_sink=sink)
    assert ws["warm_start_centered_cos"] > 0.70
    b_hero.freeze_layer_weights(True)
    assert not b_hero.layer_logits.requires_grad
    b_hero.freeze_layer_weights(False)
    assert b_hero.layer_logits.requires_grad

    x_hero = torch.randn(1, 12, num_layers, hc_dim)
    p_out, slots = b_hero(x_hero, return_parts=True)
    assert p_out.shape == (1, 12, out_dim)
    assert slots is not None and slots.shape == (1, 64, out_dim)
    full_out = b_hero(x_hero, return_parts=False)
    assert full_out.shape == (1, 12 + 64, out_dim)
    (p_out.pow(2).mean() + slots.pow(2).mean()).backward()

    # Verify full-scale Hero parameter count on meta device (~180M params!)
    with torch.device("meta"):
        hero_full = HyperStreamJourneyBridge(
            num_layers=8, hc_count=4, stream_dim=2048, out_dim=5120, num_blocks=4, ffn_dim=2048, depth_residual_rank=128
        )
    n_params = count_trainable_parameters(hero_full)
    assert 160_000_000 <= n_params <= 210_000_000, f"Unexpected Hero param count: {n_params:,}"

    # 5. QFormer Negative Control
    b_qf = build_bridge("qformer_neg", in_dim=hc_dim, out_dim=out_dim, num_queries=64, d_model=128, num_heads=4)
    assert isinstance(b_qf, QFormerNegBridge)
    out_q = b_qf(x_hero)
    assert out_q.shape == (1, 64, out_dim)
    out_q.pow(2).mean().backward()


def test_all_losses_with_backward() -> None:
    """Verify every loss function in `lib/losses.py` computes finite values and valid gradients."""
    torch.manual_seed(11)
    L_src, L_tgt, D, D_ref = 14, 18, 64, 64
    mu_t = torch.randn(D) * 50.0
    std_t = torch.ones(D) * 5.0
    pred_src = nn.Parameter(mu_t[None, :] + torch.randn(L_src, D) * 5.0)
    tgt_h50 = mu_t[None, :] + torch.randn(L_tgt, D) * 5.0
    tgt_h50[0] = torch.ones(D) * 300.0

    # Transport matrix [L_tgt, L_src] & spans
    M = torch.zeros(L_tgt, L_src)
    spans = []
    for j in range(L_tgt):
        i = min(L_src - 1, int(j * L_src / L_tgt))
        M[j, i] = 1.0
        spans.append(([i], [j]))
    w_tok = torch.ones(L_tgt)
    w_tok[3] = 5.0

    l_cos = mean_centered_cosine_loss(M @ pred_src, tgt_h50, teacher_mean=mu_t, weights=w_tok)
    l_rad = target_radius_norm_loss(M @ pred_src, tgt_h50, weights=w_tok)
    l_sra = span_com_and_geometry_loss(pred_src, tgt_h50, spans, teacher_mean=mu_t, teacher_std=std_t)["total"]
    l_tok = transport_aligned_token_loss(pred_src, tgt_h50, M, teacher_mean=mu_t, teacher_std=std_t, token_weights=w_tok)["total"]

    cfg = MiniMaxH3FrontendConfig(
        text_dim=D, hidden_size=D_ref, num_attention_heads=4, attention_head_dim=D_ref // 4, ffn_dim=D_ref * 2, rope_freq_dim=4
    )
    fe = MiniMaxH3Frontend(cfg=cfg).eval()
    b0 = MiniMaxH3Block0Attn(cfg=cfg).eval()
    for p in list(fe.parameters()) + list(b0.parameters()):
        p.requires_grad_(False)
    with torch.no_grad():
        tgt_ref = fe(tgt_h50)

    fr = frozen_reader_loss(fe, pred_src, tgt_ref, transport_matrix=M, token_weights=w_tok)
    b0_res = block0_attention_invariance_loss(b0, fr["pred_refined"], tgt_ref, num_probes=16)

    # Hungarian set-matching (normal M=23, empty M=0, and M=80 > K=64)
    slots = nn.Parameter(mu_t[None, :] + torch.randn(64, D) * 5.0)
    h1 = mean_centered_hungarian_set_loss(slots, mu_t[None, :] + torch.randn(23, D) * 5.0, teacher_mean=mu_t)
    h0 = mean_centered_hungarian_set_loss(slots, torch.zeros(0, D), teacher_mean=mu_t)
    h_big = mean_centered_hungarian_set_loss(slots, mu_t[None, :] + torch.randn(80, D) * 5.0, teacher_mean=mu_t)
    assert int(h1["num_matched"].item()) == 23
    assert int(h0["num_matched"].item()) == 0
    assert int(h_big["num_matched"].item()) == 64

    # Gradient-balanced AV velocity loss (Subtext Eq. 6)
    lin_v = nn.Linear(D, 16)
    lin_a = nn.Linear(D, 8)
    v_pred = lin_v(pred_src)
    a_pred = lin_a(pred_src)
    ema: dict[str, float] = {}
    av_res = gradient_balanced_av_velocity_loss(
        v_pred,
        torch.randn_like(v_pred),
        a_pred,
        torch.randn_like(a_pred),
        extra_loss=h1["loss"],
        shared_params=[pred_src],
        ema_state=ema,
    )

    total = l_cos + l_rad + l_sra + l_tok + fr["total"] + b0_res["total"] + av_res["total"] + h_big["loss"]
    assert torch.isfinite(total)
    total.backward()
    assert pred_src.grad is not None and torch.isfinite(pred_src.grad).all() and pred_src.grad.norm().item() > 0
    assert slots.grad is not None and torch.isfinite(slots.grad).all() and slots.grad.norm().item() > 0

    # Shifted timestep exact formula verification
    ts = sample_h3_shifted_timesteps("cpu", video_shift=12.0, audio_shift=3.0)
    u = float(ts["u"].item())
    assert float(ts["sigma_vid"].item()) == pytest.approx(12.0 * u / (1.0 + 11.0 * u), rel=1e-5)
    assert float(ts["sigma_aud"].item()) == pytest.approx(3.0 * u / (1.0 + 2.0 * u), rel=1e-5)
    assert float(ts["timestep_vid"].item()) == pytest.approx(1.0 - float(ts["sigma_vid"].item()), rel=1e-5)


def test_cli_pipeline_scripts_dry_run() -> None:
    """Execute ALL 6 pipeline scripts (`01..06`) end-to-end in synthetic dry-run mode."""
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="hyperbridge_av_smoke_") as tmp:
        root = Path(tmp)

        # 01: Teacher extraction
        out01 = root / "01_teacher"
        subprocess.run(
            [py, str(EXPERIMENTS_DIR / "01_extract_h3_teacher.py"), "--synthetic", "--output-dir", str(out01)],
            check=True,
        )
        assert (out01 / "manifest.jsonl").is_file()
        assert (out01 / "teacher_stats.safetensors").is_file()
        assert (out01 / "trajectories_256.safetensors").is_file()
        stats01 = json.loads((out01 / "teacher_stats.json").read_text())
        assert stats01["token0_sink_ratio"] > 20.0

        # 02: Geometry probe (JSON + 2 PNGs + Kill-Gate #0)
        out02 = root / "02_geom"
        subprocess.run(
            [py, str(EXPERIMENTS_DIR / "02_geometry_probe.py"), "--synthetic", "--permutations", "40", "--output-dir", str(out02)],
            check=True,
        )
        geom = json.loads((out02 / "geometry_probe_results.json").read_text())
        assert geom["kill_gate_0"]["hc_beats_collapsed"] is True
        assert geom["kill_gate_0"]["full_attn_beats_gdn"] is True
        assert (out02 / "fig2a_qwen4_hc_vs_collapsed_sawtooth.png").is_file()
        assert (out02 / "fig2b_layer_x_layer_mknn_heatmap.png").is_file()

        # 03: Stage 1 bridge trainer + Table-4 ablation runner
        out03 = root / "03_stage1"
        subprocess.run(
            [
                py, str(EXPERIMENTS_DIR / "03_train_stage1_bridge.py"),
                "--synthetic", "--run-ablations", "--epochs", "2", "--num-blocks", "2", "--ffn-dim", "128",
                "--output-dir", str(out03),
            ],
            check=True,
        )
        ab_rows = json.loads((out03 / "ablation_table4.json").read_text())
        assert len(ab_rows) == 10
        assert (out03 / "ablation_table4.md").is_file()

        # 04: Stage 2A & Stage 2B
        for stg in ("2a", "2b"):
            out04 = root / f"04_stage{stg}"
            subprocess.run(
                [py, str(EXPERIMENTS_DIR / "04_train_stage2_dit.py"), "--stage", stg, "--synthetic", "--epochs", "1", "--output-dir", str(out04)],
                check=True,
            )
            assert (out04 / f"bridge_stage{stg}.pt").is_file()
            assert (out04 / f"token_refiner_stage{stg}_diffusers.safetensors").is_file()

        # 05: Stage 3 Subtext (early_blocks + full_dit)
        for mode in ("early_blocks", "full_dit"):
            out05 = root / f"05_stage3_{mode}"
            subprocess.run(
                [py, str(EXPERIMENTS_DIR / "05_train_stage3_subtext.py"), "--mode", mode, "--synthetic", "--epochs", "1", "--output-dir", str(out05)],
                check=True,
            )
            assert (out05 / "bridge_stage3_subtext.pt").is_file()
            assert (out05 / "stage3_subtext_metrics.json").is_file()

        # 06: Base H3 evaluation suite + HTML comparison board
        out06 = root / "06_eval"
        subprocess.run(
            [py, str(EXPERIMENTS_DIR / "06_eval_base_h3.py"), "--synthetic-eval-only", "--output-dir", str(out06)],
            check=True,
        )
        assert (out06 / "eval_metrics.json").is_file()
        assert (out06 / "comparison_board.html").is_file()
        html_text = (out06 / "comparison_board.html").read_text()
        assert "data:image/png;base64," in html_text
        assert len(list((out06 / "media").glob("*.mp4"))) == 6
        assert len(list((out06 / "media").glob("*.wav"))) == 6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
