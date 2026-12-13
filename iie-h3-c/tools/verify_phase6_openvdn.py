#!/usr/bin/env python3
"""verify_phase6_openvdn.py — Phase 6 Native CUDA sm_121 OpenVDN Unit Parity, Stage Profile, & E2E 14.38s/25.0s Suite."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
VDN_REPO  = Path("./h3_phase_b/repos/vdn-minimax-h3")
VDN_CKPT  = Path("./h3_phase_b/weights/vdn-h3/stage-dmd-step-250")
LORA_DIR  = Path("./h3_phase_b/weights/loras")
E1_BASIS  = REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors"
ART_DIR   = REPO_ROOT / "artifacts" / "phase6_openvdn"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(REPO_ROOT / "iie-h3-c" / "python"))
sys.path.insert(0, str(VDN_REPO))


def cos_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    rel = float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())
    mx = float((af - bf).abs().max().item())
    return cos, rel, mx


def read_ram_gib() -> float:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        p = line.split()
        if len(p) >= 2:
            info[p[0].rstrip(":")] = int(p[1])
    return round((info.get("MemTotal", 0) - info.get("MemAvailable", 0)) / (1024 * 1024), 2)


def run_unit_parity():
    from iie_openvdn import NativeOpenVDNRuntime
    from src.models.linear_attention.delta_rule import VdnDelta
    from src.models.linear_attention.kernels import linear_epilogue
    from src.models.linear_attention.scan import (
        _run_scans_inference,
        frame_statistics,
        gather_linear_state,
    )
    from src.models.sequence_layout import SequenceLayout
    from src.models.softmax_attention.decomposed import window_softmax_decomposed
    from src.models.softmax_attention.kernels import _qk_prep_body
    from src.models.softmax_attention.window import window_bounds, window_softmax_reference

    print("\n================ PHASE 6 UNIT PARITY & KERNEL MICROBENCH ================", flush=True)
    dev = torch.device("cuda")
    rt = NativeOpenVDNRuntime(device_id=0)
    torch.manual_seed(2026)

    H, D = 56, 128
    scale = D ** -0.5

    # --- 1. Zero-Copy Online-LSE cuDNN 9.20 Window Softmax vs Exact Reference & Decomposed ---
    F_n, TPF = 32, 1008  # realistic 1344x768 grid (42x24=1008), ~34.5k tokens!
    n_txt, n_aud = 1800, 400
    T = n_txt + F_n * TPF + n_aud
    layout = SequenceLayout(
        seq_len=T,
        video_start=n_txt,
        num_frames=F_n,
        tokens_per_frame=TPF,
        frame_height=24,
        frame_width=42,
        text_start=0,
        text_len=n_txt,
    )
    bounds = window_bounds(F_n, radius=1, chunk=5)

    q = torch.randn((T, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((T, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((T, H, D), device=dev, dtype=torch.bfloat16) * 0.5

    # Warmup & parity against decomposed + reference (check on anchor_frames="both" and "none"!)
    for af in ("both", "none"):
        o_dec = window_softmax_decomposed(q, k, v, layout, bounds, scale, anchor_frames=af)
        o_nat = rt.window_softmax(q, k, v, layout, bounds, scale, anchor_frames=af)
        c, r, mx = cos_rel(o_nat, o_dec)
        print(f"  [WindowSDPA anchor={af:4s} T={T}] vs decomposed: cos={c:.6f} relL2={r:.5f} maxAbs={mx:.4f}", flush=True)
        assert c >= 0.9999 and r < 0.01, f"WindowSDPA parity FAIL (anchor={af}): cos={c} relL2={r}"

    # Also test small exact reference (F=12, TPF=128) against window_softmax_reference!
    F_sm, TPF_sm = 12, 128
    T_sm = 64 + F_sm * TPF_sm + 32
    lay_sm = SequenceLayout(T_sm, 64, F_sm, TPF_sm, frame_height=8, frame_width=16, text_start=0, text_len=64)
    bnd_sm = window_bounds(F_sm, radius=1, chunk=5)
    qs = torch.randn((T_sm, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    ks = torch.randn((T_sm, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    vs = torch.randn((T_sm, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    o_ref = window_softmax_reference(qs, ks, vs, lay_sm, bnd_sm, scale, anchor_frames="both")
    o_nat_s = rt.window_softmax(qs, ks, vs, lay_sm, bnd_sm, scale, anchor_frames="both")
    c, r, mx = cos_rel(o_nat_s, o_ref)
    print(f"  [WindowSDPA exact-ref T={T_sm}] vs reference:   cos={c:.6f} relL2={r:.5f} maxAbs={mx:.4f}", flush=True)
    assert c >= 0.9999 and r < 0.01

    # Speed & Peak-VRAM A/B benchmark at production 14.38s scale (F=105, TPF=1008 -> T=108,040)!
    del q, k, v, o_dec, o_nat; gc.collect(); torch.cuda.empty_cache()
    F_p, TPF_p = 105, 1008
    T_p = 1800 + F_p * TPF_p + 400
    lay_p = SequenceLayout(T_p, 1800, F_p, TPF_p, frame_height=24, frame_width=42, text_start=0, text_len=1800)
    bnd_p = window_bounds(F_p, radius=1, chunk=5)
    qp = torch.randn((T_p, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    kp = torch.randn((T_p, H, D), device=dev, dtype=torch.bfloat16) * 0.5
    vp = torch.randn((T_p, H, D), device=dev, dtype=torch.bfloat16) * 0.5

    # Warmup
    _ = window_softmax_decomposed(qp, kp, vp, lay_p, bnd_p, scale, anchor_frames="both")
    _ = rt.window_softmax(qp, kp, vp, lay_p, bnd_p, scale, anchor_frames="both")
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(3):
        o_d = window_softmax_decomposed(qp, kp, vp, lay_p, bnd_p, scale, anchor_frames="both")
        del o_d
    torch.cuda.synchronize()
    ms_dec = (time.perf_counter() - t0) * 1000.0 / 3.0
    vram_dec = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 3)

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(3):
        o_n = rt.window_softmax(qp, kp, vp, lay_p, bnd_p, scale, anchor_frames="both")
        del o_n
    torch.cuda.synchronize()
    ms_nat = (time.perf_counter() - t0) * 1000.0 / 3.0
    vram_nat = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 3)
    print(
        f"  >>> [14.38s WindowSDPA T={T_p}] PyTorch decomposed={ms_dec:.1f}ms (+{vram_dec:.2f} GiB) "
        f"vs Native cuDNN9={ms_nat:.1f}ms (+{vram_nat:.2f} GiB) -> {ms_dec/ms_nat:.2f}x faster!",
        flush=True,
    )
    del qp, kp, vp; gc.collect(); torch.cuda.empty_cache()

    # --- 2. Video DeltaNet Kernels Parity (frame_stats, bidir_scan, gather_state, linear_epilogue) ---
    F_d, S_d = 30, 512
    kf = torch.randn((F_d, S_d, H, D), device=dev, dtype=torch.bfloat16) * 0.2
    vf = torch.randn((F_d, S_d, H, D), device=dev, dtype=torch.bfloat16) * 0.2
    bf = torch.sigmoid(torch.randn((F_d, S_d, H), device=dev, dtype=torch.bfloat16))

    A_pt, B_pt = frame_statistics(kf.permute(0, 2, 1, 3), vf.permute(0, 2, 1, 3), bf.permute(0, 2, 1), a_fp32=True, inference=True)
    A_c, B_c = rt.frame_statistics(kf, vf, bf, a_fp32=True, chunk_frames=16)
    cA, rA, _ = cos_rel(A_c, A_pt)
    cB, rB, _ = cos_rel(B_c, B_pt)
    print(f"  [DeltaNet FrameStats] A: cos={cA:.6f} relL2={rA:.6f} | B: cos={cB:.6f} relL2={rB:.6f}", flush=True)
    assert cA >= 0.99999 and cB >= 0.99999

    alpha = torch.sigmoid(torch.randn((F_d, H, D), device=dev, dtype=torch.float32)) * 0.8 + 0.1
    txt_s = torch.randn((H, D, D), device=dev, dtype=torch.float32) * 0.05
    backend = VdnDelta()
    p_pt, s_pt = _run_scans_inference(backend, alpha, A_pt, B_pt, text_state=txt_s)
    tr, ij = backend.factor_apply(alpha, A_pt, B_pt)
    p_c, s_c = rt.bidir_scan(tr, ij, txt_s)
    cp, rp, _ = cos_rel(p_c, p_pt)
    cs, rs, _ = cos_rel(s_c, s_pt)
    print(f"  [DeltaNet BidirScan]  prefix: cos={cp:.6f} relL2={rp:.6f} | suffix: cos={cs:.6f} relL2={rs:.6f}", flush=True)
    assert cp >= 0.99999 and cs >= 0.99999

    bnds_d = window_bounds(F_d, radius=1, chunk=5)
    g_pt = gather_linear_state(p_pt, s_pt, alpha, bnds_d, bridge="alpha", text_state=txt_s, inference=False, out_dtype=torch.bfloat16)
    g_c  = rt.gather_linear_state(p_pt, s_pt, alpha, bnds_d, bridge="alpha", text_state=txt_s)
    cg, rg, _ = cos_rel(g_c, g_pt)
    print(f"  [DeltaNet GatherSt]   cos={cg:.6f} relL2={rg:.6f}", flush=True)
    assert cg >= 0.99999 and rg < 0.005

    ro = torch.randn((F_d, H, S_d, D), device=dev, dtype=torch.bfloat16)
    nw = torch.randn((D,), device=dev, dtype=torch.bfloat16)
    gt = torch.randn((F_d * S_d, H * D), device=dev, dtype=torch.bfloat16)
    e_pt = linear_epilogue(ro, nw, gt, 1e-6, inference=False, fhsd=True)
    e_c  = rt.linear_epilogue_fhsd(ro, nw, gt, 1e-6)
    ce, re_, _ = cos_rel(e_c, e_pt)
    print(f"  [DeltaNet Epilogue]   cos={ce:.6f} relL2={re_:.6f}", flush=True)
    assert ce >= 0.99999 and re_ < 0.005

    # --- 3. QK-Norm + RoPE ---
    Tq = 4096
    xq = torch.randn((Tq, H, D), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((Tq, 48), device=dev, dtype=torch.float32)
    cos96 = torch.cat([ang.cos(), ang.cos()], dim=-1).to(torch.bfloat16)
    sin96 = torch.cat([ang.sin(), ang.sin()], dim=-1).to(torch.bfloat16)
    qk_pt = _qk_prep_body(xq, nw, 1e-6, cos96, sin96)
    qk_c  = rt.qk_norm_rope(xq, nw, cos96, sin96, 1e-6)
    cq, rq, _ = cos_rel(qk_c, qk_pt)
    print(f"  [QK-Norm+RoPE]        cos={cq:.6f} relL2={rq:.6f}", flush=True)
    assert cq >= 0.99999 and rq < 0.005

    # --- 4. CUTLASS SM89 Fused FP8 FC1+SwiGLU ---
    M_f, K_f, FFN_f = 4096, 5376, 14336
    xf = torch.randn((M_f, K_f), device=dev, dtype=torch.bfloat16) * 0.5
    wf = torch.randn((2 * FFN_f, K_f), device=dev, dtype=torch.float32) * 0.02
    sb = (wf.abs().amax() / 448.0).clamp_min(1e-12).reshape(1, 1)
    wf_q = (wf / sb).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    x_fp8, x_sc, _ = rt.dyn_fp8_quant(xf)
    h_ref = torch._scaled_mm(x_fp8, wf_q.t(), scale_a=x_sc, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)
    a_ref, g_ref = h_ref.chunk(2, dim=-1)
    y_ref = a_ref * F.silu(g_ref)
    y_c = rt.fc1_swiglu_fp8(x_fp8, wf_q, x_sc, sb)
    cf, rf, _ = cos_rel(y_c, y_ref)
    print(f"  [CUTLASS FC1+SwiGLU]  cos={cf:.6f} relL2={rf:.6f}", flush=True)
    assert cf >= 0.9998 and rf < 0.02

    # --- 5. Phase 6B Fused TransformerBlock RMSNorm + AdaLN + GateRes + DynFP8 ---
    if rt.has_fused_block_adaln:
        Sb, Db = 4096, 5376
        xb = torch.randn((Sb, Db), device=dev, dtype=torch.bfloat16)
        br = torch.randn((Sb, Db), device=dev, dtype=torch.bfloat16)
        nw1 = torch.randn((Db,), device=dev, dtype=torch.bfloat16)
        nw2 = torch.randn((Db,), device=dev, dtype=torch.bfloat16)
        mod_t = torch.randn((12, 6, Db), device=dev, dtype=torch.bfloat16) * 0.2
        idx32 = torch.randint(0, 12, (Sb,), device=dev, dtype=torch.int32)
        idx64 = idx32.long()

        # Reference rmsnorm_adaln
        n1_ref = F.rms_norm(xb, (Db,), nw1, 1e-5) * (1.0 + mod_t[:, 1].index_select(0, idx64)) + mod_t[:, 0].index_select(0, idx64)
        n1_c = rt.rmsnorm_adaln_bf16(xb, nw1, mod_t, idx32, 0, 1, 1e-5)
        cn1, rn1, _ = cos_rel(n1_c, n1_ref)
        print(f"  [Fused RMSNorm+AdaLN] cos={cn1:.6f} relL2={rn1:.6f}", flush=True)
        assert cn1 >= 0.99999 and rn1 < 0.005

        # Reference gate_res + norm2 + adaln + dyn_fp8
        xb_ref = xb + mod_t[:, 2].index_select(0, idx64) * br
        n2_ref = F.rms_norm(xb_ref, (Db,), nw2, 1e-5) * (1.0 + mod_t[:, 4].index_select(0, idx64)) + mod_t[:, 3].index_select(0, idx64)
        xb_c = xb.clone()
        fp8_c, sc_c, _ = rt.gate_res_rmsnorm_adaln_dyn_fp8(xb_c, br, mod_t, idx32, 2, nw2, 3, 4, 1e-5)
        cx, rx, _ = cos_rel(xb_c, xb_ref)
        cf8, rf8, _ = cos_rel(fp8_c[:Sb].float() * sc_c.float(), n2_ref)
        print(f"  [Fused GateRes+N2FP8] res_cos={cx:.6f} | fp8_deq_cos={cf8:.6f} relL2={rf8:.6f}", flush=True)
        assert cx >= 0.99999 and cf8 >= 0.9985

    rt.close()
    print(">>> [PHASE 6 UNIT PARITY] ALL KERNELS PASSED!", flush=True)


def run_openvdn_e2e(seconds: float, compare_baseline: bool, tag: str):
    from omegaconf import OmegaConf
    from safetensors import safe_open
    from iie_openvdn import install_iie_openvdn_native_cuda
    from opt_h3_gb10.audio_post import install_e1_on_openvdn_transformer
    from src.config.inference import InferenceConfig
    from src.inference.render import generate_latents
    from src.inference.utils.assemble import build_inference_model
    from src.inference.utils.lora import load_external_lora
    from lib.h3_frontend import H3_DEFAULT_MODEL_DIR
    from lib.sprint2_ops import load_sol_h3_vae_decoder, decode_video_latents_sol_h3_vae

    ART_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n================ PHASE 6 OPENVDN E2E ({tag}: {seconds:.2f}s, compare_baseline={compare_baseline}) ================", flush=True)
    num_frames = int(round(seconds * 24.0))

    # Load real gold-01 prompt embedding
    manifest_path = REPO_ROOT / "artifacts" / "gold6_teacher" / "manifest_teacher_mm.jsonl"
    rec = json.loads(manifest_path.read_text(encoding="utf-8").splitlines()[0])
    shard_path = REPO_ROOT / "artifacts" / "gold6_teacher" / rec["teacher_shard"]
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        enc = f.get_tensor(rec["key_l50"]).to(torch.bfloat16).contiguous()
    if enc.ndim == 3:
        enc = enc[0]
    L = int(enc.shape[0])
    tags = torch.zeros((L,), dtype=torch.uint8)
    vs, ve = rec["h3_vis_slice"]
    tags[vs:ve] = 1

    base_cfg = OmegaConf.structured(InferenceConfig)
    yaml_cfg = OmegaConf.load(str(VDN_REPO / "configs" / "inference" / "8nfe_tuned_fp8.yaml"))
    duo_loras = [
        (LORA_DIR / "h3-realism-people-t2v-i2v-r2v.safetensors", 0.55),
        (LORA_DIR / "cinemagrade" / "cinemagrade_style_h3_ep50.safetensors", 0.55),
    ]
    ext_loras = []
    for lp, st_val in duo_loras:
        _, _, ranks = load_external_lora(str(lp))
        ext_loras.append({"path": str(lp), "alpha": float(st_val) * float(ranks[0])})

    cfg = OmegaConf.merge(base_cfg, yaml_cfg, {
        "checkpoint": str(VDN_CKPT),
        "base_source": str(H3_DEFAULT_MODEL_DIR),
        "vae_source": str(H3_DEFAULT_MODEL_DIR),
        "external_loras": ext_loras,
    })

    def _run_once(use_native: bool) -> dict[str, Any]:
        gc.collect(); torch.cuda.empty_cache()
        ram0 = read_ram_gib()
        t_ld = time.perf_counter()
        model = build_inference_model(cfg, "cuda:0", load_decoders=False)
        model.artifact = None
        gc.collect(); torch.cuda.empty_cache()
        rt = None
        if use_native:
            rt = install_iie_openvdn_native_cuda(model.transformer)
        load_s = time.perf_counter() - t_ld
        ram_loaded = read_ram_gib()

        e1_handles, _ = install_e1_on_openvdn_transformer(model.transformer, E1_BASIS, alpha=1.0, rank_k=8)
        step_s: list[float] = []
        torch.cuda.reset_peak_memory_stats()
        t_gen = time.perf_counter()
        v_lat, a_lat = generate_latents(
            model.transformer, enc.to("cuda:0", torch.bfloat16), tags, num_frames, 8, 2026,
            "cuda:0", video_shift=12.0, audio_shift=3.0, step_seconds=step_s, conditions=None,
        )
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t_gen
        ram_peak = read_ram_gib()
        cuda_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        v_cpu = v_lat.detach().cpu()
        a_cpu = a_lat.detach().cpu()

        for h in e1_handles:
            h.remove()
        if rt is not None:
            rt.close()
        del model, v_lat, a_lat
        gc.collect(); torch.cuda.empty_cache()
        return {
            "native": use_native,
            "load_s": round(load_s, 2),
            "denoise_s": round(gen_s, 2),
            "step_seconds": [round(x, 2) for x in step_s],
            "sec_per_nfe": round(sum(step_s) / max(1, len(step_s)), 2),
            "ram_before_gib": ram0,
            "ram_loaded_gib": ram_loaded,
            "ram_peak_gib": ram_peak,
            "cuda_peak_gib": round(cuda_peak, 2),
            "v": v_cpu,
            "a": a_cpu,
        }

    res_nat = _run_once(use_native=True)
    print(f"  [Native CUDA OpenVDN {tag}] denoise={res_nat['denoise_s']}s ({res_nat['sec_per_nfe']}s/NFE) | steps={res_nat['step_seconds']} | RAM_loaded={res_nat['ram_loaded_gib']}GiB peak={res_nat['ram_peak_gib']}GiB cuda_peak={res_nat['cuda_peak_gib']}GiB", flush=True)

    summary: dict[str, Any] = {
        "tag": tag,
        "seconds": seconds,
        "num_frames": num_frames,
        "native": {k: v for k, v in res_nat.items() if k not in ("v", "a")},
    }

    if compare_baseline:
        ref_cache = ART_DIR / f"ref_stock_openvdn_{tag}_{num_frames}f.pt"
        if ref_cache.is_file():
            res_base = torch.load(str(ref_cache), map_location="cpu", weights_only=False)
        else:
            res_base = _run_once(use_native=False)
            torch.save(res_base, str(ref_cache))
        print(f"  [Stock OpenVDN {tag}]       denoise={res_base['denoise_s']}s ({res_base['sec_per_nfe']}s/NFE) | RAM_loaded={res_base['ram_loaded_gib']}GiB peak={res_base['ram_peak_gib']}GiB cuda_peak={res_base['cuda_peak_gib']}GiB", flush=True)

        vc, vr, _ = cos_rel(res_nat["v"], res_base["v"])
        ac, ar, _ = cos_rel(res_nat["a"], res_base["a"])
        speedup = res_base["denoise_s"] / max(res_nat["denoise_s"], 1e-6)
        summary["stock"] = {k: v for k, v in res_base.items() if k not in ("v", "a")}
        summary["speedup"] = round(speedup, 3)
        summary["v_lat_cos"] = round(vc, 6)
        summary["v_lat_relL2"] = round(vr, 5)
        summary["a_lat_cos"] = round(ac, 6)
        summary["a_lat_relL2"] = round(ar, 5)
        print(
            f"  >>> [PHASE 6 {tag}] SPEEDUP={speedup:.2f}x ({res_base['denoise_s']}s -> {res_nat['denoise_s']}s) "
            f"| RAM_loaded: {res_base['ram_loaded_gib']} -> {res_nat['ram_loaded_gib']} GiB "
            f"| V_cos={vc:.6f} A_cos={ac:.6f}",
            flush=True,
        )

        # Decode mid-frame side-by-side via Sol-H3-VAE for visual verification
        sol_vae = load_sol_h3_vae_decoder(Path(H3_DEFAULT_MODEL_DIR), device="cuda")
        rgb_base = decode_video_latents_sol_h3_vae(sol_vae, res_base["v"], device="cuda", max_chunk_latents=30)
        rgb_nat  = decode_video_latents_sol_h3_vae(sol_vae, res_nat["v"],  device="cuda", max_chunk_latents=30)
        mid = min(rgb_base.shape[0], rgb_nat.shape[0]) // 2
        Image.fromarray(np.concatenate([rgb_base[mid], rgb_nat[mid]], axis=1)).save(ART_DIR / f"phase6_{tag}_stock_vs_native.png")
        del sol_vae; gc.collect(); torch.cuda.empty_cache()

    out_p = ART_DIR / f"phase6_{tag}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Phase 6 {tag}] Saved summary to {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["unit", "14s", "25s", "all"], default="unit")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    if args.stage in ("unit", "all"):
        run_unit_parity()
    if args.stage in ("14s", "all"):
        run_openvdn_e2e(14.375, compare_baseline=(not args.no_baseline), tag="14s")
    if args.stage in ("25s", "all"):
        run_openvdn_e2e(25.0, compare_baseline=False, tag="25s")


if __name__ == "__main__":
    main()
