#!/usr/bin/env python3
"""04c_eval_stage2_gold6_protection.py — Unseen Gold-6 & Native-Refiner-Drift Protection Audit
for Stage-1 vs. Stage-2 TokenRefiner Protection A/B (`frozen_refiner`, `lora_r16_refiner`, `unfrozen_lowlr`).

Runs in ~20 seconds (<3 GiB VRAM) using standalone `MiniMaxH3Frontend` + `MiniMaxH3Block0Attn`
to compare every candidate checkpoint against the IMMUTABLE native `Qwen3-VL-32B -> Native TokenRefiner`
target on all 6 strictly held-out Gold-6 long-form multimodal scripts + `eval_120`!
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from safetensors import safe_open
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import build_bridge
from lib.h3_frontend import (
    H3_DEFAULT_BLOCK0_ARTIFACT,
    H3_DEFAULT_FRONTEND_ARTIFACT,
    MiniMaxH3Block0Attn,
    MiniMaxH3Frontend,
    _normalize_h3_key,
)
from lib.losses import block0_attention_invariance_loss, frozen_reader_loss
from lib.token_alignment import (
    H3_DEFAULT_TOKENIZER_DIR,
    QWEN4_DEFAULT_TOKENIZER_DIR,
    load_h3_and_qwen4_tokenizers,
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_refiner_override(base_frontend: MiniMaxH3Frontend, refiner_safetensors: Path | None, device: torch.device) -> MiniMaxH3Frontend:
    fe = copy.deepcopy(base_frontend).to(device).eval()
    if refiner_safetensors is None or not refiner_safetensors.is_file():
        return fe
    sd = fe.state_dict()
    overrides: dict[str, torch.Tensor] = {}
    with safe_open(str(refiner_safetensors), framework="pt", device=str(device)) as f:
        for k in f.keys():
            nk = _normalize_h3_key(k)
            if nk in sd:
                overrides[nk] = f.get_tensor(k).to(dtype=sd[nk].dtype)
    fe.load_state_dict(overrides, strict=False)
    return fe


@torch.no_grad()
def _eval_candidate(
    label: str,
    ckpt_path: Path,
    refiner_path: Path | None,
    gold6_samples: list[Any],
    eval120_samples: list[Any],
    stats: dict[str, torch.Tensor],
    native_frontend: MiniMaxH3Frontend,
    block0: MiniMaxH3Block0Attn,
    m03c: Any,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    b_name = ckpt.get("bridge_name", "hyperstream_multidepth")
    b_kwargs = dict(ckpt.get("kwargs", {}))
    bridge = build_bridge(b_name, **b_kwargs).to(device=device)
    bridge.load_state_dict(ckpt["state_dict"], strict=True)
    bridge.eval()

    cand_frontend = _load_refiner_override(native_frontend, refiner_path, device)
    ref_mean = stats.get("ref_mean")
    if ref_mean is not None:
        ref_mean = ref_mean.to(device)

    # Evaluate Gold-6 against IMMUTABLE NATIVE target_ref = native_frontend(y_h50)!
    g_b0_cos, g_b0_frob, g_rdr_cos, g_native_drift = [], [], [], []
    for s in gold6_samples:
        x_stu_cpu, h50_cpu, _, ds_cpu = m03c._resolve_sample_tensors(s, b_name)
        y_h50 = h50_cpu.to(device=device, dtype=torch.bfloat16)
        M = s.transport_M.to(device=device, dtype=torch.float32)

        t_ref_native = native_frontend(y_h50)
        t_ref_cand = cand_frontend(y_h50)
        drift = float((t_ref_cand.float() - t_ref_native.float()).norm().item() / t_ref_native.float().norm().clamp_min(1e-6).item())
        g_native_drift.append(drift)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = m03c._forward_bridge(bridge, b_name, x_stu_cpu, ds_cpu, s.src_vis_slice, device, torch.bfloat16)
        fr = frozen_reader_loss(cand_frontend, pred, t_ref_native, transport_matrix=M, refiner_mean=ref_mean)
        b0 = block0_attention_invariance_loss(block0, fr["pred_refined"], t_ref_native, num_probes=32)
        g_rdr_cos.append(float(1.0 - fr["reader_cos"].item()))
        g_b0_frob.append(float(b0["attn_frob"].item()))
        g_b0_cos.append(float(1.0 - b0["attn_cos"].item()))

    # Evaluate eval_120 against IMMUTABLE NATIVE target_ref!
    e_b0_cos, e_b0_frob, e_rdr_cos = [], [], []
    for s in eval120_samples:
        x_stu_cpu, h50_cpu, _, ds_cpu = m03c._resolve_sample_tensors(s, b_name)
        y_h50 = h50_cpu.to(device=device, dtype=torch.bfloat16)
        M = s.transport_M.to(device=device, dtype=torch.float32)
        t_ref_native = native_frontend(y_h50)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = m03c._forward_bridge(bridge, b_name, x_stu_cpu, ds_cpu, s.src_vis_slice, device, torch.bfloat16)
        fr = frozen_reader_loss(cand_frontend, pred, t_ref_native, transport_matrix=M, refiner_mean=ref_mean)
        b0 = block0_attention_invariance_loss(block0, fr["pred_refined"], t_ref_native, num_probes=32)
        e_rdr_cos.append(float(1.0 - fr["reader_cos"].item()))
        e_b0_frob.append(float(b0["attn_frob"].item()))
        e_b0_cos.append(float(1.0 - b0["attn_cos"].item()))

    def _avg(xs):
        return round(float(sum(xs) / max(1, len(xs))), 5)

    res = {
        "candidate": label,
        "checkpoint": str(ckpt_path),
        "refiner_override": str(refiner_path) if refiner_path else None,
        "gold6_block0_cos": _avg(g_b0_cos),
        "gold6_block0_frob": _avg(g_b0_frob),
        "gold6_reader_cos": _avg(g_rdr_cos),
        "gold6_native_refiner_drift": _avg(g_native_drift),
        "eval120_block0_cos": _avg(e_b0_cos),
        "eval120_block0_frob": _avg(e_b0_frob),
        "eval120_reader_cos": _avg(e_rdr_cos),
    }
    print(
        f"  {label:28s} | Gold6 b0_cos={res['gold6_block0_cos']:.4f} b0_frob={res['gold6_block0_frob']:.4f} "
        f"rdr={res['gold6_reader_cos']:.4f} drift={res['gold6_native_refiner_drift']:.5f} | "
        f"Eval120 b0_cos={res['eval120_block0_cos']:.4f} rdr={res['eval120_reader_cos']:.4f}",
        flush=True,
    )
    del bridge, cand_frontend
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-ckpt", type=Path, default=Path("./outputs/faithful_stage1_multimodal/bridge_best.pt"))
    ap.add_argument("--stage2-dir", type=Path, default=Path("./outputs/stage2_faithful_ab"))
    ap.add_argument("--teacher-base-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    ap.add_argument("--student-base-dir", type=Path, default=Path("./artifacts/student_cache"))
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--out-json", type=Path, default=Path("./outputs/stage2_faithful_ab/gold6_protection_audit.json"))
    args = ap.parse_args()

    device = torch.device("cuda")
    m03c = _load_mod("m03c_mod", SCRIPT_DIR / "03c_train_faithful_multimodal.py")
    h3_tok, q4_tok = load_h3_and_qwen4_tokenizers(H3_DEFAULT_TOKENIZER_DIR, QWEN4_DEFAULT_TOKENIZER_DIR)
    stats = m03c.load_teacher_stats(args.teacher_base_dir)
    gold6 = m03c.load_multimodal_dataset(args.gold_teacher_dir, args.gold_student_dir, h3_tok, q4_tok, max_length=4096, lazy=False)
    eval120 = m03c.load_base_text_dataset(args.teacher_base_dir, args.student_base_dir, h3_tok, q4_tok, split_filter="eval", max_length=1024)

    native_frontend = MiniMaxH3Frontend.from_pretrained(H3_DEFAULT_FRONTEND_ARTIFACT, device=device, dtype=torch.bfloat16)
    block0 = MiniMaxH3Block0Attn.from_pretrained(H3_DEFAULT_BLOCK0_ARTIFACT, device=device, dtype=torch.bfloat16)

    candidates: list[tuple[str, Path, Path | None]] = [
        ("stage1_faithful_multimodal", args.stage1_ckpt, None),
    ]
    for arm in ("frozen_refiner", "lora_r16_refiner", "unfrozen_lowlr"):
        ckpt = args.stage2_dir / arm / "bridge_stage2_best.pt"
        ref = args.stage2_dir / arm / "token_refiner_best.safetensors"
        if ckpt.is_file():
            candidates.append((f"stage2_{arm}", ckpt, ref if ref.is_file() else None))

    print(f"[04c] Auditing {len(candidates)} checkpoints on strictly unseen Gold-6 ({len(gold6)}) & Eval-120 ({len(eval120)})...", flush=True)
    results = []
    for label, ckpt, ref in candidates:
        results.append(_eval_candidate(label, ckpt, ref, gold6, eval120, stats, native_frontend, block0, m03c, device))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[04c] Saved unseen Gold-6 protection audit -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
