#!/usr/bin/env python3
"""03c_train_faithful_multimodal.py — Stage-1 Joint Multimodal + Long-Form (4096-tok) Trainer
for `HyperBridge-AV-Faithful` (ZERO Subtext slots, DeepStack [8,16,24] visual branch).

Warm-starts from the winning pure-text `HyperStreamMultiDepthBridge` checkpoint (`strict=False`
so the zero-initialized DeepStack [8,16,24] visual residual branch starts identically at 0.0),
then trains jointly on:
  - Original 2,048 pure-text prompts (`teacher_h3_l50` + `student_cache`) — prevents regression
  - 300 net-new long-form (3,800–6,200 char) multimodal director's scripts (`<Picture 1>` ViT
    + DeepStack `[8,16,24]` + `<Audio 1>` + `<d>...</d>`, `--max-length 4096`)

Evaluates every epoch on BOTH:
  - Strictly held-out `gold_eval_6` (all 6 unseen 4,532–6,245 char Gold Reference Prompts + 720p stills,
    reporting separate visual-token, text-token, special/dialogue-token, post-Refiner, and Block-0 metrics!)
  - Original held-out `eval_120` (verifying zero regression on general T2VA prompts!)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import (
    HyperStreamMultiDepthBridge,
    build_bridge,
    count_trainable_parameters,
)
from lib.h3_frontend import (
    H3_DEFAULT_BLOCK0_ARTIFACT,
    H3_DEFAULT_FRONTEND_ARTIFACT,
    MiniMaxH3Block0Attn,
    MiniMaxH3Frontend,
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
    align_multimodal_prompt_tokens,
    align_prompt_tokens,
    load_h3_and_qwen4_tokenizers,
)


@dataclass
class MultimodalSample:
    sample_id: str
    is_multimodal: bool
    student_hc: torch.Tensor | None  # [L_src, 8, 8192] bf16 (None if lazy NVMe-streamed!)
    student_collapsed: torch.Tensor | None  # [L_src, 8, 2048] bf16
    teacher_h50: torch.Tensor | None  # [L_tgt, 5120] bf16
    teacher_ref: torch.Tensor | None  # [L_tgt, 5376] bf16
    transport_M: torch.Tensor  # [L_tgt, L_src] fp32 (CPU)
    span_mats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    tgt_weights: torch.Tensor  # [L_tgt] fp32
    span_weights: torch.Tensor  # [N_spans] fp32
    tgt_is_special: torch.Tensor  # [L_tgt] bool
    tgt_vis_slice: tuple[int, int]  # (s0, s1) on teacher tokens
    src_vis_slice: tuple[int, int]  # (s0, s1) on student tokens
    visual_deepstack: torch.Tensor | None  # [N_vis, 3, 1152] bf16
    # Optional lazy-loading file refs (keeps 300-script 76 GiB dataset at <2 GiB RAM on GB10!)
    lazy_refs: dict[str, Any] | None = None


def _fadvise_dontneed(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


_ACTIVE_SHARD_PATH: str | None = None
_ACTIVE_SHARD_DATA: dict[str, torch.Tensor] = {}


def _read_shard_cached(path_str: str, key: str) -> torch.Tensor:
    global _ACTIVE_SHARD_PATH, _ACTIVE_SHARD_DATA
    if _ACTIVE_SHARD_PATH != path_str:
        old = _ACTIVE_SHARD_PATH
        _ACTIVE_SHARD_DATA.clear()
        if old is not None:
            _fadvise_dontneed(Path(old))
        with safe_open(path_str, framework="pt", device="cpu") as f:
            _ACTIVE_SHARD_DATA = {k: f.get_tensor(k) for k in f.keys()}
        _ACTIVE_SHARD_PATH = path_str
    return _ACTIVE_SHARD_DATA[key]


def _resolve_sample_tensors(s: MultimodalSample, bridge_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return `(x_student, teacher_h50, teacher_ref, visual_deepstack)`, using 1-shard LRU cache if lazy."""
    if s.lazy_refs is None:
        x_stu = s.student_collapsed if bridge_name == "collapsed_mlp" else s.student_hc
        assert x_stu is not None and s.teacher_h50 is not None
        return x_stu, s.teacher_h50, s.teacher_ref, s.visual_deepstack

    r = s.lazy_refs
    s_path = r["student_shard_path"]
    t_path = r["teacher_shard_path"]
    x_stu = _read_shard_cached(s_path, r["key_collapsed"] if bridge_name == "collapsed_mlp" else r["key_hc"])
    ds = _read_shard_cached(s_path, r["key_deepstack"]) if r.get("key_deepstack") else None
    with safe_open(t_path, framework="pt", device="cpu") as f:
        h50 = f.get_tensor(r["key_l50"])
    href = None
    if r.get("refiner_shard_path") and r.get("key_ref"):
        with safe_open(r["refiner_shard_path"], framework="pt", device="cpu") as f:
            href = f.get_tensor(r["key_ref"])
    return x_stu, h50, href, ds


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
    return (S_mat, T_mat, torch.as_tensor(kept_idx, dtype=torch.long))


def _ensure_transport_shape(M: torch.Tensor, L_tgt: int, L_src: int) -> torch.Tensor:
    if M.shape == (L_tgt, L_src):
        return M
    resized = F.interpolate(M.unsqueeze(0).unsqueeze(0), size=(L_tgt, L_src), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    return resized / resized.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _effective_rank(x: torch.Tensor) -> float:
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


def load_teacher_stats(teacher_base_dir: Path) -> dict[str, torch.Tensor]:
    stats_path = teacher_base_dir / "teacher_stats.safetensors"
    with safe_open(str(stats_path), framework="pt", device="cpu") as f:
        raw = {k: f.get_tensor(k) for k in f.keys()}
    stats: dict[str, torch.Tensor] = {}
    stats["h50_mean"] = raw.get("h50_mean", raw.get("mu_T", raw.get("l50_mean"))).float()
    stats["h50_std"] = raw.get("h50_std", raw.get("sigma_T", raw.get("l50_std"))).float()
    if "token0_sink" in raw:
        stats["token0_sink"] = raw["token0_sink"].float()
    elif "s_0" in raw:
        stats["token0_sink"] = raw["s_0"].float()
    for rk in ("ref_mean", "mu_ref", "post_refiner_mean"):
        if rk in raw:
            stats["ref_mean"] = raw[rk].float()
            break
    return stats


def load_base_text_dataset(
    teacher_dir: Path,
    student_dir: Path,
    h3_tok: Any,
    q4_tok: Any,
    split_filter: str,
    max_length: int = 1024,
) -> list[MultimodalSample]:
    """Load existing pure-text dataset (`train` or `eval`) matching 03_train_stage1_bridge.py."""
    t_manifest_p = teacher_dir / "manifest.jsonl"
    s_manifest_p = student_dir / "manifest.jsonl"
    t_rows = {json.loads(l)["id"]: json.loads(l) for l in t_manifest_p.read_text().splitlines() if l.strip()}
    s_rows = [json.loads(l) for l in s_manifest_p.read_text().splitlines() if l.strip()]

    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    s_cache: dict[str, dict[str, torch.Tensor]] = {}

    def get_t(rel: str, key: str) -> torch.Tensor:
        if rel not in t_cache:
            with safe_open(str(teacher_dir / rel), framework="pt", device="cpu") as f:
                t_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}
        return t_cache[rel][key]

    def get_s(rel: str, key: str) -> torch.Tensor:
        if rel not in s_cache:
            with safe_open(str(student_dir / rel), framework="pt", device="cpu") as f:
                s_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}
        return s_cache[rel][key]

    samples: list[MultimodalSample] = []
    for sr in s_rows:
        sp = sr.get("split", "")
        if split_filter == "train" and not sp.startswith("train"):
            continue
        if split_filter == "eval" and not sp.startswith("eval"):
            continue
        rid = sr["id"]
        tr = t_rows.get(rid)
        if tr is None:
            continue

        # Flexible schema lookup for teacher shard & keys
        t_shard = tr.get("shard") or tr.get("shard_raw") or tr.get("teacher_shard")
        t_key = tr.get("key_h50") or tr.get("key_raw_l50") or tr.get("key_l50") or f"{rid}__h50"
        ref_shard = tr.get("shard_ref_raw") or tr.get("refiner_shard") or t_shard
        ref_key = tr.get("key_ref") or tr.get("key_raw_ref") or f"{rid}__ref"

        h50 = get_t(t_shard, t_key)
        try:
            href = get_t(ref_shard, ref_key)
        except Exception:
            href = None

        shc = get_s(sr["shard"], sr["key_hc"])
        scol = get_s(sr["shard"], sr["key_collapsed"])
        text = sr.get("prompt_raw") or tr.get("prompt_raw") or ""

        L_src = int(shc.shape[0])
        L_tgt = int(h50.shape[0])
        aln = align_prompt_tokens(text, q4_tok, h3_tok, max_length=max_length)
        M = _ensure_transport_shape(aln.transport_matrix, L_tgt, L_src)

        if len(aln.tgt_weights) == L_tgt:
            tw = aln.tgt_weights
            tspec = aln.tgt_is_special
        else:
            tw = torch.ones(L_tgt, dtype=torch.float32)
            tspec = torch.zeros(L_tgt, dtype=torch.bool)

        if len(aln.src_ids) == L_src and len(aln.tgt_ids) == L_tgt:
            smats = _precompute_span_mats(aln.span_groups, L_src, L_tgt)
            sw = aln.span_weights
        else:
            # Rare 1-tok tokenizer edge guard
            eye_k = min(L_src, L_tgt)
            smats = (torch.eye(eye_k, L_src), torch.eye(eye_k, L_tgt), torch.arange(eye_k))
            sw = torch.ones(eye_k, dtype=torch.float32)

        samples.append(
            MultimodalSample(
                sample_id=rid,
                is_multimodal=False,
                student_hc=shc,
                student_collapsed=scol,
                teacher_h50=h50,
                teacher_ref=href,
                transport_M=M,
                span_mats=smats,
                tgt_weights=tw,
                span_weights=sw,
                tgt_is_special=tspec,
                tgt_vis_slice=(0, 0),
                src_vis_slice=(0, 0),
                visual_deepstack=None,
            )
        )
    return samples


def load_multimodal_dataset(
    teacher_mm_dir: Path,
    student_mm_dir: Path,
    h3_tok: Any,
    q4_tok: Any,
    max_length: int = 4096,
    lazy: bool = False,
) -> list[MultimodalSample]:
    """Load extracted multimodal long-form dataset produced by `01c_extract_multimodal_longform.py`.
    Set `lazy=True` for large 300-script training sets (~76 GiB) to stream cleanly from NVMe (<2 GiB RAM!).
    """
    manifest_path = student_mm_dir / "manifest_multimodal.jsonl"
    rows = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]

    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    s_cache: dict[str, dict[str, torch.Tensor]] = {}

    def get_t(rel: str, key: str) -> torch.Tensor:
        if rel not in t_cache:
            with safe_open(str(teacher_mm_dir / rel), framework="pt", device="cpu") as f:
                t_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}
        return t_cache[rel][key]

    def get_s(rel: str, key: str) -> torch.Tensor:
        if rel not in s_cache:
            with safe_open(str(student_mm_dir / rel), framework="pt", device="cpu") as f:
                s_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}
        return s_cache[rel][key]

    samples: list[MultimodalSample] = []
    for row in rows:
        rid = row["id"]
        if lazy:
            L_src = int(row["q4_num_tokens"])
            L_tgt = int(row["h3_num_tokens"])
            h50 = href = shc = scol = ds = None
            lazy_refs = {
                "teacher_shard_path": str(teacher_mm_dir / row["teacher_shard"]),
                "key_l50": row["key_l50"],
                "refiner_shard_path": str(teacher_mm_dir / row["refiner_shard"]) if row.get("refiner_shard") else None,
                "key_ref": row.get("key_ref"),
                "student_shard_path": str(student_mm_dir / row["student_shard"]),
                "key_hc": row["key_hc"],
                "key_collapsed": row["key_collapsed"],
                "key_deepstack": row.get("key_deepstack"),
            }
        else:
            h50 = get_t(row["teacher_shard"], row["key_l50"])
            href = get_t(row["refiner_shard"], row["key_ref"]) if row.get("refiner_shard") else None
            shc = get_s(row["student_shard"], row["key_hc"])
            scol = get_s(row["student_shard"], row["key_collapsed"])
            ds = get_s(row["student_shard"], row["key_deepstack"]) if row.get("key_deepstack") else None
            L_src = int(shc.shape[0])
            L_tgt = int(h50.shape[0])
            lazy_refs = None
        num_vis = int(row.get("num_vis_tokens", 0))
        has_audio = bool(row.get("has_audio", False))

        aln = align_multimodal_prompt_tokens(
            row["prompt"],
            q4_tok,
            h3_tok,
            num_vis_tokens=num_vis,
            has_audio=has_audio,
            max_length=max_length,
            special_weight=5.0,
            dialogue_weight=5.0,
            vision_weight=2.0,
        )
        assert len(aln.src_ids) == L_src and len(aln.tgt_ids) == L_tgt, (
            f"Exact multimodal token alignment mismatch on {rid}: src {len(aln.src_ids)}!={L_src} or tgt {len(aln.tgt_ids)}!={L_tgt}"
        )
        M = aln.transport_matrix
        tw = aln.tgt_weights
        tspec = aln.tgt_is_special
        smats = _precompute_span_mats(aln.span_groups, L_src, L_tgt)
        sw = aln.span_weights

        samples.append(
            MultimodalSample(
                sample_id=rid,
                is_multimodal=True,
                student_hc=shc,
                student_collapsed=scol,
                teacher_h50=h50,
                teacher_ref=href,
                transport_M=M,
                span_mats=smats,
                tgt_weights=tw,
                span_weights=sw,
                tgt_is_special=tspec,
                tgt_vis_slice=tuple(row.get("h3_vis_slice", [0, 0])),
                src_vis_slice=tuple(row.get("q4_vis_slice", [0, 0])),
                visual_deepstack=ds,
                lazy_refs=lazy_refs,
            )
        )
    return samples


def _forward_bridge(
    bridge: nn.Module,
    bridge_name: str,
    x_stu_cpu: torch.Tensor,
    ds_cpu: torch.Tensor | None,
    src_vis_slice: tuple[int, int],
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> torch.Tensor:
    x_in = x_stu_cpu.to(device=device, dtype=autocast_dtype).unsqueeze(0)
    if isinstance(bridge, HyperStreamMultiDepthBridge) and bridge.use_visual_deepstack and ds_cpu is not None:
        return bridge(
            x_in,
            visual_deepstack=ds_cpu.to(device=device, dtype=autocast_dtype),
            visual_slice=src_vis_slice,
        ).squeeze(0)
    return bridge(x_in).squeeze(0)


@torch.no_grad()
def evaluate_split(
    bridge: nn.Module,
    bridge_name: str,
    samples: list[MultimodalSample],
    stats: dict[str, torch.Tensor],
    frontend: MiniMaxH3Frontend,
    block0: MiniMaxH3Block0Attn,
    device: torch.device,
    autocast_dtype: torch.dtype,
    prefix: str = "val",
    per_sample: bool = False,
) -> dict[str, Any]:
    bridge.eval()
    h50_mean = stats["h50_mean"].to(device)
    ref_mean = stats.get("ref_mean")
    if ref_mean is not None:
        ref_mean = ref_mean.to(device)

    ctr_list, vis_list, txt_list, sp_list, rad_list = [], [], [], [], []
    rdr_cos_list, rdr_mse_list, b0_frob_list, b0_cos_list = [], [], [], []
    pooled_preds = []
    details = []

    for s in samples:
        x_stu_cpu, h50_cpu, href_cpu, ds_cpu = _resolve_sample_tensors(s, bridge_name)
        y_h50 = h50_cpu.to(device=device, dtype=torch.float32)
        M = s.transport_M.to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
            pred = _forward_bridge(bridge, bridge_name, x_stu_cpu, ds_cpu, s.src_vis_slice, device, autocast_dtype)
        pred_f = pred.float()
        pooled_preds.append(pred_f[1:513] if pred_f.shape[0] > 1 else pred_f)

        p_aln = M @ pred_f
        p_body = p_aln[1:] if p_aln.shape[0] > 1 else p_aln
        t_body = y_h50[1:] if y_h50.shape[0] > 1 else y_h50

        c_all = float(1.0 - mean_centered_cosine_loss(p_body, t_body, teacher_mean=h50_mean).item())
        rad = float(target_radius_norm_loss(p_body, t_body, relative=True).item())
        ctr_list.append(c_all)
        rad_list.append(rad)

        c_vis = None
        c_txt = None
        vs0, vs1 = s.tgt_vis_slice
        if vs1 > vs0:
            c_vis = float(1.0 - mean_centered_cosine_loss(p_aln[vs0:vs1], y_h50[vs0:vs1], teacher_mean=h50_mean).item())
            vis_list.append(c_vis)
            txt_start = min(y_h50.shape[0] - 1, vs1 + 1)
            if y_h50.shape[0] > txt_start:
                c_txt = float(1.0 - mean_centered_cosine_loss(p_aln[txt_start:], y_h50[txt_start:], teacher_mean=h50_mean).item())
                txt_list.append(c_txt)

        c_sp = None
        if bool(s.tgt_is_special.any()):
            sm = s.tgt_is_special.to(device)
            c_sp = float(1.0 - mean_centered_cosine_loss(p_aln[sm], y_h50[sm], teacher_mean=h50_mean).item())
            sp_list.append(c_sp)

        t_ref = href_cpu.to(device=device) if href_cpu is not None else frontend(y_h50)
        fr = frozen_reader_loss(frontend, pred, t_ref, transport_matrix=M, refiner_mean=ref_mean)
        rcos = float(1.0 - fr["reader_cos"].item())
        rmse = float(fr["reader_mse"].item())
        rdr_cos_list.append(rcos)
        rdr_mse_list.append(rmse)

        b0 = block0_attention_invariance_loss(block0, fr["pred_refined"], t_ref, num_probes=32)
        bfrob = float(b0["attn_frob"].item())
        bcos = float(1.0 - b0["attn_cos"].item())
        b0_frob_list.append(bfrob)
        b0_cos_list.append(bcos)

        if per_sample:
            details.append({
                "id": s.sample_id,
                "L_src": int(x_stu_cpu.shape[0]),
                "L_tgt": int(h50_cpu.shape[0]),
                "n_vis": max(0, vs1 - vs0),
                "centered_cos": round(c_all, 4),
                "vis_cos": round(c_vis, 4) if c_vis is not None else None,
                "txt_cos": round(c_txt, 4) if c_txt is not None else None,
                "special_cos": round(c_sp, 4) if c_sp is not None else None,
                "reader_cos": round(rcos, 4),
                "block0_attn_cos": round(bcos, 4),
                "block0_attn_frob": round(bfrob, 4),
            })

    def _avg(xs: list[float]) -> float:
        return float(sum(xs) / max(1, len(xs))) if xs else 0.0

    out: dict[str, Any] = {
        f"{prefix}_centered_cos": _avg(ctr_list),
        f"{prefix}_radius_err": _avg(rad_list),
        f"{prefix}_special_centered_cos": _avg(sp_list),
        f"{prefix}_reader_centered_cos": _avg(rdr_cos_list),
        f"{prefix}_reader_rel_mse": _avg(rdr_mse_list),
        f"{prefix}_block0_attn_frob": _avg(b0_frob_list),
        f"{prefix}_block0_attn_cos": _avg(b0_cos_list),
        f"{prefix}_effective_rank": _effective_rank(torch.cat(pooled_preds, dim=0)[:2048]),
    }
    if vis_list:
        out[f"{prefix}_visual_centered_cos"] = _avg(vis_list)
    if txt_list:
        out[f"{prefix}_text_centered_cos"] = _avg(txt_list)
    if per_sample:
        out[f"{prefix}_per_sample"] = details
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-name", default="hyperstream_multidepth", choices=["hyperstream_multidepth", "collapsed_mlp"])
    ap.add_argument("--use-visual-deepstack", action="store_true")
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--teacher-base-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    ap.add_argument("--student-base-dir", type=Path, default=Path("./artifacts/student_cache"))
    ap.add_argument("--teacher-mm-dir", type=Path, default=None)
    ap.add_argument("--student-mm-dir", type=Path, default=None)
    ap.add_argument("--gold-teacher-dir", type=Path, default=Path("./artifacts/gold6_teacher"))
    ap.add_argument("--gold-student-dir", type=Path, default=Path("./artifacts/gold6_student"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--mm-oversample", type=int, default=2)
    ap.add_argument("--base-subsample", type=int, default=600, help="Random anchor subset of base text prompts per epoch (0=all)")
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    args.out_dir.mkdir(parents=True, exist_ok=True)

    h3_tok, q4_tok = load_h3_and_qwen4_tokenizers(H3_DEFAULT_TOKENIZER_DIR, QWEN4_DEFAULT_TOKENIZER_DIR)
    stats = load_teacher_stats(args.teacher_base_dir)

    frontend = MiniMaxH3Frontend.from_pretrained(H3_DEFAULT_FRONTEND_ARTIFACT, device=device, dtype=autocast_dtype).eval()
    block0 = MiniMaxH3Block0Attn.from_pretrained(H3_DEFAULT_BLOCK0_ARTIFACT, device=device, dtype=autocast_dtype).eval()
    for p in list(frontend.parameters()) + list(block0.parameters()):
        p.requires_grad_(False)

    # Load bridge from init checkpoint (`strict=False` enables adding zero-init DeepStack visual branch!)
    ckpt = torch.load(str(args.init_checkpoint), map_location="cpu", weights_only=False)
    b_kwargs = dict(ckpt.get("kwargs", {}))
    if args.bridge_name == "hyperstream_multidepth":
        b_kwargs["num_subtext_slots"] = 0  # STRICTLY ZERO SUBTEXT SLOTS FOR FAITHFUL CHECKPOINT!
        b_kwargs["use_visual_deepstack"] = bool(args.use_visual_deepstack)
    bridge = build_bridge(args.bridge_name, **b_kwargs).to(device=device)
    missing, unexpected = bridge.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"[03c] Loaded {args.bridge_name} from {args.init_checkpoint} | params={count_trainable_parameters(bridge):,} | missing={missing} | unexpected={unexpected}")

    print("[03c] Loading held-out Gold-6 multimodal eval & base eval_120...")
    gold_samples = load_multimodal_dataset(args.gold_teacher_dir, args.gold_student_dir, h3_tok, q4_tok, max_length=4096)
    eval120_samples = load_base_text_dataset(args.teacher_base_dir, args.student_base_dir, h3_tok, q4_tok, split_filter="eval")
    print(f"[03c] Loaded gold_eval_6={len(gold_samples)}, eval_120={len(eval120_samples)}")

    # Baseline / eval-only readout
    m_gold0 = evaluate_split(bridge, args.bridge_name, gold_samples, stats, frontend, block0, device, autocast_dtype, prefix="gold6", per_sample=True)
    m_e120_0 = evaluate_split(bridge, args.bridge_name, eval120_samples, stats, frontend, block0, device, autocast_dtype, prefix="eval120")
    print(
        f"[03c] BASELINE | Gold-6: blk0_cos={m_gold0['gold6_block0_attn_cos']:.4f} blk0_frob={m_gold0['gold6_block0_attn_frob']:.4f} "
        f"rdr_cos={m_gold0['gold6_reader_centered_cos']:.4f} vis_cos={m_gold0.get('gold6_visual_centered_cos', 0):.4f} "
        f"txt_cos={m_gold0.get('gold6_text_centered_cos', 0):.4f} sp_cos={m_gold0['gold6_special_centered_cos']:.4f} "
        f"| eval120: blk0_cos={m_e120_0['eval120_block0_attn_cos']:.4f} rdr_cos={m_e120_0['eval120_reader_centered_cos']:.4f}"
    )
    if args.eval_only:
        out_json = {"checkpoint": str(args.init_checkpoint), "baseline_gold6": m_gold0, "baseline_eval120": m_e120_0}
        (args.out_dir / "eval_only_metrics.json").write_text(json.dumps(out_json, indent=2) + "\n")
        for row in m_gold0["gold6_per_sample"]:
            print("  ", row)
        return

    assert args.teacher_mm_dir and args.student_mm_dir, "Training requires --teacher-mm-dir and --student-mm-dir"
    print("[03c] Loading base train_prompts & 300 net-new multimodal long-form training scripts (lazy NVMe streaming)...")
    train_base = load_base_text_dataset(args.teacher_base_dir, args.student_base_dir, h3_tok, q4_tok, split_filter="train")
    train_mm = load_multimodal_dataset(args.teacher_mm_dir, args.student_mm_dir, h3_tok, q4_tok, max_length=4096, lazy=True)
    print(f"[03c] Loaded train_base={len(train_base)}, train_mm={len(train_mm)} (lazy=True, oversample={args.mm_oversample}x)")

    h50_mean = stats["h50_mean"].to(device)
    h50_std = stats["h50_std"].to(device)
    ref_mean = stats.get("ref_mean").to(device) if "ref_mean" in stats else None

    optimizer = torch.optim.AdamW([p for p in bridge.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    base_per_ep = min(len(train_base), args.base_subsample) if args.base_subsample > 0 else len(train_base)
    epoch_size = base_per_ep + len(train_mm) * args.mm_oversample
    total_opt_steps = max(1, math.ceil(epoch_size * args.epochs / max(1, args.grad_accum)))
    warmup_steps = max(1, total_opt_steps // 12)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_score = -1e9
    history = [{"epoch": 0, "gold6": m_gold0, "eval120": m_e120_0}]

    # Group train_mm by student shard so 1-shard LRU cache gets 100% cache hit rate (zero thrash!)
    mm_by_shard: dict[str, list[MultimodalSample]] = {}
    for s in train_mm:
        sk = s.lazy_refs["student_shard_path"] if s.lazy_refs else "mem"
        mm_by_shard.setdefault(sk, []).append(s)

    for ep in range(1, args.epochs + 1):
        bridge.train()
        base_sub = random.sample(train_base, base_per_ep) if base_per_ep < len(train_base) else list(train_base)
        random.shuffle(base_sub)

        # Build shard-grouped multimodal stream interleaved cleanly with base anchor prompts
        mm_stream: list[MultimodalSample] = []
        for _ in range(args.mm_oversample):
            shard_keys = list(mm_by_shard.keys())
            random.shuffle(shard_keys)
            for sk in shard_keys:
                grp = list(mm_by_shard[sk])
                random.shuffle(grp)
                mm_stream.extend(grp)

        pool: list[MultimodalSample] = []
        bi = mi = 0
        while bi < len(base_sub) or mi < len(mm_stream):
            if mi < len(mm_stream):
                pool.append(mm_stream[mi]); mi += 1
            if bi < len(base_sub):
                pool.append(base_sub[bi]); bi += 1
        t_ep = time.perf_counter()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, s in enumerate(pool, 1):
            x_stu_cpu, h50_cpu, href_cpu, ds_cpu = _resolve_sample_tensors(s, args.bridge_name)
            y_h50 = h50_cpu.to(device=device, dtype=torch.float32)
            M = s.transport_M.to(device=device, dtype=torch.float32)
            tw = s.tgt_weights.to(device=device, dtype=torch.float32)
            sw = s.span_weights.to(device=device, dtype=torch.float32)
            S_mat, T_mat, keep_mask = s.span_mats
            smats_dev = (S_mat.to(device), T_mat.to(device), keep_mask.to(device))
            t_ref = href_cpu.to(device=device) if href_cpu is not None else frontend(y_h50)

            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                pred = _forward_bridge(bridge, args.bridge_name, x_stu_cpu, ds_cpu, s.src_vis_slice, device, autocast_dtype)
                l_tok = transport_aligned_token_loss(
                    pred, y_h50, M, teacher_mean=h50_mean, teacher_std=h50_std, token_weights=tw, sink_weight=0.5
                )
                l_sra = span_com_and_geometry_loss(
                    pred, y_h50, smats_dev, teacher_mean=h50_mean, teacher_std=h50_std, span_weights=sw
                )
                p_aln = M @ pred.float()
                l_rad = target_radius_norm_loss(p_aln[1:], y_h50[1:], relative=True) if y_h50.shape[0] > 1 else pred.new_zeros(())
                fr = frozen_reader_loss(frontend, pred, t_ref, transport_matrix=M, refiner_mean=ref_mean)
                b0 = block0_attention_invariance_loss(block0, fr["pred_refined"], t_ref, num_probes=32)
                loss = (
                    1.0 * l_tok["total"]
                    + 0.35 * l_sra["total"]
                    + 0.30 * l_rad
                    + 1.0 * (fr["reader_cos"] + 0.5 * fr["reader_mse"])
                    + 0.5 * (b0["attn_frob"] + b0["attn_cos"])
                )

            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach().item())

            if step_idx % args.grad_accum == 0 or step_idx == len(pool):
                torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % 400 == 0 or step_idx == len(pool):
                dt = time.perf_counter() - t_ep
                print(f"  [ep {ep}/{args.epochs}] {step_idx}/{len(pool)} loss={running_loss/step_idx:.4f} lr={scheduler.get_last_lr()[0]:.2e} ({dt:.1f}s)")

        m_gold = evaluate_split(bridge, args.bridge_name, gold_samples, stats, frontend, block0, device, autocast_dtype, prefix="gold6", per_sample=True)
        m_e120 = evaluate_split(bridge, args.bridge_name, eval120_samples, stats, frontend, block0, device, autocast_dtype, prefix="eval120")
        score = 0.65 * (m_gold["gold6_block0_attn_cos"] + m_gold["gold6_reader_centered_cos"] - m_gold["gold6_block0_attn_frob"]) + 0.35 * (m_e120["eval120_block0_attn_cos"] + m_e120["eval120_reader_centered_cos"] - m_e120["eval120_block0_attn_frob"])
        history.append({"epoch": ep, "train_loss": running_loss / len(pool), "score": score, "gold6": m_gold, "eval120": m_e120})
        print(
            f"[03c] EPOCH {ep} | Gold-6: blk0_cos={m_gold['gold6_block0_attn_cos']:.4f} blk0_frob={m_gold['gold6_block0_attn_frob']:.4f} "
            f"rdr_cos={m_gold['gold6_reader_centered_cos']:.4f} vis_cos={m_gold.get('gold6_visual_centered_cos', 0):.4f} "
            f"txt_cos={m_gold.get('gold6_text_centered_cos', 0):.4f} sp_cos={m_gold['gold6_special_centered_cos']:.4f} "
            f"| eval120: blk0_cos={m_e120['eval120_block0_attn_cos']:.4f} rdr_cos={m_e120['eval120_reader_centered_cos']:.4f} | score={score:.4f}"
        )

        if score > best_score:
            best_score = score
            torch.save(
                {
                    "bridge_name": args.bridge_name,
                    "kwargs": b_kwargs,
                    "state_dict": bridge.state_dict(),
                    "epoch": ep,
                    "gold6_metrics": m_gold,
                    "eval120_metrics": m_e120,
                    "checkpoint_role": "HyperBridge-AV-Faithful-Stage1-Multimodal",
                },
                args.out_dir / "bridge_best.pt",
            )
            print(f"  -> Saved NEW BEST checkpoint -> {args.out_dir / 'bridge_best.pt'}")

    (args.out_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"[03c] Training complete! Best score={best_score:.4f} -> {args.out_dir / 'bridge_best.pt'}")


if __name__ == "__main__":
    main()
