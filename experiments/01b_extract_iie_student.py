#!/usr/bin/env python3
"""
01b_extract_iie_student.py — Bare-Metal `iie-gb10` Student Feature Extractor for HyperBridge-AV.

Uses `libiie_gb10.so` (`load_lm_head=False`, ~18.3 GiB unified memory, 0-RAM NVMe 20B FP8 Engram!) to:
  1. Extract ALL 40 layers (`0..39`) non-BOS mean-pooled `8,192`-d 4-stream HC AND `2,048`-d
     stream-mean collapsed trajectories on `probe_256.jsonl` -> `probe_256_traj.safetensors`
     (exact schema consumed by `02_geometry_probe.py` for Paper Fig. 2 & Kill-Gate #0!).
  2. Extract the 8 post-`full_attention` layers `[3, 11, 19, 23, 27, 31, 35, 39]` full token
     sequences `[L_src, 8, 8192]` BF16 + collapsed `[L_src, 8, 2048]` BF16 + final `[L_src, 2048]`
     across `train_prompts.jsonl` and `eval_120.jsonl` -> sharded `.safetensors` + `manifest.jsonl`
     (exact schema consumed by `03_train_stage1_bridge.py`, `04_train_stage2_dit.py`, `05_train_stage3_subtext.py`!).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

IIE_PY_DIR = Path("./iie-gb10/python")
if str(IIE_PY_DIR) not in sys.path:
    sys.path.insert(0, str(IIE_PY_DIR))

from iie_gb10 import (
    DEFAULT_ENGRAM_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_TOKENIZER_PATH,
    IieEngine,
)

HERO_TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]
ALL_40_LAYERS = list(range(40))


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _prompt_text(row: dict) -> str:
    return row.get("prompt_raw") or row.get("prompt") or row.get("text") or ""


def extract_probe_trajectories(eng: IieEngine, probe_path: Path, out_dir: Path) -> None:
    rows = _load_jsonl(probe_path)
    n = len(rows)
    print(f"[01b] Extracting ALL 40 layers (8192d HC + 2048d collapsed) on {n} probe prompts...")
    t0 = time.perf_counter()

    hc_means = {l: [] for l in ALL_40_LAYERS}
    col_means = {l: [] for l in ALL_40_LAYERS}
    final_means = []
    tot_toks = 0

    for idx, row in enumerate(rows):
        text = _prompt_text(row)
        res = eng.extract_layers(text=text, tap_layers=ALL_40_LAYERS, out_fp16=False, return_torch=True)
        hc = res["hc_layers"]  # [40, T, 8192] fp32
        fin = res["final_hidden"]  # [T, 2048] fp32
        T = int(hc.shape[1])
        tot_toks += T
        # Non-BOS mean pooling (skip position 0 when T > 1 per Anthonio et al., arXiv:2610.33495)
        sl = slice(1, T) if T > 1 else slice(0, T)
        for li, lid in enumerate(ALL_40_LAYERS):
            h_l = hc[li, sl, :]  # [T', 8192]
            hc_means[lid].append(h_l.mean(dim=0))
            col_l = h_l.view(-1, 4, 2048).mean(dim=1)  # [T', 2048]
            col_means[lid].append(col_l.mean(dim=0))
        final_means.append(fin[sl, :].mean(dim=0))
        if (idx + 1) % 32 == 0 or (idx + 1) == n:
            dt = time.perf_counter() - t0
            print(f"  [probe] {idx + 1}/{n} ({tot_toks} toks, {tot_toks/dt:.1f} tok/s)")

    tensors: dict[str, torch.Tensor] = {}
    for lid in ALL_40_LAYERS:
        tensors[f"L{lid}_hc_mean"] = torch.stack(hc_means[lid], dim=0).to(torch.float32)
        tensors[f"L{lid}_collapsed_mean"] = torch.stack(col_means[lid], dim=0).to(torch.float32)
    tensors["final_2048_mean"] = torch.stack(final_means, dim=0).to(torch.float32)

    out_path = out_dir / "probe_256_traj.safetensors"
    save_file(tensors, str(out_path))
    dt = time.perf_counter() - t0
    print(f"[01b] Saved {out_path} ({len(tensors)} tensors, {dt:.1f}s, {tot_toks/dt:.1f} tok/s)")


def extract_split_features(
    eng: IieEngine,
    splits: list[tuple[str, Path]],
    out_dir: Path,
    tap_layers: list[int],
    shard_size: int = 128,
) -> None:
    manifest_rows = []
    shard_idx = 0
    shard_tensors: dict[str, torch.Tensor] = {}
    in_shard = 0
    tot_toks = 0
    t0 = time.perf_counter()

    def flush_shard():
        nonlocal shard_idx, shard_tensors, in_shard
        if not shard_tensors:
            return
        rel = f"student_shard_{shard_idx:04d}.safetensors"
        save_file(shard_tensors, str(out_dir / rel))
        shard_tensors = {}
        in_shard = 0
        shard_idx += 1

    for split_name, jsonl_path in splits:
        if not jsonl_path.exists():
            print(f"[01b] Skipping missing split: {jsonl_path}")
            continue
        rows = _load_jsonl(jsonl_path)
        print(f"[01b] Extracting split={split_name} ({len(rows)} prompts, layers={tap_layers})...")
        for idx, row in enumerate(rows):
            rid = row["id"]
            text = _prompt_text(row)
            res = eng.extract_layers(text=text, tap_layers=tap_layers, out_fp16=False, return_torch=True)
            # res["hc_layers"] is [N_L, T, 8192] -> transpose to [T, N_L, 8192] BF16 for 03_train_stage1_bridge.py
            hc = res["hc_layers"].transpose(0, 1).contiguous().to(torch.bfloat16)
            col = hc.float().view(hc.shape[0], hc.shape[1], 4, 2048).mean(dim=2).to(torch.bfloat16).contiguous()
            fin = res["final_hidden"].to(torch.bfloat16).contiguous()
            T = int(hc.shape[0])
            tot_toks += T

            rel = f"student_shard_{shard_idx:04d}.safetensors"
            key_hc = f"{rid}__hc"
            key_col = f"{rid}__col"
            key_fin = f"{rid}__fin"
            shard_tensors[key_hc] = hc
            shard_tensors[key_col] = col
            shard_tensors[key_fin] = fin
            in_shard += 1

            manifest_rows.append({
                "id": rid,
                "split": split_name,
                "bucket": row.get("bucket", ""),
                "language": row.get("language", ""),
                "num_tokens": T,
                "tap_layers": tap_layers,
                "shard": rel,
                "key_hc": key_hc,
                "key_collapsed": key_col,
                "key_final": key_fin,
                "prompt_raw": text,
            })

            if in_shard >= shard_size:
                flush_shard()
            if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                dt = time.perf_counter() - t0
                print(f"  [{split_name}] {idx + 1}/{len(rows)} ({tot_toks} toks, {tot_toks/dt:.1f} tok/s)")

    flush_shard()
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = time.perf_counter() - t0
    print(f"[01b] Done! Wrote {len(manifest_rows)} records across {shard_idx} shards to {out_dir} in {dt:.1f}s ({tot_toks/dt:.1f} tok/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("./data"))
    ap.add_argument("--out-dir", type=Path, default=Path("./artifacts/student_cache"))
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--engram-path", default=DEFAULT_ENGRAM_PATH)
    ap.add_argument("--tok-path", default=DEFAULT_TOKENIZER_PATH)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--shard-size", type=int, default=128)
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--skip-splits", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    eng = IieEngine(
        model_path=args.model_path,
        engram_path=args.engram_path,
        tokenizer_path=args.tok_path,
        max_ctx=args.max_ctx,
        load_lm_head=False,
    )
    print(f"[01b] Loaded iie-gb10 conditioner (load_lm_head=False) in {time.perf_counter() - t0:.2f}s | {eng.hardware_info}")
    try:
        if not args.skip_probe and (args.data_dir / "probe_256.jsonl").exists():
            extract_probe_trajectories(eng, args.data_dir / "probe_256.jsonl", args.out_dir)
        if not args.skip_splits:
            extract_split_features(
                eng,
                splits=[
                    ("train", args.data_dir / "train_prompts.jsonl"),
                    ("eval", args.data_dir / "eval_120.jsonl"),
                ],
                out_dir=args.out_dir,
                tap_layers=HERO_TAP_LAYERS,
                shard_size=args.shard_size,
            )
    finally:
        eng.close()


if __name__ == "__main__":
    main()
