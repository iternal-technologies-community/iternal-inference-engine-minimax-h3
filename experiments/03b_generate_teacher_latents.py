#!/usr/bin/env python3
"""03b_generate_teacher_latents.py — Synthesize Clean Base-H3 Teacher Latents & Export Eval Arms.

Two subcommands:
  1. `synth-latents`:
       Loads Full-Precision BF16 Base `MiniMaxAI/MiniMax-H3` DiT ONCE (61.73 GiB, dense
       `TORCH_SDPA`, `guidance_scale=1.0`, `FASTVIDEO_FA4=0`) and synthesizes clean teacher
       `(video_latents [1,24,F,H,W], audio_latents [2,32,T_aud])` pairs for Stage 2A/2B
       (`--general-out-dir`) and Stage 3 Subtext (`--subtext-out-dir`, conditioned on
       `Qwen3-VL-32B(x*_structured)`!) — ZERO real training videos required!
       Optionally runs a live GB10 Co-Residency proof (`--benchmark-coresidency`) with
       `iie-gb10` (`18.46 GiB`, `load_lm_head=False`) simultaneously resident alongside the
       61.73 GiB BF16 Base H3 DiT and logs unified memory stats for Paper Table 7.

  2. `export-eval-arms`:
       Generates per-prompt `{id}.safetensors` (`encoder_hidden_states`) for each held-out
       evaluation arm (native `Qwen3-VL(x_raw)`, Stage-1/2/3 `HyperBridge-AV(Qwen4(x_raw))`,
       and `Qwen3-VL(x*_structured)` upper bound) plus `arms_config.json` ready for
       `06_eval_base_h3.py`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.bridges import HyperStreamJourneyBridge, build_bridge


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_meminfo_gib() -> dict[str, float]:
    info: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in (
                "MemTotal",
                "MemAvailable",
                "MemFree",
                "Cached",
                "SwapTotal",
                "SwapFree",
            ):
                info[parts[0].rstrip(":") + "_gib"] = round(int(parts[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    if torch.cuda.is_available():
        info["cuda_allocated_gib"] = round(torch.cuda.memory_allocated() / (1024.0**3), 2)
        info["cuda_reserved_gib"] = round(torch.cuda.memory_reserved() / (1024.0**3), 2)
        info["cuda_max_allocated_gib"] = round(torch.cuda.max_memory_allocated() / (1024.0**3), 2)
    return info


def _load_teacher_tensor(teacher_dir: Path, cache: dict[str, dict[str, torch.Tensor]], shard: str, key: str) -> torch.Tensor:
    if shard not in cache:
        if len(cache) >= 2:
            cache.clear()
        d: dict[str, torch.Tensor] = {}
        with safe_open(str(teacher_dir / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                d[k] = f.get_tensor(k)
        cache[shard] = d
    return cache[shard][key]


def _select_stratified(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_bucket[str(r.get("bucket") or r.get("category") or "general")].append(r)
    buckets = sorted(by_bucket.keys())
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < count and any(by_bucket[b] for b in buckets):
        b = buckets[idx % len(buckets)]
        if by_bucket[b]:
            selected.append(by_bucket[b].pop(0))
        idx += 1
    return selected


def cmd_synth_latents(args: argparse.Namespace) -> None:
    os.environ["FASTVIDEO_FA4"] = "0"
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")

    s2 = _load_module("stage2_dit_mod", SCRIPT_DIR / "04_train_stage2_dit.py")
    ev = _load_module("eval_base_h3_mod", SCRIPT_DIR / "06_eval_base_h3.py")
    from fastvideo.pipelines.basic.minimax_h3.packing import unpack_audio_tokens, unpatchify_video_tokens

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_vid_lat, lat_h, lat_w, num_aud_lat = ev.validate_h3_geometry(args.width, args.height, args.num_frames)
    num_v_rows = num_vid_lat * (lat_h // 2) * (lat_w // 2)
    num_a_rows = num_aud_lat * 2

    t_rows = [
        json.loads(l)
        for l in (args.teacher_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    s_ids = {
        json.loads(l)["id"]
        for l in (args.student_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    train_rows = [r for r in t_rows if r["id"] in s_ids and "train" in str(r.get("split", "")).lower()]
    subtext_rows = [r for r in train_rows if r.get("key_h50_structured")]
    general_pool = [r for r in train_rows if not r.get("key_h50_structured")]

    sel_general = _select_stratified(general_pool, args.num_general)
    sel_subtext = subtext_rows[: args.num_subtext]

    args.general_out_dir.mkdir(parents=True, exist_ok=True)
    args.subtext_out_dir.mkdir(parents=True, exist_ok=True)

    telemetry: dict[str, Any] = {
        "width": args.width,
        "height": args.height,
        "num_frames": args.num_frames,
        "steps": args.steps,
        "num_general": len(sel_general),
        "num_subtext": len(sel_subtext),
        "mem_before": _read_meminfo_gib(),
    }

    # Load Base H3 DiT FIRST so FastVideo's transient hf_to_custom_state_dict merge spike (~35 GiB)
    # clears cleanly via gc + empty_cache + fadvise BEFORE loading iie-gb10 (18.46 GiB) co-resident!
    t_dit = time.perf_counter()
    dit = s2._load_full_base_h3_dit(args.model_dir, device=device)
    dit.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    telemetry["dit_load_s"] = round(time.perf_counter() - t_dit, 2)
    telemetry["mem_after_dit"] = _read_meminfo_gib()
    print(f"[03b] Loaded Full-Precision BF16 Base H3 DiT in {telemetry['dit_load_s']}s | mem={telemetry['mem_after_dit']}", flush=True)

    # Live GB10 Co-Residency Proof: load iie-gb10 (18.46 GiB) ON TOP of 61.73 GiB BF16 Base H3 DiT!
    iie_eng = None
    if args.benchmark_coresidency:
        iie_py = Path("./iie-gb10/python")
        if str(iie_py) not in sys.path:
            sys.path.insert(0, str(iie_py))
        from iie_gb10 import IieEngine

        t_iie = time.perf_counter()
        iie_eng = IieEngine(max_ctx=2048, load_lm_head=False)
        telemetry["iie_load_s"] = round(time.perf_counter() - t_iie, 2)
        telemetry["mem_after_iie_coresident"] = _read_meminfo_gib()
        print(f"[03b] Co-residency: iie-gb10 loaded ON TOP of 61.73 GiB Base H3 in {telemetry['iie_load_s']}s | mem={telemetry['mem_after_iie_coresident']}", flush=True)

        # Live co-resident forward through iie-gb10 while 61.73 GiB Base H3 DiT sits on GPU!
        t_ext = time.perf_counter()
        out_live = iie_eng.extract_layers(
            text="A rain-soaked neon alley in Tokyo with footsteps splashing across puddles.",
            tap_layers=[3, 11, 19, 23, 27, 31, 35, 39],
            out_fp16=False,
            return_torch=True,
        )
        telemetry["coresident_iie_extract_ms"] = round((time.perf_counter() - t_ext) * 1000.0, 2)
        telemetry["coresident_iie_shape"] = list(out_live["hc_layers"].shape)
        telemetry["mem_coresident_peak"] = _read_meminfo_gib()
        print(f"[03b] CO-RESIDENCY VERIFIED! Live iie-gb10 extract={telemetry['coresident_iie_extract_ms']} ms | mem={telemetry['mem_coresident_peak']}", flush=True)
        # Keep iie-gb10 resident during clip #1 to prove full 50-step Base H3 denoise co-resident!
        if args.telemetry_out:
            args.telemetry_out.parent.mkdir(parents=True, exist_ok=True)
            args.telemetry_out.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")

    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    t0 = time.perf_counter()

    def _run_jobs(jobs: list[dict[str, Any]], key_field: str, out_dir: Path, label: str) -> None:
        for idx, row in enumerate(jobs):
            rid = row["id"]
            out_path = out_dir / f"{rid}.safetensors"
            if out_path.is_file() and not args.overwrite:
                continue
            enc = _load_teacher_tensor(args.teacher_dir, t_cache, row["shard"], row[key_field])
            if enc.ndim == 2:
                enc = enc.unsqueeze(0)
            g = torch.Generator(device="cpu").manual_seed(args.seed + abs(hash(rid)) % 1_000_000)
            init_v = torch.randn((num_v_rows, 24 * 1 * 2 * 2), generator=g, dtype=torch.float32)
            init_a = torch.randn((num_a_rows, 32), generator=g, dtype=torch.float32)

            t_clip = time.perf_counter()
            lat_v_rows, lat_a_rows, _ = ev._denoise_one_arm_base_h3(
                dit, enc, init_v, init_a, num_vid_lat, lat_h, lat_w, num_aud_lat, args.steps, device
            )
            v_lat = unpatchify_video_tokens(lat_v_rows, num_vid_lat, lat_h, lat_w, 24, (1, 2, 2)).contiguous().to(torch.bfloat16)
            a_lat = unpack_audio_tokens(lat_a_rows, num_aud_lat).contiguous().to(torch.bfloat16)
            save_file({"video_latents": v_lat, "audio_latents": a_lat}, str(out_path))
            dt_clip = time.perf_counter() - t_clip
            nonlocal iie_eng
            if iie_eng is not None:
                telemetry["coresident_50step_denoise_s"] = round(dt_clip, 2)
                telemetry["mem_after_coresident_50step_denoise"] = _read_meminfo_gib()
                print(f"  [CO-RESIDENT 50-STEP BASE H3 DENOISE OK!] {dt_clip:.1f}s | mem={telemetry['mem_after_coresident_50step_denoise']}", flush=True)
                iie_eng.close()
                iie_eng = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if args.telemetry_out:
                    args.telemetry_out.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
            if (idx + 1) % 4 == 0 or (idx + 1) == len(jobs) or idx == 0:
                print(f"  [{label}] {idx + 1}/{len(jobs)} ({rid}) | {dt_clip:.1f}s/clip | elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    _run_jobs(sel_general, "key_h50", args.general_out_dir, "general")
    _run_jobs(sel_subtext, "key_h50_structured", args.subtext_out_dir, "subtext_x*")

    telemetry["total_synth_s"] = round(time.perf_counter() - t0, 2)
    telemetry["mem_final"] = _read_meminfo_gib()
    if args.telemetry_out:
        args.telemetry_out.parent.mkdir(parents=True, exist_ok=True)
        args.telemetry_out.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(f"[03b] Finished latent synthesis in {telemetry['total_synth_s']}s | mem={telemetry['mem_final']}")

    del dit
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cmd_export_eval_arms(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_prompts = [json.loads(l) for l in args.eval_prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.selected_ids:
        wanted = set(args.selected_ids.split(","))
        eval_prompts = [r for r in eval_prompts if r["id"] in wanted]
    elif args.max_prompts is not None:
        # Stratified slice ensuring dialogue, subtext, cinematic, compositional, ocr all represented!
        eval_prompts = _select_stratified(eval_prompts, args.max_prompts)

    selected_prompts_path = out_dir / "selected_eval_prompts.jsonl"
    with selected_prompts_path.open("w", encoding="utf-8") as f:
        for r in eval_prompts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    t_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (args.teacher_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    s_rows = {
        r["id"]: r
        for r in (json.loads(l) for l in (args.student_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    t_cache: dict[str, dict[str, torch.Tensor]] = {}
    s_cache: dict[str, dict[str, torch.Tensor]] = {}

    arms_cfg: dict[str, dict[str, Any]] = {}

    # 1. Native Teacher Baseline: Qwen3-VL-32B(x_raw)
    d_t_raw = out_dir / "embeds_teacher_qwen3vl_raw"
    d_t_raw.mkdir(parents=True, exist_ok=True)
    for r in eval_prompts:
        rid = r["id"]
        tr = t_rows[rid]
        h50 = _load_teacher_tensor(args.teacher_dir, t_cache, tr["shard"], tr["key_h50"]).to(torch.bfloat16).contiguous()
        save_file({"encoder_hidden_states": h50}, str(d_t_raw / f"{rid}.safetensors"))
    arms_cfg["teacher_qwen3vl_raw"] = {"embeds_dir": str(d_t_raw)}

    # 2. Optional Teacher Structured Upper Bound: Qwen3-VL-32B(x*_structured)
    if args.include_teacher_structured:
        d_t_str = out_dir / "embeds_teacher_qwen3vl_structured"
        d_t_str.mkdir(parents=True, exist_ok=True)
        for r in eval_prompts:
            rid = r["id"]
            tr = t_rows[rid]
            k = tr["key_h50_structured"] if tr.get("key_h50_structured") else tr["key_h50"]
            h50 = _load_teacher_tensor(args.teacher_dir, t_cache, tr["shard"], k).to(torch.bfloat16).contiguous()
            save_file({"encoder_hidden_states": h50}, str(d_t_str / f"{rid}.safetensors"))
        arms_cfg["teacher_qwen3vl_structured"] = {"embeds_dir": str(d_t_str)}

    # 3. Helper to export any bridge checkpoint arm
    def _export_bridge_arm(arm_name: str, ckpt_path: Path, refiner_ckpt: Path | None = None, is_subtext: bool = False) -> None:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        b_kwargs = dict(ckpt.get("kwargs") or {})
        if not b_kwargs:
            # Infer kwargs cleanly from Stage 2/3 checkpoints if kwargs wasn't saved explicitly
            b_kwargs = {
                "num_layers": 8,
                "hc_count": 4,
                "stream_dim": 2048,
                "out_dim": 5120,
                "num_blocks": 4,
                "ffn_dim": 2048,
                "depth_residual_rank": 128,
                "use_token0_sink": True,
            }
            if ckpt.get("num_subtext_slots"):
                b_kwargs["num_subtext_slots"] = int(ckpt["num_subtext_slots"])
                b_kwargs["subtext_slot_dim"] = 1024
        bridge = build_bridge(ckpt.get("bridge_name", "hyperstream_journey"), **b_kwargs)
        bridge.load_state_dict(ckpt["state_dict"], strict=True)
        bridge = bridge.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()

        arm_dir = out_dir / f"embeds_{arm_name}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for r in eval_prompts:
                rid = r["id"]
                sr = s_rows[rid]
                s_hc = _load_teacher_tensor(args.student_dir, s_cache, sr["shard"], sr.get("key_hc", f"{rid}__hc"))
                x_in = s_hc.unsqueeze(0).to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
                if is_subtext and isinstance(bridge, HyperStreamJourneyBridge) and bridge.subtext_head is not None:
                    p_out, slots = bridge(x_in, return_parts=True)
                    pred = torch.cat([p_out, slots], dim=1)[0]
                else:
                    pred = bridge(x_in)[0]
                save_file({"encoder_hidden_states": pred.detach().cpu().to(torch.bfloat16).contiguous()}, str(arm_dir / f"{rid}.safetensors"))
        entry: dict[str, Any] = {"embeds_dir": str(arm_dir)}
        if refiner_ckpt is not None and refiner_ckpt.is_file():
            entry["refiner_ckpt"] = str(refiner_ckpt)
        arms_cfg[arm_name] = entry
        del bridge
        gc.collect()

    if args.collapsed_ckpt and args.collapsed_ckpt.is_file():
        _export_bridge_arm("collapsed_mlp_2048", args.collapsed_ckpt, refiner_ckpt=args.collapsed_refiner)
    if args.stage1_ckpt and args.stage1_ckpt.is_file():
        _export_bridge_arm("hyperbridge_stage1", args.stage1_ckpt)
    if args.stage2_ckpt and args.stage2_ckpt.is_file():
        _export_bridge_arm("hyperbridge_stage2", args.stage2_ckpt, refiner_ckpt=args.stage2_refiner)
    if args.stage3_ckpt and args.stage3_ckpt.is_file():
        _export_bridge_arm("hyperbridge_stage3_subtext", args.stage3_ckpt, refiner_ckpt=args.stage3_refiner, is_subtext=True)

    cfg_path = out_dir / "arms_config.json"
    cfg_path.write_text(json.dumps(arms_cfg, indent=2), encoding="utf-8")
    print(f"[03b] Exported {len(arms_cfg)} eval arms ({len(eval_prompts)} prompts) -> {cfg_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("synth-latents")
    p1.add_argument("--teacher-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    p1.add_argument("--student-dir", type=Path, default=Path("./artifacts/student_cache"))
    p1.add_argument("--model-dir", type=Path, default=Path("./models/base_h3_fl2va"))
    p1.add_argument("--general-out-dir", type=Path, default=Path("./artifacts/teacher_latents"))
    p1.add_argument("--subtext-out-dir", type=Path, default=Path("./artifacts/teacher_latents_subtext"))
    p1.add_argument("--telemetry-out", type=Path, default=Path("./outputs/coresidency_telemetry.json"))
    p1.add_argument("--num-general", type=int, default=48)
    p1.add_argument("--num-subtext", type=int, default=48)
    p1.add_argument("--width", type=int, default=512)
    p1.add_argument("--height", type=int, default=288)
    p1.add_argument("--num-frames", type=int, default=56)
    p1.add_argument("--steps", type=int, default=50)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--overwrite", action="store_true")
    p1.add_argument("--benchmark-coresidency", action="store_true")

    p2 = sub.add_parser("export-eval-arms")
    p2.add_argument("--eval-prompts", type=Path, default=Path("./data/eval_120.jsonl"))
    p2.add_argument("--teacher-dir", type=Path, default=Path("./artifacts/teacher_h3_l50"))
    p2.add_argument("--student-dir", type=Path, default=Path("./artifacts/student_cache"))
    p2.add_argument("--out-dir", type=Path, default=Path("./outputs/eval_arms_prep"))
    p2.add_argument("--collapsed-ckpt", type=Path, default=None)
    p2.add_argument("--collapsed-refiner", type=Path, default=None)
    p2.add_argument("--stage1-ckpt", type=Path, default=None)
    p2.add_argument("--stage2-ckpt", type=Path, default=None)
    p2.add_argument("--stage2-refiner", type=Path, default=None)
    p2.add_argument("--stage3-ckpt", type=Path, default=None)
    p2.add_argument("--stage3-refiner", type=Path, default=None)
    p2.add_argument("--include-teacher-structured", action="store_true", default=True)
    p2.add_argument("--max-prompts", type=int, default=16)
    p2.add_argument("--selected-ids", type=str, default=None)

    args = ap.parse_args()
    if args.cmd == "synth-latents":
        cmd_synth_latents(args)
    else:
        cmd_export_eval_arms(args)


if __name__ == "__main__":
    main()
