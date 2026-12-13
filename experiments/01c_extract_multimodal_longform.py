#!/usr/bin/env python3
"""01c_extract_multimodal_longform.py — Multimodal ViT + 4096-Token Long-Form Extractor.

Extracts matched Teacher (`Qwen3-VL-32B` L50 + ViT + DeepStack `[8,16,24]` + post-`TokenRefiner`)
and Student (`Qwen4-35B-A3B` 27L ViT + DeepStack `[8,16,24]` + `iie-gb10` 8-layer `8,192`-d HC)
features for long-form (`3,500–6,500+` char, `--max-length 4096`) multimodal director's scripts
containing `<Picture 1>` reference stills and optional `<Audio 1>` dialogue markers.

Memory-safe 3-phase execution on GB10 (peak unified RAM <= 49 GiB; never co-loads Qwen3-VL & iie-gb10):
  Phase 1: Load `Qwen3-VL-32B` (50L + ViT, 47.98 GiB via direct meta->bf16->CUDA + POSIX_FADV_DONTNEED)
           -> extract Teacher L50 `[L_tgt, 5120]` BF16 -> unload completely.
  Phase 2: Load standalone `MiniMaxH3Frontend` (`TokenRefiner`, 1.49 GiB)
           -> extract exact post-`TokenRefiner` `[L_tgt, 5376]` BF16 -> unload completely.
  Phase 3: Load `Qwen4VisionEncoder` (0.83 GiB BF16) + `iie-gb10` (`18.46 GiB`, `max_ctx=4096`,
           `load_lm_head=False`) -> splice ViT `[N_vis, 2048]` into `custom_embeds`
           -> extract Student `[L_src, 8, 8192]` HC, `[L_src, 8, 2048]` collapsed, `[L_src, 2048]` final,
           and `[N_vis, 3, 1152]` ViT DeepStack `[8, 16, 24]` features!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

IIE_PY_DIR = Path("./iie-gb10/python")
if str(IIE_PY_DIR) not in sys.path:
    sys.path.insert(0, str(IIE_PY_DIR))

from lib.h3_frontend import (
    H3_DEFAULT_FRONTEND_ARTIFACT,
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3Frontend,
)
from lib.qwen4_vit import (
    H3_DEFAULT_PROCESSOR_DIR,
    QWEN4_DEFAULT_MODEL_DIR,
    Qwen4VisionEncoder,
    build_multimodal_tokens,
    load_h3_image_processor,
    prepare_multimodal_image,
)

HERO_TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]


def _fadvise_dontneed(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _load_records(jsonl_paths: list[Path], default_res: tuple[int, int], alternate_multiscale: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for jp in jsonl_paths:
        split_name = jp.stem
        for idx, line in enumerate(jp.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = str(row.get("id") or f"{split_name}_{idx:05d}")
            prompt = str(row.get("prompt") or row.get("prompt_raw") or "")
            still = row.get("still_gb10_path") or row.get("still_path") or row.get("still_local_path")
            has_audio = bool(row.get("has_audio_ref", False) or row.get("has_dialogue", False) or "<Audio 1>" in prompt)
            if alternate_multiscale:
                # 50% 1280x720 (920 vis toks) + 50% 896x512 (448 vis toks) for multi-scale visual invariance
                res = (1280, 720) if (len(records) % 2 == 0) else (896, 512)
            else:
                res = default_res
            records.append({
                "id": rid,
                "split": str(row.get("split") or split_name),
                "genre": str(row.get("genre") or row.get("world") or "cinematic"),
                "prompt": prompt,
                "still_path": str(still) if still else None,
                "has_audio": has_audio,
                "conditioning_mode": str(row.get("conditioning_mode") or "Ref2VA"),
                "picture_1_temporal_role": str(row.get("picture_1_temporal_role") or ""),
                "img_w": int(row.get("img_w", res[0])),
                "img_h": int(row.get("img_h", res[1])),
            })
    return records


def load_h3_qwen3_vl_50l(model_dir: Path, device: torch.device) -> tuple[Any, Any]:
    """Load MiniMax-H3 Qwen3-VL-32B (50 layers + 27L ViT + DeepStack) directly into BF16 CUDA (47.98 GiB)."""
    from fastvideo.configs.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConfig
    from fastvideo.distributed import maybe_init_distributed_environment_and_model_parallel
    from fastvideo.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConditioner
    from transformers import AutoTokenizer

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    maybe_init_distributed_environment_and_model_parallel(1, 1)
    te_dir = model_dir / "text_encoder"
    tok_dir = model_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

    cfg = MiniMaxH3Qwen3VLConfig()
    t0 = time.perf_counter()
    with torch.device("meta"):
        model = MiniMaxH3Qwen3VLConditioner(cfg)
    model = model.to(dtype=torch.bfloat16)
    model = model.to_empty(device=device)

    # Rebuild non-persistent FP32 rotary inv_freq buffers on CPU->device (exact FastVideo ULP parity!)
    lm = model.language_model
    head_dim = cfg.arch_config.head_dim
    rope_theta = cfg.arch_config.rope_theta
    lm_inv = (1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim))).to(device=device)
    lm.rotary_emb._buffers["inv_freq"] = lm_inv

    vis_head_dim = cfg.arch_config.vision_hidden_size // cfg.arch_config.vision_num_heads
    vis_dim = vis_head_dim // 2
    vis_inv = (1.0 / (10000.0 ** (torch.arange(0, vis_dim, 2, dtype=torch.float32, device="cpu") / vis_dim))).to(device=device)
    model.visual.rotary_pos_emb._buffers["inv_freq"] = vis_inv

    index_path = te_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard_name in weight_map.items():
        if k == "lm_head.weight":
            continue
        norm_k = k[6:] if k.startswith("model.") else k
        if model._is_omitted_checkpoint_key(norm_k):
            continue
        shard_to_keys.setdefault(shard_name, []).append(k)

    loaded = 0
    for shard_name, keys in sorted(shard_to_keys.items()):
        sp = te_dir / shard_name
        with safe_open(str(sp), framework="pt", device=str(device)) as f:
            loaded += len(model.load_weights((k, f.get_tensor(k)) for k in keys))
        torch.cuda.empty_cache()
        _fadvise_dontneed(sp.resolve())

    model.eval()
    alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
    print(f"[01c] Loaded Qwen3-VL-32B (50L + ViT + DeepStack): {loaded} tensors in {time.perf_counter()-t0:.1f}s ({alloc_gb:.2f} GiB)")
    return model, tokenizer


@torch.no_grad()
def phase1_extract_teacher(
    records: list[dict[str, Any]],
    model_dir: Path,
    teacher_out_dir: Path,
    max_length: int,
    shard_size: int,
) -> list[dict[str, Any]]:
    teacher_out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    img_proc = load_h3_image_processor(model_dir / "processor")
    merge_area = int(img_proc.merge_size) ** 2
    model, h3_tok = load_h3_qwen3_vl_50l(model_dir, device)

    manifest_rows: list[dict[str, Any]] = []
    shard_idx = 0
    shard_tensors: dict[str, torch.Tensor] = {}
    in_shard = 0
    t0 = time.perf_counter()
    tot_toks = 0

    def flush():
        nonlocal shard_idx, shard_tensors, in_shard
        if not shard_tensors:
            return
        rel = f"teacher_mm_shard_{shard_idx:04d}.safetensors"
        save_file(shard_tensors, str(teacher_out_dir / rel))
        shard_tensors = {}
        in_shard = 0
        shard_idx += 1

    try:
        for i, rec in enumerate(records):
            rid = rec["id"]
            pixel_values = None
            image_grid_thw = None
            num_vis = 0
            if rec["still_path"]:
                img = prepare_multimodal_image(rec["still_path"], rec["img_w"], rec["img_h"])
                vis = img_proc(images=[img], return_tensors="pt")
                pixel_values = vis["pixel_values"].to(device=device, dtype=torch.bfloat16)
                image_grid_thw = vis["image_grid_thw"].to(device=device)
                num_vis = int(image_grid_thw[0].prod().item()) // merge_area

            tok_info = build_multimodal_tokens(
                rec["prompt"],
                num_vis,
                has_audio=rec["has_audio"],
                h3_tokenizer=h3_tok,
                q4_encode_fn=lambda s: [],  # dummy during Phase 1
                max_length=max_length,
            )
            input_ids = torch.tensor(tok_info["h3_ids"], dtype=torch.long, device=device)
            h_l50 = model(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            ).detach().to(device="cpu", dtype=torch.bfloat16).contiguous()  # [L_tgt, 5120]

            L_tgt = int(h_l50.shape[0])
            tot_toks += L_tgt
            rel = f"teacher_mm_shard_{shard_idx:04d}.safetensors"
            key_l50 = f"{rid}__l50"
            shard_tensors[key_l50] = h_l50
            in_shard += 1

            manifest_rows.append({
                **rec,
                "num_vis_tokens": num_vis,
                "h3_num_tokens": L_tgt,
                "h3_vis_slice": list(tok_info["h3_vis_slice"]),
                "h3_prefix_len": tok_info["h3_prefix_len"],
                "teacher_shard": rel,
                "key_l50": key_l50,
            })

            if in_shard >= shard_size:
                flush()
            if (i + 1) % 25 == 0 or (i + 1) == len(records):
                dt = time.perf_counter() - t0
                print(f"  [Phase 1 Teacher] {i+1}/{len(records)} | {tot_toks} toks ({tot_toks/dt:.1f} tok/s) | last L={L_tgt} (vis={num_vis})")
        flush()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    return manifest_rows


@torch.no_grad()
def phase2_extract_post_refiner(
    manifest_rows: list[dict[str, Any]],
    teacher_out_dir: Path,
    frontend_path: Path,
) -> list[dict[str, Any]]:
    device = torch.device("cuda")
    frontend = MiniMaxH3Frontend.from_pretrained(str(frontend_path), device=device, dtype=torch.bfloat16)
    frontend.eval()
    print(f"[01c] Phase 2: Computing exact post-TokenRefiner targets for {len(manifest_rows)} multimodal prompts...")
    t0 = time.perf_counter()

    # Group by teacher_shard so each shard is loaded once
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for row in manifest_rows:
        by_shard.setdefault(row["teacher_shard"], []).append(row)

    for s_idx, (shard_rel, rows) in enumerate(sorted(by_shard.items())):
        raw = load_file(str(teacher_out_dir / shard_rel))
        ref_out: dict[str, torch.Tensor] = {}
        for row in rows:
            h_l50 = raw[row["key_l50"]].to(device=device, dtype=torch.bfloat16)  # [L, 5120]
            h_ref = frontend(h_l50).detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            ref_key = f"{row['id']}__ref"
            ref_out[ref_key] = h_ref
            row["refiner_shard"] = shard_rel.replace("teacher_mm_shard_", "teacher_mm_ref_shard_")
            row["key_ref"] = ref_key
        save_file(ref_out, str(teacher_out_dir / rows[0]["refiner_shard"]))
        if (s_idx + 1) % 4 == 0 or (s_idx + 1) == len(by_shard):
            print(f"  [Phase 2 Refiner] shard {s_idx+1}/{len(by_shard)} ({time.perf_counter()-t0:.1f}s)")

    del frontend
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return manifest_rows


@torch.no_grad()
def phase3_extract_student(
    manifest_rows: list[dict[str, Any]],
    model_dir: Path,
    qwen4_dir: Path,
    student_out_dir: Path,
    max_length: int,
    shard_size: int,
) -> list[dict[str, Any]]:
    from iie_gb10 import (
        DEFAULT_ENGRAM_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_TOKENIZER_PATH,
        IieEngine,
    )
    from lib.token_alignment import QWEN4_DEFAULT_TOKENIZER_DIR, load_h3_and_qwen4_tokenizers

    student_out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    img_proc = load_h3_image_processor(model_dir / "processor")
    merge_area = int(img_proc.merge_size) ** 2
    h3_tok, q4_tok = load_h3_and_qwen4_tokenizers(model_dir / "tokenizer", QWEN4_DEFAULT_TOKENIZER_DIR)

    t0 = time.perf_counter()
    vit = Qwen4VisionEncoder.from_pretrained(qwen4_dir, device=device, dtype=torch.bfloat16)
    print(f"[01c] Loaded Qwen4 27L ViT (333/333 strict BF16) in {time.perf_counter()-t0:.2f}s ({torch.cuda.memory_allocated()/1024**3:.2f} GiB)")

    t1 = time.perf_counter()
    eng = IieEngine(
        model_path=DEFAULT_MODEL_PATH,
        engram_path=DEFAULT_ENGRAM_PATH,
        tokenizer_path=DEFAULT_TOKENIZER_PATH,
        max_ctx=max_length,
        load_lm_head=False,
    )
    print(f"[01c] Loaded iie-gb10 (max_ctx={max_length}, load_lm_head=False) in {time.perf_counter()-t1:.2f}s | {eng.hardware_info}")

    shard_idx = 0
    shard_tensors: dict[str, torch.Tensor] = {}
    in_shard = 0
    t_run = time.perf_counter()
    tot_toks = 0

    def flush():
        nonlocal shard_idx, shard_tensors, in_shard
        if not shard_tensors:
            return
        rel = f"student_mm_shard_{shard_idx:04d}.safetensors"
        save_file(shard_tensors, str(student_out_dir / rel))
        shard_tensors = {}
        in_shard = 0
        shard_idx += 1

    try:
        for i, row in enumerate(manifest_rows):
            rid = row["id"]
            vis_embeds_f32 = None
            deepstack_bf16 = None
            num_vis = 0
            if row["still_path"]:
                img = prepare_multimodal_image(row["still_path"], row["img_w"], row["img_h"])
                vis = img_proc(images=[img], return_tensors="pt")
                pv = vis["pixel_values"].to(device=device, dtype=torch.bfloat16)
                grid = vis["image_grid_thw"].to(device=device)
                num_vis = int(grid[0].prod().item()) // merge_area
                assert num_vis == row["num_vis_tokens"], f"ViT token count mismatch on {rid}: {num_vis} vs {row['num_vis_tokens']}"
                v_emb, ds = vit(pv, grid)
                vis_embeds_f32 = v_emb.detach().cpu().float().numpy()  # [N_vis, 2048]
                deepstack_bf16 = ds.detach().cpu().to(torch.bfloat16).contiguous()  # [N_vis, 3, 1152]

            tok_info = build_multimodal_tokens(
                row["prompt"],
                num_vis,
                has_audio=row["has_audio"],
                h3_tokenizer=h3_tok,
                q4_encode_fn=lambda s: q4_tok(s, add_special_tokens=False)["input_ids"],
                max_length=max_length,
            )
            q4_ids = tok_info["q4_ids"]
            q4_vis_s0, q4_vis_s1 = tok_info["q4_vis_slice"]

            custom_embeds = None
            if vis_embeds_f32 is not None:
                # Look up exact Qwen4 text token embeddings and splice ViT embeddings at <|image_pad|>
                custom_embeds = eng.embed_tokens(q4_ids, return_torch=False)  # [L_src, 2048] fp32
                custom_embeds[q4_vis_s0:q4_vis_s1, :] = vis_embeds_f32

            res = eng.extract_layers(
                tokens=q4_ids,
                custom_embeds=custom_embeds,
                tap_layers=HERO_TAP_LAYERS,
                out_fp16=False,
                return_torch=True,
            )
            hc = res["hc_layers"].transpose(0, 1).contiguous().to(torch.bfloat16)  # [L_src, 8, 8192]
            col = hc.float().view(hc.shape[0], hc.shape[1], 4, 2048).mean(dim=2).to(torch.bfloat16).contiguous()
            fin = res["final_hidden"].to(torch.bfloat16).contiguous()

            L_src = int(hc.shape[0])
            tot_toks += L_src
            rel = f"student_mm_shard_{shard_idx:04d}.safetensors"
            key_hc = f"{rid}__hc"
            key_col = f"{rid}__col"
            key_fin = f"{rid}__fin"
            key_ds = f"{rid}__ds"
            shard_tensors[key_hc] = hc
            shard_tensors[key_col] = col
            shard_tensors[key_fin] = fin
            if deepstack_bf16 is not None:
                shard_tensors[key_ds] = deepstack_bf16
            in_shard += 1

            row["q4_num_tokens"] = L_src
            row["q4_vis_slice"] = [q4_vis_s0, q4_vis_s1]
            row["q4_prefix_len"] = tok_info["q4_prefix_len"]
            row["student_shard"] = rel
            row["key_hc"] = key_hc
            row["key_collapsed"] = key_col
            row["key_final"] = key_fin
            row["key_deepstack"] = key_ds if deepstack_bf16 is not None else None
            row["tap_layers"] = HERO_TAP_LAYERS

            if in_shard >= shard_size:
                flush()
            if (i + 1) % 25 == 0 or (i + 1) == len(manifest_rows):
                dt = time.perf_counter() - t_run
                print(f"  [Phase 3 Student] {i+1}/{len(manifest_rows)} | {tot_toks} toks ({tot_toks/dt:.1f} tok/s) | last L={L_src} (vis={num_vis})")
        flush()
    finally:
        eng.close()
        del vit
        gc.collect()
        torch.cuda.empty_cache()

    return manifest_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--teacher-out", type=Path, required=True)
    ap.add_argument("--student-out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--qwen4-dir", type=Path, default=Path(QWEN4_DEFAULT_MODEL_DIR))
    ap.add_argument("--frontend-path", type=Path, default=Path(H3_DEFAULT_FRONTEND_ARTIFACT))
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--img-width", type=int, default=1280)
    ap.add_argument("--img-height", type=int, default=720)
    ap.add_argument("--alternate-multiscale", action="store_true", help="Alternate 1280x720 and 896x512 across training records")
    ap.add_argument("--shard-size", type=int, default=16)
    ap.add_argument("--skip-teacher", action="store_true")
    args = ap.parse_args()

    records = _load_records(args.jsonl, (args.img_width, args.img_height), args.alternate_multiscale)
    print(f"[01c] Loaded {len(records)} multimodal long-form records (max_length={args.max_length})")

    t_all = time.perf_counter()
    manifest_path = args.student_out / "manifest_multimodal.jsonl"
    if args.skip_teacher and (args.teacher_out / "manifest_teacher_mm.jsonl").exists():
        manifest_rows = [json.loads(l) for l in (args.teacher_out / "manifest_teacher_mm.jsonl").read_text().splitlines() if l.strip()]
    else:
        manifest_rows = phase1_extract_teacher(records, args.model_dir, args.teacher_out, args.max_length, args.shard_size)
        manifest_rows = phase2_extract_post_refiner(manifest_rows, args.teacher_out, args.frontend_path)
        with (args.teacher_out / "manifest_teacher_mm.jsonl").open("w", encoding="utf-8") as f:
            for r in manifest_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_rows = phase3_extract_student(manifest_rows, args.model_dir, args.qwen4_dir, args.student_out, args.max_length, args.shard_size)
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[01c] ALL 3 PHASES COMPLETE in {time.perf_counter()-t_all:.1f}s -> {manifest_path}")


if __name__ == "__main__":
    main()
