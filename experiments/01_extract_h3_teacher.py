#!/usr/bin/env python3
"""01_extract_h3_teacher.py — Single-Load Qwen3-VL-32B (Layer 50) Teacher Feature Extractor.

Extracts all ground-truth MiniMax-H3 teacher targets in ONE single `Qwen3-VL-32B` load
(50 layers, 47.97 GiB BF16 via FastVideo's `MiniMaxH3Qwen3VLConditioner`, NO final RMSNorm,
verbatim `add_special_tokens=False`, max `text_len=1024`, preserving all 7 H3 special tokens
`<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_start|>`, `<|lyrics_end|>`, `<|caption_start|>`,
`<|caption_end|>` IDs 151669..151675):

  (a) Multi-layer diagnostic trajectories (`L in {8, 16, 24, 32, 40, 46, 50}`) on the first
      `--num-traj-prompts 256` prompts for Paper Fig. 2 geometry probes.
  (b) Full Layer-50 hidden states `[L_tgt, 5120]` (BF16) for all `train_prompts.jsonl` and
      `eval_120.jsonl` prompts — extracting BOTH `prompt_raw` AND `prompt_structured` for
      the Stage-3 Subtext subset!
  (c) Exact post-`TokenRefiner` targets `[L_tgt, 5376]` (BF16) computed via standalone
      `MiniMaxH3Frontend` (1.487 GiB) after unloading Qwen3-VL (keeps peak RAM <= 49 GiB!).
  (d) Exact global teacher statistics (`teacher_stats.safetensors` + `teacher_stats.json`):
      - Non-Token-0 empirical mean `mu_T` (`[5120]`), per-channel std `sigma_T` (`[5120]`)
      - Post-TokenRefiner mean `mu_ref` (`[5376]`) & std `sigma_ref` (`[5376]`)
      - Exact Token-0 Attention Sink vector `s_0` (`[5120]`, norm ~ 16,527 vs ~291, cosine consistency)
      - Exact per-special-token (`151669..151675`) mean vectors, norms, and counts!

Supports `--synthetic` mode (<200 MiB RAM, zero model weights loaded) for unit/smoke testing.
NOTE: On GB10, full extraction (`47.97 GiB`) requires pausing `qwen4-35b-a3b.service` during
the maintenance window; do NOT invoke full extraction while `qwen4-35b-a3b.service` is live!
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

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lib.h3_frontend import (
    H3_DEFAULT_FRONTEND_ARTIFACT,
    H3_DEFAULT_MODEL_DIR,
    MiniMaxH3Frontend,
    MiniMaxH3FrontendConfig,
)
from lib.token_alignment import H3_SPECIAL_TOKEN_ID_MAP, H3_SPECIAL_TOKEN_IDS

DEFAULT_TRAJ_LAYERS: tuple[int, ...] = (8, 16, 24, 32, 40, 46, 50)


class OnlineVectorStats:
    """Numerically stable float64 Welford/sum-of-squares accumulator for `[D]` vectors."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.count = 0
        self.sum_x = torch.zeros(self.dim, dtype=torch.float64)
        self.sum_x2 = torch.zeros(self.dim, dtype=torch.float64)
        self.sum_norm = 0.0

    def update(self, x: torch.Tensor) -> None:
        """Update with tensor `[N, D]`."""
        if x.numel() == 0:
            return
        xf = x.detach().to(device="cpu", dtype=torch.float64).reshape(-1, self.dim)
        self.count += int(xf.shape[0])
        self.sum_x += xf.sum(dim=0)
        self.sum_x2 += (xf * xf).sum(dim=0)
        self.sum_norm += float(xf.norm(dim=-1).sum().item())

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.count == 0:
            return (
                torch.zeros(self.dim, dtype=torch.float32),
                torch.ones(self.dim, dtype=torch.float32),
                0.0,
            )
        mean = self.sum_x / self.count
        var = (self.sum_x2 / self.count - mean * mean).clamp_min(1e-10)
        std = torch.sqrt(var)
        mean_norm = self.sum_norm / self.count
        return mean.to(torch.float32), std.to(torch.float32), float(mean_norm)


def load_prompt_records(jsonl_paths: list[Path]) -> list[dict[str, Any]]:
    """Load prompt JSONL files with flexible schema handling (`prompt`, `prompt_raw`, `prompt_structured`)."""
    records: list[dict[str, Any]] = []
    for path in jsonl_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Prompt JSONL not found: {path}")
        split_name = path.stem
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rec_id = str(row.get("id") or f"{split_name}_{idx:06d}")
                raw = row.get("prompt_raw") or row.get("prompt") or row.get("text") or ""
                structured = row.get("prompt_structured") or row.get("prompt_rewritten") or None
                if structured is not None and str(structured).strip() == str(raw).strip():
                    structured = None
                records.append(
                    {
                        "id": rec_id,
                        "split": str(row.get("split") or split_name),
                        "category": str(row.get("category") or row.get("bucket") or "general"),
                        "language": str(row.get("language") or "en"),
                        "prompt_raw": str(raw),
                        "prompt_structured": str(structured) if structured else None,
                    }
                )
    return records


def _init_fastvideo_single_rank() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29541")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    from fastvideo.distributed import maybe_init_distributed_environment_and_model_parallel

    maybe_init_distributed_environment_and_model_parallel(1, 1)


def _load_qwen3vl_teacher(model_dir: Path, device: torch.device) -> tuple[Any, Any]:
    """Load FastVideo's native 50-layer MiniMaxH3Qwen3VLConditioner directly onto CUDA in BF16.

    Bypasses FastVideo `PipelineComponentLoader` (which triggers FastVideo Issue #1709:
    ~97–114 GiB duplicate CPU+CUDA allocation & swap thrash on GB10 unified memory!).
    Direct `torch.device(cuda)` BF16 init + shard-by-shard `safe_open` streaming uses
    strictly ~48–52 GiB peak unified memory and loads in ~25 seconds!
    """
    from transformers import AutoTokenizer

    from fastvideo.configs.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConfig
    from fastvideo.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConditioner

    _init_fastvideo_single_rank()
    te_dir = model_dir / "text_encoder"
    t_load0 = time.time()
    print(f"[01_extract_h3_teacher] Direct GPU-streaming load (bypassing FastVideo #1709) from {te_dir}...")

    te_config = MiniMaxH3Qwen3VLConfig()
    # CRITICAL FIX for FastVideo #1709: ColumnParallelLinear/RowParallelLinear inside
    # MiniMaxH3Qwen3VLConditioner ignore torch.set_default_dtype(bfloat16) and default to
    # params_dtype=float32 (allocating 95.94 GiB instead of 47.97 GiB!).
    # Build on `meta`, cast ALL parameters to bfloat16 BEFORE materializing on CUDA,
    # then rebuild non-persistent FP32 rotary buffers and stream shards with POSIX_FADV_DONTNEED!
    with torch.device("meta"):
        conditioner = MiniMaxH3Qwen3VLConditioner(te_config)
    conditioner.to(dtype=torch.bfloat16)
    conditioner.to_empty(device=device)

    # Rebuild non-persistent rotary inv_freq buffer (to_empty leaves meta buffers uninitialized!)
    lm = conditioner.language_model
    head_dim = te_config.arch_config.head_dim
    rope_theta = te_config.arch_config.rope_theta
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    if hasattr(lm, "rotary_emb") and hasattr(lm.rotary_emb, "inv_freq"):
        lm.rotary_emb._buffers["inv_freq"] = inv_freq

    # Verify BF16 parameter footprint BEFORE loading a single shard (~47.97 GiB exact!)
    param_bytes = sum(p.numel() * p.element_size() for p in conditioner.parameters())
    print(
        f"[01_extract_h3_teacher] Materialized BF16 skeleton on {device}: "
        f"{param_bytes / (1024**3):.2f} GiB ({sum(p.numel() for p in conditioner.parameters()) / 1e9:.3f}B params)"
    )

    # Stream ONLY the shards containing built parameters (layers[0..49] + embed_tokens + visual)
    index_path = te_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard_name in weight_map.items():
        if k == "lm_head.weight":
            continue
        norm_k = k[6:] if k.startswith("model.") else k
        if conditioner._is_omitted_checkpoint_key(norm_k):
            continue
        shard_to_keys.setdefault(shard_name, []).append(k)

    loaded_total = 0
    shard_list = sorted(shard_to_keys.items())
    for s_idx, (shard_name, keys) in enumerate(shard_list, start=1):
        shard_path = te_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device=str(device)) as f:
            def _iter_shard():
                for key in keys:
                    yield key, f.get_tensor(key)
            loaded = conditioner.load_weights(_iter_shard())
            loaded_total += len(loaded)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        # Drop OS page cache immediately so unified memory doesn't accumulate +48 GiB buff/cache!
        try:
            fd = os.open(str(shard_path.resolve()), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except Exception:
            pass
        gc.collect()
        print(f"  [load] shard {s_idx}/{len(shard_list)} ({shard_name}): +{len(keys)} tensors ({time.time() - t_load0:.1f}s)")

    conditioner.eval()
    mem_gb = torch.cuda.memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    print(f"[01_extract_h3_teacher] Loaded {loaded_total} tensors in {time.time() - t_load0:.1f}s | GPU alloc={mem_gb:.2f} GiB")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
    return conditioner, tokenizer


class _SyntheticQwen3VLTeacher:
    """Lightweight deterministic mock teacher for `--synthetic` smoke-testing (<100 MiB)."""

    def __init__(self, hidden_dim: int = 5120, layers: tuple[int, ...] = DEFAULT_TRAJ_LAYERS) -> None:
        self.hidden_dim = hidden_dim
        self.layers = layers
        g = torch.Generator().manual_seed(42)
        self.sink_vec = F.normalize(torch.randn(hidden_dim, generator=g), dim=0) * 16527.0
        self.global_mean = torch.randn(hidden_dim, generator=g) * 3.5
        self.special_vecs = {
            tid: self.global_mean + F.normalize(torch.randn(hidden_dim, generator=g), dim=0) * 320.0
            for tid in H3_SPECIAL_TOKEN_IDS
        }

    def encode_with_trajectories(
        self,
        token_ids: list[int],
        capture_layers: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        L = max(1, len(token_ids))
        g = torch.Generator().manual_seed(sum((i + 1) * int(tid) for i, tid in enumerate(token_ids)) % (2**31 - 1))
        base = torch.randn((L, self.hidden_dim), generator=g)
        base = self.global_mean[None, :] + F.normalize(base, dim=-1) * 291.0
        base[0] = self.sink_vec + torch.randn(self.hidden_dim, generator=g) * 1.5
        for idx, tid in enumerate(token_ids):
            if idx > 0 and tid in self.special_vecs:
                base[idx] = self.special_vecs[tid] + torch.randn(self.hidden_dim, generator=g) * 5.0
        trajs: dict[int, torch.Tensor] = {}
        if capture_layers:
            for layer in capture_layers:
                alpha = float(layer) / 50.0
                noise = torch.randn((L, self.hidden_dim), generator=g) * (40.0 * (1.0 - alpha))
                h_l = (alpha * base + (1.0 - alpha) * noise).to(torch.bfloat16)
                trajs[layer] = h_l
        return base.to(torch.bfloat16), trajs


def _run_real_encode(
    conditioner: Any,
    token_ids: list[int],
    device: torch.device,
    capture_layers: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Run one prompt through `MiniMaxH3Qwen3VLConditioner` (50L, unnormalized) with optional layer hooks."""
    captured: dict[int, torch.Tensor] = {}
    handles = []
    if capture_layers:
        lm = conditioner.language_model
        for layer_1idx in capture_layers:
            idx0 = int(layer_1idx) - 1
            if 0 <= idx0 < len(lm.layers):

                def _make_hook(layer_id: int):
                    def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if t.ndim == 3:
                            t = t[0]
                        captured[layer_id] = t.detach().to(device="cpu", dtype=torch.bfloat16)

                    return _hook

                handles.append(lm.layers[idx0].register_forward_hook(_make_hook(int(layer_1idx))))
    try:
        input_ids = torch.tensor(token_ids, dtype=torch.long, device=device)
        with torch.no_grad():
            h50 = conditioner.encode_ids(input_ids)  # [L, 5120] bf16
        h50_cpu = h50.detach().to(device="cpu", dtype=torch.bfloat16)
        if capture_layers and 50 in capture_layers and 50 not in captured:
            captured[50] = h50_cpu
        return h50_cpu, captured
    finally:
        for h in handles:
            h.remove()


def _compute_refiner_targets_postpass(
    output_dir: Path,
    manifest_rows: list[dict[str, Any]],
    frontend_path: Path,
    device: torch.device,
    synthetic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Pass 2 (1.487 GiB): load standalone `MiniMaxH3Frontend` and attach post-refiner targets to shards."""
    from safetensors import safe_open

    if synthetic:
        cfg = MiniMaxH3FrontendConfig(
            text_dim=5120,
            hidden_size=256,
            num_attention_heads=4,
            attention_head_dim=64,
            ffn_dim=512,
            num_refiner_layers=2,
        )
        frontend = MiniMaxH3Frontend(cfg=cfg).to(device=device, dtype=torch.bfloat16).eval()
    else:
        src = frontend_path if frontend_path.exists() else Path(H3_DEFAULT_MODEL_DIR)
        frontend = MiniMaxH3Frontend.from_pretrained(src, device=device, dtype=torch.bfloat16).eval()

    ref_dim = frontend.cfg.hidden_size
    ref_stats = OnlineVectorStats(ref_dim)

    shard_to_rows: dict[str, list[dict[str, Any]]] = {}
    for row in manifest_rows:
        shard_to_rows.setdefault(row["shard"], []).append(row)

    with torch.no_grad():
        for shard_rel, rows in sorted(shard_to_rows.items()):
            shard_path = output_dir / shard_rel
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)

            for row in rows:
                k_h50 = row["key_h50"]
                h50 = tensors[k_h50].to(device=device, dtype=torch.bfloat16)
                ref = frontend(h50).detach().to(device="cpu", dtype=torch.bfloat16)
                k_ref = f"{row['id']}__ref"
                tensors[k_ref] = ref
                row["key_ref"] = k_ref
                ref_stats.update(ref[1:] if ref.shape[0] > 1 else ref)

                if row.get("key_h50_structured"):
                    h50_s = tensors[row["key_h50_structured"]].to(device=device, dtype=torch.bfloat16)
                    ref_s = frontend(h50_s).detach().to(device="cpu", dtype=torch.bfloat16)
                    k_ref_s = f"{row['id']}__ref_struct"
                    tensors[k_ref_s] = ref_s
                    row["key_ref_structured"] = k_ref_s

            save_file(tensors, str(shard_path))

    del frontend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ref_stats.finalize()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompts",
        type=Path,
        nargs="+",
        default=[
            Path("./data/probe_256.jsonl"),
            Path("./data/train_prompts.jsonl"),
            Path("./data/eval_120.jsonl"),
        ],
        help="Input prompt JSONL file(s) (put probe_256.jsonl first so first 256 capture trajectories).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./artifacts/teacher_h3_l50"),
        help="Directory to write sharded safetensors, trajectories, and stats.",
    )
    parser.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    parser.add_argument("--frontend-path", type=Path, default=Path(H3_DEFAULT_FRONTEND_ARTIFACT))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--num-traj-prompts", type=int, default=256)
    parser.add_argument("--num-full-token-traj", type=int, default=32)
    parser.add_argument(
        "--traj-layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_TRAJ_LAYERS),
    )
    parser.add_argument("--compute-refiner-targets", action="store_true", default=True)
    parser.add_argument("--no-refiner-targets", dest="compute_refiner_targets", action="store_false")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for quick tests.")
    parser.add_argument("--synthetic", action="store_true", help="Run zero-weight synthetic smoke extraction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = args.output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    traj_layers = tuple(int(x) for x in args.traj_layers)

    if args.synthetic:
        records = [
            {
                "id": f"syn_{i:04d}",
                "split": "train" if i < 12 else "eval",
                "category": "dialogue" if i % 2 == 0 else "subtext",
                "language": "en",
                "prompt_raw": f"<d>Test dialogue line {i}!</d> A glass falls onto stone.",
                "prompt_structured": (
                    f"<d>Test dialogue line {i}!</d> Slow-motion shot of a clear glass shattering "
                    f"on grey cobblestone with crisp acoustic clatter and flying shards."
                    if i % 2 == 1
                    else None
                ),
            }
            for i in range(16)
        ]
        synth_teacher = _SyntheticQwen3VLTeacher(hidden_dim=5120, layers=traj_layers)
        conditioner = None
        tokenizer = None
    else:
        records = load_prompt_records(args.prompts)
        if args.max_prompts is not None:
            records = records[: args.max_prompts]
        conditioner, tokenizer = _load_qwen3vl_teacher(args.model_dir, device)
        synth_teacher = None

    print(f"[01_extract_h3_teacher] Encoding {len(records)} records on {device} (synthetic={args.synthetic})...")

    h50_stats = OnlineVectorStats(5120)
    sink_vecs: list[torch.Tensor] = []
    special_stats: dict[int, OnlineVectorStats] = {tid: OnlineVectorStats(5120) for tid in H3_SPECIAL_TOKEN_IDS}

    traj_mean_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in traj_layers}
    traj_full_tokens: dict[str, torch.Tensor] = {}
    traj_ids: list[str] = []

    manifest_rows: list[dict[str, Any]] = []
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_idx = 0

    def _flush_shard() -> None:
        nonlocal shard_idx, shard_tensors
        if not shard_tensors:
            return
        shard_path = shards_dir / f"teacher_shard_{shard_idx:04d}.safetensors"
        save_file(shard_tensors, str(shard_path))
        shard_tensors = {}
        shard_idx += 1

    for idx, rec in enumerate(records):
        rec_id = rec["id"]
        raw_prompt = rec["prompt_raw"]
        struct_prompt = rec["prompt_structured"]
        need_traj = idx < args.num_traj_prompts

        if args.synthetic:
            # Deterministic pseudo-tokenization including special token IDs when present
            toks_raw = [151669 if "<d>" in raw_prompt else 100] + [100 + (ord(c) % 500) for c in raw_prompt[:20]]
            if "</d>" in raw_prompt:
                toks_raw.append(151670)
            h50, trajs = synth_teacher.encode_with_trajectories(
                toks_raw, capture_layers=traj_layers if need_traj else None
            )
        else:
            toks_raw = list(
                tokenizer(
                    raw_prompt,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=args.max_length,
                )["input_ids"]
            )
            if not toks_raw:
                toks_raw = [tokenizer.eos_token_id or 151643]
            h50, trajs = _run_real_encode(
                conditioner,
                toks_raw,
                device=device,
                capture_layers=traj_layers if need_traj else None,
            )

        # Accumulate global teacher statistics (excluding Token-0 sink!)
        if h50.shape[0] > 0:
            sink_vecs.append(h50[0].float())
        if h50.shape[0] > 1:
            h50_stats.update(h50[1:])
        else:
            h50_stats.update(h50)

        # Track H3 7 special audio/dialogue tokens (151669..151675)
        has_special = False
        for t_pos, tid in enumerate(toks_raw):
            if tid in H3_SPECIAL_TOKEN_IDS and t_pos < h50.shape[0]:
                has_special = True
                special_stats[tid].update(h50[t_pos : t_pos + 1])

        if need_traj:
            traj_ids.append(rec_id)
            for l_id in traj_layers:
                hl = trajs[l_id]
                # Non-BOS mean pooling (excludes Token-0 sink per arXiv:2610.33495)
                pooled = (hl[1:] if hl.shape[0] > 1 else hl).float().mean(dim=0).to(torch.bfloat16)
                traj_mean_by_layer[l_id].append(pooled)
                if idx < args.num_full_token_traj:
                    traj_full_tokens[f"{rec_id}__L{l_id}"] = hl

        cur_shard_rel = f"shards/teacher_shard_{shard_idx:04d}.safetensors"
        key_h50 = f"{rec_id}__h50"
        shard_tensors[key_h50] = h50

        toks_struct: list[int] | None = None
        key_h50_struct: str | None = None
        if struct_prompt:
            if args.synthetic:
                toks_struct = [151669 if "<d>" in struct_prompt else 200] + [
                    200 + (ord(c) % 500) for c in struct_prompt[:32]
                ]
                h50_s, _ = synth_teacher.encode_with_trajectories(toks_struct, capture_layers=None)
            else:
                toks_struct = list(
                    tokenizer(
                        struct_prompt,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=args.max_length,
                    )["input_ids"]
                )
                if not toks_struct:
                    toks_struct = [tokenizer.eos_token_id or 151643]
                h50_s, _ = _run_real_encode(conditioner, toks_struct, device=device, capture_layers=None)
            key_h50_struct = f"{rec_id}__h50_struct"
            shard_tensors[key_h50_struct] = h50_s

        manifest_rows.append(
            {
                "id": rec_id,
                "split": rec["split"],
                "category": rec["category"],
                "language": rec["language"],
                "prompt_raw": raw_prompt,
                "prompt_structured": struct_prompt,
                "shard": cur_shard_rel,
                "key_h50": key_h50,
                "key_ref": None,
                "key_h50_structured": key_h50_struct,
                "key_ref_structured": None,
                "token_ids": toks_raw,
                "token_ids_structured": toks_struct,
                "len_tgt": int(h50.shape[0]),
                "has_special": has_special,
            }
        )

        if (idx + 1) % args.shard_size == 0:
            _flush_shard()
        if (idx + 1) in (5, 10) or (idx + 1) % 25 == 0 or (idx + 1) == len(records):
            elapsed = max(time.time() - t0, 1e-3)
            rate = (idx + 1) / elapsed
            eta_min = (len(records) - (idx + 1)) / max(rate, 1e-6) / 60.0
            print(f"  encoded {idx + 1}/{len(records)} prompts ({elapsed:.1f}s | {rate:.2f} prompts/s | ETA {eta_min:.1f} min)")

    _flush_shard()

    # Unload Qwen3-VL-32B completely BEFORE loading standalone TokenRefiner!
    del conditioner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save 256-prompt multi-layer trajectories for Fig. 2
    traj_out: dict[str, torch.Tensor] = {}
    for l_id, vecs in traj_mean_by_layer.items():
        if vecs:
            traj_out[f"L{l_id}_mean"] = torch.stack(vecs, dim=0)  # [N_traj, 5120] bf16
    traj_out.update(traj_full_tokens)
    save_file(traj_out, str(args.output_dir / "trajectories_256.safetensors"))
    (args.output_dir / "trajectories_256_meta.json").write_text(
        json.dumps({"ids": traj_ids, "layers": list(traj_layers), "num_full_token": min(len(traj_ids), args.num_full_token_traj)}, indent=2)
    )

    # Optional Pass 2: compute exact post-TokenRefiner targets (1.487 GiB)
    ref_mean: torch.Tensor | None = None
    ref_std: torch.Tensor | None = None
    ref_mean_norm = 0.0
    if args.compute_refiner_targets:
        print("[01_extract_h3_teacher] Pass 2: computing exact post-TokenRefiner targets...")
        ref_mean, ref_std, ref_mean_norm = _compute_refiner_targets_postpass(
            args.output_dir,
            manifest_rows,
            args.frontend_path,
            device=device,
            synthetic=args.synthetic,
        )

    # Finalize and save global statistics (mu_T, sigma_T, Token-0 Sink, 7 special tokens)
    h50_mean, h50_std, h50_mean_norm = h50_stats.finalize()
    sink_stack = torch.stack(sink_vecs, dim=0) if sink_vecs else torch.zeros((1, 5120))
    token0_sink = sink_stack.mean(dim=0).to(torch.float32)
    token0_norm_mean = float(sink_stack.norm(dim=-1).mean().item())
    token0_cos = float(F.cosine_similarity(sink_stack, token0_sink.unsqueeze(0), dim=-1).mean().item())

    stats_tensors: dict[str, torch.Tensor] = {
        "h50_mean": h50_mean,
        "h50_std": h50_std,
        "token0_sink": token0_sink,
    }
    if ref_mean is not None and ref_std is not None:
        stats_tensors["ref_mean"] = ref_mean
        stats_tensors["ref_std"] = ref_std

    special_summary: dict[str, Any] = {}
    for tok_str, tid in H3_SPECIAL_TOKEN_ID_MAP.items():
        sp_mean, sp_std, sp_norm = special_stats[tid].finalize()
        cnt = special_stats[tid].count
        if cnt > 0:
            stats_tensors[f"special_{tid}_mean"] = sp_mean
            stats_tensors[f"special_{tid}_std"] = sp_std
        special_summary[tok_str] = {"token_id": tid, "count": cnt, "mean_norm": sp_norm}

    save_file(stats_tensors, str(args.output_dir / "teacher_stats.safetensors"))
    summary_json = {
        "num_prompts": len(records),
        "num_non_token0_tokens": h50_stats.count,
        "h50_mean_norm": h50_mean_norm,
        "token0_sink_norm_mean": token0_norm_mean,
        "token0_sink_ratio": token0_norm_mean / max(h50_mean_norm, 1e-6),
        "token0_sink_cosine_consistency": token0_cos,
        "ref_mean_norm": ref_mean_norm,
        "special_tokens": special_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.output_dir / "teacher_stats.json").write_text(json.dumps(summary_json, indent=2))

    # Write final manifest JSONL
    manifest_path = args.output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        for row in manifest_rows:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[01_extract_h3_teacher] Done in {summary_json['elapsed_sec']}s -> {args.output_dir}\n"
        f"  Token-0 Sink norm={token0_norm_mean:.1f} vs body norm={h50_mean_norm:.1f} "
        f"({summary_json['token0_sink_ratio']:.1f}x, cos={token0_cos:.6f})"
    )


if __name__ == "__main__":
    main()
