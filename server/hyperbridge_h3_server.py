#!/usr/bin/env python3
"""hyperbridge_h3_server.py — Production Unified Co-Resident MiniMax-H3 Server (`v2.0`)
powered by `HyperBridge-AV-Faithful` (+ Multi-Image DeepStack) & Shared `:8080` `iie-gb10`.

All 6 Production Advances Integrated (Co-Resident with `:8080` `iie-gb10.service`, ZERO LLM downtime!):
  1. Three Named Presets (`preset` / `quality_preset`, backward-compatible with `fast_lt2pct`):
       * `final_cinema` (alias `fast_lt2pct`): 24-NFE Dense `Sol-Attn` + Dream Cinema Duo (`0.55/0.55`) + ARRI v2
       * `previs_fast`: 12-NFE `Turbo-v4@1.0` + Dream Cinema Duo (`0.55/0.55`) + ARRI v2 (2.0-2.8x faster!)
       * `long_take`: Stage-Separated `OpenVDN 8-NFE Hybrid Linear-Attn FP8` (`1344x768`, up to 25.0s / 600f!)
  2. Multi-Image Reference Conditioning (`1-6` `<Picture 1..6>` plates across ALL presets via multi-slice DeepStack!)
     plus legacy single `image_base64` / `image_path` FL2VA & Ref2VA `<Audio 1>` stereo WAV support.
  3. Director-Tunable Per-Request Zero-Music Filter (`music_filter: "off" | "normal" | "strict"`, default `"normal"`):
       * `"off"`    -> alpha=0.00 (untouched atmospheric / sci-fi Foley)
       * `"normal"` -> alpha=1.00 (default: removes unwanted score while letting sci-fi hums breathe)
       * `"strict"` -> alpha=1.25 (annihilates even explicit orchestral score prompts)
     Supported across `final_cinema`, `previs_fast`, AND `long_take` (zero-shot OpenVDN E1!).
  4. Natural On-Set Organic Room-Tone Air (`room_tone_dbfs`, default `-58.0` dBFS stereo-decorrelated 1/f pink air,
     0.0000 music leak; pass `room_tone_dbfs: null` for raw silence).
  5. Opt-In Shot-Gated Post-Render Hero-Text Lock & `<160px` Distant-Face Polish (`post_refine: true`, CPU-only, 0 GPU).
  6. Cured ARRI Scene-Linear Finishing v2 (`arri_grade: true` by default).

HTTP API on `:8092`:
  GET  /health, /v1/health
  GET  /v1/models
  POST /v1/videos
  GET  /v1/videos
  GET  /v1/videos/<id>
  GET  /v1/videos/<id>/content?variant=video|audio|strip
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.parse
import urllib.request
import uuid
import wave
import zlib

import numpy as np
from PIL import Image
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE_B_DIR = Path(os.environ.get("H3_PHASE_B_DIR", str(REPO_ROOT / "h3_phase_b")))
VDN_DEFAULT_REPO = Path(os.environ.get("VDN_REPO", str(PHASE_B_DIR / "repos" / "vdn-minimax-h3")))
VDN_DEFAULT_CKPT = Path(os.environ.get("VDN_CKPT", str(PHASE_B_DIR / "weights" / "vdn-h3" / "stage-dmd-step-250")))
DEFAULT_TURBO_LORA = Path(os.environ.get("H3_TURBO_LORA", str(PHASE_B_DIR / "weights" / "loras" / "minimax_h3_turbo_v4_step600_ema.safetensors")))
DEFAULT_E1_BASIS_PATH = Path(os.environ.get("H3_E1_BASIS", str(REPO_ROOT / "opt_h3_gb10" / "exp_overnight" / "e1_pure_music_basis.safetensors")))
DEFAULT_IIE_DIR = Path(os.environ.get("H3_IIE_DIR", str(REPO_ROOT / "models" / "iie-h3-c")))

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(REPO_ROOT / "iie-h3-c" / "python"))

from lib.bridges import build_bridge
from lib.fast_h3_loader import load_fast_base_h3_dit, run_optimized_h3_denoise
from lib.h3_frontend import H3_DEFAULT_MODEL_DIR
from lib.qwen4_vit import (
    H3_DEFAULT_PROCESSOR_DIR,
    QWEN4_DEFAULT_MODEL_DIR,
    Qwen4VisionEncoder,
    load_h3_image_processor,
    prepare_multimodal_image,
)
from lib.sprint2_ops import (
    decode_video_latents_sol_h3_vae,
    install_sol_attn_hooks,
    load_sol_h3_vae_decoder,
    load_sprint2_base_h3_dit,
    patch_h3_vae_batched_decode,
    run_sprint2_h3_denoise,
)
from lib.token_alignment import QWEN4_DEFAULT_TOKENIZER_DIR
from opt_h3_gb10.arri_filmic_grade import apply_arri_filmic_grade_video_array
from opt_h3_gb10.audio_post import (
    E1_PROBE_BLOCKS,
    blend_organic_room_tone,
    install_e1_on_openvdn_transformer,
    resolve_music_filter_alpha,
)
from opt_h3_gb10.post_refine_cpu import apply_post_refine_cpu

TAP_LAYERS = [3, 11, 19, 23, 27, 31, 35, 39]
TAP_MASK = sum(1 << l for l in TAP_LAYERS)
MAX_REFERENCE_IMAGES = 6
LONG_TAKE_MAX_SECONDS = 25.0

SPRINT2_QUANT_MODES = {"nvlabs_fp8_no_fc2", "mxfp8_qkv_fcin", "bf16_folded_adaln"}

# Production presets (all backward-compatible with v1 names!)
QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "final_cinema":  {"engine": "dense", "lora_profile": "final_cinema", "mode": "geoshrink_post", "steps": 50, "n_exact": 24, "warmup": 8,  "tail": 6, "sol_dense_steps": 10},
    "previs_fast":   {"engine": "dense", "lora_profile": "previs_fast",  "mode": "exact",          "steps": 13, "n_exact": 13, "warmup": 13, "tail": 0, "sol_dense_steps": 3},
    "long_take":     {"engine": "openvdn", "nfe_steps": 8, "max_seconds": LONG_TAKE_MAX_SECONDS, "default_size": "1344x768"},
    # Backward-compatible v1 aliases
    "fast_lt2pct":   {"engine": "dense", "lora_profile": "final_cinema", "mode": "geoshrink_post", "steps": 50, "n_exact": 25, "warmup": 8,  "tail": 6, "sol_dense_steps": 10},
    "high_fidelity": {"engine": "dense", "lora_profile": "final_cinema", "mode": "geoshrink_post", "steps": 50, "n_exact": 29, "warmup": 9,  "tail": 7, "sol_dense_steps": 10},
    "max_quality":   {"engine": "dense", "lora_profile": "final_cinema", "mode": "exact",          "steps": 50, "n_exact": 50, "warmup": 50, "tail": 0, "sol_dense_steps": 10},
    "fast_draft":    {"engine": "dense", "lora_profile": "final_cinema", "mode": "geoshrink_post", "steps": 50, "n_exact": 20, "warmup": 7,  "tail": 5, "sol_dense_steps": 8},
    "turbo_draft":   {"engine": "dense", "lora_profile": "previs_fast",  "mode": "exact",          "steps": 13, "n_exact": 13, "warmup": 13, "tail": 0, "sol_dense_steps": 3},
}


def _get_ffmpeg_bin() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iie_http_embed_tokens(iie_url: str, token_ids: list[int]) -> np.ndarray:
    arr = np.asarray(token_ids, dtype=np.int32)
    req = urllib.request.Request(f"{iie_url.rstrip('/')}/v1/iie/embed_tokens", data=arr.tobytes(), method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
    return np.frombuffer(raw, dtype=np.float32).reshape(len(token_ids), 2048).copy()


def _iie_http_extract_layers(
    iie_url: str,
    token_ids: list[int],
    custom_embeds_f32: np.ndarray | None,
    tap_mask: int = TAP_MASK,
) -> tuple[np.ndarray, float]:
    arr = np.asarray(token_ids, dtype=np.int32)
    has_emb = 1 if custom_embeds_f32 is not None else 0
    hdr = struct.pack("<IIQ", len(token_ids), has_emb, tap_mask)
    body = hdr + arr.tobytes()
    if custom_embeds_f32 is not None:
        body += np.ascontiguousarray(custom_embeds_f32, dtype=np.float32).tobytes()
    req = urllib.request.Request(f"{iie_url.rstrip('/')}/v1/iie/extract_layers", data=body, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = resp.read()
        srv_ms = float(resp.headers.get("X-IIE-Extract-Ms", (time.perf_counter() - t0) * 1000.0))
    n_layers = bin(tap_mask).count("1")
    hc = np.frombuffer(raw, dtype=np.float16).reshape(n_layers, len(token_ids), 8192)
    return np.ascontiguousarray(np.transpose(hc, (1, 0, 2))), srv_ms


def _load_fastvideo_vaes(model_dir: Path, device: torch.device):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29542")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig
    from fastvideo.distributed import maybe_init_distributed_environment_and_model_parallel
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.models.loader.component_loader import PipelineComponentLoader
    from fastvideo.utils import verify_model_config_and_directory

    maybe_init_distributed_environment_and_model_parallel(1, 1)
    model_index = verify_model_config_and_directory(str(model_dir))
    fv_args = FastVideoArgs(
        model_path=str(model_dir),
        pipeline_config=MiniMaxH3PipelineConfig(),
        num_gpus=1, tp_size=1, sp_size=1, hsdp_shard_dim=1,
        use_fsdp_inference=False, dit_cpu_offload=False, dit_layerwise_offload=False,
        vae_cpu_offload=False, pin_cpu_memory=False,
    )
    vae = PipelineComponentLoader.load_module(
        module_name="vae", component_model_path=str(model_dir / "vae"),
        transformers_or_diffusers=model_index["vae"][0], fastvideo_args=fv_args,
    ).to(device).eval()
    audio_vae = PipelineComponentLoader.load_module(
        module_name="audio_vae", component_model_path=str(model_dir / "audio_vae"),
        transformers_or_diffusers=model_index["audio_vae"][0], fastvideo_args=fv_args,
    ).to(device).eval()
    return vae, audio_vae


def _decode_image_item(item: Any) -> Image.Image:
    """Decode one reference image from file path string, base64 string, or dict `{path|base64}`."""
    if isinstance(item, dict):
        if item.get("base64"):
            return Image.open(io.BytesIO(base64.b64decode(item["base64"]))).convert("RGB")
        if item.get("path"):
            return Image.open(item["path"]).convert("RGB")
        raise ValueError("reference_images dict entry must contain `path` or `base64`")
    s = str(item).strip()
    if len(s) < 512 and Path(s).is_file():
        return Image.open(s).convert("RGB")
    if s.startswith("data:image") and "," in s:
        s = s.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def _save_outputs(frames_u8: np.ndarray, wav_2n: np.ndarray, sr: int, out_dir: Path, fps: int = 24) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "video.mp4"
    wav_path = out_dir / "audio.wav"
    strip_path = out_dir / "strip.png"

    pcm16 = (np.clip(wav_2n.T, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    F_cnt, H, W, _ = frames_u8.shape
    cmd = [
        _get_ffmpeg_bin(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(wav_path),
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames_u8:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")

    idxs = np.linspace(0, F_cnt - 1, 6).round().astype(int)
    thumbs = [Image.fromarray(frames_u8[i]).resize((360, int(round(360 * H / W))), Image.Resampling.LANCZOS) for i in idxs]
    strip = Image.new("RGB", (360 * len(thumbs), thumbs[0].height))
    for k, im in enumerate(thumbs):
        strip.paste(im, (k * 360, 0))
    strip.save(strip_path)

    return {
        "video": str(mp4_path),
        "audio": str(wav_path),
        "strip": str(strip_path),
        "video_sha256": _sha256_file(mp4_path),
    }


@dataclass
class VideoJob:
    id: str
    request: dict[str, Any]
    status: str = "queued"
    stage: str = "queued"
    progress: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        sanitized = {}
        for k, v in self.request.items():
            if k in ("image_base64", "audio_base64", "last_image_base64"):
                continue
            if k == "reference_images" and isinstance(v, list):
                sanitized[k] = f"<{len(v)} reference images>"
            else:
                sanitized[k] = v
        return {
            "id": self.id,
            "object": "video",
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "created_at": int(self.created_at),
            "started_at": int(self.started_at) if self.started_at else None,
            "finished_at": int(self.finished_at) if self.finished_at else None,
            "error": self.error,
            "timings": self.timings,
            "request": sanitized,
            "content": f"/v1/videos/{self.id}/content?variant=video",
            "artifacts": list(self.artifacts.keys()),
        }


class HyperBridgeH3Engine:
    """Unified Co-Resident MiniMax-H3 Engine (`final_cinema`, `previs_fast`, `long_take`)
    sharing live `:8080` `iie-gb10-server` with zero LLM downtime.
    """

    def __init__(
        self,
        model_dir: Path,
        faithful_ckpt: Path,
        subtext_ckpt: Path | None,
        iie_url: str,
        qwen4_model_dir: Path,
        quant_mode: str = "nvlabs_fp8_no_fc2",
        default_preset: str = "final_cinema",
        enable_fusions: bool = True,
        enable_compile: bool = True,
        sparse_backend: str = "sol_attn",
        sol_tau: float = 1.0,
        sol_dense_steps: int = 10,
        sol_min_seq_len: int = 10000,
        use_sol_vae: bool = True,
        sol_vae_dir: Path = PHASE_B_DIR / "weights" / "sol-h3-vae",
        preload_subfolder: str = "transformer",
        keep_both_dits: bool = False,
        work_dir: Path = REPO_ROOT / "outputs" / "hyperbridge_h3_jobs",
        lora_specs: list[tuple[str, float]] | None = None,
        turbo_lora_path: Path | None = DEFAULT_TURBO_LORA,
        openvdn_repo: Path = VDN_DEFAULT_REPO,
        openvdn_ckpt: Path = VDN_DEFAULT_CKPT,
        openvdn_loras: list[tuple[str, float]] | None = None,
        e1_music_basis_path: Path | None = DEFAULT_E1_BASIS_PATH,
        e1_rank_k: int = 8,
        e1_alpha: float = 1.0,
        default_zero_music: bool = True,
        default_room_tone_dbfs: float | None = -58.0,
        default_arri_grade: bool = True,
        dit_backend: str = "pytorch",
        iie_paths: dict[tuple[str, str], Path] | None = None,
        iie_max_seq_len: int = 60000,
        iie_cuda_graph: bool = True,
        openvdn_native_cuda: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.dit_backend = str(dit_backend).strip().lower()
        self.iie_paths: dict[tuple[str, str], Path] = dict(iie_paths or {})
        self.iie_max_seq_len = int(iie_max_seq_len)
        self.iie_cuda_graph = bool(iie_cuda_graph)
        self.openvdn_native_cuda = bool(openvdn_native_cuda)
        self.native_engine: Any = None
        self.native_active_key: tuple[str, str] | None = None
        self.iie_url = iie_url.rstrip("/")
        self.quant_mode = quant_mode
        self.default_preset = default_preset
        self.enable_fusions = enable_fusions
        self.enable_compile = enable_compile
        self.sparse_backend = sparse_backend
        self.sol_tau = float(sol_tau)
        self.sol_dense_steps = int(sol_dense_steps)
        self.sol_min_seq_len = int(sol_min_seq_len)
        self.sol_vae_dir = Path(sol_vae_dir)
        self.use_sol_vae = bool(use_sol_vae and (self.sol_vae_dir / "sol_h3_vae.safetensors").is_file())
        self.keep_both_dits = keep_both_dits
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda")

        # Cinema LoRA stack (Dream Cinema Duo) + optional Turbo-v4 for `previs_fast`
        self.lora_specs: list[tuple[str, float]] = list(lora_specs or [])
        self.turbo_lora_path = Path(turbo_lora_path) if (turbo_lora_path and Path(turbo_lora_path).is_file()) else None
        self.previs_lora_specs: list[tuple[str, float]] = (
            ([(str(self.turbo_lora_path), 1.0)] + self.lora_specs) if self.turbo_lora_path else list(self.lora_specs)
        )

        # OpenVDN Long-Take engine config (`long_take` up to 25.0s!)
        self.openvdn_repo = Path(openvdn_repo)
        self.openvdn_ckpt = Path(openvdn_ckpt)
        self.openvdn_available = bool(self.openvdn_repo.is_dir() and self.openvdn_ckpt.is_dir())
        self.openvdn_loras: list[tuple[str, float]] = list(openvdn_loras or [])

        # Audio / Finishing defaults
        self.default_zero_music = bool(default_zero_music)
        self.default_room_tone_dbfs = default_room_tone_dbfs
        self.default_arri_grade = bool(default_arri_grade)
        self.e1_music_basis_path = Path(e1_music_basis_path) if (e1_music_basis_path and Path(e1_music_basis_path).is_file()) else None
        self.e1_rank_k = int(e1_rank_k)
        self.e1_alpha = float(e1_alpha)
        self.e1_blocks_tensors: dict[int, torch.Tensor] | None = None
        self.e1_out_u: torch.Tensor | None = None
        if self.e1_music_basis_path is not None and self.e1_rank_k > 0:
            from safetensors.torch import load_file
            basis = load_file(str(self.e1_music_basis_path))
            self.e1_blocks_tensors = {
                bi: basis[f"blk_{bi}"][:, : self.e1_rank_k].to(device=self.device, dtype=torch.bfloat16).contiguous()
                for bi in E1_PROBE_BLOCKS
                if f"blk_{bi}" in basis
            }
            self.e1_out_u = basis["audio_proj_out_in"][:, : self.e1_rank_k].to(device=self.device, dtype=torch.float32).contiguous()
            print(
                f"[hyperbridge-h3] Loaded Exp E1 Music Subspace ({self.e1_music_basis_path.name}, "
                f"k={self.e1_rank_k}, default_alpha={self.e1_alpha}, blocks={sorted(self.e1_blocks_tensors.keys())})",
                flush=True,
            )

        from transformers import AutoTokenizer
        from diffusers import MiniMaxH3Scheduler

        print(
            f"[hyperbridge-h3 v2.0] Booting Unified Co-Resident Engine "
            f"(default_preset={default_preset}, previs_turbo={self.turbo_lora_path is not None}, "
            f"openvdn_long_take={self.openvdn_available}, room_tone_dbfs={self.default_room_tone_dbfs}, "
            f"iie={self.iie_url})...",
            flush=True,
        )
        self.q4_tok = AutoTokenizer.from_pretrained(str(QWEN4_DEFAULT_TOKENIZER_DIR), trust_remote_code=True)
        self.image_pad_id = self.q4_tok.convert_tokens_to_ids("<|image_pad|>")
        self.vision_start_id = self.q4_tok.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_id = self.q4_tok.convert_tokens_to_ids("<|vision_end|>")

        # 1. Load 27L Qwen4 ViT (0.87 GiB BF16) + H3 Image Processor + Bridges (0.50 GiB each)
        self.img_proc = load_h3_image_processor(H3_DEFAULT_PROCESSOR_DIR)
        self.vit = Qwen4VisionEncoder.from_pretrained(str(qwen4_model_dir), device=self.device, dtype=torch.bfloat16)
        self.bridges: dict[str, torch.nn.Module] = {}
        self.bridges["faithful"] = self._load_bridge(faithful_ckpt)
        if subtext_ckpt and subtext_ckpt.is_file():
            self.bridges["subtext"] = self._load_bridge(subtext_ckpt)

        # 2. Load FastVideo H3 Video + Audio VAEs + resident BF16 Sol-H3-VAE (unified-memory optimized!)
        self.vae, self.audio_vae = _load_fastvideo_vaes(self.model_dir, self.device)
        patch_h3_vae_batched_decode(self.vae, tile_batch=12)
        self.sol_vae = None
        if self.use_sol_vae:
            self.sol_vae = load_sol_h3_vae_decoder(self.model_dir, sol_vae_dir=self.sol_vae_dir, device=self.device)
            # Cast 24 ViT blocks (6.00 GiB FP32 -> 3.00 GiB BF16; PSNR=53.5 dB, 13% faster) & drop unused 9.03 GiB official 36L decoder!
            for _blk in self.sol_vae.model.blocks:
                for _p in _blk.parameters():
                    _p.data = _p.data.to(torch.bfloat16)
                for _b in _blk.buffers():
                    if _b.is_floating_point():
                        _b.data = _b.data.to(torch.bfloat16)
            if hasattr(self.vae, "decoder") and self.vae.decoder is not None:
                self.vae.decoder = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[hyperbridge-h3] Loaded Sol-H3-VAE 24L fast decoder (BF16 blocks 3.06 GiB resident; released unused 9.03 GiB 36L decoder)", flush=True)
        self.audio_sr = int(getattr(self.audio_vae, "sampling_rate", 32000))
        self.sched_v = MiniMaxH3Scheduler.from_pretrained(str(self.model_dir / "scheduler"))
        self.sched_a = MiniMaxH3Scheduler.from_pretrained(str(self.model_dir / "audio_scheduler"))

        # 3. Preload primary dense DiT (`(subfolder, lora_profile)` keyed for instant swap between final_cinema & previs_fast!)
        self.dits: dict[tuple[str, str], torch.nn.Module] = {}
        self.active_dit_key: tuple[str, str] | None = None
        init_profile = "previs_fast" if default_preset == "previs_fast" else "final_cinema"
        if self.dit_backend == "native_c":
            self._ensure_native_dit(preload_subfolder, init_profile)
        else:
            self._ensure_dit(preload_subfolder, init_profile, sol_dense_steps=3 if init_profile == "previs_fast" else self.sol_dense_steps)

        alloc_gib = torch.cuda.memory_allocated(self.device) / (1024**3)
        loaded_list = (
            [f"{self.native_active_key[0]}:{self.native_active_key[1]}"]
            if (self.dit_backend == "native_c" and self.native_active_key is not None)
            else [f"{s}:{p}" for s, p in self.dits.keys()]
        )
        print(
            f"[hyperbridge-h3 v2.0] READY! backend={self.dit_backend} | Torch CUDA={alloc_gib:.2f} GiB | "
            f"loaded_dits={loaded_list} | "
            f"openvdn_long_take={self.openvdn_available} | bridges={list(self.bridges.keys())}",
            flush=True,
        )

    def _load_bridge(self, ckpt_path: Path) -> torch.nn.Module:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        b = build_bridge(ck.get("bridge_name", "hyperstream_multidepth"), **dict(ck.get("kwargs", {}))).to(self.device)
        b.load_state_dict(ck["state_dict"], strict=True)
        b.eval()
        return b

    def _build_e1_cfg(self, alpha: float) -> dict[str, Any] | None:
        if alpha <= 0.0 or self.e1_blocks_tensors is None or self.e1_out_u is None:
            return None
        return {
            "blocks": self.e1_blocks_tensors,
            "out_u": self.e1_out_u,
            "alpha": float(alpha),
            "rank_k": self.e1_rank_k,
        }

    def _evict_dense_dits(self) -> None:
        if self.native_engine is not None:
            self.native_engine.close()
            self.native_engine = None
            self.native_active_key = None
        if self.dits:
            self.dits.clear()
            self.active_dit_key = None
        gc.collect()
        torch.cuda.empty_cache()

    def _ensure_native_dit(self, subfolder: str, lora_profile: str = "final_cinema") -> Any:
        from iie_h3 import IieH3Engine

        key = (subfolder, lora_profile)
        iie_path = self.iie_paths.get(key)
        if iie_path is None or not Path(iie_path).is_file():
            raise FileNotFoundError(
                f"Native C .iie binary missing for {key}: {iie_path}. "
                f"Pack with iie-h3-c/tools/iie_h3_pack.py or pass --iie-* flags."
            )
        if self.native_engine is None:
            print(f"[hyperbridge-h3] Creating native C engine (`iie-h3-c`) for {key}: {iie_path}", flush=True)
            self.native_engine = IieH3Engine(
                model_iie_path=iie_path,
                device_id=0,
                max_seq_len=self.iie_max_seq_len,
                sol_dense_steps=self.sol_dense_steps,
                sol_min_seq_len=self.sol_min_seq_len,
                sol_tau=self.sol_tau,
                e1_rank_k=self.e1_rank_k,
                e1_alpha=self.e1_alpha,
                enable_cuda_graph=self.iie_cuda_graph,
            )
            self.native_active_key = key
            print(f"[hyperbridge-h3] Native C ready: {self.native_engine.version} | {self.native_engine.model_info}", flush=True)
            return self.native_engine

        if self.native_active_key != key:
            print(f"[hyperbridge-h3] Hot-reloading native C `.iie` {self.native_active_key} -> {key}: {iie_path}", flush=True)
            rel_s = self.native_engine.reload(iie_path)
            self.native_active_key = key
            print(f"[hyperbridge-h3] Native C in-place reload finished in {rel_s:.2f}s", flush=True)
        return self.native_engine

    def _ensure_dit(self, subfolder: str, lora_profile: str = "final_cinema", sol_dense_steps: int | None = None) -> torch.nn.Module:
        key = (subfolder, lora_profile)
        if key in self.dits:
            self.active_dit_key = key
            return self.dits[key]
        if not self.keep_both_dits and self.dits:
            print(f"[hyperbridge-h3] Hot-swapping DiT {list(self.dits.keys())} -> `{key}`...", flush=True)
            self._evict_dense_dits()

        loras = self.previs_lora_specs if lora_profile == "previs_fast" else self.lora_specs
        d_steps = int(sol_dense_steps if sol_dense_steps is not None else (3 if lora_profile == "previs_fast" else self.sol_dense_steps))

        if self.quant_mode in SPRINT2_QUANT_MODES:
            dit = load_sprint2_base_h3_dit(
                self.model_dir, subfolder=subfolder, quant_mode=self.quant_mode,
                adaln_rank=24, boundary_bf16_layers=2, enable_fusions=self.enable_fusions,
                device=self.device, lora_specs=loras or None,
            )
        else:
            dit = load_fast_base_h3_dit(
                self.model_dir, subfolder=subfolder, quant_mode=self.quant_mode,
                enable_fusions=self.enable_fusions, device=self.device,
            )
        if self.sparse_backend == "sol_attn":
            install_sol_attn_hooks(
                dit, dense_steps=d_steps, dense_first_layers=2, dense_last_layers=2,
                tau=self.sol_tau, min_seq_len=self.sol_min_seq_len,
            )
            print(
                f"[hyperbridge-h3] Attached Sol-Attn (tau={self.sol_tau}, dense_steps={d_steps}, "
                f"min_seq_len={self.sol_min_seq_len}) to `{key}`",
                flush=True,
            )
        if self.enable_compile:
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "torch_inductor_h3"))
            for bi in range(len(dit.transformer_blocks)):
                dit.transformer_blocks[bi] = torch.compile(dit.transformer_blocks[bi], mode="default", dynamic=True)
        self.dits[key] = dit
        self.active_dit_key = key
        return dit

    @torch.no_grad()
    def _encode_prompt_via_iie(
        self,
        prompt: str,
        ref_images: list[Image.Image],
        has_audio: bool,
        bridge_name: str,
        max_length: int = 8192,
    ) -> tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, float]:
        """Encode text + 0..6 reference images through shared `:8080` `iie-gb10` + resident 27L Qwen4 ViT
        + `HyperBridge-AV` with Multi-Image DeepStack `[8, 16, 24]` injection across all `<Picture 1..N>`!
        Returns `(prompt_embeds [1, L, 5120], vis_slices, text_token_tags [L], elapsed_s)`.
        """
        from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_TEXT_TAG, MINIMAX_H3_VIDEO_TAG

        t0 = time.perf_counter()
        q4_ids: list[int] = []
        tags_list: list[int] = []
        vis_slices: list[tuple[int, int]] = []
        per_img_vis: list[tuple[np.ndarray, torch.Tensor]] = []

        if has_audio:
            aud_lbl = self.q4_tok.encode("<Audio 1>: ", add_special_tokens=False)
            q4_ids.extend(aud_lbl)
            tags_list.extend([MINIMAX_H3_TEXT_TAG] * len(aud_lbl))

        if ref_images:
            self.vit.to(self.device)
            for idx, im_pil in enumerate(ref_images):
                vit_img = prepare_multimodal_image(im_pil, 1280, 720)
                proc_out = self.img_proc(images=[vit_img], return_tensors="pt")
                v_emb_t, ds_t = self.vit(proc_out["pixel_values"], proc_out["image_grid_thw"])
                v_emb = v_emb_t.float().cpu().numpy()
                ds_bf16 = ds_t.to(device=self.device, dtype=torch.bfloat16).contiguous()
                n_vis = int(v_emb.shape[0])

                lbl_ids = self.q4_tok.encode(f"<Picture {idx + 1}>: ", add_special_tokens=False)
                q4_ids.extend(lbl_ids)
                tags_list.extend([MINIMAX_H3_TEXT_TAG] * len(lbl_ids))

                q4_ids.append(self.vision_start_id)
                tags_list.append(MINIMAX_H3_VIDEO_TAG)
                s0 = len(q4_ids)
                q4_ids.extend([self.image_pad_id] * n_vis)
                tags_list.extend([MINIMAX_H3_VIDEO_TAG] * n_vis)
                s1 = len(q4_ids)
                q4_ids.append(self.vision_end_id)
                tags_list.append(MINIMAX_H3_VIDEO_TAG)

                vis_slices.append((s0, s1))
                per_img_vis.append((v_emb, ds_bf16))

        body_ids = self.q4_tok.encode(prompt, add_special_tokens=False)
        budget = max(64, max_length - len(q4_ids))
        body_ids = body_ids[:budget]
        q4_ids.extend(body_ids)
        tags_list.extend([MINIMAX_H3_TEXT_TAG] * len(body_ids))

        if per_img_vis:
            base_emb = _iie_http_embed_tokens(self.iie_url, q4_ids)
            for (s0, s1), (v_emb_np, _) in zip(vis_slices, per_img_vis, strict=True):
                base_emb[s0:s1] = v_emb_np
            hc_np, _ = _iie_http_extract_layers(self.iie_url, q4_ids, base_emb, TAP_MASK)
        else:
            hc_np, _ = _iie_http_extract_layers(self.iie_url, q4_ids, None, TAP_MASK)

        bridge = self.bridges[bridge_name]
        s_hc = torch.from_numpy(hc_np).to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if getattr(bridge, "use_visual_deepstack", False) and per_img_vis:
                visual_items = [(slc, ds_t) for slc, (_, ds_t) in zip(vis_slices, per_img_vis, strict=True)]
                enc = bridge(s_hc, visual_items=visual_items).to(torch.bfloat16).contiguous()
            else:
                enc = bridge(s_hc).to(torch.bfloat16).contiguous()
        tags = torch.tensor(tags_list, dtype=torch.long)
        return enc, vis_slices, tags, time.perf_counter() - t0

    @torch.no_grad()
    def _render_long_take_openvdn(
        self,
        job: VideoJob,
        prompt: str,
        ref_images: list[Image.Image],
        mode: str,
        dur_s: float,
        seed: int,
        e1_mode: str,
        e1_alpha: float,
        room_tone_dbfs: float | None,
        use_arri_grade: bool,
        use_post_refine: bool,
        bridge_name: str,
        t_all: float,
    ) -> None:
        """Stage-Separated OpenVDN 8-NFE Hybrid Linear-Attention FP8 Long-Take Engine (up to 25.0s / 600f).
        Co-resident safe with `:8080 iie-gb10`: evicts dense DiT + parks VAEs on CPU, loads ONLY
        OpenVDN transformer (`load_decoders=False`), denoises 8 NFEs directly, frees transformer,
        and decodes via tiled `AutoencoderKLMiniMaxH3` + `AutoencoderKLMiniMaxH3Audio`!
        """
        if not self.openvdn_available:
            raise RuntimeError(f"OpenVDN long_take unavailable: missing {self.openvdn_repo} or {self.openvdn_ckpt}")
        if str(self.openvdn_repo) not in sys.path:
            sys.path.insert(0, str(self.openvdn_repo))

        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
        from omegaconf import OmegaConf
        from src.config.inference import InferenceConfig
        from src.inference.render import PIXEL_MEAN, PIXEL_STD, generate_latents
        from src.inference.utils.assemble import build_inference_model

        req = job.request
        allow_over_25 = bool(req.get("allow_experimental_over_25s", False))
        if dur_s > LONG_TAKE_MAX_SECONDS and not allow_over_25:
            raise ValueError(
                f"long_take is capped at {LONG_TAKE_MAX_SECONDS:.1f}s for guaranteed zero-repeat narrative continuity "
                f"(got {dur_s:.1f}s; pass allow_experimental_over_25s=true to override)"
            )

        num_frames_req = max(24, int(round(dur_s * 24.0)))
        W, H = 1344, 768

        # Stage 1: Encode prompt + 0..6 reference images via live `:8080 iie-gb10` + multi-image DeepStack bridge
        job.stage = "encoding (long_take)"
        job.progress = 10
        enc, _, tags, encode_s = self._encode_prompt_via_iie(prompt, ref_images, has_audio=False, bridge_name=bridge_name)
        enc_cpu = enc[0].detach().cpu().to(torch.bfloat16).contiguous()
        del enc
        torch.cuda.empty_cache()

        # Encode reference image latents with clean 16:9 center-crop (ZERO aspect-ratio stretch!)
        conditions = None
        ref0_rgb = None
        if ref_images:
            pil_refs = [prepare_multimodal_image(im, W, H) for im in ref_images]
            ref0_rgb = np.asarray(pil_refs[0]).copy()
            # Park FastVideo VAEs + evict dense DiTs BEFORE loading diffusers VAE/OpenVDN
            self._evict_dense_dits()
            self.vae.to("cpu")
            self.audio_vae.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

            d_vae = AutoencoderKLMiniMaxH3.from_pretrained(str(self.model_dir), subfolder="vae").to(self.device).eval()
            cond_latents = [
                encode_vae_condition(
                    d_vae,
                    torch.from_numpy(np.asarray(im).copy()).to(self.device).permute(2, 0, 1)[None, :, None],
                    PIXEL_MEAN, PIXEL_STD, 42,
                ).cpu()
                for im in pil_refs
            ]
            del d_vae
            gc.collect()
            torch.cuda.empty_cache()

            if len(ref_images) == 1 and mode == "fl2va":
                anchors = ("first",)
            elif len(ref_images) == 2 and mode == "fl2va":
                anchors = ("first", "last")
            else:
                anchors = tuple(["ref"] * len(ref_images))
            conditions = (anchors, [c.to(self.device, torch.float32) for c in cond_latents])
        else:
            self._evict_dense_dits()
            self.vae.to("cpu")
            self.audio_vae.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        # Stage 2: Stage-Separated OpenVDN Transformer ONLY (`load_decoders=False`, -18 GiB RAM!)
        job.stage = f"denoising (long_take, {dur_s:.1f}s, {len(ref_images)} refs)"
        job.progress = 20
        t_load = time.perf_counter()
        base_cfg = OmegaConf.structured(InferenceConfig)
        yaml_cfg = OmegaConf.load(str(self.openvdn_repo / "configs" / "inference" / "8nfe_tuned_fp8.yaml"))
        ext_loras_cfg = []
        if self.openvdn_loras:
            from src.inference.utils.lora import load_external_lora
            for lp, strength in self.openvdn_loras:
                _, _, ranks = load_external_lora(lp)
                ext_loras_cfg.append({"path": str(lp), "alpha": float(strength) * float(ranks[0])})

        cfg = OmegaConf.merge(base_cfg, yaml_cfg, {
            "checkpoint": str(self.openvdn_ckpt),
            "base_source": str(self.model_dir),
            "vae_source": str(self.model_dir),
            "external_loras": ext_loras_cfg,
        })
        model = build_inference_model(cfg, "cuda:0", load_decoders=False)
        model.artifact = None
        gc.collect()
        torch.cuda.empty_cache()
        openvdn_rt = None
        if self.openvdn_native_cuda:
            iie_py = str(REPO_ROOT / "iie-h3-c" / "python")
            if iie_py not in sys.path:
                sys.path.insert(0, iie_py)
            from iie_openvdn import install_iie_openvdn_native_cuda
            openvdn_rt = install_iie_openvdn_native_cuda(model.transformer)
        dit_swap_s = time.perf_counter() - t_load

        e1_handles: list[Any] = []
        if e1_alpha > 0.0 and self.e1_music_basis_path is not None:
            e1_handles, _ = install_e1_on_openvdn_transformer(
                model.transformer, self.e1_music_basis_path, alpha=e1_alpha, rank_k=self.e1_rank_k
            )

        step_seconds: list[float] = []
        latents, audio_latents = generate_latents(
            model.transformer,
            enc_cpu.to(self.device, torch.bfloat16),
            tags,
            num_frames_req,
            8,
            seed,
            "cuda:0",
            video_shift=12.0,
            audio_shift=3.0,
            step_seconds=step_seconds,
            conditions=conditions,
        )
        denoise_s = round(float(sum(step_seconds)), 2)
        lat_cpu = latents.detach().cpu()
        aud_cpu = audio_latents.detach().cpu()

        for h in e1_handles:
            h.remove()
        if openvdn_rt is not None:
            openvdn_rt.close()
            openvdn_rt = None
        del model, enc_cpu, conditions, latents, audio_latents
        gc.collect()
        torch.cuda.empty_cache()

        # Stage 3: Tiled Diffusers VAE + AudioVAE decode in freed memory (zero double-compression!)
        job.stage = "decoding (long_take tiled)"
        job.progress = 80
        t_dec = time.perf_counter()
        d_vae = AutoencoderKLMiniMaxH3.from_pretrained(str(self.model_dir), subfolder="vae").to(self.device).eval()
        d_aud = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(self.model_dir), subfolder="audio_vae").to(self.device).eval()
        if hasattr(d_vae, "enable_tiling"):
            d_vae.enable_tiling()
        if hasattr(d_vae, "enable_slicing"):
            d_vae.enable_slicing()

        lm = torch.tensor(d_vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        ls = torch.tensor(d_vae.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            vid_t = d_vae.decode(lat_cpu.to(self.device) * ls + lm, return_dict=False)[0]
        pm = torch.tensor(PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        ps = torch.tensor(PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)
        vid_t = (vid_t.float() * ps + pm).clamp(0.0, 1.0)
        frames = (vid_t[0].permute(1, 2, 3, 0) * 255.0).round().to(torch.uint8).cpu().numpy()

        am = torch.tensor(d_aud.config.latents_mean, device=self.device).view(1, -1, 1)
        as_ = torch.tensor(d_aud.config.latents_std, device=self.device).view(1, -1, 1)
        aud_t = d_aud.decode(aud_cpu.to(self.device) * as_ + am, return_dict=False)[0]
        wav_2n = aud_t.float().permute(1, 0, 2)[0].cpu().numpy().astype(np.float32)  # (2, N)
        sr_out = int(getattr(d_aud.config, "sampling_rate", self.audio_sr))
        del d_vae, d_aud, vid_t, aud_t, lat_cpu, aud_cpu
        gc.collect()
        torch.cuda.empty_cache()

        # Restore FastVideo VAEs to CUDA for subsequent dense requests
        self.vae.to(self.device)
        self.audio_vae.to(self.device)

        # Stage 4: ARRI v2 + Organic Room Air + Opt-In Post-Refine CPU
        arri_grade_s = 0.0
        if use_arri_grade:
            t_ag = time.perf_counter()
            frames = apply_arri_filmic_grade_video_array(frames)
            arri_grade_s = round(time.perf_counter() - t_ag, 2)

        post_refine_info: dict[str, Any] = {"applied": False}
        if use_post_refine and ref0_rgb is not None:
            job.stage = "post_refine (CPU)"
            job.progress = 92
            try:
                frames, post_refine_info = apply_post_refine_cpu(
                    frames, ref0_rgb,
                    face_boxes_norm=req.get("face_boxes"),
                    text_rois_norm=req.get("text_rois"),
                )
            except Exception as pr_exc:
                post_refine_info = {"applied": False, "error": f"{type(pr_exc).__name__}: {pr_exc}"}
                print(f"[hyperbridge-h3] post_refine skipped due to error: {pr_exc}", flush=True)

        if room_tone_dbfs is not None and e1_mode != "off":
            wav_2n = blend_organic_room_tone(wav_2n, sr_out, target_dbfs=room_tone_dbfs, seed=seed)

        job_out = self.work_dir / job.id
        job.artifacts = _save_outputs(frames, wav_2n, sr_out, job_out, fps=24)
        decode_s = time.perf_counter() - t_dec

        nf_out, H_out, W_out = frames.shape[:3]
        job.timings = {
            "encode_s": round(encode_s, 3),
            "dit_swap_s": round(dit_swap_s, 2),
            "denoise_s": denoise_s,
            "computed_steps": len(step_seconds),
            "skipped_steps": 0,
            "sec_per_computed_step": round(denoise_s / max(1, len(step_seconds)), 2),
            "decode_s": round(decode_s, 2),
            "arri_grade_s": arri_grade_s,
            "arri_grade_applied": use_arri_grade,
            "music_filter": e1_mode,
            "e1_alpha": e1_alpha,
            "e1_zero_music_applied": e1_alpha > 0.0,
            "room_tone_dbfs": room_tone_dbfs if (room_tone_dbfs is not None and e1_mode != "off") else None,
            "post_refine": post_refine_info,
            "baked_loras": [f"{Path(p).name}@{s}" for p, s in self.openvdn_loras],
            "num_reference_images": len(ref_images),
            "vae_mode": "diffusers_tiled",
            "sparse_backend": "openvdn_native_cuda_sm121" if self.openvdn_native_cuda else "openvdn_hybrid_deltanet",
            "total_s": round(time.perf_counter() - t_all, 2),
            "resolution": f"{W_out}x{H_out}",
            "frames": nf_out,
            "duration_s": round(nf_out / 24.0, 2),
            "mode": mode,
            "preset": "long_take",
            "quant_mode": "openvdn_fp8",
        }
        job.stage = "completed"
        job.status = "completed"
        job.progress = 100
        job.finished_at = time.time()

    @torch.no_grad()
    def render_job(self, job: VideoJob) -> None:
        from fastvideo.pipelines.basic.minimax_h3.packing import (
            MINIMAX_H3_AUDIO_CHANNELS,
            MINIMAX_H3_KEYFRAME_ENCODE_SEED,
            MINIMAX_H3_KEYFRAME_NOISE_AUG,
            align_num_frames,
            audio_latent_num_frames,
            build_packed_sequence,
            build_ref2va_packed_sequence,
            keyframe_condition_noise,
            patchify_video_latents,
            unpack_audio_tokens,
            unpatchify_video_tokens,
            video_latent_num_frames,
        )
        from fastvideo.pipelines.basic.minimax_h3.reference import (
            MiniMaxH3PreparedReference,
            prepare_reference_waveform,
        )

        t_all = time.perf_counter()
        req = job.request
        prompt = str(req["prompt"])

        # Resolve Director-Tunable Zero-Music Filter (`off` | `normal` [1.0] | `strict` [1.25])
        legacy_no_music = req.get("no_music", req.get("no_music_abliteration", None))
        e1_mode, e1_alpha = resolve_music_filter_alpha(
            req.get("music_filter"),
            legacy_no_music=legacy_no_music if isinstance(legacy_no_music, bool) else None,
            default_alpha=(self.e1_alpha if self.default_zero_music else 0.0),
        )
        if e1_mode != "off" and "non_diegetic_music:" not in prompt.lower():
            prompt = prompt.rstrip() + "\n\nnon_diegetic_music: N/A"

        # Resolve Organic Room-Tone Air (-58.0 dBFS default when E1 active; pass null to disable)
        if "room_tone_dbfs" in req:
            room_tone_dbfs = None if req["room_tone_dbfs"] is None else float(req["room_tone_dbfs"])
        else:
            room_tone_dbfs = self.default_room_tone_dbfs

        use_arri_grade = bool(req.get("arri_grade", self.default_arri_grade))
        use_post_refine = bool(req.get("post_refine", False))

        # Resolve Preset (`preset` or legacy `quality_preset`)
        preset_name = str(req.get("preset") or req.get("quality_preset") or self.default_preset).strip().lower()
        if preset_name not in QUALITY_PRESETS:
            raise ValueError(f"Unknown preset `{preset_name}`; valid presets: {sorted(QUALITY_PRESETS.keys())}")
        preset = dict(QUALITY_PRESETS[preset_name])

        # Resolve 0..6 Reference Images (supports `reference_images: [...]` OR legacy single `image_base64`/`image_path`)
        ref_images: list[Image.Image] = []
        if req.get("reference_images"):
            raw_list = req["reference_images"]
            if not isinstance(raw_list, list) or len(raw_list) > MAX_REFERENCE_IMAGES:
                raise ValueError(f"`reference_images` must be a list of 1..{MAX_REFERENCE_IMAGES} images")
            ref_images = [_decode_image_item(it) for it in raw_list]
        else:
            if req.get("image_base64"):
                ref_images.append(Image.open(io.BytesIO(base64.b64decode(req["image_base64"]))).convert("RGB"))
            elif req.get("image_path"):
                ref_images.append(Image.open(req["image_path"]).convert("RGB"))
            if req.get("last_image_base64"):
                ref_images.append(Image.open(io.BytesIO(base64.b64decode(req["last_image_base64"]))).convert("RGB"))
            elif req.get("last_image_path"):
                ref_images.append(Image.open(req["last_image_path"]).convert("RGB"))

        ref_wav_bytes: bytes | None = None
        if req.get("audio_base64"):
            ref_wav_bytes = base64.b64decode(req["audio_base64"])
        elif req.get("audio_path"):
            ref_wav_bytes = Path(req["audio_path"]).read_bytes()

        # Infer mode cleanly: multi-image `reference_images` or audio ref -> `ref2va`
        if req.get("mode"):
            mode = str(req["mode"]).lower()
        elif ref_wav_bytes is not None or req.get("reference_images") or len(ref_images) > 2:
            mode = "ref2va"
        elif ref_images:
            mode = "fl2va"
        else:
            mode = "t2va"

        bridge_name = str(req.get("bridge", "faithful")).lower()
        if bridge_name not in self.bridges:
            bridge_name = "faithful"

        dur_s = float(req.get("seconds", 15.0 if preset["engine"] == "openvdn" else 5.0))
        seed = int(req.get("seed", 2026 + zlib.crc32(prompt.encode("utf-8")) % 100000))

        job.status = "in_progress"
        # Branch to Stage-Separated OpenVDN engine for `long_take`!
        if preset["engine"] == "openvdn":
            self._render_long_take_openvdn(
                job=job, prompt=prompt, ref_images=ref_images, mode=mode, dur_s=dur_s, seed=seed,
                e1_mode=e1_mode, e1_alpha=e1_alpha, room_tone_dbfs=room_tone_dbfs,
                use_arri_grade=use_arri_grade, use_post_refine=use_post_refine,
                bridge_name=bridge_name, t_all=t_all,
            )
            return

        # Dense Engine (`final_cinema` 24-NFE or `previs_fast` 12-NFE Turbo-v4!)
        size_str = str(req.get("size", "1280x704"))
        W, H = [int(x) for x in size_str.lower().split("x")]
        if W % 32 != 0 or H % 32 != 0:
            raise ValueError(f"size {W}x{H} must have width and height divisible by 32 (e.g. 1280x704, 1920x1088)")

        nf = align_num_frames(int(round(dur_s * 24.0)) + 4)
        num_vid_lat = video_latent_num_frames(nf)
        lat_h, lat_w = H // 16, W // 16
        num_aud_lat = audio_latent_num_frames(nf)

        subfolder = "transformer_ref" if mode == "ref2va" else "transformer"
        lora_profile = str(preset.get("lora_profile", "final_cinema"))
        if req.get("steps") is not None:
            preset["steps"] = int(req["steps"])

        # Stage 1: Encode prompt + 0..6 reference images via shared `:8080 iie-gb10` + Multi-Image DeepStack bridge
        job.stage = f"encoding ({preset_name})"
        job.progress = 10
        enc, _, tags, encode_s = self._encode_prompt_via_iie(
            prompt, ref_images, has_audio=(ref_wav_bytes is not None), bridge_name=bridge_name
        )

        # Stage 2: Encode 0..6 reference images + optional audio via resident full Base-H3 VAEs
        cond_v_list: list[torch.Tensor] = []
        ref_shapes: list[tuple[int, int]] = []
        ref0_rgb: np.ndarray | None = None
        if ref_images:
            for r_idx, im_pil in enumerate(ref_images):
                c_img = prepare_multimodal_image(im_pil, W, H)
                if r_idx == 0:
                    ref0_rgb = np.asarray(c_img).copy()
                pix = torch.from_numpy(np.asarray(c_img).copy()).permute(2, 0, 1)[None, :, None].to(device=self.device, dtype=torch.float32).div_(255.0)
                post = self.vae.encode_keyframe(self.vae.normalize_pixels(pix)).latent_dist
                lat = self.vae.normalize_latents(
                    post.sample(generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)).to(torch.float16).float()
                ).cpu()
                clean_rows = patchify_video_latents(lat, (1, 2, 2))
                noise_rows = keyframe_condition_noise(
                    ((1, int(lat.shape[3]), int(lat.shape[4])),), (1, 2, 2), int(self.vae.latent_channels),
                    generator=torch.Generator("cpu").manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED), device=torch.device("cpu"),
                )
                cond_v_list.append(self.sched_v.scale_noise(clean_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, noise_rows).float().contiguous())
                ref_shapes.append((int(lat.shape[3]), int(lat.shape[4])))

        cond_v = torch.cat(cond_v_list, dim=0) if cond_v_list else None
        cond_a = None
        n_ref_aud = 0
        if mode == "ref2va" and ref_wav_bytes is not None:
            with wave.open(io.BytesIO(ref_wav_bytes), "rb") as wf:
                sr, ch = wf.getframerate(), wf.getnchannels()
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                wt = torch.from_numpy(raw.reshape(-1, ch).T)
            wp = prepare_reference_waveform(wt, sr, self.audio_sr, max_duration=4.5)
            ap = self.audio_vae.encode(wp.to(self.device)[:, None]).latent_dist
            al = self.audio_vae.normalize_latents(ap.mode().float()).cpu().transpose(1, 2)
            n_ref_aud = int(al.shape[1])
            cond_a = al.reshape(-1, self.audio_vae.latent_channels).float().contiguous()

        # Stage 3: Denoise via resident (or hot-swapped) optimized Base-H3 DiT (`native_c` or `pytorch`)
        job.stage = f"denoising ({mode}, {preset_name}, {self.dit_backend})"
        job.progress = 20
        t_dit_sw = time.perf_counter()
        use_native_c = (self.dit_backend == "native_c") and (preset.get("mode") in ("geoshrink_post", "exact"))
        native_eng = None
        dit = None
        if use_native_c:
            native_eng = self._ensure_native_dit(subfolder, lora_profile)
            patch_size = (1, 2, 2)
        else:
            dit = self._ensure_dit(subfolder, lora_profile, sol_dense_steps=preset.get("sol_dense_steps"))
            patch_size = tuple(dit.patch_size)
        dit_swap_s = time.perf_counter() - t_dit_sw

        if mode == "ref2va":
            refs = []
            if cond_a is not None:
                refs.append(MiniMaxH3PreparedReference(media_type="audio", has_audio=True, num_audio_latents=n_ref_aud))
            for (rh, rw) in ref_shapes:
                refs.append(MiniMaxH3PreparedReference(media_type="image", has_audio=False, num_latent_frames=1, latent_height=rh, latent_width=rw))
            layout = build_ref2va_packed_sequence(
                text_token_tags=tags, references=refs, num_latent_frames=num_vid_lat,
                latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat, patch_size=patch_size,
            )
        else:
            kf_anchors = (["first", "last"] if len(ref_shapes) == 2 else (["first"] if len(ref_shapes) == 1 else []))
            layout = build_packed_sequence(
                text_token_tags=tags, num_latent_frames=num_vid_lat,
                latent_height=lat_h, latent_width=lat_w, num_audio_latents=num_aud_lat,
                patch_size=patch_size, keyframe_anchors=kf_anchors,
            )

        g = torch.Generator("cpu").manual_seed(seed)
        num_v_target = num_vid_lat * (lat_h // 2) * (lat_w // 2)
        num_a_target = num_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
        v_noise = torch.randn((num_v_target, 24 * 4), generator=g, dtype=torch.float32)
        a_noise = torch.randn((num_a_target, 32), generator=g, dtype=torch.float32)

        v_rows_init = torch.cat([cond_v, v_noise], dim=0) if cond_v is not None else v_noise
        a_rows_init = torch.cat([cond_a, a_noise], dim=0) if (cond_a is not None and mode == "ref2va") else a_noise

        e1_cfg = self._build_e1_cfg(e1_alpha)
        if use_native_c:
            d_steps_ov = int(preset.get("sol_dense_steps", self.sol_dense_steps)) if self.sparse_backend == "sol_attn" else 9999
            v_raw, a_raw, denoise_stats = native_eng.denoise(
                enc, layout, v_rows_init, a_rows_init, self.sched_v, self.sched_a,
                steps=preset["steps"], mode=preset["mode"],
                n_exact=preset.get("n_exact", 24), warmup=preset.get("warmup", 8), tail=preset.get("tail", 6),
                e1_alpha=e1_alpha, sol_dense_steps_override=d_steps_ov,
            )
        elif preset.get("mode") in ("geoshrink_post", "exact"):
            v_raw, a_raw, denoise_stats = run_sprint2_h3_denoise(
                dit, enc, layout, v_rows_init, a_rows_init, self.sched_v, self.sched_a,
                steps=preset["steps"], mode=preset["mode"],
                n_exact=preset.get("n_exact", 24), warmup=preset.get("warmup", 8), tail=preset.get("tail", 6),
                device=self.device, e1_audio_ablit=e1_cfg,
            )
        else:
            v_raw, a_raw, denoise_stats = run_optimized_h3_denoise(
                dit, enc, layout, v_rows_init, a_rows_init, self.sched_v, self.sched_a,
                steps=preset["steps"], cache_interval=preset.get("cache_interval", 2),
                cache_warmup=preset.get("cache_warmup", 10), cache_tail=preset.get("cache_tail", 8),
                taylor_order=preset.get("taylor_order", 2), device=self.device,
            )

        # Stage 4: Decode via Sol-H3-VAE 24L or Official 36L ViT VAE
        job.stage = "decoding"
        job.progress = 80
        t_dec = time.perf_counter()
        del enc
        torch.cuda.empty_cache()
        v_lat = unpatchify_video_tokens(v_raw, num_vid_lat, lat_h, lat_w, 24, patch_size).float()
        a_lat = unpack_audio_tokens(a_raw, num_aud_lat).float()

        vae_mode = str(req.get("vae_mode", "sol_24l" if self.sol_vae is not None else "official_36l")).lower()
        if vae_mode == "sol_24l" and self.sol_vae is not None:
            # Adaptive 5-latent-overlap chunking keeps 1080p decode peak delta <= 13.2 GiB on unified memory!
            sol_chunk = 10 if (W * H > 1_200_000) else 15
            try:
                frames = decode_video_latents_sol_h3_vae(self.sol_vae, v_lat, device=self.device, max_chunk_latents=sol_chunk)
            finally:
                torch.cuda.empty_cache()
        else:
            if getattr(self.vae, "decoder", None) is None:
                self.vae, _ = _load_fastvideo_vaes(self.model_dir, self.device)
                patch_h3_vae_batched_decode(self.vae, tile_batch=12)
            v_dn = self.vae.denormalize_latents(v_lat.to(device=self.device, dtype=torch.float32))
            out_pix = torch.empty(self.vae.decoded_pixel_shape(v_dn.shape), device="cpu", dtype=torch.float32)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                self.vae.decode_to_pixels(v_dn, out_pix)
            frames = (out_pix[0].clamp(0.0, 1.0) * 255.0).round().permute(1, 2, 3, 0).byte().numpy()
            del v_dn, out_pix
        a_dec = self.audio_vae.decode(self.audio_vae.denormalize_latents(a_lat.to(device=self.device, dtype=torch.float32))).sample.float()
        wav_2n = a_dec[:, 0, :].cpu().numpy().astype(np.float32)

        # Stage 5: ARRI v2 + Organic Room Air + Opt-In Track 4.4 CPU Post-Refine
        arri_grade_s = 0.0
        if use_arri_grade:
            t_ag = time.perf_counter()
            frames = apply_arri_filmic_grade_video_array(frames)
            arri_grade_s = round(time.perf_counter() - t_ag, 2)

        post_refine_info: dict[str, Any] = {"applied": False}
        if use_post_refine and ref0_rgb is not None:
            job.stage = "post_refine (CPU)"
            job.progress = 92
            try:
                frames, post_refine_info = apply_post_refine_cpu(
                    frames, ref0_rgb,
                    face_boxes_norm=req.get("face_boxes"),
                    text_rois_norm=req.get("text_rois"),
                )
            except Exception as pr_exc:
                post_refine_info = {"applied": False, "error": f"{type(pr_exc).__name__}: {pr_exc}"}
                print(f"[hyperbridge-h3] post_refine skipped due to error: {pr_exc}", flush=True)

        if room_tone_dbfs is not None and e1_mode != "off":
            wav_2n = blend_organic_room_tone(wav_2n, self.audio_sr, target_dbfs=room_tone_dbfs, seed=seed)

        job_out = self.work_dir / job.id
        job.artifacts = _save_outputs(frames, wav_2n, self.audio_sr, job_out, fps=24)
        decode_s = time.perf_counter() - t_dec

        active_loras = self.previs_lora_specs if lora_profile == "previs_fast" else self.lora_specs
        job.timings = {
            "encode_s": round(encode_s, 3),
            "dit_swap_s": round(dit_swap_s, 2),
            "denoise_s": denoise_stats["elapsed_s"],
            "computed_steps": denoise_stats["computed_steps"],
            "skipped_steps": denoise_stats["skipped_steps"],
            "sec_per_computed_step": denoise_stats["sec_per_computed_step"],
            "decode_s": round(decode_s, 2),
            "arri_grade_s": arri_grade_s,
            "arri_grade_applied": use_arri_grade,
            "music_filter": e1_mode,
            "e1_alpha": e1_alpha,
            "e1_zero_music_applied": (e1_alpha > 0.0) if use_native_c else (e1_cfg is not None),
            "dit_backend": "native_c" if use_native_c else "pytorch",
            "used_cuda_graph": bool(denoise_stats.get("used_cuda_graph", False)),
            "native_peak_cuda_gib": denoise_stats.get("peak_cuda_gib"),
            "room_tone_dbfs": room_tone_dbfs if (room_tone_dbfs is not None and e1_mode != "off") else None,
            "post_refine": post_refine_info,
            "baked_loras": [f"{Path(p).name}@{s}" for p, s in active_loras],
            "num_reference_images": len(ref_images),
            "vae_mode": vae_mode,
            "sparse_backend": self.sparse_backend,
            "total_s": round(time.perf_counter() - t_all, 2),
            "resolution": f"{W}x{H}",
            "frames": nf,
            "duration_s": round(nf / 24.0, 2),
            "mode": mode,
            "preset": preset_name,
            "quant_mode": self.quant_mode,
        }
        job.stage = "completed"
        job.status = "completed"
        job.progress = 100
        job.finished_at = time.time()
        del a_dec
        torch.cuda.empty_cache()


class HyperBridgeServerState:
    def __init__(self, engine: HyperBridgeH3Engine) -> None:
        self.engine = engine
        self.jobs: dict[str, VideoJob] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

    def submit(self, req: dict[str, Any]) -> VideoJob:
        jid = f"hb3_{uuid.uuid4().hex[:12]}"
        job = VideoJob(id=jid, request=req)
        with self.lock:
            self.jobs[jid] = job
        self.q.put(jid)
        return job

    def _worker_loop(self) -> None:
        while True:
            jid = self.q.get()
            with self.lock:
                job = self.jobs[jid]
            job.started_at = time.time()
            try:
                self.engine.render_job(job)
            except Exception as exc:
                job.status = "failed"
                job.stage = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                print(f"[hyperbridge-h3] Job {jid} FAILED: {job.error}", flush=True)
            finally:
                self.q.task_done()


def _make_handler(state: HyperBridgeServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[hyperbridge-h3 HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/health", "/v1/health"):
                iie_ok = False
                try:
                    with urllib.request.urlopen(f"{state.engine.iie_url}/health", timeout=3) as r:
                        iie_ok = (r.status == 200)
                except Exception:
                    pass
                self._send_json(200, {
                    "status": "ok",
                    "version": "2.0.0",
                    "service": "hyperbridge-h3",
                    "co_resident_with_iie_8080": iie_ok,
                    "iie_url": state.engine.iie_url,
                    "quant_mode": state.engine.quant_mode,
                    "sparse_backend": state.engine.sparse_backend,
                    "sol_vae_enabled": state.engine.sol_vae is not None,
                    "compile_enabled": state.engine.enable_compile,
                    "default_preset": state.engine.default_preset,
                    "primary_presets": ["previs_fast", "final_cinema", "long_take"],
                    "long_take_available": state.engine.openvdn_available,
                    "long_take_max_seconds": LONG_TAKE_MAX_SECONDS,
                    "openvdn_loras": [f"{Path(p).name}@{s}" for p, s in state.engine.openvdn_loras],
                    "previs_turbo_available": state.engine.turbo_lora_path is not None,
                    "dit_backend": state.engine.dit_backend,
                    "native_c_model_info": state.engine.native_engine.model_info if state.engine.native_engine is not None else None,
                    "loaded_dits": (
                        [f"{state.engine.native_active_key[0]}:{state.engine.native_active_key[1]}"]
                        if (state.engine.dit_backend == "native_c" and state.engine.native_active_key is not None)
                        else [f"{s}:{p}" for s, p in state.engine.dits.keys()]
                    ),
                    "baked_loras": [f"{Path(p).name}@{s}" for p, s in state.engine.lora_specs],
                    "music_filter_modes": ["off", "normal", "strict"],
                    "default_music_filter": ("off" if not state.engine.default_zero_music else ("strict" if state.engine.e1_alpha >= 1.2 else "normal")),
                    "default_e1_alpha": state.engine.e1_alpha,
                    "default_room_tone_dbfs": state.engine.default_room_tone_dbfs,
                    "default_arri_grade_v2": state.engine.default_arri_grade,
                    "max_reference_images": MAX_REFERENCE_IMAGES,
                    "post_refine_supported": True,
                    "bridges": list(state.engine.bridges.keys()),
                    "cuda_alloc_gib": round(torch.cuda.memory_allocated(state.engine.device) / (1024**3), 2),
                    "queue_depth": state.q.qsize(),
                })
                return

            if path == "/v1/models":
                sizes = ["512x288", "640x352", "832x480", "960x544", "1280x704", "1344x768", "1920x1088"]
                self._send_json(200, {
                    "object": "list",
                    "supported_sizes": sizes,
                    "max_reference_images": MAX_REFERENCE_IMAGES,
                    "music_filter_modes": {"off": 0.0, "normal": 1.0, "strict": 1.25},
                    "default_room_tone_dbfs": state.engine.default_room_tone_dbfs,
                    "post_refine_supported": True,
                    "quality_presets": QUALITY_PRESETS,
                    "data": [
                        {"id": "hyperbridge-h3-final-cinema", "preset": "final_cinema", "bridge": "faithful", "quant": state.engine.quant_mode, "supported_sizes": sizes},
                        {"id": "hyperbridge-h3-previs-fast", "preset": "previs_fast", "bridge": "faithful", "quant": state.engine.quant_mode, "supported_sizes": sizes},
                        {"id": "hyperbridge-h3-long-take", "preset": "long_take", "bridge": "faithful", "quant": "openvdn_fp8", "max_seconds": LONG_TAKE_MAX_SECONDS, "supported_sizes": ["1344x768"]},
                        {"id": "hyperbridge-h3-subtext", "preset": "final_cinema", "bridge": "subtext", "quant": state.engine.quant_mode, "supported_sizes": sizes},
                    ],
                })
                return

            if path == "/v1/videos":
                with state.lock:
                    rows = [j.to_dict() for j in reversed(list(state.jobs.values()))]
                self._send_json(200, {"object": "list", "data": rows})
                return

            if path.startswith("/v1/videos/"):
                parts = path[len("/v1/videos/"):].split("/")
                jid = parts[0]
                with state.lock:
                    job = state.jobs.get(jid)
                if job is None:
                    self._send_json(404, {"error": f"Unknown job {jid}"})
                    return
                if len(parts) == 1:
                    self._send_json(200, job.to_dict())
                    return
                if len(parts) == 2 and parts[1] == "content":
                    if job.status != "completed":
                        self._send_json(409, {"error": "not_ready", "status": job.status, "stage": job.stage})
                        return
                    variant = (qs.get("variant", ["video"])[0] or "video").strip()
                    fpath = job.artifacts.get(variant)
                    if not fpath or not Path(fpath).is_file():
                        self._send_json(404, {"error": f"Variant {variant} unavailable"})
                        return
                    data = Path(fpath).read_bytes()
                    ctype = {"video": "video/mp4", "audio": "audio/wav", "strip": "image/png"}.get(variant, "application/octet-stream")
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-SHA256", job.artifacts.get("video_sha256", ""))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self._send_json(404, {"error": f"Unknown route {path}"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path.rstrip("/")
            if path != "/v1/videos":
                self._send_json(404, {"error": f"Unknown POST route {path}"})
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return
            if not req.get("prompt"):
                self._send_json(400, {"error": "Missing required `prompt` field"})
                return
            job = state.submit(req)
            self._send_json(201, job.to_dict())

    return Handler


def _parse_lora_specs(items: list[str]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for item in items:
        if ":" in item:
            p_str, s_str = item.rsplit(":", 1)
            out.append((p_str.strip(), float(s_str)))
        else:
            out.append((item.strip(), 1.0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--iie-url", default=os.environ.get("IIE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--model-dir", type=Path, default=Path(H3_DEFAULT_MODEL_DIR))
    ap.add_argument("--qwen4-model-dir", type=Path, default=Path(QWEN4_DEFAULT_MODEL_DIR))
    ap.add_argument("--faithful-ckpt", type=Path, default=REPO_ROOT / "outputs" / "faithful_stage1_multimodal" / "bridge_best.pt")
    ap.add_argument("--subtext-ckpt", type=Path, default=REPO_ROOT / "outputs" / "stage3_subtext_paper" / "bridge_stage3_subtext.pt")
    ap.add_argument(
        "--quant-mode",
        default="nvlabs_fp8_no_fc2",
        choices=["nvlabs_fp8_no_fc2", "mxfp8_qkv_fcin", "bf16_folded_adaln", "fp8_tensorwise", "fp8_compute_only", "bf16_fp8_adaln", "bf16"],
    )
    ap.add_argument("--default-preset", default="final_cinema", choices=list(QUALITY_PRESETS.keys()))
    ap.add_argument("--sparse-backend", default="sol_attn", choices=["sol_attn", "dense"])
    ap.add_argument("--sol-tau", type=float, default=1.0)
    ap.add_argument("--sol-dense-steps", type=int, default=10)
    ap.add_argument("--sol-min-seq-len", type=int, default=10000)
    ap.add_argument("--no-sol-vae", action="store_true")
    ap.add_argument("--sol-vae-dir", type=Path, default=PHASE_B_DIR / "weights" / "sol-h3-vae")
    ap.add_argument("--no-fusions", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--preload-subfolder", default="transformer", choices=["transformer", "transformer_ref"])
    ap.add_argument("--keep-both-dits", action="store_true")
    ap.add_argument("--lora", action="append", default=[], help="Cinema LoRA merge spec `path:strength` (repeatable)")
    ap.add_argument("--turbo-lora", type=Path, default=DEFAULT_TURBO_LORA, help="Turbo-v4 LoRA for `previs_fast` 12-NFE preset")
    ap.add_argument("--openvdn-repo", type=Path, default=VDN_DEFAULT_REPO)
    ap.add_argument("--openvdn-ckpt", type=Path, default=VDN_DEFAULT_CKPT)
    ap.add_argument("--openvdn-lora", action="append", default=[], help="Optional external LoRA spec `path:strength` merged into OpenVDN `long_take`")
    ap.add_argument("--e1-music-basis", type=Path, default=DEFAULT_E1_BASIS_PATH)
    ap.add_argument("--e1-rank-k", type=int, default=8)
    ap.add_argument("--e1-alpha", type=float, default=1.0)
    ap.add_argument("--room-tone-dbfs", type=float, default=-58.0, help="Default organic room-air floor dBFS (<= -100 disables)")
    ap.add_argument("--no-default-zero-music", action="store_true")
    ap.add_argument("--no-arri-grade", action="store_true")
    ap.add_argument("--dit-backend", default="pytorch", choices=["pytorch", "native_c"], help="Dense DiT backend (`pytorch` or bare-metal `native_c` libiie_h3_c.so)")
    ap.add_argument("--iie-final-cinema", type=Path, default=DEFAULT_IIE_DIR / "h3_final_cinema_duo055.iie")
    ap.add_argument("--iie-previs-fast", type=Path, default=DEFAULT_IIE_DIR / "h3_previs_fast_turbo12_duo055.iie")
    ap.add_argument("--iie-ref-final-cinema", type=Path, default=DEFAULT_IIE_DIR / "h3_ref_final_cinema_duo055.iie")
    ap.add_argument("--iie-ref-previs-fast", type=Path, default=DEFAULT_IIE_DIR / "h3_ref_previs_fast_turbo12_duo055.iie")
    ap.add_argument("--iie-max-seq-len", type=int, default=60000)
    ap.add_argument("--no-iie-cuda-graph", action="store_true")
    ap.add_argument("--openvdn-native-cuda", action="store_true", help="Enable Phase 6 native sm_121 CUDA/cuDNN9 kernels + Rank-24 FoldedAdaLN for `long_take`")
    args = ap.parse_args()

    rt_default = None if args.room_tone_dbfs <= -100.0 else float(args.room_tone_dbfs)
    iie_paths = {
        ("transformer", "final_cinema"): args.iie_final_cinema,
        ("transformer", "previs_fast"): args.iie_previs_fast,
        ("transformer_ref", "final_cinema"): args.iie_ref_final_cinema,
        ("transformer_ref", "previs_fast"): args.iie_ref_previs_fast,
    }
    engine = HyperBridgeH3Engine(
        model_dir=args.model_dir,
        faithful_ckpt=args.faithful_ckpt,
        subtext_ckpt=args.subtext_ckpt,
        iie_url=args.iie_url,
        qwen4_model_dir=args.qwen4_model_dir,
        quant_mode=args.quant_mode,
        default_preset=args.default_preset,
        enable_fusions=not args.no_fusions,
        enable_compile=args.compile,
        sparse_backend=args.sparse_backend,
        sol_tau=args.sol_tau,
        sol_dense_steps=args.sol_dense_steps,
        sol_min_seq_len=args.sol_min_seq_len,
        use_sol_vae=not args.no_sol_vae,
        sol_vae_dir=args.sol_vae_dir,
        preload_subfolder=args.preload_subfolder,
        keep_both_dits=args.keep_both_dits,
        lora_specs=_parse_lora_specs(args.lora),
        turbo_lora_path=args.turbo_lora,
        openvdn_repo=args.openvdn_repo,
        openvdn_ckpt=args.openvdn_ckpt,
        openvdn_loras=_parse_lora_specs(args.openvdn_lora),
        e1_music_basis_path=args.e1_music_basis,
        e1_rank_k=args.e1_rank_k,
        e1_alpha=args.e1_alpha,
        default_zero_music=not args.no_default_zero_music,
        default_room_tone_dbfs=rt_default,
        default_arri_grade=not args.no_arri_grade,
        dit_backend=args.dit_backend,
        iie_paths=iie_paths,
        iie_max_seq_len=args.iie_max_seq_len,
        iie_cuda_graph=not args.no_iie_cuda_graph,
        openvdn_native_cuda=args.openvdn_native_cuda or (args.dit_backend == "native_c"),
    )
    state = HyperBridgeServerState(engine)
    srv = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    print(f"[hyperbridge-h3 v2.0] Listening on http://{args.host}:{args.port} (co-resident with {args.iie_url})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
