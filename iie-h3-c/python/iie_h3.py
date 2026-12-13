"""iie_h3.py — Python ctypes wrapper for `libiie_h3_c.so` (MiniMax-H3 33B Native C++/CUDA Engine).

Mirrors `iie-gb10/python/iie_gb10.py` and provides a drop-in `denoise(...)` replacement for
`run_sprint2_h3_denoise` in `server/hyperbridge_h3_server.py` (`--dit-backend native_c`).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


DEFAULT_LIB_CANDIDATES = (
    Path(__file__).resolve().parent.parent / "build" / "libiie_h3_c.so",
)


class IieH3Params(ctypes.Structure):
    _fields_ = [
        ("model_iie_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int),
        ("max_seq_len", ctypes.c_int),
        ("sol_dense_steps", ctypes.c_int),
        ("sol_min_seq_len", ctypes.c_int),
        ("sol_tau", ctypes.c_float),
        ("e1_rank_k", ctypes.c_int),
        ("e1_alpha", ctypes.c_float),
        ("enable_cuda_graph", ctypes.c_int),
    ]


class IieH3DenoiseReq(ctypes.Structure):
    _fields_ = [
        ("seq_len", ctypes.c_int),
        ("num_text", ctypes.c_int),
        ("num_video", ctypes.c_int),
        ("num_audio", ctypes.c_int),
        ("v_start", ctypes.c_int),
        ("a_start", ctypes.c_int),
        ("text_indices", ctypes.POINTER(ctypes.c_int32)),
        ("video_indices", ctypes.POINTER(ctypes.c_int32)),
        ("audio_indices", ctypes.POINTER(ctypes.c_int32)),
        ("token_tags", ctypes.POINTER(ctypes.c_uint8)),
        ("position_ids_f64", ctypes.POINTER(ctypes.c_double)),
        ("num_steps", ctypes.c_int),
        ("sigmas_v", ctypes.POINTER(ctypes.c_float)),
        ("sigmas_a", ctypes.POINTER(ctypes.c_float)),
        ("anchor_mask", ctypes.POINTER(ctypes.c_uint8)),
        ("cond_video_noise_aug", ctypes.c_float),
        ("geoshrink_rho", ctypes.c_float),
        ("postcache_alpha", ctypes.c_float),
        ("e1_alpha", ctypes.c_float),
        ("sol_dense_steps_override", ctypes.c_int),
    ]


class IieH3Stats(ctypes.Structure):
    _fields_ = [
        ("seq_len", ctypes.c_int),
        ("num_steps", ctypes.c_int),
        ("computed_steps", ctypes.c_int),
        ("skipped_steps", ctypes.c_int),
        ("dense_layer_calls", ctypes.c_int),
        ("sparse_layer_calls", ctypes.c_int),
        ("cold_load_ms", ctypes.c_double),
        ("refiner_ms", ctypes.c_double),
        ("denoise_ms", ctypes.c_double),
        ("sec_per_nfe", ctypes.c_double),
        ("weight_arena_gib", ctypes.c_double),
        ("scratch_arena_gib", ctypes.c_double),
        ("peak_cuda_gib", ctypes.c_double),
        ("used_cuda_graph", ctypes.c_int),
    ]


def _find_library(lib_path: Optional[str] = None) -> str:
    if lib_path:
        return lib_path
    env_p = os.environ.get("IIE_H3_C_LIB")
    if env_p and os.path.exists(env_p):
        return env_p
    for c in DEFAULT_LIB_CANDIDATES:
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"libiie_h3_c.so not found in {[str(c) for c in DEFAULT_LIB_CANDIDATES]}")


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_library(lib_path))

    lib.iie_h3_default_params.restype = IieH3Params
    lib.iie_h3_default_params.argtypes = []

    lib.iie_h3_create.restype = ctypes.c_void_p
    lib.iie_h3_create.argtypes = [ctypes.POINTER(IieH3Params)]

    lib.iie_h3_reload.restype = ctypes.c_int
    lib.iie_h3_reload.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]

    lib.iie_h3_destroy.restype = None
    lib.iie_h3_destroy.argtypes = [ctypes.c_void_p]

    lib.iie_h3_denoise.restype = ctypes.c_int
    lib.iie_h3_denoise.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(IieH3DenoiseReq),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(IieH3Stats),
    ]

    lib.iie_h3_forward_step.restype = ctypes.c_int
    lib.iie_h3_forward_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]

    lib.iie_h3_version.restype = ctypes.c_char_p
    lib.iie_h3_version.argtypes = []

    lib.iie_h3_model_info.restype = ctypes.c_char_p
    lib.iie_h3_model_info.argtypes = [ctypes.c_void_p]
    return lib


class IieH3Engine:
    """High-level Python interface to native C++/CUDA MiniMax-H3 33B DiT (`libiie_h3_c.so`)."""

    def __init__(
        self,
        model_iie_path: str | Path,
        device_id: int = 0,
        max_seq_len: int = 60000,
        sol_dense_steps: int = 10,
        sol_min_seq_len: int = 10000,
        sol_tau: float = 1.0,
        e1_rank_k: int = 8,
        e1_alpha: float = 1.0,
        enable_cuda_graph: bool = True,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        self._handle = None
        self.model_iie_path = str(model_iie_path)
        self._b_path = self.model_iie_path.encode("utf-8")

        params = IieH3Params(
            model_iie_path=self._b_path,
            device_id=int(device_id),
            max_seq_len=int(max_seq_len),
            sol_dense_steps=int(sol_dense_steps),
            sol_min_seq_len=int(sol_min_seq_len),
            sol_tau=float(sol_tau),
            e1_rank_k=int(e1_rank_k),
            e1_alpha=float(e1_alpha),
            enable_cuda_graph=1 if enable_cuda_graph else 0,
        )
        handle = self._lib.iie_h3_create(ctypes.byref(params))
        if not handle:
            raise RuntimeError(f"iie_h3_create failed for {self.model_iie_path}")
        self._handle = handle

    def reload(self, model_iie_path: str | Path) -> float:
        """Hot-swap `.iie` weights in-place into the existing 24.52 GiB GPU arena (returns reload seconds)."""
        self.model_iie_path = str(model_iie_path)
        self._b_path = self.model_iie_path.encode("utf-8")
        ms = ctypes.c_double(0.0)
        rc = self._lib.iie_h3_reload(self._handle, self._b_path, ctypes.byref(ms))
        if rc != 0:
            raise RuntimeError(f"iie_h3_reload failed with rc={rc} for {self.model_iie_path}")
        return float(ms.value) / 1000.0

    def close(self) -> None:
        if self._handle:
            self._lib.iie_h3_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "IieH3Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def version(self) -> str:
        return self._lib.iie_h3_version().decode("utf-8")

    @property
    def model_info(self) -> str:
        return self._lib.iie_h3_model_info(self._handle).decode("utf-8")

    def forward_step(
        self,
        enc: torch.Tensor,
        v_rows_f32: torch.Tensor,
        a_rows_f32: torch.Tensor,
        layout: Any,
        unique_ts: torch.Tensor,
        timestep_indices: torch.Tensor,
        use_sparse_attn: bool = False,
        e1_alpha: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Single 50-layer forward step (returns `(v_vel_cpu, a_vel_cpu, step_ms)`)."""
        enc_2d = enc[0] if enc.ndim == 3 else enc
        enc_u16 = np.ascontiguousarray(enc_2d.detach().cpu().to(torch.bfloat16).view(torch.uint16).numpy(), dtype=np.uint16)
        v_in = np.ascontiguousarray(v_rows_f32.detach().cpu().float().numpy(), dtype=np.float32)
        a_in = np.ascontiguousarray(a_rows_f32.detach().cpu().float().numpy(), dtype=np.float32)

        t_idx = np.ascontiguousarray(layout.text_indices.detach().cpu().numpy(), dtype=np.int32)
        v_idx = np.ascontiguousarray(layout.video_indices.detach().cpu().numpy(), dtype=np.int32)
        a_idx = np.ascontiguousarray(layout.audio_indices.detach().cpu().numpy(), dtype=np.int32)
        tags = np.ascontiguousarray(layout.token_tags.detach().cpu().numpy(), dtype=np.uint8)
        pos_f64 = np.ascontiguousarray(layout.position_ids.detach().cpu().double().numpy(), dtype=np.float64)
        uts = np.ascontiguousarray(unique_ts.detach().cpu().float().numpy(), dtype=np.float32)
        ts_idx = np.ascontiguousarray(timestep_indices.detach().cpu().numpy(), dtype=np.int32)

        v_out = np.empty_like(v_in)
        a_out = np.empty_like(a_in)
        step_ms = ctypes.c_double(0.0)
        rc = self._lib.iie_h3_forward_step(
            self._handle,
            enc_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            v_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(pos_f64.shape[0]),
            int(t_idx.shape[0]),
            int(v_idx.shape[0]),
            int(a_idx.shape[0]),
            int(layout.num_condition_video_rows),
            int(layout.num_condition_audio_rows),
            t_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            v_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            a_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pos_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(uts.shape[0]),
            uts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ts_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1 if use_sparse_attn else 0,
            float(e1_alpha),
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(step_ms),
        )
        if rc != 0:
            raise RuntimeError(f"iie_h3_forward_step failed with rc={rc}")
        return torch.from_numpy(v_out), torch.from_numpy(a_out), float(step_ms.value)

    def denoise(
        self,
        enc: torch.Tensor,
        layout: Any,
        v_rows_init: torch.Tensor,
        a_rows_init: torch.Tensor,
        sched_v: Any,
        sched_a: Any,
        steps: int = 50,
        mode: str = "geoshrink_post",
        n_exact: int = 24,
        warmup: int = 8,
        tail: int = 6,
        geoshrink_rho: float = 1.5,
        postcache_alpha: float = 0.5,
        e1_alpha: float = -1.0,
        sol_dense_steps_override: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Drop-in replacement for `run_sprint2_h3_denoise` returning `(v_rows_gen_cpu, a_rows_gen_cpu, stats)`."""
        from experiments.lib.sprint2_ops import build_geoshrink_anchor_schedule
        from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG

        sched_v.set_timesteps(steps, device="cpu")
        sched_a.set_timesteps(steps, device="cpu")
        sig_v = np.ascontiguousarray(sched_v.sigmas.detach().cpu().float().numpy(), dtype=np.float32)
        sig_a = np.ascontiguousarray(sched_a.sigmas.detach().cpu().float().numpy(), dtype=np.float32)
        num_steps = int(len(sig_v) - 1)
        assert len(sig_a) == num_steps + 1

        if mode == "geoshrink_post":
            # Match sprint2_ops.py:1035 exactly: build_geoshrink_anchor_schedule takes `steps` (not num_steps)!
            anchors = build_geoshrink_anchor_schedule(steps, n_exact=n_exact, warmup=warmup, tail=tail)
            anchor_mask = np.array([1 if i in anchors else 0 for i in range(num_steps)], dtype=np.uint8)
        else:
            anchor_mask = np.ones((num_steps,), dtype=np.uint8)

        # Normalize input buffers to exact contiguous host arrays
        enc_2d = enc[0] if enc.ndim == 3 else enc
        enc_u16 = np.ascontiguousarray(enc_2d.detach().cpu().to(torch.bfloat16).view(torch.uint16).numpy(), dtype=np.uint16)
        v_init = np.ascontiguousarray(v_rows_init.detach().cpu().float().numpy(), dtype=np.float32)
        a_init = np.ascontiguousarray(a_rows_init.detach().cpu().float().numpy(), dtype=np.float32)

        t_idx = np.ascontiguousarray(layout.text_indices.detach().cpu().numpy(), dtype=np.int32)
        v_idx = np.ascontiguousarray(layout.video_indices.detach().cpu().numpy(), dtype=np.int32)
        a_idx = np.ascontiguousarray(layout.audio_indices.detach().cpu().numpy(), dtype=np.int32)
        tags = np.ascontiguousarray(layout.token_tags.detach().cpu().numpy(), dtype=np.uint8)
        pos_f64 = np.ascontiguousarray(layout.position_ids.detach().cpu().double().numpy(), dtype=np.float64)

        v_start = int(layout.num_condition_video_rows)
        a_start = int(layout.num_condition_audio_rows)
        seq_len = int(pos_f64.shape[0])

        v_out = np.empty((int(v_idx.shape[0]) - v_start, 96), dtype=np.float32)
        a_out = np.empty((int(a_idx.shape[0]) - a_start, 32), dtype=np.float32)

        req = IieH3DenoiseReq(
            seq_len=seq_len,
            num_text=int(t_idx.shape[0]),
            num_video=int(v_idx.shape[0]),
            num_audio=int(a_idx.shape[0]),
            v_start=v_start,
            a_start=a_start,
            text_indices=t_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            video_indices=v_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            audio_indices=a_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            token_tags=tags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            position_ids_f64=pos_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            num_steps=num_steps,
            sigmas_v=sig_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sigmas_a=sig_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            anchor_mask=anchor_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cond_video_noise_aug=float(MINIMAX_H3_KEYFRAME_NOISE_AUG),
            geoshrink_rho=float(geoshrink_rho),
            postcache_alpha=float(postcache_alpha),
            e1_alpha=float(e1_alpha),
            sol_dense_steps_override=int(sol_dense_steps_override),
        )
        st = IieH3Stats()
        rc = self._lib.iie_h3_denoise(
            self._handle,
            enc_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            v_init.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_init.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(req),
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"iie_h3_denoise failed with rc={rc}")

        stats = {
            "backend": "native_c",
            "mode": mode,
            "seq_len": st.seq_len,
            "steps": steps,
            "num_steps": st.num_steps,
            "computed_steps": st.computed_steps,
            "skipped_steps": st.skipped_steps,
            "dense_layer_calls": st.dense_layer_calls,
            "sparse_layer_calls": st.sparse_layer_calls,
            "cold_load_s": round(st.cold_load_ms / 1000.0, 3),
            "refiner_s": round(st.refiner_ms / 1000.0, 3),
            "elapsed_s": round(st.denoise_ms / 1000.0, 2),
            "sec_per_computed_step": round(st.sec_per_nfe, 3),
            "weight_arena_gib": round(st.weight_arena_gib, 3),
            "scratch_arena_gib": round(st.scratch_arena_gib, 3),
            "peak_cuda_gib": round(st.peak_cuda_gib, 3),
            "used_cuda_graph": bool(st.used_cuda_graph),
        }
        return torch.from_numpy(v_out), torch.from_numpy(a_out), stats
