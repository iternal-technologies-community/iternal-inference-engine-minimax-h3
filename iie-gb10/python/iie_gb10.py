"""
iie_gb10.py - Python ctypes wrapper for libiie_gb10.so (Iternal Inference Engine on NVIDIA GB10)

Supports:
  1. MiniMax-H3 Multi-Layer 8,192-d 4-Stream Hyper-Connection Extraction (`extract_layers`)
     with optional custom ViT image embeddings (`custom_embeds`) and zero-RAM LM head skipping.
  2. Fast bare-metal Qwen4-35B-A3B + 20B Native-FP8 PLE text generation (`generate`).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError:
    torch = None


_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = Path(os.environ.get("IIE_MODELS_DIR", str(_REPO_ROOT / "models" / "iie-gb10")))
DEFAULT_MODEL_PATH = str(_MODELS_DIR / "qwen4-35b-a3b.iie")
DEFAULT_ENGRAM_PATH = str(_MODELS_DIR / "qwen4-35b-a3b.iie_engram")
DEFAULT_TOKENIZER_PATH = str(_MODELS_DIR / "qwen4-35b-a3b.iie_tok")

IIE_NUM_LAYERS = 40
IIE_HIDDEN_SIZE = 2048
IIE_HC_HIDDEN = 8192
IIE_VOCAB_SIZE = 248320
DEFAULT_QSA_TAP_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)


class IieParams(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("engram_path", ctypes.c_char_p),
        ("tokenizer_path", ctypes.c_char_p),
        ("max_ctx", ctypes.c_int),
        ("load_lm_head", ctypes.c_int),
        ("resident_embed", ctypes.c_int),
        ("num_io_threads", ctypes.c_int),
        ("device_id", ctypes.c_int),
    ]


class IieGenParams(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_int),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int),
        ("top_p", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("raw_prompt", ctypes.c_int),
        ("system_prompt", ctypes.c_char_p),
        ("thinking", ctypes.c_char_p),
        ("seed", ctypes.c_uint64),
    ]


class IieGenStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int),
        ("generated_tokens", ctypes.c_int),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prefill_tok_s", ctypes.c_double),
        ("decode_tok_s", ctypes.c_double),
        ("engram_nvme_wait_ms", ctypes.c_double),
        ("gpu_mem_mb", ctypes.c_double),
    ]


TOKEN_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)


def _find_library(lib_path: Optional[str] = None) -> str:
    if lib_path:
        return lib_path
    env_p = os.environ.get("IIE_GB10_LIB")
    if env_p and os.path.exists(env_p):
        return env_p
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "build" / "libiie_gb10.so",
        here / "libiie_gb10.so",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"libiie_gb10.so not found in {[str(c) for c in candidates]}")


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    path = _find_library(lib_path)
    lib = ctypes.CDLL(path)

    lib.iie_default_params.restype = IieParams
    lib.iie_default_params.argtypes = []

    lib.iie_default_gen_params.restype = IieGenParams
    lib.iie_default_gen_params.argtypes = []

    lib.iie_engine_create.restype = ctypes.c_void_p
    lib.iie_engine_create.argtypes = [ctypes.POINTER(IieParams)]

    lib.iie_engine_destroy.restype = None
    lib.iie_engine_destroy.argtypes = [ctypes.c_void_p]

    lib.iie_engine_reset.restype = None
    lib.iie_engine_reset.argtypes = [ctypes.c_void_p]

    lib.iie_tokenize.restype = ctypes.c_int
    lib.iie_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]

    lib.iie_decode_token.restype = ctypes.c_int
    lib.iie_decode_token.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int]

    lib.iie_format_chat.restype = ctypes.c_int
    lib.iie_format_chat.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]

    lib.iie_embed_tokens.restype = ctypes.c_int
    lib.iie_embed_tokens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]

    lib.iie_extract_layers.restype = ctypes.c_int
    lib.iie_extract_layers.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]

    lib.iie_generate.restype = ctypes.c_int
    lib.iie_generate.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(IieGenParams),
        ctypes.c_char_p, ctypes.c_int, TOKEN_CB_TYPE, ctypes.c_void_p,
        ctypes.POINTER(IieGenStats),
    ]

    lib.iie_version.restype = ctypes.c_char_p
    lib.iie_version.argtypes = []

    lib.iie_hardware_info.restype = ctypes.c_char_p
    lib.iie_hardware_info.argtypes = [ctypes.c_void_p]

    return lib


class IieEngine:
    """High-level Python interface to bare-metal CUDA 13.0 Qwen4-35B-A3B (`iie-gb10`)."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        engram_path: Optional[str] = DEFAULT_ENGRAM_PATH,
        tokenizer_path: Optional[str] = DEFAULT_TOKENIZER_PATH,
        max_ctx: int = 8192,
        load_lm_head: bool = False,
        resident_embed: bool = False,
        num_io_threads: int = 16,
        device_id: int = 0,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        self._handle = None
        self.max_ctx = max_ctx
        self.load_lm_head = load_lm_head

        # Keep byte strings alive for C struct pointer safety
        self._b_model = model_path.encode("utf-8")
        self._b_engram = (engram_path or "").encode("utf-8")
        self._b_tok = (tokenizer_path or "").encode("utf-8")

        params = IieParams(
            model_path=self._b_model,
            engram_path=self._b_engram,
            tokenizer_path=self._b_tok,
            max_ctx=int(max_ctx),
            load_lm_head=1 if load_lm_head else 0,
            resident_embed=1 if resident_embed else 0,
            num_io_threads=int(num_io_threads),
            device_id=int(device_id),
        )
        handle = self._lib.iie_engine_create(ctypes.byref(params))
        if not handle:
            raise RuntimeError(f"iie_engine_create failed for model={model_path}")
        self._handle = handle

    def close(self) -> None:
        if self._handle:
            self._lib.iie_engine_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "IieEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def version(self) -> str:
        return self._lib.iie_version().decode("utf-8")

    @property
    def hardware_info(self) -> str:
        return self._lib.iie_hardware_info(self._handle).decode("utf-8")

    def reset(self) -> None:
        self._lib.iie_engine_reset(self._handle)

    def tokenize(self, text: str, max_ids: Optional[int] = None) -> np.ndarray:
        cap = max_ids or self.max_ctx
        buf = np.empty(cap, dtype=np.int32)
        n = self._lib.iie_tokenize(
            self._handle,
            text.encode("utf-8"),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(cap),
        )
        if n < 0:
            raise RuntimeError(f"iie_tokenize failed: {n}")
        return buf[:n].copy()

    def format_chat(
        self,
        user_prompt: str,
        system_prompt: str = "",
        thinking: str = "off",
        max_ids: Optional[int] = None,
    ) -> np.ndarray:
        cap = max_ids or self.max_ctx
        buf = np.empty(cap, dtype=np.int32)
        n = self._lib.iie_format_chat(
            self._handle,
            system_prompt.encode("utf-8"),
            user_prompt.encode("utf-8"),
            thinking.encode("utf-8"),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(cap),
        )
        if n < 0:
            raise RuntimeError(f"iie_format_chat failed: {n}")
        return buf[:n].copy()

    def decode_token(self, token_id: int) -> str:
        buf = ctypes.create_string_buffer(256)
        n = self._lib.iie_decode_token(self._handle, int(token_id), buf, len(buf))
        if n < 0:
            return ""
        return buf.raw[:n].decode("utf-8", errors="replace")

    def embed_tokens(self, tokens: Sequence[int] | np.ndarray, return_torch: bool = False):
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        T = int(toks.shape[0])
        out = np.empty((T, IIE_HIDDEN_SIZE), dtype=np.float32)
        rc = self._lib.iie_embed_tokens(
            self._handle,
            toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            T,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"iie_embed_tokens failed: rc={rc}")
        if return_torch and torch is not None:
            return torch.from_numpy(out)
        return out

    def extract_layers(
        self,
        tokens: Optional[Sequence[int] | np.ndarray] = None,
        text: Optional[str] = None,
        custom_embeds=None,
        tap_layers: Iterable[int] = DEFAULT_QSA_TAP_LAYERS,
        out_fp16: bool = False,
        return_logits_last: bool = False,
        return_torch: bool = False,
    ) -> dict:
        """
        Extract multi-layer 8,192-d 4-stream Hyper-Connection states `[num_tapped, T, 8192]`
        plus post-mixer `[T, 2048]` final hidden states (and optional last-token logits).

        Accepts either `tokens` (int32 array), `text` (UTF-8 string), or `custom_embeds`
        (`[T, 2048]` float32 numpy/torch array for FL2VA ViT image+text embeddings).
        """
        if tokens is None and text is not None:
            tok_arr = self.tokenize(text)
        elif tokens is not None:
            tok_arr = np.ascontiguousarray(tokens, dtype=np.int32)
        else:
            tok_arr = None

        emb_arr = None
        if custom_embeds is not None:
            if torch is not None and isinstance(custom_embeds, torch.Tensor):
                emb_arr = np.ascontiguousarray(custom_embeds.detach().cpu().float().numpy(), dtype=np.float32)
            else:
                emb_arr = np.ascontiguousarray(custom_embeds, dtype=np.float32)
            if emb_arr.ndim != 2 or emb_arr.shape[1] != IIE_HIDDEN_SIZE:
                raise ValueError(f"custom_embeds must have shape [T, {IIE_HIDDEN_SIZE}], got {emb_arr.shape}")

        if tok_arr is None and emb_arr is None:
            raise ValueError("Must supply at least one of tokens, text, or custom_embeds")

        T = int(emb_arr.shape[0]) if emb_arr is not None else int(tok_arr.shape[0])
        if tok_arr is not None and int(tok_arr.shape[0]) != T:
            raise ValueError(f"tokens length ({tok_arr.shape[0]}) != custom_embeds length ({T})")

        layers_sorted = sorted({int(l) for l in tap_layers})
        mask = 0
        for l in layers_sorted:
            if l < 0 or l >= IIE_NUM_LAYERS:
                raise ValueError(f"Invalid layer index {l} (expected 0..{IIE_NUM_LAYERS - 1})")
            mask |= (1 << l)
        n_tap = len(layers_sorted)

        hc_dtype = np.float16 if out_fp16 else np.float32
        hc_out = np.empty((n_tap, T, IIE_HC_HIDDEN), dtype=hc_dtype) if n_tap > 0 else None
        fin_out = np.empty((T, IIE_HIDDEN_SIZE), dtype=np.float32)
        logits_out = np.empty((IIE_VOCAB_SIZE,), dtype=np.float32) if return_logits_last else None

        rc = self._lib.iie_extract_layers(
            self._handle,
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if tok_arr is not None else None,
            T,
            emb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if emb_arr is not None else None,
            ctypes.c_uint64(mask),
            1 if out_fp16 else 0,
            hc_out.ctypes.data_as(ctypes.c_void_p) if hc_out is not None else None,
            fin_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            logits_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if logits_out is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"iie_extract_layers failed: rc={rc}")

        if return_torch and torch is not None:
            res = {
                "layers": layers_sorted,
                "hc_layers": torch.from_numpy(hc_out) if hc_out is not None else None,
                "final_hidden": torch.from_numpy(fin_out),
                "tokens": torch.from_numpy(tok_arr) if tok_arr is not None else None,
            }
            if logits_out is not None:
                res["logits_last"] = torch.from_numpy(logits_out)
            return res

        res = {
            "layers": layers_sorted,
            "hc_layers": hc_out,
            "final_hidden": fin_out,
            "tokens": tok_arr,
        }
        if logits_out is not None:
            res["logits_last"] = logits_out
        return res

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.80,
        presence_penalty: float = 0.0,
        raw_prompt: bool = False,
        system_prompt: str = "",
        thinking: str = "off",
        seed: int = 0x123456789ABCDEF0,
        stream_cb: Optional[Callable[[str], Optional[bool]]] = None,
    ) -> tuple[str, dict]:
        if not self.load_lm_head:
            raise RuntimeError("Engine was initialized with load_lm_head=False; set load_lm_head=True for generate().")

        b_sys = system_prompt.encode("utf-8")
        b_thk = thinking.encode("utf-8")
        gp = IieGenParams(
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            presence_penalty=float(presence_penalty),
            raw_prompt=1 if raw_prompt else 0,
            system_prompt=b_sys,
            thinking=b_thk,
            seed=int(seed),
        )
        stats = IieGenStats()
        out_cap = max(65536, int(max_tokens) * 32)
        out_buf = ctypes.create_string_buffer(out_cap)

        cb_func = TOKEN_CB_TYPE(0)
        if stream_cb is not None:
            def _trampoline(piece_ptr, piece_len, _ud):
                piece = ctypes.string_at(piece_ptr, piece_len).decode("utf-8", errors="replace")
                stop = stream_cb(piece)
                return 1 if stop else 0
            cb_func = TOKEN_CB_TYPE(_trampoline)

        written = self._lib.iie_generate(
            self._handle,
            prompt.encode("utf-8"),
            ctypes.byref(gp),
            out_buf,
            out_cap,
            cb_func,
            None,
            ctypes.byref(stats),
        )
        if written < 0:
            raise RuntimeError(f"iie_generate failed: rc={written}")

        text = out_buf.raw[:written].decode("utf-8", errors="replace")
        stats_dict = {
            "prompt_tokens": stats.prompt_tokens,
            "generated_tokens": stats.generated_tokens,
            "prefill_ms": stats.prefill_ms,
            "decode_ms": stats.decode_ms,
            "prefill_tok_s": stats.prefill_tok_s,
            "decode_tok_s": stats.decode_tok_s,
            "engram_nvme_wait_ms": stats.engram_nvme_wait_ms,
            "gpu_mem_mb": stats.gpu_mem_mb,
        }
        return text, stats_dict
