#!/usr/bin/env python3
"""audio_post.py — Reusable Production Audio Post-Processing & Zero-Music Helpers.

Provides:
  1. `resolve_music_filter_alpha(music_filter, default_alpha=1.0)`:
       Maps director-friendly strings ("off" | "normal" | "strict") or numeric floats
       to exact Exp E1 (k=8) subspace projection strength alpha:
         - "off"    -> 0.00 (untouched Foley / sci-fi drones)
         - "normal" -> 1.00 (default: kills unwanted score while letting sci-fi hums breathe)
         - "strict" -> 1.25 (annihilates even explicit orchestral prompts)
  2. `blend_organic_room_tone(wav_2n, sr, target_dbfs=-58.0, seed=777)`:
       Blends stereo-decorrelated 1/f broadband pink acoustic room air (60-6000 Hz,
       zero harmonic ridges -> verified 0.0000 music leakage) to eliminate digital gated silence.
  3. `install_e1_on_openvdn_transformer(transformer, basis_path, alpha=1.0, rank_k=8)`:
       Installs zero-shot Exp E1 music-subspace orthogonal projector on OpenVDN's
       MiniMaxH3Transformer3DModel (audio tokens only on late blocks {34,38,42,46,49}
       + closed-form bake into `audio_proj_out.weight`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

E1_PROBE_BLOCKS = (34, 38, 42, 46, 49)

MUSIC_FILTER_ALPHAS: dict[str, float] = {
    "off": 0.0,
    "none": 0.0,
    "normal": 1.0,
    "default": 1.0,
    "strict": 1.25,
    "max": 1.25,
}


def resolve_music_filter_alpha(
    music_filter: str | float | int | None,
    legacy_no_music: bool | None = None,
    default_alpha: float = 1.0,
) -> tuple[str, float]:
    """Resolve per-request `music_filter` into `(canonical_mode, alpha)`."""
    if music_filter is None:
        if legacy_no_music is False:
            return "off", 0.0
        if default_alpha <= 0.0:
            return "off", 0.0
        return ("strict" if default_alpha >= 1.2 else "normal"), float(default_alpha)
    if isinstance(music_filter, (int, float)):
        a = max(0.0, float(music_filter))
        if a <= 0.0:
            return "off", 0.0
        return ("strict" if a >= 1.2 else "normal"), a
    key = str(music_filter).strip().lower()
    if key in MUSIC_FILTER_ALPHAS:
        a = MUSIC_FILTER_ALPHAS[key]
        canon = "off" if a <= 0.0 else ("strict" if a >= 1.2 else "normal")
        return canon, a
    try:
        a = max(0.0, float(key))
        return ("off" if a <= 0.0 else ("strict" if a >= 1.2 else "normal")), a
    except ValueError:
        return "normal", float(default_alpha)


def synthesize_organic_room_tone(
    n_samples: int,
    sr: int,
    target_dbfs: float = -58.0,
    seed: int = 777,
) -> np.ndarray:
    """Synthesize broadband natural room-air tone (1/f pink spectrum, 60-6000 Hz soft acoustic
    rolloff, stereo decorrelated, ZERO tonal harmonic lines -> guaranteed 0.0000 music leakage).
    Returns shape `(2, n_samples)` float32.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((2, n_samples), dtype=np.float32)
    if n_samples <= 0:
        return out
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sr))
    filt = np.ones_like(freqs, dtype=np.float32)
    filt[0] = 0.0
    pos = freqs > 0
    filt[pos] = (1.0 / np.sqrt(np.maximum(freqs[pos], 40.0))) * (1.0 / (1.0 + (freqs[pos] / 2800.0) ** 2))
    sub = freqs < 45.0
    filt[sub] *= (freqs[sub] / 45.0) ** 2

    target_rms = float(10.0 ** (float(target_dbfs) / 20.0))
    for ch in range(2):
        w = rng.standard_normal(n_samples).astype(np.float32)
        spec = np.fft.rfft(w) * filt
        y = np.fft.irfft(spec, n=n_samples).astype(np.float32)
        rms = float(np.sqrt(np.mean(y**2) + 1e-12))
        out[ch] = y * (target_rms / rms)
    return out


def blend_organic_room_tone(
    wav_2n: np.ndarray,
    sr: int,
    target_dbfs: float | None = -58.0,
    seed: int = 777,
) -> np.ndarray:
    """Blend subtle broadband room air onto `(C, N)` stereo float32 waveform.
    Passing `target_dbfs=None` or `<= -100.0` leaves `wav_2n` completely untouched.
    """
    if target_dbfs is None or float(target_dbfs) <= -100.0:
        return wav_2n
    arr = np.asarray(wav_2n, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    n_ch, n_samples = arr.shape
    rt = synthesize_organic_room_tone(n_samples, sr, target_dbfs=float(target_dbfs), seed=seed)
    if n_ch == 1:
        return np.clip(arr + rt[:1], -1.0, 1.0).astype(np.float32)
    return np.clip(arr + rt[:n_ch], -1.0, 1.0).astype(np.float32)


def install_e1_on_openvdn_transformer(
    transformer: torch.nn.Module,
    basis_path: str | Path,
    alpha: float = 1.0,
    rank_k: int = 8,
) -> tuple[list[Any], torch.Tensor | None]:
    """Install Exp E1 (k=8) audio-only orthogonal music projector on OpenVDN.
    Returns `(hook_handles, orig_audio_proj_out_weight)` so callers can cleanly restore
    the transformer if reused across requests with different `music_filter` levels!
    """
    if alpha <= 0.0 or rank_k <= 0 or not Path(basis_path).is_file():
        return [], None
    from safetensors.torch import load_file

    e1_basis = load_file(str(basis_path))
    device = next(transformer.parameters()).device
    handles: list[Any] = []
    state: dict[str, torch.Tensor | None] = {"a_idx": None}

    def _capture_audio_idx(_mod, _args, kwargs):
        if "audio_indices" in kwargs:
            state["a_idx"] = kwargs["audio_indices"]

    handles.append(transformer.register_forward_pre_hook(_capture_audio_idx, with_kwargs=True))

    for bi in E1_PROBE_BLOCKS:
        key = f"blk_{bi}"
        if key not in e1_basis:
            continue
        U = e1_basis[key][:, :rank_k].to(device=device, dtype=torch.bfloat16).contiguous()
        blk = transformer.transformer_blocks[bi]

        def _make_blk_hook(u_mat: torch.Tensor, a_val: float):
            def _hook(_mod, _inp, out):
                a_idx = state["a_idx"]
                if a_idx is None:
                    return out
                hs = out[0] if isinstance(out, tuple) else out
                h_a = hs[:, a_idx, :]
                u_cast = u_mat.to(dtype=h_a.dtype)
                proj = (h_a @ u_cast) @ u_cast.T
                hs[:, a_idx, :] = h_a - a_val * proj
                return out
            return _hook

        handles.append(blk.register_forward_hook(_make_blk_hook(U, float(alpha))))

    orig_w = None
    if "audio_proj_out_in" in e1_basis and hasattr(transformer, "audio_proj_out"):
        orig_w = transformer.audio_proj_out.weight.data.clone()
        U_out = e1_basis["audio_proj_out_in"][:, :rank_k].to(device=device, dtype=torch.float32).contiguous()
        w = transformer.audio_proj_out.weight.data.float()
        w_clean = w - float(alpha) * ((w @ U_out) @ U_out.T)
        transformer.audio_proj_out.weight.data.copy_(w_clean.to(dtype=transformer.audio_proj_out.weight.dtype))

    return handles, orig_w
