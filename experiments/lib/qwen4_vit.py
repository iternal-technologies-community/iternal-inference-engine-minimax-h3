"""Standalone Qwen4-35B-A3B 27-layer ViT Vision Encoder + DeepStack [8, 16, 24] Tapper.

Loads the exact 333 BF16 `model.visual.*` parameters (~0.83 GiB) directly from the cached
`Qwen/Qwen4-35B-A3B-FP8` safetensors shards into FastVideo's `MiniMaxH3Qwen3VLVisionModel`
(whose 27-layer, 1152-d, 16-head, patch=16, merge=2 architecture is 100% identical to Qwen4's
ViT, with `vision_out_hidden_size=2048` and `vision_deepstack_visual_indexes=()`).

Returns both:
  - `visual_embeds`: `[N_vis, 2048]` BF16/FP32 ready to splice into `iie_extract_layers(..., custom_embeds=...)`
  - `deepstack_feats`: `[N_vis, 3, 1152]` BF16 (2x2-merged mean features from ViT blocks 8, 16, 24)
    to bridge Qwen3-VL-32B's DeepStack `[8, 16, 24]` gap inside `HyperStreamMultiDepthBridge`!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from safetensors import safe_open
import torch
from torch import nn

_HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
QWEN4_DEFAULT_MODEL_DIR = os.environ.get(
    "QWEN4_MODEL_DIR",
    str(_HF_CACHE / "models--Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / "4d35041fcd017a5608bd83bb65388757919d029c"),
)
H3_DEFAULT_PROCESSOR_DIR = os.environ.get(
    "H3_PROCESSOR_DIR",
    str(_HF_CACHE / "models--MiniMaxAI--MiniMax-H3" / "snapshots" / "42ed227ee7df40d41602854ae760620d6eb651fe" / "processor"),
)

# Token IDs verified from HF configs
H3_VISION_START_ID = 151652
H3_VISION_END_ID = 151653
H3_IMAGE_PAD_ID = 151655
H3_VIDEO_PAD_ID = 151656

QWEN4_VISION_START_ID = 248053
QWEN4_VISION_END_ID = 248054
QWEN4_IMAGE_PAD_ID = 248056
QWEN4_VIDEO_PAD_ID = 248057

DEEPSTACK_TAP_BLOCKS: tuple[int, ...] = (8, 16, 24)


def prepare_multimodal_image(
    image_path: str | Path | Image.Image,
    target_width: int = 1280,
    target_height: int = 720,
    preserve_aspect: bool = False,
) -> Image.Image:
    """Load an RGB reference image and resize cleanly to multiple-of-32 canvas.

    When `preserve_aspect=False` (default, matching MiniMax-H3 FL2VA keyframe canvas):
    center-crops and LANCZOS-resizes to exact `(target_width, target_height)` (e.g., 1280x720 -> 920 vis tokens,
    or 896x512 -> 448 vis tokens).
    When `preserve_aspect=True`: fits inside `(target_width, target_height)` preserving aspect ratio,
    snapped to multiples of 32.
    """
    if isinstance(image_path, Image.Image):
        img = image_path
    else:
        img = Image.open(str(image_path))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if preserve_aspect:
        w0, h0 = img.size
        scale = min(target_width / w0, target_height / h0)
        w = max(32, round(w0 * scale / 32) * 32)
        h = max(32, round(h0 * scale / 32) * 32)
        return img if img.size == (w, h) else img.resize((w, h), Image.Resampling.LANCZOS)

    if img.size == (target_width, target_height):
        return img
    scale = max(target_width / img.size[0], target_height / img.size[1])
    resized_size = (max(target_width, round(img.size[0] * scale)), max(target_height, round(img.size[1] * scale)))
    resized = img.resize(resized_size, Image.Resampling.LANCZOS)
    left = max(0, (resized_size[0] - target_width) // 2)
    top = max(0, (resized_size[1] - target_height) // 2)
    return resized.crop((left, top, left + target_width, top + target_height))


def load_h3_image_processor(processor_dir: str | Path = H3_DEFAULT_PROCESSOR_DIR) -> Any:
    """Load Qwen3VLProcessor.image_processor shared identically by Qwen3-VL-32B and Qwen4-35B-A3B."""
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(str(processor_dir))
    return proc.image_processor


class Qwen4VisionEncoder(nn.Module):
    """Exact 27-layer Qwen4-35B-A3B ViT (~0.83 GiB BF16) + DeepStack [8, 16, 24] feature tapper."""

    def __init__(self, visual: nn.Module, deepstack_blocks: tuple[int, ...] = DEEPSTACK_TAP_BLOCKS) -> None:
        super().__init__()
        self.visual = visual
        self.deepstack_blocks = tuple(deepstack_blocks)
        self.spatial_merge_area = int(getattr(visual, "spatial_merge_size", 2)) ** 2

    @classmethod
    def from_pretrained(
        cls,
        qwen4_model_dir: str | Path = QWEN4_DEFAULT_MODEL_DIR,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen4VisionEncoder":
        from fastvideo.configs.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConfig
        from fastvideo.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLVisionModel

        model_dir = Path(qwen4_model_dir)
        cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        vc = cfg_json["vision_config"]

        # Instantiate exact 27-layer ViT matching Qwen4's vision_config
        vis_cfg = MiniMaxH3Qwen3VLConfig()
        vis_cfg.arch_config.vision_depth = int(vc["depth"])
        vis_cfg.arch_config.vision_hidden_size = int(vc["hidden_size"])
        vis_cfg.arch_config.vision_intermediate_size = int(vc["intermediate_size"])
        vis_cfg.arch_config.vision_num_heads = int(vc["num_heads"])
        vis_cfg.arch_config.vision_in_channels = int(vc["in_channels"])
        vis_cfg.arch_config.vision_patch_size = int(vc["patch_size"])
        vis_cfg.arch_config.vision_spatial_merge_size = int(vc["spatial_merge_size"])
        vis_cfg.arch_config.vision_temporal_patch_size = int(vc["temporal_patch_size"])
        vis_cfg.arch_config.vision_num_position_embeddings = int(vc["num_position_embeddings"])
        vis_cfg.arch_config.vision_out_hidden_size = int(vc["out_hidden_size"])
        vis_cfg.arch_config.vision_deepstack_visual_indexes = ()
        visual = MiniMaxH3Qwen3VLVisionModel(vis_cfg).to(dtype=dtype)

        # Load exact 333 BF16 visual keys from only the shards containing `model.visual.*`
        index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        vis_shards = sorted({index[k] for k in index if k.startswith("model.visual.")})
        state: dict[str, torch.Tensor] = {}
        for shard in vis_shards:
            shard_path = model_dir / shard
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        state[k[len("model.visual."):]] = f.get_tensor(k).to(dtype=dtype)
            # Evict shard from OS page cache to keep unified RAM clean on GB10
            try:
                fd = os.open(str(shard_path), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

        missing, unexpected = visual.load_state_dict(state, strict=True)
        assert not missing and not unexpected, f"Qwen4 ViT mismatch: missing={missing}, unexpected={unexpected}"
        visual.to(device=device, dtype=dtype).eval()
        return cls(visual)

    @torch.no_grad()
    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Qwen4 27-layer ViT and return `(visual_embeds [N_vis, 2048], deepstack [N_vis, 3, 1152])`."""
        vis = self.visual
        dev = next(vis.parameters()).device
        dt = next(vis.parameters()).dtype
        pixels = pixel_values.to(device=dev, dtype=dt)
        grid = image_grid_thw.to(device=dev)

        hidden_states = vis.patch_embed(pixels)
        hidden_states = hidden_states + vis._interpolate_position_embeddings(grid)
        rotary = vis._rotary_positions(grid).reshape(hidden_states.shape[0], -1)
        emb = torch.cat((rotary, rotary), dim=-1)
        pos_emb = (emb.cos(), emb.sin())
        seq_lens = [int(v) for v in torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])]

        tapped: list[torch.Tensor] = []
        tap_set = set(self.deepstack_blocks)
        for idx, blk in enumerate(vis.blocks):
            hidden_states = blk(hidden_states, seq_lens, pos_emb)
            if idx in tap_set:
                # Merge each 2x2 spatial patch group (consecutive 4 tokens) -> [N_vis, 1152]
                merged = hidden_states.view(-1, self.spatial_merge_area, hidden_states.shape[-1]).mean(dim=1)
                tapped.append(merged)

        visual_embeds = vis.merger(hidden_states)  # [N_vis, 2048]
        deepstack = torch.stack(tapped, dim=1)  # [N_vis, 3, 1152]
        return visual_embeds, deepstack


def build_multimodal_tokens(
    prompt: str,
    num_vis_tokens: int,
    *,
    has_audio: bool,
    h3_tokenizer: Any,
    q4_encode_fn: Any,
    max_length: int = 4096,
) -> dict[str, Any]:
    """Build exact parallel H3 (Qwen3-VL) & Qwen4 token ID lists for `<Audio 1>? <Picture 1>: <vis> <prompt>`.

    Returns dict with:
      - `h3_ids`: list[int]
      - `q4_ids`: list[int]
      - `h3_vis_slice`: (start_pad, end_pad) inclusive-start, exclusive-end indices of `<|image_pad|>` tokens
      - `q4_vis_slice`: (start_pad, end_pad) indices of Qwen4 `<|image_pad|>` tokens
      - `prefix_text`: str (exact text prefix before vision block)
      - `body_text`: str (exact prompt text after vision block, truncated only if needed)
      - `h3_token_tags`: list[int] (0=text, 1=vision matching FastVideo MINIMAX_H3_TEXT_TAG/VIDEO_TAG)
    """
    prefix_parts: list[str] = []
    if has_audio:
        prefix_parts.append("<Audio 1>: ")
    if num_vis_tokens > 0:
        prefix_parts.append("<Picture 1>: ")
    prefix_text = "".join(prefix_parts)

    h3_prefix = h3_tokenizer(prefix_text, add_special_tokens=False)["input_ids"] if prefix_text else []
    q4_prefix = list(q4_encode_fn(prefix_text)) if prefix_text else []

    h3_body = h3_tokenizer(prompt, add_special_tokens=False)["input_ids"]
    q4_body = list(q4_encode_fn(prompt))

    vis_len = (num_vis_tokens + 2) if num_vis_tokens > 0 else 0
    # Guard against exceeding max_length (rare; our scripts are ~1.2k-1.6k + 922 vis ~ 2.5k << 4096)
    h3_budget = max(1, max_length - len(h3_prefix) - vis_len)
    q4_budget = max(1, max_length - len(q4_prefix) - vis_len)
    if len(h3_body) > h3_budget:
        h3_body = h3_body[:h3_budget]
    if len(q4_body) > q4_budget:
        q4_body = q4_body[:q4_budget]

    h3_ids: list[int] = list(h3_prefix)
    q4_ids: list[int] = list(q4_prefix)
    h3_tags: list[int] = [0] * len(h3_prefix)

    h3_vis_slice = (0, 0)
    q4_vis_slice = (0, 0)
    if num_vis_tokens > 0:
        h3_vis_start = len(h3_ids) + 1
        q4_vis_start = len(q4_ids) + 1
        h3_ids.extend([H3_VISION_START_ID] + [H3_IMAGE_PAD_ID] * num_vis_tokens + [H3_VISION_END_ID])
        q4_ids.extend([QWEN4_VISION_START_ID] + [QWEN4_IMAGE_PAD_ID] * num_vis_tokens + [QWEN4_VISION_END_ID])
        h3_tags.extend([1] * (num_vis_tokens + 2))
        h3_vis_slice = (h3_vis_start, h3_vis_start + num_vis_tokens)
        q4_vis_slice = (q4_vis_start, q4_vis_start + num_vis_tokens)

    h3_ids.extend(h3_body)
    q4_ids.extend(q4_body)
    h3_tags.extend([0] * len(h3_body))

    return {
        "h3_ids": h3_ids,
        "q4_ids": q4_ids,
        "h3_prefix_len": len(h3_prefix),
        "q4_prefix_len": len(q4_prefix),
        "h3_vis_slice": h3_vis_slice,
        "q4_vis_slice": q4_vis_slice,
        "num_vis_tokens": num_vis_tokens,
        "prefix_text": prefix_text,
        "body_text": prompt,
        "h3_token_tags": h3_tags,
    }
