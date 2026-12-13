"""HyperBridge-AV: Cross-architecture Hyper-Connection trajectory stitching
and asymmetric audio-visual subtext distillation for full-precision MiniMax-H3.
"""

from .h3_frontend import (
    H3_DEFAULT_MODEL_DIR,
    H3_FRONTEND_TENSOR_KEYS,
    MiniMaxH3Block0Attn,
    MiniMaxH3EarlyBlocks,
    MiniMaxH3Frontend,
    MiniMaxH3FrontendConfig,
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3TokenRefiner,
)
from .token_alignment import (
    H3_SPECIAL_TOKENS,
    AlignedSpan,
    TokenAlignment,
    align_prompt_tokens,
    extract_subtext_novel_token_mask,
    load_h3_and_qwen4_tokenizers,
)
from .bridges import (
    CollapsedMLPBridge,
    HyperStreamJourneyBridge,
    ProcrustesBridge,
    QFormerNegBridge,
    RidgeSpreadBridge,
    build_bridge,
)
from .losses import (
    block0_attention_invariance_loss,
    frozen_reader_loss,
    gradient_balanced_av_velocity_loss,
    mean_centered_cosine_loss,
    mean_centered_hungarian_set_loss,
    sample_h3_shifted_timesteps,
    span_com_and_geometry_loss,
    target_radius_norm_loss,
    transport_aligned_token_loss,
)

__all__ = [
    "H3_DEFAULT_MODEL_DIR",
    "H3_FRONTEND_TENSOR_KEYS",
    "MiniMaxH3FrontendConfig",
    "MiniMaxH3RotaryPosEmbed",
    "MiniMaxH3TokenRefiner",
    "MiniMaxH3Frontend",
    "MiniMaxH3Block0Attn",
    "MiniMaxH3EarlyBlocks",
    "H3_SPECIAL_TOKENS",
    "AlignedSpan",
    "TokenAlignment",
    "align_prompt_tokens",
    "extract_subtext_novel_token_mask",
    "load_h3_and_qwen4_tokenizers",
    "ProcrustesBridge",
    "RidgeSpreadBridge",
    "CollapsedMLPBridge",
    "HyperStreamJourneyBridge",
    "QFormerNegBridge",
    "build_bridge",
    "mean_centered_cosine_loss",
    "target_radius_norm_loss",
    "span_com_and_geometry_loss",
    "transport_aligned_token_loss",
    "frozen_reader_loss",
    "block0_attention_invariance_loss",
    "mean_centered_hungarian_set_loss",
    "gradient_balanced_av_velocity_loss",
    "sample_h3_shifted_timesteps",
]
