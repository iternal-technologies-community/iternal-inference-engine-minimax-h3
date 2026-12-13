/*
 * gpu_cuda.h - Bare-Metal CUDA 13.0 (sm_121) Execution Engine for Qwen4-35B-A3B on NVIDIA GB10
 *
 * Unified-memory zero-copy architecture:
 *   - Dense weights (~3.2 GiB FP16 + FP32 norms/scalars) & MoE experts (15.08 GiB RHT-INT4)
 *     live in hardware-coherent cudaMallocManaged memory.
 *   - Native FP16 Tensor Core prefill (cuBLASGemmEx) + coalesced FP16 GEMV decode (T=1).
 *   - Exact 4-Stream Hyper-Connections, Layer-1 PLE/Engram (dilated conv k=4,d=3),
 *     30-Layer Register-Resident Gated DeltaNet, 10-Layer QSA Sparse Attention (partial RoPE 64/256
 *     + 4-token compressed block indexer >2048), and SWAR __dp4a() RHT-2048 INT4 MoE!
 */
#ifndef IIE_GPU_CUDA_H
#define IIE_GPU_CUDA_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "../include/iie_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct IieCudaCtx IieCudaCtx;

/* Unified memory helpers (zero-copy hardware-coherent on GB10) */
void* iie_cuda_alloc_unified(size_t bytes, int device_id);
void  iie_cuda_free_unified(void* ptr);
bool  iie_cuda_get_device_info(int device_id, char* out_name, size_t cap, int* out_sm_count, size_t* out_total_mem);

/* Context lifecycle */
IieCudaCtx* iie_cuda_create(int device_id, int max_ctx, int max_batch, uint64_t rht_seed, float rope_theta, float rms_eps, uint32_t hdr_flags);
void        iie_cuda_destroy(IieCudaCtx* ctx);
void        iie_cuda_reset_state(IieCudaCtx* ctx);
void        iie_cuda_sync(IieCudaCtx* ctx);

/* Optional: override GDN head mapping (0 = HF/vLLM native hk = hv >> 1 [default]; 1 = GGUF tiled hk = hv & 15) */
void        iie_cuda_set_gdn_tiled_hk(IieCudaCtx* ctx, int tiled_hk);

/* Buffer accessors (all in unified/device-accessible memory) */
float*      iie_cuda_h_buf(IieCudaCtx* ctx);           /* [max_batch, 8192] active 4-stream HC state */
float*      iie_cuda_final_hidden_buf(IieCudaCtx* ctx);/* [max_batch, 2048] post-mixer hidden state */
float*      iie_cuda_ple_emb_buf(IieCudaCtx* ctx);     /* [max_batch, 2048] PLE embedding staging */
float*      iie_cuda_logits_buf(IieCudaCtx* ctx);      /* [248320] FP32 output logits */
int         iie_cuda_max_batch(const IieCudaCtx* ctx);

/* Initialize 4-stream hidden state h[T, 8192] by replicating emb[T, 2048] (FP16 or FP32) */
void iie_cuda_init_streams_from_f16(IieCudaCtx* ctx, const uint16_t* emb_f16, int T);
void iie_cuda_init_streams_from_f32(IieCudaCtx* ctx, const float* emb_f32, int T);

/* Copy active h[T, 8192] out to host buffer (dst_fp16=0 -> float*, dst_fp16=1 -> uint16_t*) */
void iie_cuda_capture_h(IieCudaCtx* ctx, int T, int dst_fp16, void* dst);

/* Full Layer-1 PLE/Engram Fusion (reads ple_emb from iie_cuda_ple_emb_buf(ctx), updates h in-place!) */
void iie_cuda_ple_forward(
    IieCudaCtx*            ctx,
    const uint8_t*         dense_arena,
    const IiePleDenseDesc* ple_desc,
    int                    T
);

/* Full Decoder Layer (0..39): attn_hc -> DeltaNet/QSA -> hc_inject -> mlp_hc -> MoE -> hc_inject */
void iie_cuda_decoder_layer(
    IieCudaCtx*              ctx,
    int                      layer_idx,
    const uint8_t*           dense_arena,
    const IieLayerDenseDesc* L,
    const uint8_t*           experts_arena, /* base of layer's 256 experts (or global + layer*256*REC) */
    int                      pos0,
    int                      T
);

/* Final Hyper-Connection Collapse (8192 -> 2048) into final_hidden_buf */
void iie_cuda_final_hc(
    IieCudaCtx*         ctx,
    const uint8_t*      dense_arena,
    const IieHcOffsets* final_hc,
    int                 T
);

/* FP16 LM Head: logits[248320] = final_hidden[token_idx, 2048] @ lm_head[248320, 2048]^T */
void iie_cuda_lm_head_single(
    IieCudaCtx*     ctx,
    const uint16_t* lm_head_f16,
    int             token_idx
);

/* ============================================================================
 * Low-level kernel wrappers (also exposed for direct unit testing!)
 * ============================================================================ */
void iie_cuda_linear_f16w(IieCudaCtx* ctx, const float* x_f32, const uint16_t* w_f16, float* out_f32, int T, int M, int K);
void iie_cuda_rht2048_f32(IieCudaCtx* ctx, const float* in_f32, float* out_f32, int T);
void iie_cuda_hc_forward_raw(
    IieCudaCtx*     ctx,
    const float*    h_in,          /* [T, 8192] */
    const float*    hc_norm_w,     /* [8192] f32 */
    const uint16_t* w_down_f16,    /* [256, 8192] f16 */
    const uint16_t* w_up_f16,      /* [8192, 256] f16 */
    const float*    w_inject_f32,  /* [4, 8192] f32 or NULL */
    int             T,
    float*          out_mixed,     /* [T, 2048] */
    float*          out_inject     /* [T, 4] or NULL */
);
void iie_cuda_hc_inject_raw(IieCudaCtx* ctx, float* h_io, const float* delta, const float* inject, int T);
void iie_cuda_deltanet_raw(
    IieCudaCtx*     ctx,
    int             layer_idx,
    const float*    x_in,          /* [T, 2048] */
    const uint16_t* w_in_f16,      /* [12288, 2048] */
    const uint16_t* w_out_f16,     /* [2048, 4096] */
    const float*    dn_wa,         /* [32, 2048] */
    const float*    dn_wb,         /* [32, 2048] */
    const float*    dn_conv,       /* [8192, 4] */
    const float*    dn_alog,       /* [32] */
    const float*    dn_dtbias,     /* [32] */
    const float*    dn_norm,       /* [128] */
    int             T,
    float*          out_2048       /* [T, 2048] */
);
void iie_cuda_qsa_raw(
    IieCudaCtx*     ctx,
    int             layer_idx,
    const float*    x_in,          /* [T, 2048] */
    const uint16_t* w_in_f16,      /* [9856, 2048] */
    const uint16_t* w_out_f16,     /* [2048, 4096] */
    const float*    q_norm,        /* [256] */
    const float*    k_norm,        /* [256] */
    const float*    idx_qnorm,     /* [128] */
    const float*    idx_knorm,     /* [128] */
    int             pos0,
    int             T,
    float*          out_2048       /* [T, 2048] */
);
void iie_cuda_moe_raw(
    IieCudaCtx*     ctx,
    const float*    x_in,          /* [T, 2048] */
    const uint16_t* router_w_f16,  /* [256, 2048] */
    const uint16_t* sh_gu_w_f16,   /* [1024, 2048] */
    const uint16_t* sh_dn_w_f16,   /* [2048, 512] */
    const float*    sh_gate_w_f32, /* [2048] */
    const uint8_t*  layer_experts, /* [256 * IIE_EXP_RECORD_BYTES] */
    int             T,
    float*          out_2048       /* [T, 2048] */
);

#ifdef __cplusplus
}
#endif

#endif /* IIE_GPU_CUDA_H */
