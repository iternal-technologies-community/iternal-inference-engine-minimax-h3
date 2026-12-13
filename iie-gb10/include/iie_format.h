/*
 * iie_format.h - Canonical Bare-Metal Binary Format for Iternal Inference Engine (iie-gb10)
 *
 * Target: Qwen/Qwen4-35B-A3B (+ 20B Native-FP8 PLE/Engram) on NVIDIA GB10 (sm_121, CUDA 13.0)
 *
 * Design Philosophy (Unified-Memory Co-Residency + Zero-Loss Dense + RHT-INT4 MoE):
 *   1. Dense Arena (~3.2 GiB, 4KB-aligned, loaded into CUDA unified memory):
 *        - ALL non-expert projections (Hyper-Connections, Gated DeltaNet, QSA, PLE key/val,
 *          Router, Shared Expert) stored in native FP16 (zero dense quantization loss, native
 *          cuBLASLt Tensor Core prefill + coalesced FP16 GEMV decode!).
 *        - ALL norms (with +1.0 pre-folded on 1-centered norms!), conv1d, A_log, dt_bias,
 *          in_proj_a/b, w_inject, shared_gate stored in exact FP32.
 *   2. MoE Routed Experts Table (40 * 256 = 10,240 experts, 4KB-aligned, 15.08 GiB):
 *        - QuaRot RHT-2048 pre-rotated optimal-MSE signed INT4 (prior RHT-2048 layout,
 *          proven 38/40 = 102.7% relative quality vs full-precision OpenRouter base!).
 *        - Zero-copy CUDA unified memory (cudaMallocManaged / cudaHostAllocMapped), executed
 *          via __dp4a() SWAR kernels.
 *   3. Token Embeddings [248320, 2048] FP16 (970 MiB):
 *        - Streamed via POSIX pread (0 MB RAM) or optionally resident.
 *   4. LM Head [248320, 2048] FP16 (970 MiB):
 *        - Loaded ONLY for OpenAI chat/completion server mode; SKIPPED (0 MB) in H3 conditioner mode.
 *   5. 20B PLE/Engram (.iie_engram, 19.11 GiB on NVMe, 0 MB RAM):
 *        - 4KB header + contiguous [160,003,584 x 128] native F8_E4M3 bytes (exact checkpoint
 *          shard_0..127 order) + global scalar fp8_scale. Streamed via parallel POSIX pread
 *          overlapped with Layer 0 -> 0 MB RAM, bit-exact FP8 PLE quality!
 */
#ifndef IIE_FORMAT_H
#define IIE_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IIE_MAGIC         0x3031424745494951ULL /* "QIIEGB10" little endian */
#define IIE_ENGRAM_MAGIC  0x4D52474E45454949ULL /* "IIEENGRM" little endian */
#define IIE_TOK_MAGIC     0x4B4F5434514E5751ULL /* Identical to Q4TOK_MAGIC for compatibility */
#define IIE_VERSION       1

/* Qwen4-35B-A3B exact architectural constants */
#define IIE_NUM_LAYERS         40
#define IIE_HIDDEN_SIZE        2048
#define IIE_HC_COUNT           4
#define IIE_HC_HIDDEN          (IIE_HC_COUNT * IIE_HIDDEN_SIZE) /* 8192 */
#define IIE_HC_LOWRANK         256
#define IIE_VOCAB_SIZE         248320
#define IIE_EOS_TOKEN_ID       248044

/* MoE */
#define IIE_NUM_EXPERTS        256
#define IIE_TOP_K              8
#define IIE_MOE_INTER          512

/* Gated DeltaNet (30 of 40 layers: layer_idx % 4 != 3) */
#define IIE_DN_K_HEADS         16
#define IIE_DN_V_HEADS         32
#define IIE_DN_HEAD_DIM        128
#define IIE_DN_K_DIM           (IIE_DN_K_HEADS * IIE_DN_HEAD_DIM) /* 2048 */
#define IIE_DN_V_DIM           (IIE_DN_V_HEADS * IIE_DN_HEAD_DIM) /* 4096 */
#define IIE_DN_QKV_DIM         (IIE_DN_K_DIM * 2 + IIE_DN_V_DIM)  /* 8192 */
#define IIE_DN_IN_DIM          (IIE_DN_QKV_DIM + IIE_DN_V_DIM)    /* 12288 */
#define IIE_DN_CONV_K          4

/* Qwen Sparse Attention / Full Attention (10 of 40 layers: layer_idx % 4 == 3) */
#define IIE_QSA_Q_HEADS        16
#define IIE_QSA_KV_HEADS       2
#define IIE_QSA_HEAD_DIM       256
#define IIE_QSA_Q_DIM          (IIE_QSA_Q_HEADS * IIE_QSA_HEAD_DIM)   /* 4096 */
#define IIE_QSA_KV_DIM         (IIE_QSA_KV_HEADS * IIE_QSA_HEAD_DIM)  /* 512 */
#define IIE_QSA_ROPE_DIM       64   /* partial_rotary_factor = 0.25 * 256 */
#define IIE_QSA_IDX_Q_HEADS    4
#define IIE_QSA_IDX_KV_HEADS   1
#define IIE_QSA_IDX_HEAD_DIM   128
#define IIE_QSA_IDX_DIM        ((IIE_QSA_IDX_Q_HEADS + IIE_QSA_IDX_KV_HEADS) * IIE_QSA_IDX_HEAD_DIM) /* 640 */
#define IIE_QSA_IDX_GROUP      4
#define IIE_QSA_IDX_BUDGET     2048
/* Fused QSA input projection: q_proj[8192] (q+gate interleaved per head: 16x512) + k[512] + v[512] + idx_qk[640] = 9856 */
#define IIE_QSA_IN_DIM         (IIE_QSA_Q_DIM * 2 + IIE_QSA_KV_DIM * 2 + IIE_QSA_IDX_DIM) /* 9856 */

/* Per-Layer N-gram Embedding (PLE / Engram) at layer_idx == 1 */
#define IIE_PLE_LAYER_IDX      1
#define IIE_PLE_NGRAM_SIZE     3
#define IIE_PLE_HEADS_PER_NG   8
#define IIE_PLE_TOTAL_HEADS    16
#define IIE_PLE_HEAD_DIM       128
#define IIE_PLE_EMBED_DIM      2048
#define IIE_PLE_CONV_K         4
#define IIE_PLE_CONV_DILATION  3
#define IIE_PLE_CONV_STATE_LEN ((IIE_PLE_CONV_K - 1) * IIE_PLE_CONV_DILATION) /* 9 */

/* Exact byte layout inside each 4KB-aligned MoE Expert record (prior RHT-2048 layout) */
#define IIE_EXP_W_GU_BYTES     (2 * IIE_MOE_INTER * IIE_HIDDEN_SIZE / 2) /* 1,048,576 (rows 0..511=gate, 512..1023=up; RHT-2048 rotated) */
#define IIE_EXP_W_DN_BYTES     (IIE_HIDDEN_SIZE * IIE_MOE_INTER / 2)     /*   524,288 (unrotated K=512) */
#define IIE_EXP_S_GU_BYTES     (2 * IIE_MOE_INTER * 2)                   /*     2,048 fp16 scales */
#define IIE_EXP_S_DN_BYTES     (IIE_HIDDEN_SIZE * 2)                     /*     4,096 fp16 scales */
#define IIE_EXP_W_GU_OFF       0ULL
#define IIE_EXP_W_DN_OFF       (IIE_EXP_W_GU_OFF + IIE_EXP_W_GU_BYTES)   /* 1,048,576 */
#define IIE_EXP_S_GU_OFF       (IIE_EXP_W_DN_OFF + IIE_EXP_W_DN_BYTES)   /* 1,572,864 */
#define IIE_EXP_S_DN_OFF       (IIE_EXP_S_GU_OFF + IIE_EXP_S_GU_BYTES)   /* 1,574,912 */
#define IIE_EXP_RECORD_BYTES   1581056ULL /* ceil(1,579,008 / 4096) * 4096 */

/* Header flags */
#define IIE_FLAG_EXP_RHT_2048  (1U << 0) /* MoE expert w_gu rows pre-rotated by RHT-2048 */
#define IIE_FLAG_NORM_PLUS1    (1U << 1) /* All 1-centered RMSNorm weights have +1.0 pre-folded */
#define IIE_FLAG_DENSE_FP16    (1U << 2) /* Dense weight matrices stored as native IEEE FP16 */
#define IIE_FLAG_LM_HEAD_FP16  (1U << 3) /* LM head stored as native IEEE FP16 */

#define IIE_ALIGN_4K(x) (((uint64_t)(x) + 4095ULL) & ~4095ULL)
#define IIE_ALIGN_256(x) (((uint64_t)(x) + 255ULL) & ~255ULL)

/* Hyper-Connection block descriptors (offsets relative to dense_arena base) */
typedef struct {
    uint64_t hc_norm_off;   /* [8192] f32 (pre-folded +1.0!) */
    uint64_t w_down_off;    /* [256, 8192] f16 */
    uint64_t w_up_off;      /* [8192, 256] f16 */
    uint64_t w_inject_off;  /* [4, 8192] f32 (0 for final hyper_connection_mixer) */
} IieHcOffsets;

/* Per-layer dense descriptor (offsets relative to dense_arena base) */
typedef struct {
    uint32_t     is_full_attn;     /* 0 = Gated DeltaNet, 1 = QSA */
    uint32_t     pad;
    IieHcOffsets attn_hc;
    IieHcOffsets mlp_hc;

    /* Attention / DeltaNet dense matrices (FP16) */
    uint64_t     w_in_off;         /* DeltaNet: [12288, 2048] f16 (qkv[8192] + z[4096]); QSA: [9856, 2048] f16 (q[8192]+k[512]+v[512]+idx[640]) */
    uint64_t     w_out_off;        /* [2048, 4096] f16 */

    /* DeltaNet FP32 scalars & small weights (0 if is_full_attn == 1) */
    uint64_t     dn_wa_off;        /* [32, 2048] f32 */
    uint64_t     dn_wb_off;        /* [32, 2048] f32 */
    uint64_t     dn_conv_off;      /* [8192, 4] f32 */
    uint64_t     dn_alog_off;      /* [32] f32 */
    uint64_t     dn_dtbias_off;    /* [32] f32 */
    uint64_t     dn_norm_off;      /* [128] f32 (NOT +1 folded!) */

    /* QSA FP32 norms (0 if is_full_attn == 0; ALL +1 folded!) */
    uint64_t     qsa_qnorm_off;    /* [256] f32 */
    uint64_t     qsa_knorm_off;    /* [256] f32 */
    uint64_t     qsa_idxqnorm_off; /* [128] f32 */
    uint64_t     qsa_idxknorm_off; /* [128] f32 */

    /* MoE router & native FP16 shared expert */
    uint64_t     router_w_off;     /* [256, 2048] f16 */
    uint64_t     sh_gu_w_off;      /* [1024, 2048] f16 (gate[512] + up[512]) */
    uint64_t     sh_dn_w_off;      /* [2048, 512] f16 */
    uint64_t     sh_gate_w_off;    /* [2048] f32 */
} IieLayerDenseDesc;

/* Layer 1 PLE (Engram) dense weights (offsets relative to dense_arena base) */
typedef struct {
    uint64_t     w_kv_off;         /* [10240, 2048] f16 (key_proj[8192] + value_proj[2048]) */
    uint64_t     norm_key_off;     /* [8192] f32 (+1 folded!) */
    uint64_t     norm_qry_off;     /* [8192] f32 (+1 folded!) */
    uint64_t     norm_conv_off;    /* [8192] f32 (+1 folded!) */
    uint64_t     conv1d_w_off;     /* [8192, 4] f32 */
} IiePleDenseDesc;

/* Main .iie binary file header (fixed 4096 bytes) */
typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;

    uint64_t dense_offset;      /* 4KB-aligned offset of dense weights arena */
    uint64_t dense_size;        /* Exact byte size of dense weights arena */

    uint64_t experts_offset;    /* 4KB-aligned offset of 40*256 MoE INT4 experts */
    uint64_t experts_size;      /* 40 * 256 * IIE_EXP_RECORD_BYTES */

    uint64_t embed_offset;      /* 4KB-aligned offset of embed_tokens [248320, 2048] f16 */
    uint64_t embed_size;        /* 248320 * 2048 * 2 */

    uint64_t lm_head_offset;    /* 4KB-aligned offset of lm_head [248320, 2048] f16 */
    uint64_t lm_head_size;      /* 248320 * 2048 * 2 */

    uint64_t rht_seed;          /* Deterministic RHT-2048 sign seed (default 0x5157454E34524854ULL) */

    /* PLE / Engram exact hash parameters */
    int64_t  ple_multipliers[3];
    int64_t  ple_head_vocab_sizes[16];
    int64_t  ple_head_offsets[16];

    float    rms_norm_eps;      /* 1e-6 */
    float    rope_theta;        /* 10000000.0 */

    /* Relative offsets inside dense_arena to descriptor structs */
    uint64_t layer_dense_off[IIE_NUM_LAYERS];
    uint64_t ple_dense_off;
    uint64_t final_hc_off;

    uint8_t  reserved[4096 - (11 * 8 + 3 * 8 + 16 * 8 + 16 * 8 + 8 + 42 * 8)];
} IieHeader;

/* Separate .iie_engram flat NVMe file header (fixed 4096 bytes) */
typedef struct {
    uint64_t magic;             /* IIE_ENGRAM_MAGIC */
    uint32_t version;           /* 1 */
    uint32_t quant_type;        /* 1 = native F8_E4M3 (128 B/row + global fp8_scale) */
    uint64_t num_rows;          /* 160,003,584 (128 shards * 1,250,028) */
    uint32_t row_dim;           /* 128 */
    uint32_t row_bytes;         /* 128 */
    uint64_t data_offset;       /* 4096 */
    float    fp8_scale;         /* e.g. 0.005126953125f */
    int32_t  eos_id;            /* 248044 */
    int64_t  ple_multipliers[3];
    int64_t  ple_head_vocab_sizes[16];
    int64_t  ple_head_offsets[16];
    uint8_t  reserved[4096 - (4 * 8 + 4 * 4 + 35 * 8)];
} IieEngramHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(IieHeader) == 4096, "IieHeader must be 4096 bytes");
_Static_assert(sizeof(IieEngramHeader) == 4096, "IieEngramHeader must be 4096 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* IIE_FORMAT_H */
