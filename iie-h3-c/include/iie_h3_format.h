/*
 * iie_h3_format.h - Canonical Bare-Metal Binary Format for MiniMax-H3 33B DiT (`iie-h3-c`)
 *
 * Target Hardware: NVIDIA GB10 (Blackwell sm_121, CUDA 13.0, 128 GB unified LPDDR5X)
 * Precision Layout (`nvlabs_fp8_no_fc2` + Rank-24 FoldedAdaLN):
 *   - Globals (`proj_in/out`, `audio_proj_in/out`, `time_embedder`): FP32
 *   - `context_embedder`, `norm_out`, `V_24`, 2-layer `token_refiner`: BF16 (V_24 also stored FP32)
 *   - 4 Boundary Transformer Blocks (`{0, 1, 48, 49}`): Pure BF16
 *   - 46 Middle Transformer Blocks (`{2..47}`):
 *       * `qkv` ([21504, 5376]), `to_out` ([5376, 7168]), `fc1` ([28672, 5376]): Per-tensor FP8 E4M3 + FP32 scale_b
 *       * `fc2` ([5376, 14336]): ALWAYS PURE BF16 (never quantized!)
 *   - All 50 `adaln_proj.linear`: Rank-24 Folded `[96768, 24]` BF16 + `[96768]` BF16 bias
 *   - Exp E1 Audio-Only Music Abliteration Basis: 6 x [5376, 16] FP32 (blocks {34,38,42,46,49} + audio_proj_out_in)
 *   - Total single contiguous payload: ~24.52 GiB (4KB section aligned, 256B matrix aligned)
 */
#ifndef IIE_H3_FORMAT_H
#define IIE_H3_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IIE_H3_MAGIC                  0x3348454949544E49ULL /* "INTIIEH3" little-endian */
#define IIE_H3_VERSION                1U

/* MiniMax-H3 33B exact architectural constants */
#define IIE_H3_HIDDEN_SIZE            5376
#define IIE_H3_NUM_LAYERS             50
#define IIE_H3_NUM_REFINER_LAYERS     2
#define IIE_H3_NUM_HEADS              56
#define IIE_H3_HEAD_DIM               128
#define IIE_H3_ATTN_DIM               (IIE_H3_NUM_HEADS * IIE_H3_HEAD_DIM)     /* 7168 */
#define IIE_H3_QKV_DIM                (3 * IIE_H3_ATTN_DIM)                    /* 21504 */
#define IIE_H3_FFN_DIM                14336
#define IIE_H3_FC1_DIM                (2 * IIE_H3_FFN_DIM)                     /* 28672 */
#define IIE_H3_TEXT_DIM               5120
#define IIE_H3_VIDEO_PATCH_DIM        96    /* 24 * 1 * 2 * 2 */
#define IIE_H3_AUDIO_IN_CHANNELS      32
#define IIE_H3_FREQ_DIM               256
#define IIE_H3_TIME_EMBED_HIDDEN      5376
#define IIE_H3_TIME_EMBED_DIM         2688
#define IIE_H3_MODALITY_NUM           3
#define IIE_H3_ADALN_OUT_DIM          (6 * IIE_H3_HIDDEN_SIZE * IIE_H3_MODALITY_NUM) /* 96768 */
#define IIE_H3_ADALN_RANK             24
#define IIE_H3_ROPE_FREQ_DIM          16
#define IIE_H3_ROPE_DIM               96    /* 3 * 16 * 2 */
#define IIE_H3_E1_MAX_K               16
#define IIE_H3_E1_MAX_HOOKS           8

#define IIE_H3_BOUNDARY_MASK_DEFAULT  0x0003000000000003ULL /* bits 0, 1, 48, 49 */

/* Header feature flags */
#define IIE_H3_FLAG_FP8_NO_FC2        (1U << 0)
#define IIE_H3_FLAG_FOLDED_ADALN_24   (1U << 1)
#define IIE_H3_FLAG_E1_BASIS          (1U << 2)
#define IIE_H3_FLAG_FC1_PAIRED_SWIGLU (1U << 3)
#define IIE_H3_FLAG_LORAS_MERGED      (1U << 4)
#define IIE_H3_FLAG_REF2VA            (1U << 5)

#define IIE_H3_ALIGN_256(x) (((uint64_t)(x) + 255ULL) & ~255ULL)
#define IIE_H3_ALIGN_4K(x)  (((uint64_t)(x) + 4095ULL) & ~4095ULL)

/*
 * All offsets inside the descriptor structs below are byte offsets relative to
 * the start of the contiguous weight payload (`file_offset = header.payload_offset + off`,
 * `device_ptr = (uint8_t*)d_weight_arena + off`).
 */

typedef struct {
    /* FP32 modules (`_keep_in_fp32_modules`) */
    uint64_t proj_in_w_off;           /* [5376, 96]   FP32 */
    uint64_t proj_in_b_off;           /* [5376]       FP32 */
    uint64_t proj_out_w_off;          /* [96, 5376]   FP32 */
    uint64_t proj_out_b_off;          /* [96]         FP32 */
    uint64_t audio_proj_in_w_off;     /* [5376, 32]   FP32 */
    uint64_t audio_proj_in_b_off;     /* [5376]       FP32 */
    uint64_t audio_proj_out_w_off;    /* [32, 5376]   FP32 */
    uint64_t audio_proj_out_b_off;    /* [32]         FP32 */
    uint64_t time_fc1_w_off;          /* [5376, 256]  FP32 */
    uint64_t time_fc1_b_off;          /* [5376]       FP32 */
    uint64_t time_fc2_w_off;          /* [2688, 5376] FP32 */
    uint64_t time_fc2_b_off;          /* [2688]       FP32 */

    /* BF16 conditioning & output norm */
    uint64_t context_embed_w_off;     /* [5376, 5120] BF16 */
    uint64_t context_embed_b_off;     /* [5376]       BF16 */
    uint64_t norm_out_w_off;          /* [5376]       BF16 */
    uint64_t norm_out_lin_w_off;      /* [10752, 2688] BF16 */
    uint64_t norm_out_lin_b_off;      /* [10752]      BF16 */

    /* Rank-24 FoldedAdaLN right-singular basis V_24 [24, 2688] */
    uint64_t adaln_v_basis_bf16_off;  /* [24, 2688]   BF16 (exact match to FoldedAdaLNLinear.v_basis_T.T) */
    uint64_t adaln_v_basis_f32_off;   /* [24, 2688]   FP32 */
    uint64_t reserved[5];
} IieH3GlobalsDesc; /* 24 * 8 = 192 bytes */

typedef struct {
    uint64_t norm1_w_off;             /* [5376]        BF16 */
    uint64_t norm2_w_off;             /* [5376]        BF16 */
    uint64_t norm_q_w_off;            /* [128]         BF16 */
    uint64_t norm_k_w_off;            /* [128]         BF16 */
    uint64_t qkv_w_off;               /* [21504, 5376] BF16 (fused [W_q; W_k; W_v]) */
    uint64_t out_w_off;               /* [5376, 7168]  BF16 */
    uint64_t fc1_w_off;               /* [28672, 5376] BF16 ([val; gate]) */
    uint64_t fc2_w_off;               /* [5376, 14336] BF16 */
} IieH3RefinerBlockDesc; /* 64 bytes */

typedef struct {
    IieH3RefinerBlockDesc blocks[IIE_H3_NUM_REFINER_LAYERS]; /* 128 bytes */
    uint64_t final_norm_w_off;        /* [5376] BF16 */
    uint64_t reserved[3];
} IieH3RefinerDesc; /* 160 bytes */

typedef struct {
    uint32_t block_idx;               /* 0..49 */
    uint32_t is_fp8;                  /* 0 = BF16 boundary block, 1 = FP8 E4M3 (qkv, to_out, fc1; fc2 ALWAYS BF16) */

    uint64_t norm1_w_off;             /* [5376]        BF16 */
    uint64_t norm2_w_off;             /* [5376]        BF16 */
    uint64_t norm_q_w_off;            /* [128]         BF16 */
    uint64_t norm_k_w_off;            /* [128]         BF16 */

    uint64_t qkv_w_off;               /* [21504, 5376] FP8 (if is_fp8) or BF16 */
    uint64_t out_w_off;               /* [5376, 7168]  FP8 (if is_fp8) or BF16 */
    uint64_t fc1_w_off;               /* [28672, 5376] FP8 (if is_fp8) or BF16 */
    uint64_t fc2_w_off;               /* [5376, 14336] ALWAYS BF16 */

    uint64_t adaln_w_folded_off;      /* [96768, 24]   BF16 */
    uint64_t adaln_bias_off;          /* [96768]       BF16 */

    /* Device-resident FP32 scale scalars (0 if is_fp8 == 0) */
    uint64_t qkv_scale_off;           /* float[1] in device arena */
    uint64_t out_scale_off;           /* float[1] in device arena */
    uint64_t fc1_scale_off;           /* float[1] in device arena */

    /* Host-readable copies of weight scales */
    float    qkv_scale_val;
    float    out_scale_val;
    float    fc1_scale_val;
    float    pad_f;
} IieH3BlockDesc; /* 128 bytes */

typedef struct {
    uint32_t num_block_hooks;                 /* 5 for {34, 38, 42, 46, 49} */
    uint32_t max_k;                           /* 16 */
    int32_t  hook_blocks[IIE_H3_E1_MAX_HOOKS];/* {34, 38, 42, 46, 49, -1, -1, -1} */
    uint64_t block_u_off[IIE_H3_E1_MAX_HOOKS];/* Each [5376, max_k] FP32 row-major */
    uint64_t out_u_off;                       /* audio_proj_out_in [5376, max_k] FP32 row-major */
    uint64_t reserved[3];
} IieH3E1Desc; /* 136 bytes */

/* Fixed 4096-byte binary header at file offset 0 */
typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;

    /* Architecture */
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_refiner_layers;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t ffn_dim;
    uint32_t text_dim;
    uint32_t video_patch_dim;
    uint32_t audio_in_channels;
    uint32_t freq_dim;
    uint32_t time_embed_hidden_dim;
    uint32_t time_embed_dim;
    uint32_t adaln_rank;
    uint32_t e1_max_k;
    uint32_t rope_freq_dim;
    uint32_t fc1_pair_tile_n;

    float    rope_theta;
    float    norm_eps;
    float    qk_norm_eps;
    float    final_norm_eps;

    uint64_t boundary_bf16_mask;

    /* Payload & section layout (all offsets except payload_offset are relative to payload_offset) */
    uint64_t payload_offset;          /* 4096 */
    uint64_t payload_size;            /* 4KB-aligned total weight arena bytes */

    uint64_t globals_desc_off;        /* offset of IieH3GlobalsDesc inside payload */
    uint64_t globals_size;

    uint64_t refiner_desc_off;        /* offset of IieH3RefinerDesc inside payload */
    uint64_t refiner_size;

    uint64_t blocks_desc_off;         /* offset of IieH3BlockDesc[50] inside payload */
    uint64_t blocks_data_off;
    uint64_t blocks_data_size;

    uint64_t e1_desc_off;             /* offset of IieH3E1Desc inside payload (UINT64_MAX if absent) */
    uint64_t e1_size;

    /* Checksums & metadata */
    uint32_t header_crc32;            /* IEEE CRC32 of header with this field = 0 */
    uint32_t payload_crc32;           /* IEEE CRC32 of payload[0..payload_size) */
    uint8_t  payload_sha256[32];      /* SHA-256 digest of payload */
    char     model_tag[64];           /* Short preset identifier */
    char     lora_manifest[512];      /* Null-terminated manifest of merged LoRAs + checkpoint */

    /* Fixed total size = 4096 bytes */
    uint8_t  reserved[4096 - (16 + 16*4 + 4*4 + 12*8 + 8 + 32 + 64 + 512)];
} IieH3Header;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(IieH3Header) == 4096, "IieH3Header must be exactly 4096 bytes");
_Static_assert(sizeof(IieH3BlockDesc) == 128, "IieH3BlockDesc must be 128 bytes");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(IieH3Header) == 4096, "IieH3Header must be exactly 4096 bytes");
static_assert(sizeof(IieH3BlockDesc) == 128, "IieH3BlockDesc must be 128 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* IIE_H3_FORMAT_H */
