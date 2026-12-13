/*
 * model_gb10.h - Bare-Metal Qwen4-35B-A3B + 20B Native-FP8 PLE Orchestrator for NVIDIA GB10
 */
#ifndef IIE_MODEL_GB10_H
#define IIE_MODEL_GB10_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "../include/iie_format.h"
#include "gpu_cuda.h"
#include "engram_nvme.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t tokens_processed;
    double   t_embed_us;
    double   t_ple_us;
    double   t_layers_us;
    double   t_final_hc_us;
    double   t_lm_head_us;
} IieModelStats;

typedef struct {
    IieHeader         hdr;
    IieLayerDenseDesc layers[IIE_NUM_LAYERS];
    IiePleDenseDesc   ple_desc;
    IieHcOffsets      final_hc;

    /* Unified memory weights */
    uint8_t*          dense_arena;   /* ~3.2 GiB */
    uint8_t*          experts_arena; /* 15.08 GiB */
    uint16_t*         lm_head_f16;   /* ~970 MiB (NULL when load_lm_head==0!) */
    uint16_t*         embed_f16;     /* ~970 MiB (NULL when resident_embed==0 -> 0-RAM pread!) */
    uint16_t*         embed_stage;   /* [max_batch * 2048] unified memory staging for pread */
    int               embed_fd;

    /* CUDA execution context */
    IieCudaCtx*       cuda;

    /* Zero-RAM async NVMe 20B Engram streamer */
    IieEngramStreamer engram;
    bool              has_engram;

    /* Runtime sequence state */
    int               max_ctx;
    int               pos;
    int32_t           tok_m2;
    int32_t           tok_m1;

    /* Telemetry & device info */
    double            gpu_mem_mb;
    char              device_name[128];
    int               sm_count;
    IieModelStats     stats;
} IieModel;

bool    iie_model_load(
    IieModel*   m,
    const char* model_path,
    const char* engram_path,
    int         max_ctx,
    bool        load_lm_head,
    bool        resident_embed,
    int         num_io_threads,
    int         device_id
);

void    iie_model_free(IieModel* m);
void    iie_model_reset_state(IieModel* m);

/* Read [T, 2048] FP32 embeddings from embed_tokens */
bool    iie_model_embed_tokens(IieModel* m, const int32_t* tokens, int T, float* out_f32);

/* Single-token decode step (async Engram pread overlapped with Layer 0 on GPU!) */
bool    iie_model_forward_token(IieModel* m, int32_t token_id, bool compute_logits);

/* Batched forward / prefill / multi-layer HC extractor */
bool    iie_model_forward_batch(
    IieModel*      m,
    const int32_t* tokens,            /* [T] (may be NULL only if custom_embeds_f32 != NULL) */
    int            T,
    const float*   custom_embeds_f32, /* optional [T, 2048] FP32 embeddings */
    uint64_t       tap_layer_mask,    /* bitmask of layers 0..39 to capture post-MLP [T, 8192] */
    int            out_fp16,          /* 0 = FP32, 1 = FP16 */
    void*          out_tapped_hc,     /* [popcount(mask), T, 8192] or NULL */
    float*         out_final_hidden,  /* optional [T, 2048] FP32 */
    bool           compute_last_logits
);

/* Sampling with greedy / temperature / top-k / top-p / OpenAI presence_penalty */
int32_t iie_sample_token(
    const float*   logits,
    int            vocab_size,
    float          temperature,
    int            top_k,
    float          top_p,
    float          presence_penalty,
    const int32_t* seen_tokens,
    int            num_seen,
    uint64_t*      rng_state
);

void    iie_model_print_stats(const IieModel* m);

/* IEEE-754 FP16 <-> FP32 scalar helper */
float   iie_fp16_to_f32(uint16_t h);
uint16_t iie_f32_to_fp16(float f);

#ifdef __cplusplus
}
#endif

#endif /* IIE_MODEL_GB10_H */
