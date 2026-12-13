/*
 * iie_h3_api.h - Stable C ABI for MiniMax-H3 33B Native C++/CUDA Engine (`libiie_h3_c.so`)
 *
 * Mirrors `iie-gb10/include/iie_api.h` for drop-in ctypes integration into
 * `server/hyperbridge_h3_server.py` (`--dit-backend native_c`).
 */
#ifndef IIE_H3_API_H
#define IIE_H3_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define IIE_H3_API __attribute__((visibility("default")))
#else
#  define IIE_H3_API
#endif

typedef struct iie_h3_engine iie_h3_engine_t;

typedef struct {
    const char* model_iie_path;   /* Packed .iie binary (transformer or transformer_ref) */
    int         device_id;        /* CUDA device index (default 0) */
    int         max_seq_len;      /* Scratch arena pre-allocation cap (e.g. 60000 for 1080p) */
    int         sol_dense_steps;  /* Default 10 for 50-step GeoShrink, 3 for 12-step Turbo-v4 */
    int         sol_min_seq_len;  /* Default 10000 */
    float       sol_tau;          /* Default 1.0f */
    int         e1_rank_k;        /* Default 8 (0 to disable) */
    float       e1_alpha;         /* Default 1.0f */
    int         enable_cuda_graph;/* 1 = capture per-S dense/sparse CUDA graphs */
} iie_h3_params_t;

typedef struct {
    /* Packed sequence geometry (caller passes exact FastVideo layout arrays: T2VA, FL2VA, Ref2VA!) */
    int            seq_len;
    int            num_text;
    int            num_video;
    int            num_audio;
    int            v_start;              /* num_condition_video_rows (spans 1..6 ref images!) */
    int            a_start;              /* num_condition_audio_rows (E1 NEVER touches < a_start!) */
    const int32_t* text_indices;         /* [num_text] */
    const int32_t* video_indices;        /* [num_video] */
    const int32_t* audio_indices;        /* [num_audio] */
    const uint8_t* token_tags;           /* [seq_len] in {0=video, 1=text, 2=audio} */
    const double*  position_ids_f64;     /* [seq_len, 3] */

    /* Schedule & solver controls */
    int            num_steps;            /* Length of sigmas_v - 1 (e.g. 49 for steps=50, 12 for Turbo-v4) */
    const float*   sigmas_v;             /* [num_steps + 1], ending in 0.0f */
    const float*   sigmas_a;             /* [num_steps + 1], ending in 0.0f */
    const uint8_t* anchor_mask;          /* [num_steps] (1 = exact NFE, 0 = GeoShrink skip) */
    float          cond_video_noise_aug; /* MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999f */
    float          geoshrink_rho;        /* 1.5f */
    float          postcache_alpha;      /* 0.5f */

    /* Runtime-tunable controls (NEVER hard-baked!) */
    float          e1_alpha;             /* <0 uses engine default; 0.0="off", 1.0="normal", 1.25="strict" */
    int            sol_dense_steps_override; /* >=0 overrides engine default (10 final_cinema, 3 previs_fast) */
} iie_h3_denoise_req_t;

typedef struct {
    int      seq_len;
    int      num_steps;
    int      computed_steps;
    int      skipped_steps;
    int      dense_layer_calls;
    int      sparse_layer_calls;
    double   cold_load_ms;
    double   refiner_ms;
    double   denoise_ms;
    double   sec_per_nfe;
    double   weight_arena_gib;
    double   scratch_arena_gib;
    double   peak_cuda_gib;
    int      used_cuda_graph;
} iie_h3_stats_t;

IIE_H3_API iie_h3_params_t  iie_h3_default_params(void);
IIE_H3_API iie_h3_engine_t* iie_h3_create(const iie_h3_params_t* params);
IIE_H3_API int              iie_h3_reload(iie_h3_engine_t* eng, const char* model_iie_path, double* out_reload_ms);
IIE_H3_API void             iie_h3_destroy(iie_h3_engine_t* eng);

/*
 * Run complete MiniMax-H3 denoising trajectory (TokenRefiner + 3D RoPE + 50L DiT + Sol-Attn + E1 + GeoShrink/PoSTCache).
 * Returns 0 on success, negative error code on failure.
 */
IIE_H3_API int iie_h3_denoise(
    iie_h3_engine_t*            eng,
    const uint16_t*             enc_bf16,      /* [num_text, 5120] BF16 from HyperBridge-AV */
    const float*                v_rows_init,   /* [num_video, 96] FP32 */
    const float*                a_rows_init,   /* [num_audio, 32] FP32 */
    const iie_h3_denoise_req_t* req,
    float*                      v_rows_out,    /* [num_video - v_start, 96] FP32 */
    float*                      a_rows_out,    /* [num_audio - a_start, 32] FP32 */
    iie_h3_stats_t*             out_stats
);

/*
 * Single-step forward API (useful for parity testing, CFG, or custom external solvers).
 * Runs one 50-layer DiT forward on provided packed latents & pre-encoded text embeddings.
 */
IIE_H3_API int iie_h3_forward_step(
    iie_h3_engine_t*  eng,
    const uint16_t*   enc_bf16,         /* [num_text, 5120] BF16 (cached across calls if same ptr/hash) */
    const float*      v_rows_f32,       /* [num_video, 96] FP32 */
    const float*      a_rows_f32,       /* [num_audio, 32] FP32 */
    int               seq_len,
    int               num_text,
    int               num_video,
    int               num_audio,
    int               v_start,
    int               a_start,
    const int32_t*    text_indices,
    const int32_t*    video_indices,
    const int32_t*    audio_indices,
    const uint8_t*    token_tags,
    const double*     position_ids_f64,
    int               num_unique_ts,
    const float*      unique_ts,        /* [num_unique_ts] */
    const int32_t*    timestep_indices, /* [seq_len] */
    int               use_sparse_attn,  /* 0 = all dense, 1 = Sol-Attn on middle blocks 2..47 */
    float             e1_alpha,         /* 0.0 = off */
    float*            v_vel_out,        /* [num_video, 96] FP32 */
    float*            a_vel_out,        /* [num_audio, 32] FP32 */
    double*           out_step_ms
);

IIE_H3_API const char* iie_h3_version(void);
IIE_H3_API const char* iie_h3_model_info(iie_h3_engine_t* eng);

#ifdef __cplusplus
}
#endif

#endif /* IIE_H3_API_H */
