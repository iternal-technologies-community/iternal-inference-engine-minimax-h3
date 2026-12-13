/*
 * iie_api.h - Stable C ABI for Iternal Inference Engine on NVIDIA GB10 (libiie_gb10.so)
 *
 * Dual-purpose bare-metal CUDA 13.0 (sm_121) Qwen4-35B-A3B + 20B Native-FP8 PLE Engine:
 *   1. MiniMax-H3 Multi-Layer 8,192-d 4-Stream Hyper-Connection Extractor (`iie_extract_layers`)
 *      with optional custom ViT embeddings (FL2VA) and zero-RAM LM head skipping (~18.3 GiB total).
 *   2. Production OpenAI-compatible `:8080` Chat & Completion Server (`iie_generate`).
 */
#ifndef IIE_API_H
#define IIE_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define IIE_API __attribute__((visibility("default")))
#else
#  define IIE_API
#endif

typedef struct iie_engine iie_engine_t;

typedef struct {
    const char* model_path;       /* Path to packed .iie binary */
    const char* engram_path;      /* Path to 20B Native-FP8 .iie_engram (NULL/"" to disable) */
    const char* tokenizer_path;   /* Path to tokenizer.q4tok (optional if only using token IDs) */
    int         max_ctx;          /* Max context window (default: 8192; auto YaRN > 262144) */
    int         load_lm_head;     /* 1 = load FP16 lm_head (970 MiB, chat/server); 0 = skip (H3 mode) */
    int         resident_embed;   /* 0 = 0-RAM NVMe pread (default); 1 = preload embed_tokens (970 MiB) */
    int         num_io_threads;   /* Async Engram NVMe pthread pool size (default: 16) */
    int         device_id;        /* CUDA device index (default: 0) */
} iie_params_t;

typedef struct {
    int         max_tokens;        /* Max generated tokens (default: 256) */
    float       temperature;       /* 0.0 = greedy deterministic */
    int         top_k;             /* Default: 20 */
    float       top_p;             /* Default: 0.80 */
    float       presence_penalty;  /* Default: 0.0 (OpenAI presence_penalty for seen generated tokens) */
    int         raw_prompt;        /* 0 = apply Qwen4 ChatML template; 1 = raw prompt */
    const char* system_prompt;     /* Optional system prompt (NULL/"" for none) */
    const char* thinking;          /* "off"/"none" (default) or "low"/"high"/"xhigh" */
    uint64_t    seed;              /* Sampling RNG seed (0 = default fixed seed) */
} iie_gen_params_t;

typedef struct {
    int      prompt_tokens;
    int      generated_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   prefill_tok_s;
    double   decode_tok_s;
    double   engram_nvme_wait_ms;
    double   gpu_mem_mb;
} iie_gen_stats_t;

/* Streaming callback invoked for each decoded UTF-8 piece. Return 0 to continue, non-zero to stop. */
typedef int (*iie_token_cb)(const char* piece_utf8, int piece_len, void* user_data);

/* Return sensible defaults */
IIE_API iie_params_t     iie_default_params(void);
IIE_API iie_gen_params_t iie_default_gen_params(void);

/* Lifecycle */
IIE_API iie_engine_t*    iie_engine_create(const iie_params_t* params);
IIE_API void             iie_engine_destroy(iie_engine_t* eng);
IIE_API void             iie_engine_reset(iie_engine_t* eng);

/* Tokenization helpers */
IIE_API int              iie_tokenize(iie_engine_t* eng, const char* text, int32_t* out_ids, int max_ids);
IIE_API int              iie_decode_token(iie_engine_t* eng, int32_t id, char* out_buf, int out_cap);
IIE_API int              iie_format_chat(
    iie_engine_t* eng,
    const char*   system_prompt,
    const char*   user_prompt,
    const char*   thinking_mode,
    int32_t*      out_ids,
    int           max_ids
);

/* Look up FP32 token embeddings [num_tokens, 2048] from embed_tokens (useful for ViT/FL2VA fusion).
 * Returns 0 on success, negative on error. */
IIE_API int              iie_embed_tokens(
    iie_engine_t*  eng,
    const int32_t* tokens,
    int            num_tokens,
    float*         out_embeds_f32
);

/*
 * MiniMax-H3 Multi-Layer 8,192-d 4-Stream Hyper-Connection Extractor:
 *   - Resets recurrent/KV state and runs exact batched forward over `num_tokens` tokens.
 *   - `tokens`: [num_tokens] int32 token IDs (used for embed_tokens AND Layer-1 PLE n-gram hashing).
 *     May be NULL ONLY if `custom_embeds_f32 != NULL` (PLE then receives eos_id).
 *   - `custom_embeds_f32`: optional [num_tokens * 2048] FP32 embeddings overriding embed_tokens
 *     (e.g., FL2VA ViT image embeddings spliced with text embeddings). Pass NULL for pure text.
 *   - `tap_layer_mask`: 64-bit bitmask of layers 0..39 to tap right AFTER each layer's MLP HC inject.
 *     Example: bits {3,7,11,15,19,23,27,31,35,39} = 0x8888888888ULL (10 QSA layers).
 *   - `out_fp16`: 0 -> write IEEE FP32 into `out_tapped_hc`; 1 -> write IEEE FP16 (uint16_t).
 *   - `out_tapped_hc`: caller-allocated buffer of shape [popcount(tap_layer_mask), num_tokens, 8192]
 *     (ordered by ascending layer index). May be NULL if tap_layer_mask == 0.
 *   - `out_final_hidden`: optional caller-allocated [num_tokens * 2048] FP32 post-mixer hidden states.
 *   - `out_logits_last`: optional caller-allocated [248320] FP32 logits for the last token (requires load_lm_head=1).
 * Returns 0 on success, negative error code on failure.
 */
IIE_API int              iie_extract_layers(
    iie_engine_t*  eng,
    const int32_t* tokens,
    int            num_tokens,
    const float*   custom_embeds_f32,
    uint64_t       tap_layer_mask,
    int            out_fp16,
    void*          out_tapped_hc,
    float*         out_final_hidden,
    float*         out_logits_last
);

/* Text generation (supports streaming callback + presence penalty + ChatML) */
IIE_API int              iie_generate(
    iie_engine_t*           eng,
    const char*             prompt,
    const iie_gen_params_t* gp,
    char*                   out_buf,
    int                     out_buf_cap,
    iie_token_cb            cb,
    void*                   user_data,
    iie_gen_stats_t*        out_stats
);

/* Version & hardware summary */
IIE_API const char*      iie_version(void);
IIE_API const char*      iie_hardware_info(iie_engine_t* eng);

#ifdef __cplusplus
}
#endif

#endif /* IIE_API_H */
