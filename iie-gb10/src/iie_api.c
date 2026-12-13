/*
 * iie_api.c - Stable C ABI implementation (libiie_gb10.so)
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/iie_api.h"
#include "model_gb10.h"
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct iie_engine {
    IieTokenizer tok;
    bool         has_tok;
    IieModel     model;
    char         hw_info[256];
};

static double api_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

IIE_API iie_params_t iie_default_params(void) {
    iie_params_t p;
    memset(&p, 0, sizeof(p));
    const char* models_dir = getenv("IIE_MODELS_DIR");
    (void)models_dir;
    p.model_path     = "./models/iie-gb10/qwen4-35b-a3b.iie";
    p.engram_path    = "./models/iie-gb10/qwen4-35b-a3b.iie_engram";
    p.tokenizer_path = "./models/iie-gb10/qwen4-35b-a3b.iie_tok";
    p.max_ctx        = 8192;
    p.load_lm_head   = 1;
    p.resident_embed = 0;
    p.num_io_threads = 16;
    p.device_id      = 0;
    return p;
}

IIE_API iie_gen_params_t iie_default_gen_params(void) {
    iie_gen_params_t g;
    memset(&g, 0, sizeof(g));
    g.max_tokens       = 256;
    g.temperature      = 0.0f;
    g.top_k            = 20;
    g.top_p            = 0.80f;
    g.presence_penalty = 0.0f;
    g.raw_prompt       = 0;
    g.system_prompt    = "";
    g.thinking         = "off";
    g.seed             = 0x123456789ABCDEF0ULL;
    return g;
}

IIE_API iie_engine_t* iie_engine_create(const iie_params_t* params) {
    iie_params_t p = params ? *params : iie_default_params();
    if (!p.model_path || !p.model_path[0]) return NULL;
    if (p.max_ctx <= 0) p.max_ctx = 8192;
    if (p.num_io_threads <= 0) p.num_io_threads = 16;

    iie_engine_t* eng = (iie_engine_t*)calloc(1, sizeof(iie_engine_t));
    if (!eng) return NULL;

    if (p.tokenizer_path && p.tokenizer_path[0]) {
        if (!iie_tok_load(&eng->tok, p.tokenizer_path)) {
            free(eng);
            return NULL;
        }
        eng->has_tok = true;
    }

    if (!iie_model_load(&eng->model, p.model_path,
                        p.engram_path ? p.engram_path : "",
                        p.max_ctx, p.load_lm_head != 0,
                        p.resident_embed != 0, p.num_io_threads, p.device_id)) {
        if (eng->has_tok) iie_tok_free(&eng->tok);
        free(eng);
        return NULL;
    }

    snprintf(eng->hw_info, sizeof(eng->hw_info),
             "iie-gb10 CUDA 13.0 | %s (%d SMs) | Weights=%.2f GiB Unified | Engram=%s | LM=%s",
             eng->model.device_name, eng->model.sm_count,
             eng->model.gpu_mem_mb / 1024.0,
             eng->model.has_engram ? "20B Native-FP8 NVMe 0-RAM" : "off",
             eng->model.lm_head_f16 ? "FP16" : "skipped");
    return eng;
}

IIE_API void iie_engine_destroy(iie_engine_t* eng) {
    if (!eng) return;
    iie_model_free(&eng->model);
    if (eng->has_tok) iie_tok_free(&eng->tok);
    free(eng);
}

IIE_API void iie_engine_reset(iie_engine_t* eng) {
    if (!eng) return;
    iie_model_reset_state(&eng->model);
}

IIE_API int iie_tokenize(iie_engine_t* eng, const char* text, int32_t* out_ids, int max_ids) {
    if (!eng || !eng->has_tok || !text || !out_ids || max_ids <= 0) return -1;
    return iie_tok_encode(&eng->tok, text, out_ids, max_ids);
}

IIE_API int iie_decode_token(iie_engine_t* eng, int32_t id, char* out_buf, int out_cap) {
    if (!eng || !eng->has_tok || !out_buf || out_cap <= 0) return -1;
    uint32_t len = 0;
    const char* s = iie_tok_decode(&eng->tok, id, &len);
    int cp = ((int)len < out_cap - 1) ? (int)len : (out_cap - 1);
    if (cp > 0) memcpy(out_buf, s, (size_t)cp);
    out_buf[cp] = '\0';
    return cp;
}

IIE_API int iie_format_chat(
    iie_engine_t* eng,
    const char*   system_prompt,
    const char*   user_prompt,
    const char*   thinking_mode,
    int32_t*      out_ids,
    int           max_ids
) {
    if (!eng || !eng->has_tok || !user_prompt || !out_ids || max_ids <= 0) return -1;
    return iie_tok_format_chat(&eng->tok, system_prompt, user_prompt, thinking_mode, out_ids, max_ids);
}

IIE_API int iie_embed_tokens(
    iie_engine_t*  eng,
    const int32_t* tokens,
    int            num_tokens,
    float*         out_embeds_f32
) {
    if (!eng || !tokens || num_tokens <= 0 || !out_embeds_f32) return -1;
    return iie_model_embed_tokens(&eng->model, tokens, num_tokens, out_embeds_f32) ? 0 : -2;
}

IIE_API int iie_extract_layers(
    iie_engine_t*  eng,
    const int32_t* tokens,
    int            num_tokens,
    const float*   custom_embeds_f32,
    uint64_t       tap_layer_mask,
    int            out_fp16,
    void*          out_tapped_hc,
    float*         out_final_hidden,
    float*         out_logits_last
) {
    if (!eng || num_tokens <= 0) return -1;
    if (!tokens && !custom_embeds_f32) return -2;
    if (tap_layer_mask != 0 && !out_tapped_hc) return -3;
    if (out_logits_last && !eng->model.lm_head_f16) return -4;

    iie_model_reset_state(&eng->model);

    bool ok = iie_model_forward_batch(
        &eng->model,
        tokens, num_tokens,
        custom_embeds_f32,
        tap_layer_mask, out_fp16, out_tapped_hc,
        out_final_hidden,
        out_logits_last != NULL
    );
    if (!ok) return -5;

    if (out_logits_last) {
        memcpy(out_logits_last, iie_cuda_logits_buf(eng->model.cuda), IIE_VOCAB_SIZE * sizeof(float));
    }
    return 0;
}

IIE_API int iie_generate(
    iie_engine_t*           eng,
    const char*             prompt,
    const iie_gen_params_t* gp,
    char*                   out_buf,
    int                     out_buf_cap,
    iie_token_cb            cb,
    void*                   user_data,
    iie_gen_stats_t*        out_stats
) {
    if (!eng || !eng->has_tok || !prompt || !eng->model.lm_head_f16) return -1;
    iie_gen_params_t g = gp ? *gp : iie_default_gen_params();
    if (g.max_tokens <= 0) g.max_tokens = 256;
    if (g.seed == 0) g.seed = 0x123456789ABCDEF0ULL;

    iie_model_reset_state(&eng->model);

    int max_prompt_ids = eng->model.max_ctx - 1;
    if (max_prompt_ids < 64) max_prompt_ids = 64;
    int32_t* ids = (int32_t*)malloc((size_t)max_prompt_ids * sizeof(int32_t));
    if (!ids) return -2;

    int np = g.raw_prompt
        ? iie_tok_encode(&eng->tok, prompt, ids, max_prompt_ids)
        : iie_tok_format_chat(&eng->tok,
                              g.system_prompt ? g.system_prompt : "",
                              prompt,
                              g.thinking ? g.thinking : "off",
                              ids, max_prompt_ids);
    if (np <= 0) {
        free(ids);
        return -3;
    }

    double t0 = api_now_ms();
    bool ok = iie_model_forward_batch(&eng->model, ids, np, NULL, 0, 0, NULL, NULL, true);
    free(ids);
    if (!ok) return -4;
    double t1 = api_now_ms();

    int32_t* seen = (int32_t*)malloc((size_t)(g.max_tokens + 1) * sizeof(int32_t));
    int num_seen = 0;

    uint64_t rng = g.seed;
    const float* logits = iie_cuda_logits_buf(eng->model.cuda);
    int32_t next_tok = iie_sample_token(logits, IIE_VOCAB_SIZE,
                                        g.temperature, g.top_k, g.top_p,
                                        g.presence_penalty, seen, num_seen, &rng);
    int written = 0;
    int gen = 0;
    if (out_buf && out_buf_cap > 0) out_buf[0] = '\0';

    while (gen < g.max_tokens) {
        if (next_tok == eng->tok.id_eos || next_tok == eng->tok.id_im_end) break;
        if (seen) seen[num_seen++] = next_tok;

        uint32_t plen = 0;
        const char* piece = iie_tok_decode(&eng->tok, next_tok, &plen);
        if (piece && plen > 0) {
            if (out_buf && out_buf_cap > 1) {
                int avail = (out_buf_cap - 1) - written;
                int cp = ((int)plen < avail) ? (int)plen : avail;
                if (cp > 0) {
                    memcpy(out_buf + written, piece, (size_t)cp);
                    written += cp;
                    out_buf[written] = '\0';
                }
            }
            if (cb && cb(piece, (int)plen, user_data) != 0) {
                gen++;
                break;
            }
        }
        gen++;
        if (gen >= g.max_tokens) break;
        if (!iie_model_forward_token(&eng->model, next_tok, true)) break;
        next_tok = iie_sample_token(logits, IIE_VOCAB_SIZE,
                                    g.temperature, g.top_k, g.top_p,
                                    g.presence_penalty, seen, num_seen, &rng);
    }
    free(seen);
    double t2 = api_now_ms();

    if (out_stats) {
        double pms = t1 - t0;
        double dms = t2 - t1;
        out_stats->prompt_tokens       = np;
        out_stats->generated_tokens    = gen;
        out_stats->prefill_ms          = pms;
        out_stats->decode_ms           = dms;
        out_stats->prefill_tok_s       = (pms > 1e-6) ? (np * 1000.0 / pms) : 0.0;
        out_stats->decode_tok_s        = (dms > 1e-6) ? (gen * 1000.0 / dms) : 0.0;
        out_stats->engram_nvme_wait_ms = (eng->model.has_engram && eng->model.engram.total_lookups > 0)
            ? (eng->model.engram.total_wait_us * 1e-3 / (double)eng->model.engram.total_lookups) : 0.0;
        out_stats->gpu_mem_mb          = eng->model.gpu_mem_mb;
    }
    return written;
}

IIE_API const char* iie_version(void) {
    return "iie-gb10 1.0.0 (Iternal Inference Engine: CUDA 13.0 sm_121 + FP16 Dense + RHT-INT4 MoE + 0-RAM 20B Native-FP8 PLE)";
}

IIE_API const char* iie_hardware_info(iie_engine_t* eng) {
    return eng ? eng->hw_info : "uninitialized";
}
