/*
 * model_gb10.c - Bare-Metal Qwen4-35B-A3B + 20B Native-FP8 PLE Orchestrator for NVIDIA GB10
 */
#define _POSIX_C_SOURCE 200809L
#include "model_gb10.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>

static double m_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* Exact IEEE-754 half-precision <-> float32 conversion */
float iie_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t iie_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t res = (mant + round_bit) >> shift;
        return (uint16_t)(sign | res);
    } else if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    uint32_t res = ((uint32_t)exp << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (res & 1u))) {
        res++;
    }
    return (uint16_t)(sign | res);
}

static bool pread_all(int fd, uint64_t offset, void* dst, uint64_t bytes) {
    uint8_t* p = (uint8_t*)dst;
    uint64_t rem = bytes;
    uint64_t off = offset;
    while (rem > 0) {
        size_t chunk = (rem > (64ULL << 20)) ? (64ULL << 20) : (size_t)rem;
        ssize_t r = pread(fd, p, chunk, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[iie-gb10] pread failed at off=%llu: %s\n",
                    (unsigned long long)off, strerror(errno));
            return false;
        }
        if (r == 0) {
            fprintf(stderr, "[iie-gb10] Unexpected EOF at off=%llu\n", (unsigned long long)off);
            return false;
        }
        p   += (size_t)r;
        off += (uint64_t)r;
        rem -= (uint64_t)r;
    }
    return true;
}

bool iie_model_load(
    IieModel*   m,
    const char* model_path,
    const char* engram_path,
    int         max_ctx,
    bool        load_lm_head,
    bool        resident_embed,
    int         num_io_threads,
    int         device_id
) {
    memset(m, 0, sizeof(*m));
    m->embed_fd = -1;
    m->max_ctx  = (max_ctx > 0) ? max_ctx : 8192;

    size_t dev_mem = 0;
    if (!iie_cuda_get_device_info(device_id, m->device_name, sizeof(m->device_name), &m->sm_count, &dev_mem)) {
        fprintf(stderr, "[iie-gb10] Failed to query CUDA device %d\n", device_id);
        return false;
    }
    printf("[iie-gb10] GPU %d: %s | %d SMs | %.2f GiB unified RAM\n",
           device_id, m->device_name, m->sm_count, dev_mem / (1024.0 * 1024.0 * 1024.0));

    int fd = open(model_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[iie-gb10] Cannot open model %s: %s\n", model_path, strerror(errno));
        return false;
    }
    if (!pread_all(fd, 0, &m->hdr, sizeof(IieHeader))) {
        close(fd);
        return false;
    }
    if (m->hdr.magic != IIE_MAGIC || m->hdr.version != IIE_VERSION) {
        fprintf(stderr, "[iie-gb10] Invalid .iie header (magic=0x%llx, ver=%u)\n",
                (unsigned long long)m->hdr.magic, m->hdr.version);
        close(fd);
        return false;
    }

    double t0 = m_now_us();
    size_t total_alloc_bytes = 0;

    /* 1. Dense arena (~3.2 GiB) -> zero-copy unified memory */
    printf("[iie-gb10] Loading dense FP16/FP32 arena (%.2f GiB) into CUDA unified memory...\n",
           m->hdr.dense_size / (1024.0 * 1024.0 * 1024.0));
    m->dense_arena = (uint8_t*)iie_cuda_alloc_unified((size_t)m->hdr.dense_size, device_id);
    if (!m->dense_arena || !pread_all(fd, m->hdr.dense_offset, m->dense_arena, m->hdr.dense_size)) {
        close(fd);
        iie_model_free(m);
        return false;
    }
#if defined(POSIX_FADV_DONTNEED)
    posix_fadvise(fd, (off_t)m->hdr.dense_offset, (off_t)m->hdr.dense_size, POSIX_FADV_DONTNEED);
#endif
    total_alloc_bytes += (size_t)m->hdr.dense_size;

    for (int l = 0; l < IIE_NUM_LAYERS; l++) {
        memcpy(&m->layers[l], m->dense_arena + m->hdr.layer_dense_off[l], sizeof(IieLayerDenseDesc));
    }
    memcpy(&m->ple_desc, m->dense_arena + m->hdr.ple_dense_off, sizeof(IiePleDenseDesc));
    memcpy(&m->final_hc, m->dense_arena + m->hdr.final_hc_off, sizeof(IieHcOffsets));

    /* 2. MoE RHT-INT4 routed experts (15.08 GiB) -> zero-copy unified memory */
    printf("[iie-gb10] Loading 40x256 MoE RHT-INT4 experts (%.2f GiB) into CUDA unified memory...\n",
           m->hdr.experts_size / (1024.0 * 1024.0 * 1024.0));
    m->experts_arena = (uint8_t*)iie_cuda_alloc_unified((size_t)m->hdr.experts_size, device_id);
    if (!m->experts_arena || !pread_all(fd, m->hdr.experts_offset, m->experts_arena, m->hdr.experts_size)) {
        close(fd);
        iie_model_free(m);
        return false;
    }
#if defined(POSIX_FADV_DONTNEED)
    posix_fadvise(fd, (off_t)m->hdr.experts_offset, (off_t)m->hdr.experts_size, POSIX_FADV_DONTNEED);
#endif
    total_alloc_bytes += (size_t)m->hdr.experts_size;

    /* 3. Optional FP16 LM Head (~970 MiB; skipped in H3 conditioner mode!) */
    if (load_lm_head && m->hdr.lm_head_size > 0) {
        printf("[iie-gb10] Loading FP16 LM head (%.1f MiB)...\n",
               m->hdr.lm_head_size / (1024.0 * 1024.0));
        m->lm_head_f16 = (uint16_t*)iie_cuda_alloc_unified((size_t)m->hdr.lm_head_size, device_id);
        if (!m->lm_head_f16 || !pread_all(fd, m->hdr.lm_head_offset, m->lm_head_f16, m->hdr.lm_head_size)) {
            close(fd);
            iie_model_free(m);
            return false;
        }
#if defined(POSIX_FADV_DONTNEED)
        posix_fadvise(fd, (off_t)m->hdr.lm_head_offset, (off_t)m->hdr.lm_head_size, POSIX_FADV_DONTNEED);
#endif
        total_alloc_bytes += (size_t)m->hdr.lm_head_size;
    } else {
        printf("[iie-gb10] LM head SKIPPED (0 MB — H3 conditioner / extractor mode)\n");
    }

    /* 4. Optional resident embed_tokens (~970 MiB) or 0-RAM NVMe pread */
    if (resident_embed && m->hdr.embed_size > 0) {
        printf("[iie-gb10] Preloading FP16 embed_tokens (%.1f MiB)...\n",
               m->hdr.embed_size / (1024.0 * 1024.0));
        m->embed_f16 = (uint16_t*)malloc((size_t)m->hdr.embed_size);
        if (!m->embed_f16 || !pread_all(fd, m->hdr.embed_offset, m->embed_f16, m->hdr.embed_size)) {
            close(fd);
            iie_model_free(m);
            return false;
        }
        close(fd);
    } else {
        m->embed_fd = fd;
#if defined(POSIX_FADV_RANDOM)
        posix_fadvise(m->embed_fd, (off_t)m->hdr.embed_offset, (off_t)m->hdr.embed_size, POSIX_FADV_RANDOM);
#endif
    }

    /* 5. Create CUDA execution context (chunk size = 256 tokens -> ~145 MB scratch) */
    int max_batch = 256;
    m->cuda = iie_cuda_create(device_id, m->max_ctx, max_batch,
                              m->hdr.rht_seed, m->hdr.rope_theta, m->hdr.rms_norm_eps, m->hdr.flags);
    if (!m->cuda) {
        iie_model_free(m);
        return false;
    }
    m->embed_stage = (uint16_t*)iie_cuda_alloc_unified((size_t)max_batch * IIE_HIDDEN_SIZE * sizeof(uint16_t), device_id);
    if (!m->embed_stage) {
        iie_model_free(m);
        return false;
    }

    /* 6. Open 0-RAM Async NVMe 20B Native-FP8 PLE/Engram streamer */
    if (engram_path && engram_path[0]) {
        if (iie_engram_open(&m->engram, engram_path, num_io_threads > 0 ? num_io_threads : 16)) {
            m->has_engram = true;
        } else {
            fprintf(stderr, "[iie-gb10] WARNING: Engram file failed to open; continuing without PLE!\n");
        }
    }

    m->gpu_mem_mb = total_alloc_bytes / (1024.0 * 1024.0);
    iie_model_reset_state(m);
    printf("[iie-gb10] Model loaded in %.2f s | Unified GPU weights = %.2f GiB | max_ctx=%d\n",
           (m_now_us() - t0) * 1e-6, m->gpu_mem_mb / 1024.0, m->max_ctx);
    return true;
}

void iie_model_reset_state(IieModel* m) {
    if (!m) return;
    m->pos = 0;
    m->tok_m2 = IIE_EOS_TOKEN_ID;
    m->tok_m1 = IIE_EOS_TOKEN_ID;
    if (m->cuda) iie_cuda_reset_state(m->cuda);
    memset(&m->stats, 0, sizeof(m->stats));
}

void iie_model_free(IieModel* m) {
    if (!m) return;
    if (m->has_engram) {
        iie_engram_close(&m->engram);
        m->has_engram = false;
    }
    if (m->embed_fd >= 0) {
        close(m->embed_fd);
        m->embed_fd = -1;
    }
    free(m->embed_f16);
    m->embed_f16 = NULL;
    iie_cuda_free_unified(m->embed_stage);
    m->embed_stage = NULL;
    if (m->cuda) {
        iie_cuda_destroy(m->cuda);
        m->cuda = NULL;
    }
    iie_cuda_free_unified(m->lm_head_f16);
    m->lm_head_f16 = NULL;
    iie_cuda_free_unified(m->experts_arena);
    m->experts_arena = NULL;
    iie_cuda_free_unified(m->dense_arena);
    m->dense_arena = NULL;
}

static bool load_embed_rows_f16(IieModel* m, const int32_t* tokens, int T, uint16_t* dst_f16) {
    for (int t = 0; t < T; t++) {
        int32_t id = tokens[t];
        if (id < 0 || id >= IIE_VOCAB_SIZE) id = IIE_EOS_TOKEN_ID;
        uint16_t* dst = dst_f16 + (size_t)t * IIE_HIDDEN_SIZE;
        if (m->embed_f16) {
            memcpy(dst, m->embed_f16 + (size_t)id * IIE_HIDDEN_SIZE, IIE_HIDDEN_SIZE * sizeof(uint16_t));
        } else {
            uint64_t off = m->hdr.embed_offset + (uint64_t)id * (IIE_HIDDEN_SIZE * 2ULL);
            if (!pread_all(m->embed_fd, off, dst, IIE_HIDDEN_SIZE * 2ULL)) return false;
        }
    }
    return true;
}

bool iie_model_embed_tokens(IieModel* m, const int32_t* tokens, int T, float* out_f32) {
    if (!m || !tokens || T <= 0 || !out_f32) return false;
    uint16_t row[IIE_HIDDEN_SIZE];
    for (int t = 0; t < T; t++) {
        if (!load_embed_rows_f16(m, &tokens[t], 1, row)) return false;
        float* dst = out_f32 + (size_t)t * IIE_HIDDEN_SIZE;
        for (int d = 0; d < IIE_HIDDEN_SIZE; d++) {
            dst[d] = iie_fp16_to_f32(row[d]);
        }
    }
    return true;
}

bool iie_model_forward_token(IieModel* m, int32_t token_id, bool compute_logits) {
    if (!m || !m->cuda) return false;
    if (m->pos >= m->max_ctx) {
        fprintf(stderr, "[iie-gb10] Context full (pos=%d >= max_ctx=%d)\n", m->pos, m->max_ctx);
        return false;
    }

    /* 0. Kick off async 16-thread NVMe 20B Engram prefetch IMMEDIATELY (overlaps with Layer 0!) */
    if (m->has_engram) {
        iie_engram_prefetch_async(&m->engram, m->tok_m2, m->tok_m1, token_id);
    }

    /* 1. Read 4 KB FP16 token embedding & replicate to 4 HC streams */
    double te0 = m_now_us();
    if (!load_embed_rows_f16(m, &token_id, 1, m->embed_stage)) return false;
    iie_cuda_init_streams_from_f16(m->cuda, m->embed_stage, 1);
    m->stats.t_embed_us += (m_now_us() - te0);

    /* 2. Run all 40 decoder layers on GB10 GPU */
    const uint64_t layer_exp_stride = (uint64_t)IIE_NUM_EXPERTS * IIE_EXP_RECORD_BYTES;
    double tl0 = m_now_us();

    /* Layer 0 runs while 16-thread NVMe Engram pread finishes in background! */
    iie_cuda_decoder_layer(m->cuda, 0, m->dense_arena, &m->layers[0], m->experts_arena, m->pos, 1);

    /* Layer 1 PLE / Engram fusion */
    if (m->has_engram) {
        double tp0 = m_now_us();
        if (!iie_engram_wait_and_dequant(&m->engram, iie_cuda_ple_emb_buf(m->cuda))) return false;
        iie_cuda_ple_forward(m->cuda, m->dense_arena, &m->ple_desc, 1);
        m->stats.t_ple_us += (m_now_us() - tp0);
    }

    for (int l = 1; l < IIE_NUM_LAYERS; l++) {
        iie_cuda_decoder_layer(
            m->cuda, l, m->dense_arena, &m->layers[l],
            m->experts_arena + (uint64_t)l * layer_exp_stride,
            m->pos, 1
        );
    }
    m->stats.t_layers_us += (m_now_us() - tl0);

    /* 3. Final Hyper-Connection Collapse (8192 -> 2048) */
    double tf0 = m_now_us();
    iie_cuda_final_hc(m->cuda, m->dense_arena, &m->final_hc, 1);
    m->stats.t_final_hc_us += (m_now_us() - tf0);

    /* 4. Optional FP16 LM head */
    if (compute_logits && m->lm_head_f16) {
        double th0 = m_now_us();
        iie_cuda_lm_head_single(m->cuda, m->lm_head_f16, 0);
        iie_cuda_sync(m->cuda);
        m->stats.t_lm_head_us += (m_now_us() - th0);
    } else {
        iie_cuda_sync(m->cuda);
    }

    m->tok_m2 = m->tok_m1;
    m->tok_m1 = token_id;
    m->pos++;
    m->stats.tokens_processed++;
    return true;
}

bool iie_model_forward_batch(
    IieModel*      m,
    const int32_t* tokens,
    int            T,
    const float*   custom_embeds_f32,
    uint64_t       tap_layer_mask,
    int            out_fp16,
    void*          out_tapped_hc,
    float*         out_final_hidden,
    bool           compute_last_logits
) {
    if (!m || !m->cuda || T <= 0) return false;
    if (!tokens && !custom_embeds_f32) return false;
    if (m->pos + T > m->max_ctx) {
        fprintf(stderr, "[iie-gb10] Batch exceeds max_ctx (%d + %d > %d)\n", m->pos, T, m->max_ctx);
        return false;
    }

    /* Map each set bit in tap_layer_mask to its output layer slot 0..num_tapped-1 */
    int tap_slot[IIE_NUM_LAYERS];
    int num_tapped = 0;
    for (int l = 0; l < IIE_NUM_LAYERS; l++) {
        if ((tap_layer_mask >> l) & 1ULL) {
            tap_slot[l] = num_tapped++;
        } else {
            tap_slot[l] = -1;
        }
    }

    const int max_b = iie_cuda_max_batch(m->cuda);
    const uint64_t layer_exp_stride = (uint64_t)IIE_NUM_EXPERTS * IIE_EXP_RECORD_BYTES;
    const size_t elem_bytes = out_fp16 ? sizeof(uint16_t) : sizeof(float);

    float* emb_f32_stage = NULL;
    if (custom_embeds_f32) {
        emb_f32_stage = (float*)iie_cuda_alloc_unified((size_t)max_b * IIE_HIDDEN_SIZE * sizeof(float), 0);
        if (!emb_f32_stage) return false;
    }

    for (int offset = 0; offset < T; offset += max_b) {
        int C = T - offset;
        if (C > max_b) C = max_b;
        const int32_t* chunk_toks = tokens ? (tokens + offset) : NULL;

        /* 1. Initialize 4-stream HC states for chunk [offset .. offset+C-1] */
        double te0 = m_now_us();
        if (custom_embeds_f32) {
            memcpy(emb_f32_stage, custom_embeds_f32 + (size_t)offset * IIE_HIDDEN_SIZE,
                   (size_t)C * IIE_HIDDEN_SIZE * sizeof(float));
            iie_cuda_init_streams_from_f32(m->cuda, emb_f32_stage, C);
        } else {
            if (!load_embed_rows_f16(m, chunk_toks, C, m->embed_stage)) {
                iie_cuda_free_unified(emb_f32_stage);
                return false;
            }
            iie_cuda_init_streams_from_f16(m->cuda, m->embed_stage, C);
        }
        m->stats.t_embed_us += (m_now_us() - te0);

        /* 2. Run Layers 0..39 */
        double tl0 = m_now_us();
        for (int l = 0; l < IIE_NUM_LAYERS; l++) {
            if (l == IIE_PLE_LAYER_IDX && m->has_engram) {
                double tp0 = m_now_us();
                if (!iie_engram_lookup_batch(&m->engram, chunk_toks, C, m->tok_m2, m->tok_m1,
                                             iie_cuda_ple_emb_buf(m->cuda))) {
                    iie_cuda_free_unified(emb_f32_stage);
                    return false;
                }
                iie_cuda_ple_forward(m->cuda, m->dense_arena, &m->ple_desc, C);
                m->stats.t_ple_us += (m_now_us() - tp0);
            }

            iie_cuda_decoder_layer(
                m->cuda, l, m->dense_arena, &m->layers[l],
                m->experts_arena + (uint64_t)l * layer_exp_stride,
                m->pos, C
            );

            /* Tap post-MLP 8,192-d 4-stream HC state if requested! */
            if (tap_slot[l] >= 0 && out_tapped_hc) {
                size_t dst_off = ((size_t)tap_slot[l] * (size_t)T + (size_t)offset) * IIE_HC_HIDDEN * elem_bytes;
                iie_cuda_capture_h(m->cuda, C, out_fp16, (uint8_t*)out_tapped_hc + dst_off);
            }
        }
        m->stats.t_layers_us += (m_now_us() - tl0);

        /* 3. Final Hyper-Connection Collapse */
        double tf0 = m_now_us();
        iie_cuda_final_hc(m->cuda, m->dense_arena, &m->final_hc, C);
        if (out_final_hidden) {
            iie_cuda_sync(m->cuda);
            memcpy(out_final_hidden + (size_t)offset * IIE_HIDDEN_SIZE,
                   iie_cuda_final_hidden_buf(m->cuda),
                   (size_t)C * IIE_HIDDEN_SIZE * sizeof(float));
        }
        m->stats.t_final_hc_us += (m_now_us() - tf0);

        /* 4. Optional LM head on last token of final chunk */
        if (compute_last_logits && (offset + C == T) && m->lm_head_f16) {
            double th0 = m_now_us();
            iie_cuda_lm_head_single(m->cuda, m->lm_head_f16, C - 1);
            iie_cuda_sync(m->cuda);
            m->stats.t_lm_head_us += (m_now_us() - th0);
        } else {
            iie_cuda_sync(m->cuda);
        }

        /* Update PLE token history & sequence position */
        for (int t = 0; t < C; t++) {
            int32_t tid = chunk_toks ? chunk_toks[t] : IIE_EOS_TOKEN_ID;
            m->tok_m2 = m->tok_m1;
            m->tok_m1 = tid;
        }
        m->pos += C;
        m->stats.tokens_processed += (uint64_t)C;
    }

    if (emb_f32_stage) iie_cuda_free_unified(emb_f32_stage);
    return true;
}

/* ============================================================================
 * Sampling (Greedy / Temperature / Top-K / Top-P / OpenAI Presence Penalty)
 * ============================================================================ */
typedef struct { float val; int32_t idx; } ProbIdx;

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
) {
    /* Optionally apply presence penalty to a temporary adjusted copy only if needed */
    float* adj = NULL;
    const float* src = logits;
    if (presence_penalty != 0.0f && seen_tokens && num_seen > 0) {
        adj = (float*)malloc((size_t)vocab_size * sizeof(float));
        if (adj) {
            memcpy(adj, logits, (size_t)vocab_size * sizeof(float));
            /* Apply penalty once per unique seen token ID */
            uint8_t* mark = (uint8_t*)calloc((size_t)vocab_size, 1);
            if (mark) {
                for (int i = 0; i < num_seen; i++) {
                    int32_t id = seen_tokens[i];
                    if (id >= 0 && id < vocab_size && !mark[id]) {
                        mark[id] = 1;
                        adj[id] -= presence_penalty;
                    }
                }
                free(mark);
            }
            src = adj;
        }
    }

    if (temperature <= 1e-5f || top_k == 1) {
        int32_t best = 0;
        float best_v = src[0];
        for (int i = 1; i < vocab_size; i++) {
            if (src[i] > best_v) { best_v = src[i]; best = i; }
        }
        free(adj);
        return best;
    }

    if (top_k <= 0 || top_k > 64) top_k = 20;
    ProbIdx top[64];
    for (int k = 0; k < top_k; k++) { top[k].val = -1e30f; top[k].idx = 0; }

    for (int i = 0; i < vocab_size; i++) {
        float v = src[i];
        if (v > top[top_k - 1].val) {
            int p = top_k - 1;
            while (p > 0 && v > top[p - 1].val) {
                top[p] = top[p - 1];
                p--;
            }
            top[p].val = v;
            top[p].idx = i;
        }
    }
    free(adj);

    float max_v = top[0].val;
    float inv_t = 1.0f / temperature;
    float sum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        top[k].val = expf((top[k].val - max_v) * inv_t);
        sum += top[k].val;
    }
    for (int k = 0; k < top_k; k++) top[k].val /= sum;

    int cutoff = top_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int k = 0; k < top_k; k++) {
            cum += top[k].val;
            if (cum >= top_p) { cutoff = k + 1; break; }
        }
    }
    float csum = 0.0f;
    for (int k = 0; k < cutoff; k++) csum += top[k].val;

    /* SplitMix64 uniform [0, 1) */
    uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float r = (float)((z >> 11) * (1.0 / 9007199254740992.0)) * csum;

    float acc = 0.0f;
    for (int k = 0; k < cutoff; k++) {
        acc += top[k].val;
        if (r <= acc) return top[k].idx;
    }
    return top[0].idx;
}

void iie_model_print_stats(const IieModel* m) {
    double n = (double)(m->stats.tokens_processed ? m->stats.tokens_processed : 1);
    double tot = (m->stats.t_embed_us + m->stats.t_ple_us + m->stats.t_layers_us +
                  m->stats.t_final_hc_us + m->stats.t_lm_head_us) / n;
    printf("\n=== iie-gb10 Per-Token Breakdown (avg over %llu tokens, %.2f ms/tok = %.1f tok/s) ===\n",
           (unsigned long long)m->stats.tokens_processed, tot * 1e-3, 1e6 / (tot > 1.0 ? tot : 1.0));
    printf("  Embed (NVMe 0-RAM) : %6.2f ms\n", m->stats.t_embed_us / n * 1e-3);
    printf("  PLE 20B FP8 Engram : %6.2f ms (NVMe wait avg %.3f ms)\n",
           m->stats.t_ple_us / n * 1e-3,
           m->engram.total_lookups ? (m->engram.total_wait_us / m->engram.total_lookups * 1e-3) : 0.0);
    printf("  40 Layers (CUDA)   : %6.2f ms\n", m->stats.t_layers_us / n * 1e-3);
    printf("  Final HC Mixer     : %6.2f ms\n", m->stats.t_final_hc_us / n * 1e-3);
    printf("  LM Head (FP16)     : %6.2f ms\n", m->stats.t_lm_head_us / n * 1e-3);
}
