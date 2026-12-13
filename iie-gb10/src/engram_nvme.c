/*
 * engram_nvme.c - Zero-RAM Async POSIX NVMe Streamer for 20B Native-FP8 PLE Table (.iie_engram)
 */
#define _POSIX_C_SOURCE 200809L
#include "engram_nvme.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>

static double engram_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static bool pread_exact(int fd, void* dst, size_t nbytes, off_t offset) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, offset + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

void iie_build_fp8_e4m3_lut(float scale, float out_lut[256]) {
    /*
     * Exact OCP / IEEE FP8 E4M3fn (matches PyTorch torch.float8_e4m3fn bit-for-bit):
     *   bit 7:    sign s
     *   bits 6-3: exponent e (4 bits, bias = 7)
     *   bits 2-0: mantissa m (3 bits)
     *   Special:  e == 15 && m == 7 (0x7F, 0xFF) -> NaN -> mapped safely to 0.0f.
     *   No +/-Inf in E4M3fn; max finite value is (1 + 6/8) * 2^(15-7) = 448.0f.
     */
    for (int b = 0; b < 256; b++) {
        int s = (b >> 7) & 1;
        int e = (b >> 3) & 0x0F;
        int m = b & 0x07;
        float val = 0.0f;
        if (e == 15 && m == 7) {
            val = 0.0f; /* NaN -> 0.0f */
        } else if (e == 0) {
            /* Subnormal: (-1)^s * (m / 8) * 2^(1 - 7) = m / 512 */
            val = ((float)m) * (1.0f / 512.0f);
            if (s) val = -val;
        } else {
            /* Normal: (-1)^s * (1 + m / 8) * 2^(e - 7) */
            val = ldexpf(1.0f + ((float)m) * 0.125f, e - 7);
            if (s) val = -val;
        }
        out_lut[b] = val * scale;
    }
}

void iie_ple_compute_row_indices(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_0,
    int32_t eos_id,
    const int64_t mult[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int64_t out_rows[16]
) {
    /* Exact _shift_right_ignore_eos semantics matching modeling_qwen4_exp.py */
    int64_t t0 = (int64_t)tok_0;
    int64_t t1 = (tok_m1 == eos_id) ? (int64_t)eos_id : (int64_t)tok_m1;
    int64_t t2 = (tok_m1 == eos_id || tok_m2 == eos_id) ? (int64_t)eos_id : (int64_t)tok_m2;

    /* Use unsigned 64-bit multiplication to match PyTorch int64 wrap with zero C UB */
    uint64_t p0 = (uint64_t)t0 * (uint64_t)mult[0];
    uint64_t p1 = (uint64_t)t1 * (uint64_t)mult[1];
    uint64_t p2 = (uint64_t)t2 * (uint64_t)mult[2];

    int64_t mix2 = (int64_t)(p0 ^ p1);
    int64_t mix3 = (int64_t)((p0 ^ p1) ^ p2);

    /* Floored modulo matching torch.remainder (always in [0, vocab_sizes[h] - 1]) */
    for (int h = 0; h < 8; h++) {
        int64_t vs = vocab_sizes[h];
        int64_t r = mix2 % vs;
        if (r < 0) r += vs;
        out_rows[h] = r + offsets[h];
    }
    for (int h = 8; h < 16; h++) {
        int64_t vs = vocab_sizes[h];
        int64_t r = mix3 % vs;
        if (r < 0) r += vs;
        out_rows[h] = r + offsets[h];
    }
}

typedef struct {
    IieEngramStreamer* es;
    int                wid;
} EngramWorkerArg;

static void* engram_worker_main(void* arg) {
    EngramWorkerArg* wa = (EngramWorkerArg*)arg;
    IieEngramStreamer* es = wa->es;
    int wid = wa->wid;
    free(wa);

    uint64_t last_gen = 0;
    for (;;) {
        pthread_mutex_lock(&es->mu);
        while (!es->stop && es->job_gen == last_gen) {
            pthread_cond_wait(&es->cv_work, &es->mu);
        }
        if (es->stop) {
            pthread_mutex_unlock(&es->mu);
            break;
        }
        last_gen = es->job_gen;
        int mode = es->job_mode;
        int nworkers = es->num_threads;
        pthread_mutex_unlock(&es->mu);

        int local_err = 0;
        if (mode == 1) {
            /* Single-token async: each worker reads its assigned head(s) */
            for (int h = wid; h < 16; h += nworkers) {
                uint64_t row = (uint64_t)es->single_rows[h];
                if (row >= es->hdr.num_rows) row = 0;
                off_t off = (off_t)(es->hdr.data_offset + row * (uint64_t)es->hdr.row_bytes);
                if (!pread_exact(es->fd, es->single_raw[h], 128, off)) {
                    local_err = 1;
                }
            }
        } else if (mode == 2) {
            /* Batched prefill: parallelize over all (T * 16) head reads! */
            int total_reads = es->batch_T * 16;
            uint8_t raw[128];
            const float* lut = es->fp8_lut;
            for (int idx = wid; idx < total_reads; idx += nworkers) {
                int t = idx >> 4;
                int h = idx & 15;
                int32_t t0 = es->batch_tokens ? es->batch_tokens[t] : es->hdr.eos_id;
                int32_t t1 = (t >= 1) ? (es->batch_tokens ? es->batch_tokens[t - 1] : es->hdr.eos_id) : es->batch_tok_m1;
                int32_t t2 = (t >= 2) ? (es->batch_tokens ? es->batch_tokens[t - 2] : es->hdr.eos_id)
                                      : ((t == 1) ? es->batch_tok_m1 : es->batch_tok_m2);
                int64_t rows[16];
                iie_ple_compute_row_indices(t2, t1, t0, es->hdr.eos_id,
                                            es->hdr.ple_multipliers,
                                            es->hdr.ple_head_vocab_sizes,
                                            es->hdr.ple_head_offsets,
                                            rows);
                uint64_t row = (uint64_t)rows[h];
                if (row >= es->hdr.num_rows) row = 0;
                off_t off = (off_t)(es->hdr.data_offset + row * (uint64_t)es->hdr.row_bytes);
                if (!pread_exact(es->fd, raw, 128, off)) {
                    local_err = 1;
                    memset(raw, 0, sizeof(raw));
                }
                float* dst = es->batch_out + (size_t)t * IIE_PLE_EMBED_DIM + (size_t)h * 128;
                for (int d = 0; d < 128; d++) {
                    dst[d] = lut[raw[d]];
                }
            }
        }

        pthread_mutex_lock(&es->mu);
        if (local_err) es->job_err = 1;
        es->workers_done++;
        if (es->workers_done == es->num_threads) {
            pthread_cond_signal(&es->cv_done);
        }
        pthread_mutex_unlock(&es->mu);
    }
    return NULL;
}

bool iie_engram_open(IieEngramStreamer* es, const char* engram_path, int num_threads) {
    memset(es, 0, sizeof(*es));
    es->fd = -1;
    if (!engram_path || !engram_path[0]) return false;

    es->fd = open(engram_path, O_RDONLY);
    if (es->fd < 0) {
        fprintf(stderr, "[engram] Cannot open %s: %s\n", engram_path, strerror(errno));
        return false;
    }

    if (!pread_exact(es->fd, &es->hdr, sizeof(IieEngramHeader), 0)) {
        fprintf(stderr, "[engram] Failed to read 4KB header from %s\n", engram_path);
        close(es->fd);
        es->fd = -1;
        return false;
    }
    if (es->hdr.magic != IIE_ENGRAM_MAGIC || es->hdr.version != IIE_VERSION) {
        fprintf(stderr, "[engram] Invalid magic/version in %s (magic=0x%llx, ver=%u)\n",
                engram_path, (unsigned long long)es->hdr.magic, es->hdr.version);
        close(es->fd);
        es->fd = -1;
        return false;
    }
    if (es->hdr.quant_type != 1 || es->hdr.row_dim != 128 || es->hdr.row_bytes != 128) {
        fprintf(stderr, "[engram] Unsupported engram format (quant=%u, dim=%u, bytes=%u)\n",
                es->hdr.quant_type, es->hdr.row_dim, es->hdr.row_bytes);
        close(es->fd);
        es->fd = -1;
        return false;
    }

    /* Hint random access so kernel doesn't waste page cache on useless readahead */
#if defined(POSIX_FADV_RANDOM)
    posix_fadvise(es->fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    iie_build_fp8_e4m3_lut(es->hdr.fp8_scale, es->fp8_lut);

    if (num_threads <= 0) num_threads = 16;
    if (num_threads > IIE_ENGRAM_MAX_THREADS) num_threads = IIE_ENGRAM_MAX_THREADS;
    es->num_threads = num_threads;

    pthread_mutex_init(&es->mu, NULL);
    pthread_cond_init(&es->cv_work, NULL);
    pthread_cond_init(&es->cv_done, NULL);

    for (int i = 0; i < es->num_threads; i++) {
        EngramWorkerArg* wa = (EngramWorkerArg*)malloc(sizeof(EngramWorkerArg));
        wa->es = es;
        wa->wid = i;
        if (pthread_create(&es->threads[i], NULL, engram_worker_main, wa) != 0) {
            free(wa);
            es->num_threads = i;
            iie_engram_close(es);
            return false;
        }
    }

    printf("[engram] Opened %s | rows=%llu | native FP8 E4M3fn (scale=%.8g) | threads=%d | RAM=0 MB\n",
           engram_path, (unsigned long long)es->hdr.num_rows, es->hdr.fp8_scale, es->num_threads);
    return true;
}

void iie_engram_close(IieEngramStreamer* es) {
    if (!es) return;
    if (es->num_threads > 0) {
        pthread_mutex_lock(&es->mu);
        es->stop = 1;
        pthread_cond_broadcast(&es->cv_work);
        pthread_mutex_unlock(&es->mu);
        for (int i = 0; i < es->num_threads; i++) {
            pthread_join(es->threads[i], NULL);
        }
        pthread_mutex_destroy(&es->mu);
        pthread_cond_destroy(&es->cv_work);
        pthread_cond_destroy(&es->cv_done);
        es->num_threads = 0;
    }
    if (es->fd >= 0) {
        close(es->fd);
        es->fd = -1;
    }
}

void iie_engram_prefetch_async(IieEngramStreamer* es, int32_t tok_m2, int32_t tok_m1, int32_t tok_0) {
    if (!es || es->fd < 0) return;
    iie_ple_compute_row_indices(
        tok_m2, tok_m1, tok_0, es->hdr.eos_id,
        es->hdr.ple_multipliers, es->hdr.ple_head_vocab_sizes, es->hdr.ple_head_offsets,
        es->single_rows
    );
    pthread_mutex_lock(&es->mu);
    es->job_mode = 1;
    es->job_err = 0;
    es->workers_done = 0;
    es->job_gen++;
    es->in_flight = true;
    pthread_cond_broadcast(&es->cv_work);
    pthread_mutex_unlock(&es->mu);
}

bool iie_engram_wait_and_dequant(IieEngramStreamer* es, float* out_2048) {
    if (!es || !es->in_flight) return false;
    double t0 = engram_now_us();

    pthread_mutex_lock(&es->mu);
    while (es->workers_done < es->num_threads) {
        pthread_cond_wait(&es->cv_done, &es->mu);
    }
    int err = es->job_err;
    es->in_flight = false;
    pthread_mutex_unlock(&es->mu);

    const float* lut = es->fp8_lut;
    for (int h = 0; h < 16; h++) {
        const uint8_t* raw = es->single_raw[h];
        float* dst = out_2048 + h * 128;
        for (int d = 0; d < 128; d++) {
            dst[d] = lut[raw[d]];
        }
    }

    es->total_wait_us += (engram_now_us() - t0);
    es->total_lookups++;
    return err == 0;
}

bool iie_engram_lookup_sync(IieEngramStreamer* es, int32_t tok_m2, int32_t tok_m1, int32_t tok_0, float* out_2048) {
    iie_engram_prefetch_async(es, tok_m2, tok_m1, tok_0);
    return iie_engram_wait_and_dequant(es, out_2048);
}

bool iie_engram_lookup_batch(
    IieEngramStreamer* es,
    const int32_t*     tokens,
    int                T,
    int32_t            tok_m2,
    int32_t            tok_m1,
    float*             out_T_2048
) {
    if (!es || es->fd < 0 || T <= 0 || !out_T_2048) return false;
    if (T == 1) {
        int32_t t0 = tokens ? tokens[0] : es->hdr.eos_id;
        return iie_engram_lookup_sync(es, tok_m2, tok_m1, t0, out_T_2048);
    }

    double t0 = engram_now_us();
    pthread_mutex_lock(&es->mu);
    es->job_mode = 2;
    es->batch_tokens = tokens;
    es->batch_T = T;
    es->batch_tok_m2 = tok_m2;
    es->batch_tok_m1 = tok_m1;
    es->batch_out = out_T_2048;
    es->job_err = 0;
    es->workers_done = 0;
    es->job_gen++;
    pthread_cond_broadcast(&es->cv_work);
    while (es->workers_done < es->num_threads) {
        pthread_cond_wait(&es->cv_done, &es->mu);
    }
    int err = es->job_err;
    pthread_mutex_unlock(&es->mu);

    es->total_wait_us += (engram_now_us() - t0);
    es->total_lookups += (uint64_t)T;
    return err == 0;
}
