/*
 * engram_nvme.h - Zero-RAM Async POSIX NVMe Streamer for Qwen4-35B-A3B's 20B Native-FP8 PLE Table
 *
 * Streams .iie_engram [160,003,584 x 128] native FP8 E4M3fn rows directly from NVMe SSD via
 * POSIX pread() across a persistent 16-thread pthread pool overlapped with Layer 0 on GPU.
 * RAM usage: < 64 KB. Numerical fidelity: bit-exact FP8 E4M3fn x global fp8_scale!
 */
#ifndef IIE_ENGRAM_NVME_H
#define IIE_ENGRAM_NVME_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <pthread.h>
#include "../include/iie_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IIE_ENGRAM_MAX_THREADS 16

typedef struct IieEngramStreamer IieEngramStreamer;

struct IieEngramStreamer {
    int             fd;
    IieEngramHeader hdr;

    /* Precomputed 256-entry exact FP8 E4M3fn -> FP32 * hdr.fp8_scale LUT */
    float           fp8_lut[256];

    /* Persistent POSIX pthread pool for concurrent NVMe pread() */
    int             num_threads;
    pthread_t       threads[IIE_ENGRAM_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    int             stop;
    uint64_t        job_gen;
    int             workers_done;

    /* Active async/batch job state */
    int             job_mode; /* 1 = single-token async (16 heads), 2 = batch (T * 16 heads) */
    int64_t         single_rows[16];
    uint8_t         single_raw[16][128];
    const int32_t*  batch_tokens;
    int             batch_T;
    int32_t         batch_tok_m2;
    int32_t         batch_tok_m1;
    float*          batch_out;
    int             job_err;
    bool            in_flight;

    /* Telemetry */
    uint64_t        total_lookups;
    double          total_wait_us;
};

/* Build exact IEEE/OCP FP8 E4M3fn -> FP32 LUT scaled by `scale` (NaN 0x7F/0xFF -> 0.0f) */
void iie_build_fp8_e4m3_lut(float scale, float out_lut[256]);

/* Exact Qwen4 _shift_right_ignore_eos + 16-head prime-modulo row index hashing */
void iie_ple_compute_row_indices(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_0,
    int32_t eos_id,
    const int64_t mult[3],
    const int64_t vocab_sizes[16],
    const int64_t offsets[16],
    int64_t out_rows[16]
);

/* Open .iie_engram file and spawn persistent I/O thread pool (default num_threads = 16) */
bool iie_engram_open(IieEngramStreamer* es, const char* engram_path, int num_threads);
void iie_engram_close(IieEngramStreamer* es);

/* Async single-token prefetch: launch 16 concurrent NVMe pread()s (overlap with Layer 0 on GPU!) */
void iie_engram_prefetch_async(IieEngramStreamer* es, int32_t tok_m2, int32_t tok_m1, int32_t tok_0);

/* Wait for in-flight reads and dequantize via fp8_lut to out_2048[2048] FP32 */
bool iie_engram_wait_and_dequant(IieEngramStreamer* es, float* out_2048);

/* Synchronous single-token lookup */
bool iie_engram_lookup_sync(IieEngramStreamer* es, int32_t tok_m2, int32_t tok_m1, int32_t tok_0, float* out_2048);

/* Parallel batched lookup for T tokens -> out_T_2048[T * 2048] FP32 (all 16 I/O threads busy!) */
bool iie_engram_lookup_batch(
    IieEngramStreamer* es,
    const int32_t*     tokens, /* may be NULL -> treated as eos_id */
    int                T,
    int32_t            tok_m2,
    int32_t            tok_m1,
    float*             out_T_2048
);

#ifdef __cplusplus
}
#endif

#endif /* IIE_ENGRAM_NVME_H */
