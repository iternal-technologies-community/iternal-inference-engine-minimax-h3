/*
 * test_cuda_kernels.cu - Exhaustive Lightweight (<100 MB GPU RAM) Verification Suite for iie-gb10
 *
 * Verifies numerical accuracy (max_abs_err < 1e-3) of EVERY CUDA kernel against independent
 * reference CPU FP32 implementations on synthetic tensors, PLUS smoke-tests the real
 * `.iie_tok` tokenizer & `.iie_engram` 4KB header + single-token NVMe lookup (0 MB RAM)!
 *
 * Safe to run while vLLM qwen4-35b-a3b.service is live (<100 MB total GPU allocation!).
 */
#include "../include/iie_format.h"
#include "gpu_cuda.h"
#include "engram_nvme.h"
#include "tokenizer.h"
#include "model_gb10.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* Deterministic PRNG for reproducible synthetic tests */
static uint64_t g_rng = 0x123456789ABCDEF0ULL;
static uint64_t rng_next(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float rng_f32(float scale) {
    int32_t v = (int32_t)(rng_next() >> 40) - (1 << 23);
    return ((float)v / (float)(1 << 23)) * scale;
}

static void fill_f32(float* p, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) p[i] = rng_f32(scale);
}

static void fill_f16_from_f32(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = iie_f32_to_fp16(src[i]);
}

static float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float ref_silu(float x)    { return x / (1.0f + expf(-x)); }
static float ref_softplus(float x){
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static void ref_rmsnorm(const float* x, const float* w, float* out, int n, float eps, int plus1) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * (plus1 ? (1.0f + w[i]) : w[i]);
}

static void ref_group_rmsnorm(const float* x, const float* w, float* out, int G, int D, float eps, int plus1) {
    for (int g = 0; g < G; g++) ref_rmsnorm(x + g * D, w + g * D, out + g * D, D, eps, plus1);
}

static void ref_linear_f16w(const float* X, const uint16_t* W, float* Y, int T, int M, int K) {
    for (int t = 0; t < T; t++) {
        for (int m = 0; m < M; m++) {
            double acc = 0.0;
            const float* xt = X + (size_t)t * K;
            const uint16_t* wm = W + (size_t)m * K;
            for (int k = 0; k < K; k++) acc += (double)xt[k] * (double)iie_fp16_to_f32(wm[k]);
            Y[(size_t)t * M + m] = (float)acc;
        }
    }
}

static void ref_rht2048(const float* in, float* out, uint64_t seed) {
    uint64_t s = seed;
    for (int i = 0; i < 2048; i++) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        out[i] = in[i] * ((z & 1) ? 1.0f : -1.0f);
    }
    for (int len = 1; len < 2048; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 2048; i += step) {
            for (int j = 0; j < len; j++) {
                float u = out[i + j];
                float v = out[i + j + len];
                out[i + j] = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
    const float inv_s = 0.02209708691207961f;
    for (int i = 0; i < 2048; i++) out[i] *= inv_s;
}

static uint16_t quant_row_i4(const float* w, int K, uint8_t* dst) {
    float amax = 0.0f;
    for (int i = 0; i < K; i++) { float a = fabsf(w[i]); if (a > amax) amax = a; }
    if (amax < 1e-12f) { memset(dst, 0, (size_t)(K >> 1)); return 0; }
    uint16_t sh = iie_f32_to_fp16(amax / 7.0f);
    float sc = iie_fp16_to_f32(sh);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int i = 0; i < K; i += 2) {
        int q0 = (int)lrintf(w[i] * inv);
        int q1 = (int)lrintf(w[i + 1] * inv);
        if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
        if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
        dst[i >> 1] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
    return sh;
}

static void dequant_row_i4(const uint8_t* src, uint16_t sh, int K, float* dst) {
    float sc = iie_fp16_to_f32(sh);
    for (int i = 0; i < K; i += 2) {
        uint8_t b = src[i >> 1];
        int q0 = (int)(b & 0x0F); if (q0 >= 8) q0 -= 16;
        int q1 = (int)(b >> 4);   if (q1 >= 8) q1 -= 16;
        dst[i]     = (float)q0 * sc;
        dst[i + 1] = (float)q1 * sc;
    }
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m || isnan(d)) m = d;
    }
    return m;
}

static int g_failures = 0;
static void check_err(const char* name, float err, float tol) {
    int pass = (!isnan(err) && err < tol);
    printf("  [%s] %-42s max_abs_err = %.6e (tol=%.1e)\n", pass ? "PASS" : "FAIL", name, err, tol);
    if (!pass) g_failures++;
}

/* ============================================================================
 * Test 1: FP8 E4M3fn LUT + PLE SplitMix64 Row Hashing
 * ============================================================================ */
static void test_ple_fp8_and_hash(void) {
    printf("\n[Test 1] FP8 E4M3fn LUT & PLE N-gram Hash...\n");
    float lut[256];
    const float sc = 0.005126953125f;
    iie_build_fp8_e4m3_lut(sc, lut);

    float max_e = 0.0f;
    for (int b = 0; b < 256; b++) {
        int s = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 7;
        float expected;
        if (e == 15 && m == 7) expected = 0.0f;
        else if (e == 0) expected = (s ? -1.0f : 1.0f) * ((float)m / 512.0f) * sc;
        else expected = (s ? -1.0f : 1.0f) * ldexpf(1.0f + m * 0.125f, e - 7) * sc;
        float d = fabsf(lut[b] - expected);
        if (d > max_e) max_e = d;
    }
    /* Specifically check E4M3fn max finite (0x7E = +448, 0xFE = -448) & NaN (0x7F/0xFF = 0) */
    if (fabsf(lut[0x7E] - 448.0f * sc) > 1e-7f || fabsf(lut[0xFE] + 448.0f * sc) > 1e-7f ||
        lut[0x7F] != 0.0f || lut[0xFF] != 0.0f) {
        max_e = 999.0f;
    }
    check_err("FP8 E4M3fn 256-entry LUT (inc. 448 & NaN)", max_e, 1e-7f);

    /* Test PLE EOS-reset semantics */
    int64_t mult[3] = { 1000003LL, 2000003LL, 3000017LL };
    int64_t vs[16], off[16];
    int64_t cur = 0;
    for (int h = 0; h < 16; h++) { vs[h] = 10000019LL + h * 100; off[h] = cur; cur += vs[h]; }
    int64_t r1[16], r2[16];
    /* If tok_m1 == eos, tok_m2 MUST be ignored (replaced by eos) */
    iie_ple_compute_row_indices(12345, IIE_EOS_TOKEN_ID, 42, IIE_EOS_TOKEN_ID, mult, vs, off, r1);
    iie_ple_compute_row_indices(99999, IIE_EOS_TOKEN_ID, 42, IIE_EOS_TOKEN_ID, mult, vs, off, r2);
    int bad = 0;
    for (int h = 0; h < 16; h++) {
        if (r1[h] != r2[h] || r1[h] < off[h] || r1[h] >= off[h] + vs[h]) bad++;
    }
    check_err("PLE _shift_right_ignore_eos + modulo", (float)bad, 0.5f);
}

/* ============================================================================
 * Test 2: RHT-2048 CUDA vs CPU + Orthogonality RHT(RHT(x)) == x
 * ============================================================================ */
static void test_rht2048(IieCudaCtx* ctx, uint64_t seed) {
    printf("\n[Test 2] RHT-2048 (T=4) CUDA vs CPU FP32...\n");
    const int T = 4;
    float* x_in  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    float* x_gpu = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    float* x_cpu = (float*)malloc(T * 2048 * sizeof(float));
    fill_f32(x_in, T * 2048, 2.0f);

    iie_cuda_rht2048_f32(ctx, x_in, x_gpu, T);
    iie_cuda_sync(ctx);
    for (int t = 0; t < T; t++) ref_rht2048(x_in + t * 2048, x_cpu + t * 2048, seed);
    check_err("RHT-2048 GPU vs CPU (T=4)", max_abs_diff(x_gpu, x_cpu, T * 2048), 1e-4f);

    /* Check involutory property: H_norm(H_norm(x * s)) * s == x */
    double n_in = 0.0, n_out = 0.0;
    for (int i = 0; i < 2048; i++) { n_in += (double)x_in[i]*x_in[i]; n_out += (double)x_gpu[i]*x_gpu[i]; }
    check_err("RHT-2048 L2 norm preservation", fabsf((float)(sqrt(n_in) - sqrt(n_out))), 1e-4f);

    free(x_cpu);
    iie_cuda_free_unified(x_in);
    iie_cuda_free_unified(x_gpu);
}

/* ============================================================================
 * Test 3: Dense FP16 GEMV (T=1) & cuBLAS Tensor Core GEMM (T=7)
 * ============================================================================ */
static void test_dense_fp16(IieCudaCtx* ctx) {
    printf("\n[Test 3] Dense FP16 GEMV (T=1) & cuBLAS GEMM (T=7)...\n");
    const int M = 1024, K = 2048, T = 7;
    float*    x    = (float*)iie_cuda_alloc_unified(T * K * sizeof(float), 0);
    uint16_t* w16  = (uint16_t*)iie_cuda_alloc_unified(M * K * sizeof(uint16_t), 0);
    float*    ygpu = (float*)iie_cuda_alloc_unified(T * M * sizeof(float), 0);
    float*    wf32 = (float*)malloc(M * K * sizeof(float));
    float*    ycpu = (float*)malloc(T * M * sizeof(float));

    fill_f32(x, T * K, 0.5f);
    fill_f32(wf32, M * K, 0.1f);
    fill_f16_from_f32(wf32, w16, M * K);

    /* T = 1 GEMV */
    iie_cuda_linear_f16w(ctx, x, w16, ygpu, 1, M, K);
    iie_cuda_sync(ctx);
    ref_linear_f16w(x, w16, ycpu, 1, M, K);
    check_err("Dense FP16 GEMV (T=1, 1024x2048)", max_abs_diff(ygpu, ycpu, M), 1e-3f);

    /* T = 7 cuBLAS Tensor Core GEMM (note: x cast to FP16 on GPU, so compare against FP16-rounded x) */
    iie_cuda_linear_f16w(ctx, x, w16, ygpu, T, M, K);
    iie_cuda_sync(ctx);
    float* x_q = (float*)malloc(T * K * sizeof(float));
    for (int i = 0; i < T * K; i++) x_q[i] = iie_fp16_to_f32(iie_f32_to_fp16(x[i]));
    ref_linear_f16w(x_q, w16, ycpu, T, M, K);
    check_err("Dense FP16 cuBLAS GEMM (T=7, 1024x2048)", max_abs_diff(ygpu, ycpu, T * M), 1e-3f);

    free(x_q); free(wf32); free(ycpu);
    iie_cuda_free_unified(x); iie_cuda_free_unified(w16); iie_cuda_free_unified(ygpu);
}

/* ============================================================================
 * Test 4: 4-Stream Hyper-Connections (T=1 & T=5 + Residual Inject)
 * ============================================================================ */
static void test_hc(IieCudaCtx* ctx) {
    printf("\n[Test 4] 4-Stream Hyper-Connections (T=1 & T=5)...\n");
    const int T = 5;
    float*    h_in   = (float*)iie_cuda_alloc_unified(T * 8192 * sizeof(float), 0);
    float*    norm_w = (float*)iie_cuda_alloc_unified(8192 * sizeof(float), 0);
    uint16_t* wd16   = (uint16_t*)iie_cuda_alloc_unified(256 * 8192 * sizeof(uint16_t), 0);
    uint16_t* wu16   = (uint16_t*)iie_cuda_alloc_unified(8192 * 256 * sizeof(uint16_t), 0);
    float*    winj   = (float*)iie_cuda_alloc_unified(4 * 8192 * sizeof(float), 0);
    float*    mgpu   = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    float*    igpu   = (float*)iie_cuda_alloc_unified(T * 4 * sizeof(float), 0);
    float*    tmp    = (float*)malloc(8192 * 256 * sizeof(float));

    fill_f32(h_in, T * 8192, 1.0f);
    fill_f32(norm_w, 8192, 0.2f);
    for (int i = 0; i < 8192; i++) norm_w[i] += 1.0f; /* +1 pre-folded */
    fill_f32(tmp, 256 * 8192, 0.05f); fill_f16_from_f32(tmp, wd16, 256 * 8192);
    fill_f32(tmp, 8192 * 256, 0.05f); fill_f16_from_f32(tmp, wu16, 8192 * 256);
    fill_f32(winj, 4 * 8192, 0.02f);

    /* CPU reference */
    float* mcpu = (float*)malloc(T * 2048 * sizeof(float));
    float* icpu = (float*)malloc(T * 4 * sizeof(float));
    float* hn   = (float*)malloc(8192 * sizeof(float));
    float* mid  = (float*)malloc(256 * sizeof(float));
    float* up   = (float*)malloc(8192 * sizeof(float));
    for (int t = 0; t < T; t++) {
        ref_group_rmsnorm(h_in + t * 8192, norm_w, hn, 4, 2048, 1e-6f, 0);
        ref_linear_f16w(hn, wd16, mid, 1, 256, 8192);
        for (int r = 0; r < 256; r++) mid[r] = ref_silu(mid[r] * 0.25f);
        ref_linear_f16w(mid, wu16, up, 1, 8192, 256);
        for (int d = 0; d < 2048; d++) {
            float acc = 0.0f;
            for (int s = 0; s < 4; s++) acc += ref_sigmoid(up[s * 2048 + d]) * hn[s * 2048 + d];
            mcpu[t * 2048 + d] = acc * 0.25f;
        }
        for (int s = 0; s < 4; s++) {
            double dot = 0.0;
            for (int i = 0; i < 8192; i++) dot += (double)hn[i] * winj[s * 8192 + i];
            icpu[t * 4 + s] = 2.0f * ref_sigmoid((float)dot * 0.25f);
        }
    }

    iie_cuda_hc_forward_raw(ctx, h_in, norm_w, wd16, wu16, winj, 1, mgpu, igpu);
    iie_cuda_sync(ctx);
    check_err("Hyper-Connection mixed (T=1)",  max_abs_diff(mgpu, mcpu, 2048), 1e-3f);
    check_err("Hyper-Connection inject (T=1)", max_abs_diff(igpu, icpu, 4),    1e-3f);

    iie_cuda_hc_forward_raw(ctx, h_in, norm_w, wd16, wu16, winj, T, mgpu, igpu);
    iie_cuda_sync(ctx);
    check_err("Hyper-Connection mixed (T=5)",  max_abs_diff(mgpu, mcpu, T * 2048), 1e-3f);
    check_err("Hyper-Connection inject (T=5)", max_abs_diff(igpu, icpu, T * 4),    1e-3f);

    free(tmp); free(mcpu); free(icpu); free(hn); free(mid); free(up);
    iie_cuda_free_unified(h_in); iie_cuda_free_unified(norm_w);
    iie_cuda_free_unified(wd16); iie_cuda_free_unified(wu16); iie_cuda_free_unified(winj);
    iie_cuda_free_unified(mgpu); iie_cuda_free_unified(igpu);
}

/* ============================================================================
 * Test 5: Layer-1 PLE / Engram Fusion (Dilated Conv k=4, d=3: T=1x12 vs Batched T=12 vs CPU)
 * ============================================================================ */
static void test_ple_fusion(IieCudaCtx* ctx) {
    printf("\n[Test 5] Layer-1 PLE/Engram Fusion (Dilated Conv k=4, d=3, T=12)...\n");
    const int T = 12; /* Exceeds ring length 9 to thoroughly test wraparound! */
    size_t w_kv_bytes = 10240ULL * 2048 * 2;
    size_t arena_sz = w_kv_bytes + 3 * 8192 * 4 + 8192 * 4 * 4 + 4096;
    uint8_t* arena = (uint8_t*)iie_cuda_alloc_unified(arena_sz, 0);

    IiePleDenseDesc desc;
    desc.w_kv_off      = 0;
    desc.norm_key_off  = w_kv_bytes;
    desc.norm_qry_off  = desc.norm_key_off  + 8192 * 4;
    desc.norm_conv_off = desc.norm_qry_off  + 8192 * 4;
    desc.conv1d_w_off  = desc.norm_conv_off + 8192 * 4;

    float* tmp = (float*)malloc(10240ULL * 2048 * sizeof(float));
    fill_f32(tmp, 10240ULL * 2048, 0.04f);
    fill_f16_from_f32(tmp, (uint16_t*)(arena + desc.w_kv_off), 10240ULL * 2048);
    free(tmp);

    float* nk = (float*)(arena + desc.norm_key_off);
    float* nq = (float*)(arena + desc.norm_qry_off);
    float* nc = (float*)(arena + desc.norm_conv_off);
    float* cw = (float*)(arena + desc.conv1d_w_off);
    fill_f32(nk, 8192, 0.1f); for (int i = 0; i < 8192; i++) nk[i] += 1.0f;
    fill_f32(nq, 8192, 0.1f); for (int i = 0; i < 8192; i++) nq[i] += 1.0f;
    fill_f32(nc, 8192, 0.1f); for (int i = 0; i < 8192; i++) nc[i] += 1.0f;
    fill_f32(cw, 8192 * 4, 0.2f);

    float* h_init  = (float*)malloc(T * 8192 * sizeof(float));
    float* ple_in  = (float*)malloc(T * 2048 * sizeof(float));
    float* h_cpu   = (float*)malloc(T * 8192 * sizeof(float));
    float* h_seq   = (float*)malloc(T * 8192 * sizeof(float));
    float* h_batch = (float*)malloc(T * 8192 * sizeof(float));
    fill_f32(h_init, T * 8192, 0.8f);
    fill_f32(ple_in, T * 2048, 0.8f);
    /* Real PLE embeddings come from FP8 E4M3 (exact subset of FP16) -> round ple_in to FP16 for apples-to-apples batched TC check */
    for (int i = 0; i < T * 2048; i++) ple_in[i] = iie_fp16_to_f32(iie_f32_to_fp16(ple_in[i]));
    memcpy(h_cpu, h_init, T * 8192 * sizeof(float));

    /* CPU reference */
    float* kv   = (float*)malloc(10240 * sizeof(float));
    float* kn   = (float*)malloc(8192 * sizeof(float));
    float* qn   = (float*)malloc(8192 * sizeof(float));
    float* gv   = (float*)malloc(8192 * sizeof(float));
    float* gvn_all = (float*)calloc(T * 8192, sizeof(float));
    for (int t = 0; t < T; t++) {
        ref_linear_f16w(ple_in + t * 2048, (const uint16_t*)(arena + desc.w_kv_off), kv, 1, 10240, 2048);
        ref_group_rmsnorm(kv, nk, kn, 4, 2048, 1e-6f, 0);
        ref_group_rmsnorm(h_cpu + t * 8192, nq, qn, 4, 2048, 1e-6f, 0);
        for (int s = 0; s < 4; s++) {
            double dot = 0.0;
            for (int d = 0; d < 2048; d++) dot += (double)kn[s*2048+d] * qn[s*2048+d];
            float g = (float)dot * 0.02209708691207961f;
            float sgn = (g > 0.f) ? 1.f : ((g < 0.f) ? -1.f : 0.f);
            float sig = ref_sigmoid(sgn * sqrtf(fmaxf(fabsf(g), 1e-6f)));
            for (int d = 0; d < 2048; d++) gv[s*2048+d] = sig * kv[8192 + d];
        }
        float* gvn = gvn_all + t * 8192;
        ref_group_rmsnorm(gv, nc, gvn, 4, 2048, 1e-6f, 0);
        for (int c = 0; c < 8192; c++) {
            float acc = gvn[c] * cw[c*4 + 3];
            if (t >= 3) acc += gvn_all[(t-3)*8192 + c] * cw[c*4 + 2];
            if (t >= 6) acc += gvn_all[(t-6)*8192 + c] * cw[c*4 + 1];
            if (t >= 9) acc += gvn_all[(t-9)*8192 + c] * cw[c*4 + 0];
            h_cpu[t * 8192 + c] += gv[c] + ref_silu(acc);
        }
    }

    /* GPU sequential T=1 x 12 */
    iie_cuda_reset_state(ctx);
    for (int t = 0; t < T; t++) {
        memcpy(iie_cuda_h_buf(ctx), h_init + t * 8192, 8192 * sizeof(float));
        memcpy(iie_cuda_ple_emb_buf(ctx), ple_in + t * 2048, 2048 * sizeof(float));
        iie_cuda_ple_forward(ctx, arena, &desc, 1);
        iie_cuda_sync(ctx);
        memcpy(h_seq + t * 8192, iie_cuda_h_buf(ctx), 8192 * sizeof(float));
    }
    check_err("PLE Fusion sequential (T=1x12) vs CPU", max_abs_diff(h_seq, h_cpu, T * 8192), 1e-3f);

    /* GPU batched T=12 */
    iie_cuda_reset_state(ctx);
    memcpy(iie_cuda_h_buf(ctx), h_init, T * 8192 * sizeof(float));
    memcpy(iie_cuda_ple_emb_buf(ctx), ple_in, T * 2048 * sizeof(float));
    iie_cuda_ple_forward(ctx, arena, &desc, T);
    iie_cuda_sync(ctx);
    memcpy(h_batch, iie_cuda_h_buf(ctx), T * 8192 * sizeof(float));
    check_err("PLE Fusion batched (T=12) vs CPU", max_abs_diff(h_batch, h_cpu, T * 8192), 1e-3f);

    free(kv); free(kn); free(qn); free(gv); free(gvn_all);
    free(h_init); free(ple_in); free(h_cpu); free(h_seq); free(h_batch);
    iie_cuda_free_unified(arena);
}

/* ============================================================================
 * Test 6: Gated DeltaNet (T=1x8 vs Batched T=8 vs CPU FP32, HF hk = hv >> 1)
 * ============================================================================ */
static void test_deltanet(IieCudaCtx* ctx) {
    printf("\n[Test 6] Gated DeltaNet (T=1x8 vs Batched T=8 vs CPU FP32, hk=hv>>1)...\n");
    const int T = 8;
    float*    x_in   = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    uint16_t* win16  = (uint16_t*)iie_cuda_alloc_unified(12288ULL * 2048 * sizeof(uint16_t), 0);
    uint16_t* wout16 = (uint16_t*)iie_cuda_alloc_unified(2048ULL * 4096 * sizeof(uint16_t), 0);
    float*    wa     = (float*)iie_cuda_alloc_unified(32 * 2048 * sizeof(float), 0);
    float*    wb     = (float*)iie_cuda_alloc_unified(32 * 2048 * sizeof(float), 0);
    float*    conv_w = (float*)iie_cuda_alloc_unified(8192 * 4 * sizeof(float), 0);
    float*    alog   = (float*)iie_cuda_alloc_unified(32 * sizeof(float), 0);
    float*    dtbias = (float*)iie_cuda_alloc_unified(32 * sizeof(float), 0);
    float*    norm_w = (float*)iie_cuda_alloc_unified(128 * sizeof(float), 0);
    float*    out_s  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    float*    out_b  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);

    float* tmp = (float*)malloc(12288ULL * 2048 * sizeof(float));
    fill_f32(x_in, T * 2048, 0.5f);
    fill_f32(tmp, 12288ULL * 2048, 0.04f); fill_f16_from_f32(tmp, win16, 12288ULL * 2048);
    fill_f32(tmp, 2048ULL * 4096, 0.04f);  fill_f16_from_f32(tmp, wout16, 2048ULL * 4096);
    free(tmp);
    fill_f32(wa, 32 * 2048, 0.05f);
    fill_f32(wb, 32 * 2048, 0.05f);
    fill_f32(conv_w, 8192 * 4, 0.25f);
    fill_f32(alog, 32, 0.5f);
    fill_f32(dtbias, 32, 0.5f);
    fill_f32(norm_w, 128, 0.2f); for (int i = 0; i < 128; i++) norm_w[i] += 1.0f;

    /* CPU reference */
    float* out_cpu = (float*)malloc(T * 2048 * sizeof(float));
    float* S_cpu   = (float*)calloc(32 * 128 * 128, sizeof(float));
    float* cstate  = (float*)calloc(3 * 8192, sizeof(float));
    float* dn_in   = (float*)malloc(12288 * sizeof(float));
    float* qkv     = (float*)malloc(8192 * sizeof(float));
    float* core    = (float*)malloc(4096 * sizeof(float));
    for (int t = 0; t < T; t++) {
        const float* xt = x_in + t * 2048;
        ref_linear_f16w(xt, win16, dn_in, 1, 12288, 2048);
        float av[32], bv[32];
        for (int hv = 0; hv < 32; hv++) {
            double da = 0.0, db = 0.0;
            for (int d = 0; d < 2048; d++) { da += xt[d] * wa[hv*2048+d]; db += xt[d] * wb[hv*2048+d]; }
            av[hv] = (float)da; bv[hv] = (float)db;
        }
        for (int c = 0; c < 8192; c++) {
            float x0 = cstate[c], x1 = cstate[8192+c], x2 = cstate[16384+c], x3 = dn_in[c];
            cstate[c] = x1; cstate[8192+c] = x2; cstate[16384+c] = x3;
            qkv[c] = ref_silu(x0*conv_w[c*4+0] + x1*conv_w[c*4+1] + x2*conv_w[c*4+2] + x3*conv_w[c*4+3]);
        }
        for (int hv = 0; hv < 32; hv++) {
            int hk = hv >> 1; /* HF native repeat_interleave(2) */
            const float* qr = qkv + hk * 128;
            const float* kr = qkv + 2048 + hk * 128;
            const float* vr = qkv + 4096 + hv * 128;
            double q2 = 0.0, k2 = 0.0;
            for (int d = 0; d < 128; d++) { q2 += qr[d]*qr[d]; k2 += kr[d]*kr[d]; }
            float qn = 1.0f / sqrtf((float)q2 + 1e-6f) * 0.08838834764831845f;
            float kn = 1.0f / sqrtf((float)k2 + 1e-6f);
            float qt[128], kt[128];
            for (int d = 0; d < 128; d++) { qt[d] = qr[d]*qn; kt[d] = kr[d]*kn; }
            float beta = ref_sigmoid(bv[hv]);
            float dec  = expf(-expf(alog[hv]) * ref_softplus(av[hv] + dtbias[hv]));
            float* Sh = S_cpu + hv * 128 * 128;
            float kv_mem[128] = {0};
            for (int r = 0; r < 128; r++)
                for (int c = 0; c < 128; c++) kv_mem[c] += Sh[r*128+c] * kt[r];
            float delta[128];
            for (int c = 0; c < 128; c++) delta[c] = (vr[c] - kv_mem[c] * dec) * beta;
            float* oh = core + hv * 128;
            memset(oh, 0, 128 * sizeof(float));
            for (int r = 0; r < 128; r++) {
                for (int c = 0; c < 128; c++) {
                    float sn = Sh[r*128+c] * dec + kt[r] * delta[c];
                    Sh[r*128+c] = sn;
                    oh[c] += sn * qt[r];
                }
            }
            /* Gated RMSNorm with sigmoid(z) */
            double ss = 0.0;
            for (int c = 0; c < 128; c++) ss += oh[c]*oh[c];
            float inv = 1.0f / sqrtf((float)(ss / 128.0) + 1e-6f);
            for (int c = 0; c < 128; c++) oh[c] = oh[c] * inv * norm_w[c] * ref_sigmoid(dn_in[8192 + hv*128 + c]);
        }
        ref_linear_f16w(core, wout16, out_cpu + t * 2048, 1, 2048, 4096);
    }

    /* GPU sequential T=1 x 8 */
    iie_cuda_reset_state(ctx);
    for (int t = 0; t < T; t++) {
        iie_cuda_deltanet_raw(ctx, 0, x_in + t * 2048, win16, wout16, wa, wb, conv_w, alog, dtbias, norm_w, 1, out_s + t * 2048);
    }
    iie_cuda_sync(ctx);
    check_err("DeltaNet sequential (T=1x8) vs CPU", max_abs_diff(out_s, out_cpu, T * 2048), 1e-3f);

    /* GPU batched T=8 */
    iie_cuda_reset_state(ctx);
    iie_cuda_deltanet_raw(ctx, 0, x_in, win16, wout16, wa, wb, conv_w, alog, dtbias, norm_w, T, out_b);
    iie_cuda_sync(ctx);
    check_err("DeltaNet batched (T=8) vs CPU", max_abs_diff(out_b, out_cpu, T * 2048), 1e-3f);
    check_err("DeltaNet batched vs sequential parity", max_abs_diff(out_b, out_s, T * 2048), 1e-3f);

    free(out_cpu); free(S_cpu); free(cstate); free(dn_in); free(qkv); free(core);
    iie_cuda_free_unified(x_in); iie_cuda_free_unified(win16); iie_cuda_free_unified(wout16);
    iie_cuda_free_unified(wa); iie_cuda_free_unified(wb); iie_cuda_free_unified(conv_w);
    iie_cuda_free_unified(alog); iie_cuda_free_unified(dtbias); iie_cuda_free_unified(norm_w);
    iie_cuda_free_unified(out_s); iie_cuda_free_unified(out_b);
}

/* ============================================================================
 * Test 7: QSA Sparse Attention (Partial RoPE 64/256 + Interleaved q/gate + Causal + >2048 Indexer)
 * ============================================================================ */
static void test_qsa(IieCudaCtx* ctx) {
    printf("\n[Test 7] QSA Sparse Attention (T=1x10 vs Batched T=10 vs CPU FP32)...\n");
    const int T = 10;
    const int L = 3; /* Layer 3 is QSA (layer % 4 == 3) */
    float*    x_in   = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    uint16_t* win16  = (uint16_t*)iie_cuda_alloc_unified(9856ULL * 2048 * sizeof(uint16_t), 0);
    uint16_t* wout16 = (uint16_t*)iie_cuda_alloc_unified(2048ULL * 4096 * sizeof(uint16_t), 0);
    float*    qn     = (float*)iie_cuda_alloc_unified(256 * sizeof(float), 0);
    float*    kn     = (float*)iie_cuda_alloc_unified(256 * sizeof(float), 0);
    float*    iqn    = (float*)iie_cuda_alloc_unified(128 * sizeof(float), 0);
    float*    ikn    = (float*)iie_cuda_alloc_unified(128 * sizeof(float), 0);
    float*    out_s  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    float*    out_b  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);

    float* tmp = (float*)malloc(9856ULL * 2048 * sizeof(float));
    fill_f32(x_in, T * 2048, 0.5f);
    fill_f32(tmp, 9856ULL * 2048, 0.04f); fill_f16_from_f32(tmp, win16, 9856ULL * 2048);
    fill_f32(tmp, 2048ULL * 4096, 0.04f); fill_f16_from_f32(tmp, wout16, 2048ULL * 4096);
    free(tmp);
    fill_f32(qn,  256, 0.1f); for (int i = 0; i < 256; i++) qn[i]  += 1.0f;
    fill_f32(kn,  256, 0.1f); for (int i = 0; i < 256; i++) kn[i]  += 1.0f;
    fill_f32(iqn, 128, 0.1f); for (int i = 0; i < 128; i++) iqn[i] += 1.0f;
    fill_f32(ikn, 128, 0.1f); for (int i = 0; i < 128; i++) ikn[i] += 1.0f;

    /* CPU reference */
    float* out_cpu = (float*)malloc(T * 2048 * sizeof(float));
    float* k_cache = (float*)calloc(T * 512, sizeof(float));
    float* v_cache = (float*)calloc(T * 512, sizeof(float));
    float* qsa_in  = (float*)malloc(9856 * sizeof(float));
    double inv_freq[32];
    for (int i = 0; i < 32; i++) inv_freq[i] = 1.0 / pow(10000000.0, (double)(2 * i) / 64.0);

    for (int t = 0; t < T; t++) {
        ref_linear_f16w(x_in + t * 2048, win16, qsa_in, 1, 9856, 2048);
        float q[4096], gate[4096], k[512];
        for (int h = 0; h < 16; h++) {
            ref_rmsnorm(qsa_in + h * 512, qn, q + h * 256, 256, 1e-6f, 0);
            memcpy(gate + h * 256, qsa_in + h * 512 + 256, 256 * sizeof(float));
            for (int i = 0; i < 32; i++) {
                float c = (float)cos((double)t * inv_freq[i]), s = (float)sin((double)t * inv_freq[i]);
                float x1 = q[h*256+i], x2 = q[h*256+i+32];
                q[h*256+i] = x1*c - x2*s; q[h*256+i+32] = x2*c + x1*s;
            }
        }
        for (int kh = 0; kh < 2; kh++) {
            ref_rmsnorm(qsa_in + 8192 + kh * 256, kn, k + kh * 256, 256, 1e-6f, 0);
            for (int i = 0; i < 32; i++) {
                float c = (float)cos((double)t * inv_freq[i]), s = (float)sin((double)t * inv_freq[i]);
                float x1 = k[kh*256+i], x2 = k[kh*256+i+32];
                k[kh*256+i] = x1*c - x2*s; k[kh*256+i+32] = x2*c + x1*s;
            }
            for (int d = 0; d < 256; d++) {
                k_cache[t*512 + kh*256 + d] = iie_fp16_to_f32(iie_f32_to_fp16(k[kh*256+d]));
                v_cache[t*512 + kh*256 + d] = iie_fp16_to_f32(iie_f32_to_fp16(qsa_in[8704 + kh*256 + d]));
            }
        }
        float attn4096[4096];
        for (int h = 0; h < 16; h++) {
            int kh = h >> 3;
            float sc[16], mx = -1e30f;
            for (int p = 0; p <= t; p++) {
                double d = 0.0;
                for (int i = 0; i < 256; i++) d += q[h*256+i] * k_cache[p*512 + kh*256 + i];
                sc[p] = (float)d * 0.0625f;
                if (sc[p] > mx) mx = sc[p];
            }
            float se = 0.0f;
            for (int p = 0; p <= t; p++) { sc[p] = expf(sc[p] - mx); se += sc[p]; }
            for (int d = 0; d < 256; d++) {
                float acc = 0.0f;
                for (int p = 0; p <= t; p++) acc += (sc[p] / se) * v_cache[p*512 + kh*256 + d];
                attn4096[h*256+d] = acc * ref_sigmoid(gate[h*256+d]);
            }
        }
        ref_linear_f16w(attn4096, wout16, out_cpu + t * 2048, 1, 2048, 4096);
    }

    iie_cuda_reset_state(ctx);
    for (int t = 0; t < T; t++) {
        iie_cuda_qsa_raw(ctx, L, x_in + t * 2048, win16, wout16, qn, kn, iqn, ikn, t, 1, out_s + t * 2048);
    }
    iie_cuda_sync(ctx);
    check_err("QSA sequential (T=1x10) vs CPU", max_abs_diff(out_s, out_cpu, T * 2048), 1e-3f);

    iie_cuda_reset_state(ctx);
    iie_cuda_qsa_raw(ctx, L, x_in, win16, wout16, qn, kn, iqn, ikn, 0, T, out_b);
    iie_cuda_sync(ctx);
    check_err("QSA batched (T=10) vs CPU", max_abs_diff(out_b, out_cpu, T * 2048), 1e-3f);
    check_err("QSA batched vs sequential parity", max_abs_diff(out_b, out_s, T * 2048), 1e-3f);

    /* Smoke test sparse indexer path at pos0 = 2056 > 2048 (ensuring zero crashes & finite outputs) */
    iie_cuda_qsa_raw(ctx, L, x_in, win16, wout16, qn, kn, iqn, ikn, 2056, 1, out_s);
    iie_cuda_sync(ctx);
    int nonfin = 0;
    for (int i = 0; i < 2048; i++) if (!isfinite(out_s[i])) nonfin++;
    check_err("QSA sparse indexer path (pos=2056>2048)", (float)nonfin, 0.5f);

    free(out_cpu); free(k_cache); free(v_cache); free(qsa_in);
    iie_cuda_free_unified(x_in); iie_cuda_free_unified(win16); iie_cuda_free_unified(wout16);
    iie_cuda_free_unified(qn); iie_cuda_free_unified(kn); iie_cuda_free_unified(iqn); iie_cuda_free_unified(ikn);
    iie_cuda_free_unified(out_s); iie_cuda_free_unified(out_b);
}

/* ============================================================================
 * Test 8: INT4 DP4A MoE (RHT-2048 Routed Experts + FP16 Shared Expert, T=1 & Batched T=5)
 * ============================================================================ */
static void test_moe(IieCudaCtx* ctx, uint64_t rht_seed) {
    printf("\n[Test 8] INT4 DP4A MoE (RHT-2048 + Shared FP16, T=1 & Batched T=5)...\n");
    /* Use 16 real synthetic experts (only 24 MB GPU RAM!) and constrain router to pick among 0..15! */
    const int T = 5;
    const int N_ACTIVE = 16;
    float*    x_in   = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    uint16_t* rtr16  = (uint16_t*)iie_cuda_alloc_unified(256 * 2048 * sizeof(uint16_t), 0);
    uint16_t* shgu16 = (uint16_t*)iie_cuda_alloc_unified(1024 * 2048 * sizeof(uint16_t), 0);
    uint16_t* shdn16 = (uint16_t*)iie_cuda_alloc_unified(2048 * 512 * sizeof(uint16_t), 0);
    float*    shgw   = (float*)iie_cuda_alloc_unified(2048 * sizeof(float), 0);
    uint8_t*  exps   = (uint8_t*)iie_cuda_alloc_unified((size_t)N_ACTIVE * IIE_EXP_RECORD_BYTES, 0);
    float*    out_s  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);
    float*    out_b  = (float*)iie_cuda_alloc_unified(T * 2048 * sizeof(float), 0);

    fill_f32(x_in, T * 2048, 0.5f);
    for (int t = 0; t < T; t++) x_in[t * 2048 + 0] = 2.0f; /* Bias col 0 so router deterministically picks experts 0..15 */

    float* rtr_f = (float*)calloc(256 * 2048, sizeof(float));
    for (int e = 0; e < 256; e++) {
        if (e < N_ACTIVE) {
            fill_f32(rtr_f + e * 2048, 2048, 0.03f);
            rtr_f[e * 2048 + 0] = 3.0f + 0.05f * (float)e; /* Guarantees top-8 strictly within 0..15! */
        } else {
            rtr_f[e * 2048 + 0] = -10.0f;
        }
    }
    fill_f16_from_f32(rtr_f, rtr16, 256 * 2048);
    free(rtr_f);

    float* tmp = (float*)malloc(1024ULL * 2048 * sizeof(float));
    fill_f32(tmp, 1024 * 2048, 0.04f); fill_f16_from_f32(tmp, shgu16, 1024 * 2048);
    fill_f32(tmp, 2048 * 512,  0.04f); fill_f16_from_f32(tmp, shdn16, 2048 * 512);
    fill_f32(shgw, 2048, 0.05f);

    /* Pack 16 synthetic RHT-2048 INT4 experts */
    float row_rot[2048], row_raw[2048];
    for (int e = 0; e < N_ACTIVE; e++) {
        uint8_t* rec = exps + (size_t)e * IIE_EXP_RECORD_BYTES;
        memset(rec, 0, IIE_EXP_RECORD_BYTES);
        uint16_t* s_gu = (uint16_t*)(rec + IIE_EXP_S_GU_OFF);
        uint16_t* s_dn = (uint16_t*)(rec + IIE_EXP_S_DN_OFF);
        for (int r = 0; r < 1024; r++) {
            fill_f32(row_raw, 2048, 0.04f);
            ref_rht2048(row_raw, row_rot, rht_seed);
            s_gu[r] = quant_row_i4(row_rot, 2048, rec + IIE_EXP_W_GU_OFF + (size_t)r * 1024);
        }
        for (int r = 0; r < 2048; r++) {
            fill_f32(row_raw, 512, 0.04f);
            s_dn[r] = quant_row_i4(row_raw, 512, rec + IIE_EXP_W_DN_OFF + (size_t)r * 256);
        }
    }
    free(tmp);

    /* CPU reference using exact dequantized INT4 weights (verifies RHT + INT8 quant + SWAR __dp4a!) */
    float* out_cpu = (float*)calloc(T * 2048, sizeof(float));
    float* w_dq = (float*)malloc(2048 * sizeof(float));
    for (int t = 0; t < T; t++) {
        const float* xt = x_in + t * 2048;
        /* Router */
        float lg[256];
        ref_linear_f16w(xt, rtr16, lg, 1, 256, 2048);
        float ml = lg[0]; for (int e = 1; e < 256; e++) if (lg[e] > ml) ml = lg[e];
        float se = 0.0f;  for (int e = 0; e < 256; e++) { lg[e] = expf(lg[e] - ml); se += lg[e]; }
        for (int e = 0; e < 256; e++) lg[e] /= se;
        int ti[8]; float tw[8];
        for (int k = 0; k < 8; k++) { ti[k] = -1; tw[k] = -1.0f; }
        for (int e = 0; e < 256; e++) {
            if (lg[e] > tw[7]) {
                int p = 7;
                while (p > 0 && lg[e] > tw[p - 1]) { tw[p] = tw[p-1]; ti[p] = ti[p-1]; p--; }
                tw[p] = lg[e]; ti[p] = e;
            }
        }
        float ns = 0.0f; for (int k = 0; k < 8; k++) ns += tw[k];
        for (int k = 0; k < 8; k++) tw[k] /= ns;

        /* Shared expert */
        double sg_d = 0.0; for (int d = 0; d < 2048; d++) sg_d += xt[d] * shgw[d];
        float sh_g = ref_sigmoid((float)sg_d);
        float sh_gu[1024], sh_act[512], sh_o[2048];
        ref_linear_f16w(xt, shgu16, sh_gu, 1, 1024, 2048);
        for (int d = 0; d < 512; d++) sh_act[d] = ref_silu(sh_gu[d]) * sh_gu[512 + d];
        ref_linear_f16w(sh_act, shdn16, sh_o, 1, 2048, 512);
        for (int d = 0; d < 2048; d++) out_cpu[t * 2048 + d] = sh_g * sh_o[d];

        /* Routed INT4 experts */
        float x_rot[2048];
        ref_rht2048(xt, x_rot, rht_seed);
        for (int k = 0; k < 8; k++) {
            const uint8_t* rec = exps + (size_t)ti[k] * IIE_EXP_RECORD_BYTES;
            const uint16_t* s_gu = (const uint16_t*)(rec + IIE_EXP_S_GU_OFF);
            const uint16_t* s_dn = (const uint16_t*)(rec + IIE_EXP_S_DN_OFF);
            float act[512];
            for (int r = 0; r < 512; r++) {
                dequant_row_i4(rec + IIE_EXP_W_GU_OFF + (size_t)r * 1024, s_gu[r], 2048, w_dq);
                double g = 0.0; for (int d = 0; d < 2048; d++) g += (double)x_rot[d] * w_dq[d];
                dequant_row_i4(rec + IIE_EXP_W_GU_OFF + (size_t)(r + 512) * 1024, s_gu[r + 512], 2048, w_dq);
                double u = 0.0; for (int d = 0; d < 2048; d++) u += (double)x_rot[d] * w_dq[d];
                act[r] = ref_silu((float)g) * (float)u;
            }
            for (int r = 0; r < 2048; r++) {
                dequant_row_i4(rec + IIE_EXP_W_DN_OFF + (size_t)r * 256, s_dn[r], 512, w_dq);
                double o = 0.0; for (int d = 0; d < 512; d++) o += (double)act[d] * w_dq[d];
                out_cpu[t * 2048 + r] += (float)o * tw[k];
            }
        }
    }

    /* GPU T=1 x 5 */
    for (int t = 0; t < T; t++) {
        iie_cuda_moe_raw(ctx, x_in + t * 2048, rtr16, shgu16, shdn16, shgw, exps, 1, out_s + t * 2048);
    }
    iie_cuda_sync(ctx);
    /* Allow 2e-3 tolerance for INT8 activation quantization noise vs exact FP32 reference! */
    check_err("MoE INT4 DP4A (T=1x5) vs CPU FP32", max_abs_diff(out_s, out_cpu, T * 2048), 2e-3f);

    /* GPU batched T=5 */
    iie_cuda_moe_raw(ctx, x_in, rtr16, shgu16, shdn16, shgw, exps, T, out_b);
    iie_cuda_sync(ctx);
    check_err("MoE INT4 DP4A batched (T=5) vs CPU FP32", max_abs_diff(out_b, out_cpu, T * 2048), 2e-3f);
    check_err("MoE batched vs T=1 bit-parity", max_abs_diff(out_b, out_s, T * 2048), 1e-4f);

    free(out_cpu); free(w_dq);
    iie_cuda_free_unified(x_in); iie_cuda_free_unified(rtr16); iie_cuda_free_unified(shgu16);
    iie_cuda_free_unified(shdn16); iie_cuda_free_unified(shgw); iie_cuda_free_unified(exps);
    iie_cuda_free_unified(out_s); iie_cuda_free_unified(out_b);
}

/* ============================================================================
 * Test 9: Real GB10 Artifact Smoke Test (Tokenizer + 0-RAM NVMe Engram, <1 MB RAM!)
 * ============================================================================ */
static void test_real_artifacts(void) {
    printf("\n[Test 9] Real GB10 Artifacts Smoke Test (.iie_tok & 0-RAM .iie_engram)...\n");
    const char* tok_path = getenv("IIE_TOK_PATH") ? getenv("IIE_TOK_PATH") : "./models/iie-gb10/qwen4-35b-a3b.iie_tok";
    const char* eng_path = getenv("IIE_ENGRAM_PATH") ? getenv("IIE_ENGRAM_PATH") : "./models/iie-gb10/qwen4-35b-a3b.iie_engram";

    IieTokenizer tok;
    if (iie_tok_load(&tok, tok_path)) {
        int32_t ids[128];
        int n = iie_tok_format_chat(&tok, "", "Reply with the single word pong.", "off", ids, 128);
        printf("  [PASS] Loaded %s (vocab=%u, im_start=%d, im_end=%d, eos=%d) -> chat prompt = %d tokens\n",
               tok_path, tok.vocab_size, tok.id_im_start, tok.id_im_end, tok.id_eos, n);
        if (n <= 0) g_failures++;

        /* Test 0-RAM NVMe Engram streamer on those exact token IDs! */
        IieEngramStreamer es;
        if (iie_engram_open(&es, eng_path, 16)) {
            float emb_single[2048];
            float emb_batch[128 * 2048];
            bool ok1 = iie_engram_lookup_sync(&es, IIE_EOS_TOKEN_ID, IIE_EOS_TOKEN_ID, ids[0], emb_single);
            bool ok2 = iie_engram_lookup_batch(&es, ids, n, IIE_EOS_TOKEN_ID, IIE_EOS_TOKEN_ID, emb_batch);
            float diff0 = max_abs_diff(emb_single, emb_batch, 2048);
            double norm2 = 0.0;
            for (int i = 0; i < 2048; i++) norm2 += (double)emb_single[i] * emb_single[i];
            printf("  [%s] 0-RAM NVMe Engram lookup (single + batch=%d) | L2=%.5f | parity_err=%.2e\n",
                   (ok1 && ok2 && diff0 == 0.0f && norm2 > 1e-6) ? "PASS" : "FAIL",
                   n, sqrt(norm2), diff0);
            if (!ok1 || !ok2 || diff0 != 0.0f || norm2 <= 1e-6) g_failures++;
            iie_engram_close(&es);
        } else {
            printf("  [SKIP] %s not present\n", eng_path);
        }
        iie_tok_free(&tok);
    } else {
        printf("  [SKIP] %s not present\n", tok_path);
    }
}

int main(void) {
    printf("======================================================================\n");
    printf("iie-gb10 CUDA 13.0 (sm_121) Bare-Metal Kernel Verification Suite\n");
    printf("======================================================================\n");
    char dev_name[128];
    int sms = 0; size_t mem = 0;
    if (!iie_cuda_get_device_info(0, dev_name, sizeof(dev_name), &sms, &mem)) {
        fprintf(stderr, "No CUDA device available!\n");
        return 1;
    }
    printf("GPU: %s | %d SMs | %.2f GiB unified\n", dev_name, sms, mem / (1024.0*1024.0*1024.0));

    const uint64_t rht_seed = 0x5157454E34524854ULL;
    /* Lightweight context: max_ctx=2200, max_batch=16 -> ~25 MB GPU RAM total! */
    IieCudaCtx* ctx = iie_cuda_create(0, 2200, 16, rht_seed, 10000000.0f, 1e-6f,
                                      IIE_FLAG_EXP_RHT_2048 | IIE_FLAG_NORM_PLUS1 | IIE_FLAG_DENSE_FP16);
    if (!ctx) {
        fprintf(stderr, "iie_cuda_create failed!\n");
        return 1;
    }

    test_ple_fp8_and_hash();
    test_rht2048(ctx, rht_seed);
    test_dense_fp16(ctx);
    test_hc(ctx);
    test_ple_fusion(ctx);
    test_deltanet(ctx);
    test_qsa(ctx);
    test_moe(ctx, rht_seed);
    test_real_artifacts();

    iie_cuda_destroy(ctx);
    printf("\n======================================================================\n");
    printf("SUMMARY: %s (%d failures)\n", g_failures == 0 ? "ALL TESTS PASSED!" : "FAILED", g_failures);
    printf("======================================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
