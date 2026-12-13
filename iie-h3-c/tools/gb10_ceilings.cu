// gb10_ceilings.cu - Measure REAL NVIDIA GB10 (sm_121) hardware ceilings & cuBLASLt top-K heuristics
// Follows inference-optimisation/references/ceilings.md: measure, never trust spec sheets!
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLASLt err %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while(0)

static double measure_d2d_gbps(size_t bytes, int iters = 15) {
    void *src = nullptr, *dst = nullptr;
    CUDA_CHECK(cudaMalloc(&src, bytes));
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    CUDA_CHECK(cudaMemset(src, 0x5a, bytes));
    CUDA_CHECK(cudaMemset(dst, 0x00, bytes));
    for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> samples;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        // Read + Write = 2 * bytes
        samples.push_back((2.0 * (double)bytes) / ((double)ms * 1e6));
    }
    std::sort(samples.begin(), samples.end());
    double med = samples[samples.size() / 2];
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    cudaFree(src);
    cudaFree(dst);
    return med;
}

static void sweep_cublaslt_shape(
    cublasLtHandle_t handle, void* ws, size_t ws_bytes,
    const char* name, int M, int N, int K, bool fp8, int topk = 16
) {
    size_t elem_sz = fp8 ? 1 : 2;
    void *d_W = nullptr, *d_X = nullptr, *d_Y = nullptr;
    float *d_sa = nullptr, *d_sb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)N * K * elem_sz));
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)M * K * elem_sz));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)M * N * 2));
    CUDA_CHECK(cudaMemset(d_W, fp8 ? 0x38 : 0x3c, (size_t)N * K * elem_sz));
    CUDA_CHECK(cudaMemset(d_X, fp8 ? 0x38 : 0x3c, (size_t)M * K * elem_sz));
    CUDA_CHECK(cudaMalloc(&d_sa, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sb, sizeof(float)));
    float one = 1.0f / 64.0f;
    CUDA_CHECK(cudaMemcpy(d_sa, &one, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, &one, sizeof(float), cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t opDesc;
    cublasLtMatrixLayout_t aLayout, bLayout, cLayout;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
    if (fp8) {
        int8_t fast_accum = 1;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sb, sizeof(d_sb)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sa, sizeof(d_sa)));
    }
    cudaDataType_t in_type = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&aLayout, in_type, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&bLayout, in_type, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cLayout, CUDA_R_16BF, N, M, N));

    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    std::vector<cublasLtMatmulHeuristicResult_t> heurs(topk);
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, opDesc, aLayout, bLayout, cLayout, cLayout, pref, topk, heurs.data(), &returned));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    double default_ms = 1e9, best_ms = 1e9;
    int best_idx = 0;
    float alpha = 1.0f, beta = 0.0f;
    int iters = (M >= 40000) ? 5 : 9;

    for (int hi = 0; hi < returned; ++hi) {
        if (heurs[hi].state != CUBLAS_STATUS_SUCCESS) continue;
        // Warmup
        cublasStatus_t st = cublasLtMatmul(handle, opDesc, &alpha, d_W, aLayout, d_X, bLayout, &beta, d_Y, cLayout, d_Y, cLayout, &heurs[hi].algo, ws, ws_bytes, 0);
        if (st != CUBLAS_STATUS_SUCCESS) continue;
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaEventRecord(e0));
            CUBLAS_CHECK(cublasLtMatmul(handle, opDesc, &alpha, d_W, aLayout, d_X, bLayout, &beta, d_Y, cLayout, d_Y, cLayout, &heurs[hi].algo, ws, ws_bytes, 0));
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            times.push_back((double)ms);
        }
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        if (hi == 0) default_ms = med;
        if (med < best_ms) { best_ms = med; best_idx = hi; }
    }

    double flops = 2.0 * (double)M * (double)N * (double)K;
    double def_tf = flops / (default_ms * 1e9);
    double best_tf = flops / (best_ms * 1e9);
    printf("{\"op\":\"%s\",\"dtype\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"returned\":%d,\"default_ms\":%.3f,\"default_tflops\":%.2f,\"best_idx\":%d,\"best_ms\":%.3f,\"best_tflops\":%.2f,\"gain_pct\":%.2f}\n",
           name, fp8 ? "fp8_e4m3" : "bf16", M, N, K, returned,
           default_ms, def_tf, best_idx, best_ms, best_tf,
           (default_ms - best_ms) / default_ms * 100.0);
    fflush(stdout);

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(aLayout);
    cublasLtMatrixLayoutDestroy(bLayout);
    cublasLtMatrixLayoutDestroy(cLayout);
    cublasLtMatmulDescDestroy(opDesc);
    cudaFree(d_W); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_sa); cudaFree(d_sb);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[gb10_ceilings] %s | SM %d.%d | SMs=%d | Mem=%.2f GiB | L2=%.1f MiB\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
            (double)prop.l2CacheSize / (1024.0 * 1024.0));

    // 1. Measure REAL D2D bandwidth across sizes (unified LPDDR5X)
    for (size_t mb : {256ULL, 512ULL, 1024ULL, 2048ULL}) {
        double gbps = measure_d2d_gbps(mb * 1024ULL * 1024ULL);
        printf("{\"op\":\"d2d_copy\",\"size_mb\":%zu,\"median_gbps\":%.2f}\n", mb, gbps);
    }
    fflush(stdout);

    // 2. Measure REAL GEMM compute + top-16 heuristic autotuning sweep
    cublasLtHandle_t handle;
    CUBLAS_CHECK(cublasLtCreate(&handle));
    size_t ws_bytes = 64ULL * 1024ULL * 1024ULL;
    void* ws = nullptr;
    CUDA_CHECK(cudaMalloc(&ws, ws_bytes));

    // Standard square ceilings
    sweep_cublaslt_shape(handle, ws, ws_bytes, "square_4096_bf16", 4096, 4096, 4096, false, 8);
    sweep_cublaslt_shape(handle, ws, ws_bytes, "square_8192_bf16", 8192, 8192, 8192, false, 8);
    sweep_cublaslt_shape(handle, ws, ws_bytes, "square_8192_fp8",  8192, 8192, 8192, true,  8);

    // Real MiniMax-H3 shapes at 720p (S=28000), 1080p-E5 (S=50688), and Real 1080p-90f (S=57744 aligned to 16)
    for (int S : {28000, 50688, 57744}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "h3_qkv_S%d", S);  sweep_cublaslt_shape(handle, ws, ws_bytes, buf, S, 21504, 5376, true, 16);
        snprintf(buf, sizeof(buf), "h3_out_S%d", S);  sweep_cublaslt_shape(handle, ws, ws_bytes, buf, S, 5376, 7168, true, 16);
        snprintf(buf, sizeof(buf), "h3_fc1_S%d", S);  sweep_cublaslt_shape(handle, ws, ws_bytes, buf, S, 28672, 5376, true, 16);
        snprintf(buf, sizeof(buf), "h3_fc2_S%d", S);  sweep_cublaslt_shape(handle, ws, ws_bytes, buf, S, 5376, 14336, false, 16);
    }

    cudaFree(ws);
    cublasLtDestroy(handle);
    return 0;
}
