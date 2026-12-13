#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace iie_h3 {

#define IIE_CUDA_CHECK(x)                                                               \
    do {                                                                                \
        cudaError_t err_ = (x);                                                         \
        if (err_ != cudaSuccess) {                                                      \
            fprintf(stderr, "[iie-h3-c] CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err_));                                          \
            abort();                                                                    \
        }                                                                               \
    } while (0)

#define IIE_CUBLAS_CHECK(x)                                                             \
    do {                                                                                \
        cublasStatus_t st_ = (x);                                                       \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                             \
            fprintf(stderr, "[iie-h3-c] cuBLASLt error %s:%d: status=%d\n",             \
                    __FILE__, __LINE__, (int)st_);                                      \
            abort();                                                                    \
        }                                                                               \
    } while (0)

struct GemmAlgoKey {
    int M, N, K;
    int dtype_code; // 0=FP8->BF16, 1=BF16->BF16, 2=FP32->FP32
    bool operator==(const GemmAlgoKey& o) const {
        return M == o.M && N == o.N && K == o.K && dtype_code == o.dtype_code;
    }
};

struct GemmAlgoKeyHash {
    size_t operator()(const GemmAlgoKey& k) const {
        uint64_t h = (uint64_t)k.M * 1315423911ULL ^ ((uint64_t)k.N * 2654435761ULL)
                   ^ ((uint64_t)k.K * 97531ULL) ^ (uint64_t)(k.dtype_code * 7919);
        return (size_t)h;
    }
};

// Direct cuBLASLt Row-Major GEMM: C[M, N] = A[M, K] @ B[N, K]^T
// Executed via col-major equivalence: C_col[N, M] = B_col[K, N]^T @ A_col[K, M]
// CRITICAL: For FP8, A_SCALE_POINTER = &d_scale_b (WEIGHT!), B_SCALE_POINTER = &d_scale_a (ACTIVATION!)
class LtGemmCache {
public:
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t ws_bytes = 64ULL * 1024ULL * 1024ULL;
    bool enable_autotune = true;

    void init(size_t workspace_bytes = 64ULL * 1024ULL * 1024ULL, bool autotune = true) {
        ws_bytes = workspace_bytes;
        enable_autotune = autotune;
        IIE_CUBLAS_CHECK(cublasLtCreate(&handle));
        IIE_CUDA_CHECK(cudaMalloc(&workspace, ws_bytes));
    }

    void destroy() {
        algo_cache_.clear();
        if (workspace) { cudaFree(workspace); workspace = nullptr; }
        if (handle) { cublasLtDestroy(handle); handle = nullptr; }
    }

    // Select or retrieve empirically fastest cuBLASLt heuristic for (M, N, K, dtype_code).
    // Note: sample pointers W_nk, X_mk, Y_mn are used ONLY on cache miss when autotuning!
    // CRITICAL: Always synchronize & benchmark on the caller's `stream` (NEVER stream 0!)
    // so non-blocking stream work reading aliased slabs finishes before autotuning writes Y_mn.
    cublasLtMatmulAlgo_t get_or_tune_algo(
        int M, int N, int K, int dtype_code,
        const void* W_nk, const void* X_mk, void* Y_mn,
        const float* d_scale_a, const float* d_scale_b,
        cudaStream_t stream) {
        GemmAlgoKey key{M, N, K, dtype_code};
        auto it = algo_cache_.find(key);
        if (it != algo_cache_.end()) return it->second;

        cublasLtMatmulDesc_t opDesc;
        cublasLtMatrixLayout_t aLayout, bLayout, cLayout;
        build_descs(M, N, K, dtype_code, d_scale_a, d_scale_b, &opDesc, &aLayout, &bLayout, &cLayout);

        cublasLtMatmulPreference_t pref;
        IIE_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        IIE_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        constexpr int TOPK = 16;
        cublasLtMatmulHeuristicResult_t heurs[TOPK];
        int returned = 0;
        IIE_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            handle, opDesc, aLayout, bLayout, cLayout, cLayout, pref, TOPK, heurs, &returned));
        cublasLtMatmulPreferenceDestroy(pref);

        if (returned == 0) {
            fprintf(stderr, "[iie-h3-c] No cuBLASLt heuristic for M=%d N=%d K=%d dtype=%d\n", M, N, K, dtype_code);
            abort();
        }

        cublasLtMatmulAlgo_t best_algo = heurs[0].algo;
        // Empirically sweep heuristics on large GEMMs (M >= 1024, N >= 5376) when buffers are provided
        if (enable_autotune && returned > 1 && M >= 1024 && N >= 5376 && W_nk && X_mk && Y_mn) {
            // Ensure all prior kernels on `stream` have produced X_mk/scales and finished reading Y_mn's slab!
            IIE_CUDA_CHECK(cudaStreamSynchronize(stream));
            float alpha = 1.0f, beta = 0.0f;
            cudaEvent_t e0, e1;
            IIE_CUDA_CHECK(cudaEventCreate(&e0));
            IIE_CUDA_CHECK(cudaEventCreate(&e1));
            double best_ms = 1e18;
            for (int hi = 0; hi < returned; ++hi) {
                if (heurs[hi].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t st = cublasLtMatmul(
                    handle, opDesc, &alpha, W_nk, aLayout, X_mk, bLayout, &beta,
                    Y_mn, cLayout, Y_mn, cLayout, &heurs[hi].algo, workspace, ws_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                IIE_CUDA_CHECK(cudaStreamSynchronize(stream));
                float times[3];
                for (int r = 0; r < 3; ++r) {
                    IIE_CUDA_CHECK(cudaEventRecord(e0, stream));
                    IIE_CUBLAS_CHECK(cublasLtMatmul(
                        handle, opDesc, &alpha, W_nk, aLayout, X_mk, bLayout, &beta,
                        Y_mn, cLayout, Y_mn, cLayout, &heurs[hi].algo, workspace, ws_bytes, stream));
                    IIE_CUDA_CHECK(cudaEventRecord(e1, stream));
                    IIE_CUDA_CHECK(cudaEventSynchronize(e1));
                    IIE_CUDA_CHECK(cudaEventElapsedTime(&times[r], e0, e1));
                }
                std::sort(times, times + 3);
                if (times[1] < best_ms) {
                    best_ms = times[1];
                    best_algo = heurs[hi].algo;
                }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }

        cublasLtMatrixLayoutDestroy(aLayout);
        cublasLtMatrixLayoutDestroy(bLayout);
        cublasLtMatrixLayoutDestroy(cLayout);
        cublasLtMatmulDescDestroy(opDesc);

        algo_cache_[key] = best_algo;
        return best_algo;
    }

    // Run row-major Y[M, N] = X[M, K] @ W[N, K]^T (CUDA-Graph safe once algo is cached!)
    void run_gemm(
        int M, int N, int K, int dtype_code,
        const void* W_nk, const void* X_mk, void* Y_mn,
        const float* d_scale_a, const float* d_scale_b,
        cudaStream_t stream) {
        cublasLtMatmulAlgo_t algo = get_or_tune_algo(M, N, K, dtype_code, W_nk, X_mk, Y_mn, d_scale_a, d_scale_b, stream);
        cublasLtMatmulDesc_t opDesc;
        cublasLtMatrixLayout_t aLayout, bLayout, cLayout;
        build_descs(M, N, K, dtype_code, d_scale_a, d_scale_b, &opDesc, &aLayout, &bLayout, &cLayout);

        float alpha = 1.0f, beta = 0.0f;
        IIE_CUBLAS_CHECK(cublasLtMatmul(
            handle, opDesc, &alpha, W_nk, aLayout, X_mk, bLayout, &beta,
            Y_mn, cLayout, Y_mn, cLayout, &algo, workspace, ws_bytes, stream));

        cublasLtMatrixLayoutDestroy(aLayout);
        cublasLtMatrixLayoutDestroy(bLayout);
        cublasLtMatrixLayoutDestroy(cLayout);
        cublasLtMatmulDescDestroy(opDesc);
    }

private:
    std::unordered_map<GemmAlgoKey, cublasLtMatmulAlgo_t, GemmAlgoKeyHash> algo_cache_;

    static void build_descs(
        int M, int N, int K, int dtype_code,
        const float* d_scale_a, const float* d_scale_b,
        cublasLtMatmulDesc_t* opDesc,
        cublasLtMatrixLayout_t* aLayout,
        cublasLtMatrixLayout_t* bLayout,
        cublasLtMatrixLayout_t* cLayout) {
        IIE_CUBLAS_CHECK(cublasLtMatmulDescCreate(opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        IIE_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(*opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        IIE_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(*opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));

        cudaDataType_t in_type = CUDA_R_16BF;
        cudaDataType_t out_type = CUDA_R_16BF;
        if (dtype_code == 0) {
            in_type = CUDA_R_8F_E4M3;
            out_type = CUDA_R_16BF;
            int8_t fast_accum = 1;
            IIE_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(*opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
            // CRITICAL: A=Weight, B=Activation!
            IIE_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(*opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
            IIE_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(*opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
        } else if (dtype_code == 1) {
            in_type = CUDA_R_16BF;
            out_type = CUDA_R_16BF;
        } else if (dtype_code == 3) {
            in_type = CUDA_R_16BF;
            out_type = CUDA_R_32F;
        } else {
            in_type = CUDA_R_32F;
            out_type = CUDA_R_32F;
        }

        IIE_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(aLayout, in_type, K, N, K));
        IIE_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(bLayout, in_type, K, M, K));
        IIE_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(cLayout, out_type, N, M, N));
    }
};

} // namespace iie_h3
