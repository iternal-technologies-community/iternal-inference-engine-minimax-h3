// bench_h3_block_sm121.cu — Bare-Metal C++/CUDA sm_121 MiniMax-H3 DiT Block Prototype (`iie-h3-c`)
// Implements zero-Python, zero-framework fused kernels + direct cuBLASLt FP8/BF16 Tensor Core GEMMs
// matching the exact MiniMax-H3 33B architecture (D=5376, H=56, Dh=128, QKV=21504, FFN=14336, FC1=28672)
// and NVlabs GB10 lossless precision layout (QKV + to_out + fc1 = FP8 E4M3, fc2 = pure BF16)!
//
// Fused Custom Kernels:
//   1. `fused_rmsnorm_adaln_fp8_quant_kernel`: RMSNorm + AdaLN Modulate + FP8 E4M3 Quant in ONE pass
//      (eliminates 545 MB/call BF16 intermediate global-memory round-trip at 1080p S=50,688!)
//   2. `fused_swiglu_bf16_kernel`: vectorized BF16 SwiGLU (`up * silu(gate)`) in ONE pass!
//   3. `fused_gate_residual_bf16_kernel`: in-place `x += gate[tag] * branch` in ONE pass!
//   4. Direct `cublasLtMatmul` FP8 E4M3 (QKV, to_out, fc1) + BF16 (fc2) with 64 MB persistent workspace.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x)                                                                         \
    do {                                                                                      \
        cudaError_t err = (x);                                                                \
        if (err != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                    cudaGetErrorString(err));                                                 \
            exit(1);                                                                          \
        }                                                                                     \
    } while (0)

#define CUBLAS_CHECK(x)                                                                       \
    do {                                                                                      \
        cublasStatus_t st = (x);                                                              \
        if (st != CUBLAS_STATUS_SUCCESS) {                                                    \
            fprintf(stderr, "cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, (int)st);\
            exit(1);                                                                          \
        }                                                                                     \
    } while (0)

// ============================================================================
// Kernel 1: Fused RMSNorm + AdaLN Modulate + Static/Dynamic FP8 E4M3 Quant
//   x: [S, D] bf16, norm_w: [D] bf16, scale/shift: [3, D] bf16, tags: [S] uint8
//   inv_scale_a: scalar float (1.0 / scale_a) -> out_fp8: [S, D] __nv_fp8_e4m3
// ============================================================================
__global__ void fused_rmsnorm_adaln_fp8_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ adaln_scale,
    const __nv_bfloat16* __restrict__ adaln_shift,
    const uint8_t* __restrict__ tags,
    const float* __restrict__ inv_scale_a,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    int D) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int tag = (int)tags[row];

    const __nv_bfloat16* x_row = x + (size_t)row * D;
    const __nv_bfloat16* sc_row = adaln_scale + (size_t)tag * D;
    const __nv_bfloat16* sh_row = adaln_shift + (size_t)tag * D;
    __nv_fp8_e4m3* out_row = out_fp8 + (size_t)row * D;

    // Pass 1: sum of squares across row (vectorized float2 / 4 bf16 per load)
    float sum_sq = 0.0f;
    for (int col = tid * 2; col < D; col += blockDim.x * 2) {
        __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(x_row + col);
        float2 f2 = __bfloat1622float2(v2);
        sum_sq += f2.x * f2.x + f2.y * f2.y;
    }

    // Warp + block reduction
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + 1e-5f);
    }
    __syncthreads();
    float rms_inv = smem[0];
    float isc = *inv_scale_a;

    // Pass 2: normalize + modulate + clamp + FP8 E4M3 RTNE store in ONE pass!
    for (int col = tid * 2; col < D; col += blockDim.x * 2) {
        float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + col));
        float2 nw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + col));
        float2 sc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sc_row + col));
        float2 sh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sh_row + col));

        float y0 = (xv.x * rms_inv * nw.x) * (1.0f + sc.x) + sh.x;
        float y1 = (xv.y * rms_inv * nw.y) * (1.0f + sc.y) + sh.y;

        y0 = fminf(fmaxf(y0 * isc, -448.0f), 448.0f);
        y1 = fminf(fmaxf(y1 * isc, -448.0f), 448.0f);

        out_row[col]     = __nv_fp8_e4m3(y0);
        out_row[col + 1] = __nv_fp8_e4m3(y1);
    }
}

// ============================================================================
// Kernel 2: Fused BF16 SwiGLU (`out = val * silu(gate)`) over `[S, 2*H] -> [S, H]`
// ============================================================================
__global__ void fused_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ fc1_out,
    __nv_bfloat16* __restrict__ out,
    int S,
    int H) {
    size_t idx2 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total2 = (size_t)S * (H / 2);
    if (idx2 >= total2) return;
    int row = (int)(idx2 / (H / 2));
    int col = (int)((idx2 % (H / 2)) * 2);

    const __nv_bfloat16* base = fc1_out + (size_t)row * (2 * H);
    float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(base + col));
    float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(base + H + col));

    float s0 = g.x / (1.0f + expf(-g.x));
    float s1 = g.y / (1.0f + expf(-g.y));
    __nv_bfloat162 res = __floats2bfloat162_rn(v.x * s0, v.y * s1);
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * H + col) = res;
}

// ============================================================================
// Kernel 3: Fused In-Place Residual Gate Add (`x += gate[tag] * branch`)
// ============================================================================
__global__ void fused_gate_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ tags,
    int S,
    int D) {
    size_t idx2 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total2 = (size_t)S * (D / 2);
    if (idx2 >= total2) return;
    int row = (int)(idx2 / (D / 2));
    int col = (int)((idx2 % (D / 2)) * 2);
    int tag = (int)tags[row];

    size_t off = (size_t)row * D + col;
    float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + off));
    float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(branch + off));
    float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)tag * D + col));

    __nv_bfloat162 res = __floats2bfloat162_rn(xv.x + gv.x * bv.x, xv.y + gv.y * bv.y);
    *reinterpret_cast<__nv_bfloat162*>(x + off) = res;
}

// ============================================================================
// Kernel 4: Fast Vectorized BF16 -> FP8 Quantize (`to_out` input)
// ============================================================================
__global__ void quant_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_scale,
    __nv_fp8_e4m3* __restrict__ out,
    size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 >= n) return;
    float isc = *inv_scale;
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + i));
    out[i]     = __nv_fp8_e4m3(fminf(fmaxf(f2.x * isc, -448.0f), 448.0f));
    out[i + 1] = __nv_fp8_e4m3(fminf(fmaxf(f2.y * isc, -448.0f), 448.0f));
}

// ============================================================================
// Direct cuBLASLt GEMM Plan Wrapper (Row-Major C[M, N] = A[M, K] * B[N, K]^T)
// Uses col-major equivalence: C_col[N, M] = B_col[K, N]^T * A_col[K, M]
// ============================================================================
struct LtGemmPlan {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aLayout = nullptr;  // B^T in col-major: [K, N], trans=T -> [N, K]
    cublasLtMatrixLayout_t bLayout = nullptr;  // A   in col-major: [K, M], trans=N -> [K, M]
    cublasLtMatrixLayout_t cLayout = nullptr;  // C   in col-major: [N, M]
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;

    void init(cublasLtHandle_t handle, int M, int N, int K, bool fp8,
              const float* d_scale_a, const float* d_scale_b, void* workspace, size_t ws_bytes) {
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        if (fp8) {
            int8_t fast_accum = 1;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
        }
        cudaDataType_t in_type = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
        // Row-major B[N, K] is col-major [K, N]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&aLayout, in_type, K, N, K));
        // Row-major A[M, K] is col-major [K, M]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&bLayout, in_type, K, M, K));
        // Row-major C[M, N] is col-major [N, M]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cLayout, CUDA_R_16BF, N, M, N));

        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, opDesc, aLayout, bLayout, cLayout, cLayout, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            fprintf(stderr, "No cuBLASLt heuristic found for M=%d N=%d K=%d fp8=%d\n", M, N, K, (int)fp8);
            exit(1);
        }
        algo = heur.algo;
        valid = true;
    }

    void run(cublasLtHandle_t handle, const void* W_nk, const void* X_mk, void* Y_mn,
             void* workspace, size_t ws_bytes, cudaStream_t stream) const {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(handle, opDesc, &alpha, W_nk, aLayout, X_mk, bLayout, &beta, Y_mn, cLayout, Y_mn, cLayout, &algo, workspace, ws_bytes, stream));
    }

    ~LtGemmPlan() {
        if (valid) {
            cublasLtMatrixLayoutDestroy(aLayout);
            cublasLtMatrixLayoutDestroy(bLayout);
            cublasLtMatrixLayoutDestroy(cLayout);
            cublasLtMatmulDescDestroy(opDesc);
        }
    }
};

static void bench_shape(cublasLtHandle_t handle, void* ws, size_t ws_bytes, const char* label, int S, double attn_ms_ref) {
    const int D = 5376;
    const int QKV = 21504;   // 3 * 56 * 128
    const int ATTN_D = 7168; // 56 * 128
    const int FFN = 14336;
    const int FC1 = 28672;

    // Allocate device buffers for 1 complete MiniMax-H3 block
    __nv_bfloat16 *d_x, *d_norm_w, *d_adaln_sc, *d_adaln_sh, *d_adaln_g;
    __nv_bfloat16 *d_qkv_out, *d_attn_out, *d_proj_out, *d_fc1_out, *d_swiglu_out, *d_fc2_w;
    __nv_fp8_e4m3 *d_x_fp8, *d_attn_fp8, *d_qkv_w, *d_out_w, *d_fc1_w;
    uint8_t* d_tags;
    float *d_scale_a, *d_scale_b, *d_inv_scale;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)S * D * 2));
    CUDA_CHECK(cudaMalloc(&d_norm_w, (size_t)D * 2));
    CUDA_CHECK(cudaMalloc(&d_adaln_sc, (size_t)3 * D * 2));
    CUDA_CHECK(cudaMalloc(&d_adaln_sh, (size_t)3 * D * 2));
    CUDA_CHECK(cudaMalloc(&d_adaln_g, (size_t)3 * D * 2));
    CUDA_CHECK(cudaMalloc(&d_tags, (size_t)S));

    CUDA_CHECK(cudaMalloc(&d_x_fp8, (size_t)S * D));
    CUDA_CHECK(cudaMalloc(&d_attn_fp8, (size_t)S * ATTN_D));
    CUDA_CHECK(cudaMalloc(&d_qkv_w, (size_t)QKV * D));
    CUDA_CHECK(cudaMalloc(&d_out_w, (size_t)D * ATTN_D));
    CUDA_CHECK(cudaMalloc(&d_fc1_w, (size_t)FC1 * D));
    CUDA_CHECK(cudaMalloc(&d_fc2_w, (size_t)D * FFN * 2));

    CUDA_CHECK(cudaMalloc(&d_qkv_out, (size_t)S * QKV * 2));
    CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)S * ATTN_D * 2));
    CUDA_CHECK(cudaMalloc(&d_proj_out, (size_t)S * D * 2));
    CUDA_CHECK(cudaMalloc(&d_fc1_out, (size_t)S * FC1 * 2));
    CUDA_CHECK(cudaMalloc(&d_swiglu_out, (size_t)S * FFN * 2));

    CUDA_CHECK(cudaMalloc(&d_scale_a, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scale_b, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv_scale, sizeof(float)));

    CUDA_CHECK(cudaMemset(d_x, 0x3c, (size_t)S * D * 2));
    CUDA_CHECK(cudaMemset(d_norm_w, 0x3f, (size_t)D * 2));
    CUDA_CHECK(cudaMemset(d_adaln_sc, 0, (size_t)3 * D * 2));
    CUDA_CHECK(cudaMemset(d_adaln_sh, 0, (size_t)3 * D * 2));
    CUDA_CHECK(cudaMemset(d_adaln_g, 0x3f, (size_t)3 * D * 2));
    CUDA_CHECK(cudaMemset(d_tags, 0, (size_t)S));
    CUDA_CHECK(cudaMemset(d_qkv_w, 0x38, (size_t)QKV * D));
    CUDA_CHECK(cudaMemset(d_out_w, 0x38, (size_t)D * ATTN_D));
    CUDA_CHECK(cudaMemset(d_fc1_w, 0x38, (size_t)FC1 * D));
    CUDA_CHECK(cudaMemset(d_fc2_w, 0x3c, (size_t)D * FFN * 2));
    CUDA_CHECK(cudaMemset(d_attn_out, 0x3c, (size_t)S * ATTN_D * 2));

    float h_one = 1.0f / 64.0f, h_inv = 64.0f;
    CUDA_CHECK(cudaMemcpy(d_scale_a, &h_one, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale_b, &h_one, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inv_scale, &h_inv, sizeof(float), cudaMemcpyHostToDevice));

    LtGemmPlan p_qkv, p_out, p_fc1, p_fc2;
    p_qkv.init(handle, S, QKV, D, true, d_scale_a, d_scale_b, ws, ws_bytes);
    p_out.init(handle, S, D, ATTN_D, true, d_scale_a, d_scale_b, ws, ws_bytes);
    p_fc1.init(handle, S, FC1, D, true, d_scale_a, d_scale_b, ws, ws_bytes);
    p_fc2.init(handle, S, D, FFN, false, nullptr, nullptr, ws, ws_bytes);

    auto run_block = [&](cudaStream_t st) {
        // 1. Fused RMSNorm + AdaLN + FP8 Quant -> QKV FP8 GEMM
        fused_rmsnorm_adaln_fp8_quant_kernel<<<S, 256, 0, st>>>(d_x, d_norm_w, d_adaln_sc, d_adaln_sh, d_tags, d_inv_scale, d_x_fp8, D);
        p_qkv.run(handle, d_qkv_w, d_x_fp8, d_qkv_out, ws, ws_bytes, st);
        // (Attention runs here — measured separately via Sol-Attn cute_sm120)
        // 2. Quantize Attn Out -> to_out FP8 GEMM -> Fused Gate Residual Add
        size_t n_attn2 = ((size_t)S * ATTN_D) / 2;
        quant_bf16_to_fp8_kernel<<<(n_attn2 + 255) / 256, 256, 0, st>>>(d_attn_out, d_inv_scale, d_attn_fp8, (size_t)S * ATTN_D);
        p_out.run(handle, d_out_w, d_attn_fp8, d_proj_out, ws, ws_bytes, st);
        size_t n_d2 = ((size_t)S * D) / 2;
        fused_gate_residual_bf16_kernel<<<(n_d2 + 255) / 256, 256, 0, st>>>(d_x, d_proj_out, d_adaln_g, d_tags, S, D);
        // 3. Fused RMSNorm + AdaLN + FP8 Quant -> FC1 FP8 GEMM -> Fused SwiGLU -> FC2 BF16 GEMM -> Fused Gate Residual Add
        fused_rmsnorm_adaln_fp8_quant_kernel<<<S, 256, 0, st>>>(d_x, d_norm_w, d_adaln_sc, d_adaln_sh, d_tags, d_inv_scale, d_x_fp8, D);
        p_fc1.run(handle, d_fc1_w, d_x_fp8, d_fc1_out, ws, ws_bytes, st);
        size_t n_ffn2 = ((size_t)S * FFN) / 2;
        fused_swiglu_bf16_kernel<<<(n_ffn2 + 255) / 256, 256, 0, st>>>(d_fc1_out, d_swiglu_out, S, FFN);
        p_fc2.run(handle, d_fc2_w, d_swiglu_out, d_proj_out, ws, ws_bytes, st);
        fused_gate_residual_bf16_kernel<<<(n_d2 + 255) / 256, 256, 0, st>>>(d_x, d_proj_out, d_adaln_g, d_tags, S, D);
    };

    // Warmup
    for (int i = 0; i < 3; ++i) run_block(0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Measure individual components + full fused block
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    int iters = (S >= 40000) ? 5 : 10;

    auto time_fn = [&](auto fn) -> double {
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (double)ms / (double)iters;
    };

    double ms_qkv = time_fn([&]() { p_qkv.run(handle, d_qkv_w, d_x_fp8, d_qkv_out, ws, ws_bytes, 0); });
    double ms_out = time_fn([&]() { p_out.run(handle, d_out_w, d_attn_fp8, d_proj_out, ws, ws_bytes, 0); });
    double ms_fc1 = time_fn([&]() { p_fc1.run(handle, d_fc1_w, d_x_fp8, d_fc1_out, ws, ws_bytes, 0); });
    double ms_fc2 = time_fn([&]() { p_fc2.run(handle, d_fc2_w, d_swiglu_out, d_proj_out, ws, ws_bytes, 0); });
    double ms_norm_q = time_fn([&]() { fused_rmsnorm_adaln_fp8_quant_kernel<<<S, 256>>>(d_x, d_norm_w, d_adaln_sc, d_adaln_sh, d_tags, d_inv_scale, d_x_fp8, D); });
    double ms_swiglu = time_fn([&]() { fused_swiglu_bf16_kernel<<<(((size_t)S * FFN) / 2 + 255) / 256, 256>>>(d_fc1_out, d_swiglu_out, S, FFN); });
    double ms_full_nonattn = time_fn([&]() { run_block(0); });

    double tflops_qkv = (2.0 * S * QKV * D) / (ms_qkv * 1e9);
    double tflops_fc1 = (2.0 * S * FC1 * D) / (ms_fc1 * 1e9);
    double tflops_fc2 = (2.0 * S * D * FFN) / (ms_fc2 * 1e9);

    double step_nonattn_s = (ms_full_nonattn * 50.0) / 1000.0;
    double step_total_s = ((ms_full_nonattn + attn_ms_ref) * 50.0) / 1000.0;
    double run24_min = (step_total_s * 24.0) / 60.0;

    printf("{\"label\":\"%s\",\"S\":%d,\"ms_qkv_fp8\":%.2f,\"tflops_qkv\":%.1f,\"ms_out_fp8\":%.2f,\"ms_fc1_fp8\":%.2f,\"tflops_fc1\":%.1f,\"ms_fc2_bf16\":%.2f,\"tflops_fc2\":%.1f,\"ms_fused_norm_adaln_fp8\":%.2f,\"ms_fused_swiglu\":%.2f,\"ms_block_nonattn\":%.2f,\"ms_attn_ref\":%.2f,\"proj_50L_step_s\":%.2f,\"proj_24nfe_min\":%.2f}\n",
           label, S, ms_qkv, tflops_qkv, ms_out, ms_fc1, tflops_fc1, ms_fc2, tflops_fc2,
           ms_norm_q, ms_swiglu, ms_full_nonattn, attn_ms_ref, step_total_s, run24_min);
    fflush(stdout);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    cudaFree(d_x); cudaFree(d_norm_w); cudaFree(d_adaln_sc); cudaFree(d_adaln_sh); cudaFree(d_adaln_g);
    cudaFree(d_tags); cudaFree(d_x_fp8); cudaFree(d_attn_fp8); cudaFree(d_qkv_w); cudaFree(d_out_w);
    cudaFree(d_fc1_w); cudaFree(d_fc2_w); cudaFree(d_qkv_out); cudaFree(d_attn_out); cudaFree(d_proj_out);
    cudaFree(d_fc1_out); cudaFree(d_swiglu_out); cudaFree(d_scale_a); cudaFree(d_scale_b); cudaFree(d_inv_scale);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[iie-h3-c] Device: %s | SM %d.%d | SMs=%d | GlobalMem=%.2f GiB\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    cublasLtHandle_t handle;
    CUBLAS_CHECK(cublasLtCreate(&handle));
    size_t ws_bytes = 64ULL * 1024ULL * 1024ULL;
    void* ws = nullptr;
    CUDA_CHECK(cudaMalloc(&ws, ws_bytes));

    // Benchmark exact MiniMax-H3 sequence lengths across 640p, 720p, and 1080p!
    // Reference attention ms/layer from our GB10 sm_121 measurements:
    //   640p (S=7680):  ~16 ms dense SDPA
    //   720p (S=28000): ~72 ms Sol-Attn cute_sm120
    //   1080p (S=50688): 158.5 ms Sol-Attn cute_sm120
    bench_shape(handle, ws, ws_bytes, "640x352_5s",  7680,  16.0);
    bench_shape(handle, ws, ws_bytes, "720p_5s",    28000,  72.0);
    bench_shape(handle, ws, ws_bytes, "1080p_3.75s", 50688, 158.5);

    cudaFree(ws);
    cublasLtDestroy(handle);
    return 0;
}
