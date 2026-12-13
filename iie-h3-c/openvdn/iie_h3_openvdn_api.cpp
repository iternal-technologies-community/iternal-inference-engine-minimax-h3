// iie_h3_openvdn_api.cpp — Clean C ABI for Native CUDA sm_121 OpenVDN Acceleration (`libiie_h3_openvdn.so`)
#include "openvdn_kernels.cuh"
#include "openvdn_window_sdpa.h"
#include "iie_h3_fc1_swiglu.h"
#include "iie_h3_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

using namespace iie_openvdn;

struct iie_openvdn_ctx {
    CudnnWindowSdpaRunner window_sdpa;
    cublasHandle_t cublas = nullptr;
    cublasHandle_t cublas_tc = nullptr; // default Tensor-Core math for BF16->FP32 frame_stats!
    // Tiny device scratch for dynamic FP8 quant + log_alpha_prefix
    uint32_t* d_amax_bits = nullptr;
    float*    d_scale_a = nullptr;
    float*    d_inv_scale_a = nullptr;
    float*    d_log_prefix_ws = nullptr;
    size_t    log_prefix_cap = 0;
    float*    d_rms_inv_ws = nullptr;
    size_t    rms_inv_cap = 0;

    void ensure_log_prefix(size_t elems) {
        if (elems > log_prefix_cap) {
            if (d_log_prefix_ws) cudaFree(d_log_prefix_ws);
            log_prefix_cap = elems;
            cudaMalloc(&d_log_prefix_ws, elems * sizeof(float));
        }
    }

    void ensure_rms_inv(size_t elems) {
        if (elems > rms_inv_cap) {
            if (d_rms_inv_ws) cudaFree(d_rms_inv_ws);
            rms_inv_cap = elems;
            cudaMalloc(&d_rms_inv_ws, elems * sizeof(float));
        }
    }
};

extern "C" {

void* iie_openvdn_create(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    auto* ctx = new iie_openvdn_ctx();
    ctx->window_sdpa.init();
    cublasCreate(&ctx->cublas);
    // Keep exact FP32 math for DeltaNet scan matching torch.baddbmm!
    cublasSetMathMode(ctx->cublas, CUBLAS_PEDANTIC_MATH);
    cublasCreate(&ctx->cublas_tc);
    cublasSetMathMode(ctx->cublas_tc, CUBLAS_DEFAULT_MATH);
    cudaMalloc(&ctx->d_amax_bits, sizeof(uint32_t));
    cudaMalloc(&ctx->d_scale_a, sizeof(float));
    cudaMalloc(&ctx->d_inv_scale_a, sizeof(float));
    cudaMemset(ctx->d_amax_bits, 0, sizeof(uint32_t));
    return ctx;
}

void iie_openvdn_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    ctx->window_sdpa.destroy();
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->cublas_tc) cublasDestroy(ctx->cublas_tc);
    if (ctx->d_amax_bits) cudaFree(ctx->d_amax_bits);
    if (ctx->d_scale_a) cudaFree(ctx->d_scale_a);
    if (ctx->d_inv_scale_a) cudaFree(ctx->d_inv_scale_a);
    if (ctx->d_log_prefix_ws) cudaFree(ctx->d_log_prefix_ws);
    if (ctx->d_rms_inv_ws) cudaFree(ctx->d_rms_inv_ws);
    delete ctx;
}

int iie_openvdn_window_softmax(
    void* handle,
    uint64_t q_ptr, uint64_t k_ptr, uint64_t v_ptr, uint64_t out_ptr,
    int T, int H, int D, float scale,
    uint64_t dense_q_idx_ptr, int n_dense_q,
    uint64_t extra_kv_idx_ptr, int n_extra_kv,
    const WindowChunkDesc* h_chunks, int n_chunks,
    uint64_t stream_ptr) {
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    ctx->window_sdpa.run_window_softmax(
        reinterpret_cast<const __nv_bfloat16*>(q_ptr),
        reinterpret_cast<const __nv_bfloat16*>(k_ptr),
        reinterpret_cast<const __nv_bfloat16*>(v_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        T, H, D, scale,
        reinterpret_cast<const int32_t*>(dense_q_idx_ptr), n_dense_q,
        reinterpret_cast<const int32_t*>(extra_kv_idx_ptr), n_extra_kv,
        h_chunks, n_chunks, st);
    return 0;
}

int iie_openvdn_frame_stats_prep(
    uint64_t k_ptr, uint64_t v_ptr, uint64_t beta_ptr,
    uint64_t kf16_ptr, uint64_t kf32_ptr, uint64_t scaled32_ptr, uint64_t vb_ptr,
    int F, int S, int H, int D, uint64_t stream_ptr) {
    launch_openvdn_frame_stats_prep(
        reinterpret_cast<const __nv_bfloat16*>(k_ptr),
        reinterpret_cast<const __nv_bfloat16*>(v_ptr),
        reinterpret_cast<const __nv_bfloat16*>(beta_ptr),
        reinterpret_cast<__nv_bfloat16*>(kf16_ptr),
        reinterpret_cast<float*>(kf32_ptr),
        reinterpret_cast<float*>(scaled32_ptr),
        reinterpret_cast<__nv_bfloat16*>(vb_ptr),
        F, S, H, D, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

int iie_openvdn_frame_stats_fast(
    void* handle,
    uint64_t k_ptr, uint64_t v_ptr, uint64_t beta_ptr,
    uint64_t ws_kf16_ptr, uint64_t ws_kb16_ptr, uint64_t ws_vb16_ptr,
    uint64_t A_out_ptr, uint64_t B_out_ptr,
    int F, int S, int H, int D, int chunk_F, uint64_t stream_ptr) {
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    launch_openvdn_frame_stats_fast(
        ctx->cublas_tc,
        reinterpret_cast<const __nv_bfloat16*>(k_ptr),
        reinterpret_cast<const __nv_bfloat16*>(v_ptr),
        reinterpret_cast<const __nv_bfloat16*>(beta_ptr),
        reinterpret_cast<__nv_bfloat16*>(ws_kf16_ptr),
        reinterpret_cast<__nv_bfloat16*>(ws_kb16_ptr),
        reinterpret_cast<__nv_bfloat16*>(ws_vb16_ptr),
        reinterpret_cast<float*>(A_out_ptr),
        reinterpret_cast<float*>(B_out_ptr),
        F, S, H, D, chunk_F, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

int iie_openvdn_bidir_scan(
    void* handle,
    uint64_t trans_ptr, uint64_t inj_ptr, uint64_t text_state_ptr,
    uint64_t prefix_ptr, uint64_t suffix_ptr,
    int F, int H, int D, uint64_t stream_ptr) {
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    launch_openvdn_bidir_scan(
        ctx->cublas,
        reinterpret_cast<const float*>(trans_ptr),
        reinterpret_cast<const float*>(inj_ptr),
        reinterpret_cast<const float*>(text_state_ptr),
        reinterpret_cast<float*>(prefix_ptr),
        reinterpret_cast<float*>(suffix_ptr),
        F, H, D, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

int iie_openvdn_gather_state(
    void* handle,
    uint64_t prefix_ptr, uint64_t suffix_ptr, uint64_t text_state_ptr,
    uint64_t alpha_ptr,
    uint64_t before_idx_ptr, uint64_t after_idx_ptr,
    uint64_t has_before_ptr, uint64_t has_after_ptr,
    uint64_t bridge_before_ptr, uint64_t bridge_after_ptr,
    uint64_t out_bf16_ptr,
    int F, int H, int D, int bridge_alpha, uint64_t stream_ptr) {
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    ctx->ensure_log_prefix((size_t)(F + 1) * H * D);
    launch_openvdn_gather_state(
        reinterpret_cast<const float*>(prefix_ptr),
        reinterpret_cast<const float*>(suffix_ptr),
        reinterpret_cast<const float*>(text_state_ptr),
        reinterpret_cast<const float*>(alpha_ptr),
        reinterpret_cast<const int32_t*>(before_idx_ptr),
        reinterpret_cast<const int32_t*>(after_idx_ptr),
        reinterpret_cast<const uint8_t*>(has_before_ptr),
        reinterpret_cast<const uint8_t*>(has_after_ptr),
        reinterpret_cast<const int32_t*>(bridge_before_ptr),
        reinterpret_cast<const int32_t*>(bridge_after_ptr),
        ctx->d_log_prefix_ws,
        reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
        F, H, D, bridge_alpha != 0, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

int iie_openvdn_linear_epilogue_fhsd(
    uint64_t readout_ptr, uint64_t norm_w_ptr, uint64_t gate_ptr, uint64_t out_ptr,
    int F, int H, int S, int D, float eps, uint64_t stream_ptr) {
    launch_openvdn_linear_epilogue_fhsd(
        reinterpret_cast<const __nv_bfloat16*>(readout_ptr),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        F, H, S, D, eps, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

int iie_openvdn_softmax_gate_inplace(
    uint64_t x_ptr, uint64_t gate_ptr, int T, int H, int D, uint64_t stream_ptr) {
    launch_openvdn_softmax_gate_inplace(
        reinterpret_cast<__nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
        T, H, D, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

int iie_openvdn_qk_norm_rope(
    uint64_t x_in_ptr, uint64_t norm_w_ptr, uint64_t cos96_ptr, uint64_t sin96_ptr,
    uint64_t x_out_ptr, int T, int H, float eps, uint64_t stream_ptr) {
    launch_openvdn_qk_norm_rope(
        reinterpret_cast<const __nv_bfloat16*>(x_in_ptr),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(cos96_ptr),
        reinterpret_cast<const __nv_bfloat16*>(sin96_ptr),
        reinterpret_cast<__nv_bfloat16*>(x_out_ptr),
        T, H, eps, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

// Reuses our proven 223.4 TFLOPS CUTLASS SM89 2-pass in-place fused FP8 FC1+SwiGLU!
// Eliminates OpenVDN's 6.2-10.7 GiB [S, 28672] BF16 FFN intermediate!
int iie_openvdn_fc1_swiglu_fp8(
    uint64_t x_fp8_ptr, uint64_t fc1_w_fp8_ptr,
    uint64_t scale_a_ptr, uint64_t scale_b_ptr,
    uint64_t out_bf16_ptr,
    int M_pad, int ffn_dim, int K, uint64_t stream_ptr) {
    bool ok = iie_h3::launch_fused_fp8_fc1_swiglu_sm89(
        reinterpret_cast<const __nv_fp8_e4m3*>(x_fp8_ptr),
        reinterpret_cast<const __nv_fp8_e4m3*>(fc1_w_fp8_ptr),
        reinterpret_cast<const float*>(scale_a_ptr),
        reinterpret_cast<const float*>(scale_b_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
        M_pad, ffn_dim, K, nullptr, reinterpret_cast<cudaStream_t>(stream_ptr));
    return ok ? 0 : -1;
}

// Reuses our zero-host-sync vectorized dynamic FP8 quantizer (replaces 2 Triton launches!)
int iie_openvdn_dyn_fp8_quant(
    void* handle, uint64_t x_bf16_ptr, uint64_t out_fp8_ptr, uint64_t out_scale_ptr,
    int S, int M_pad, int K, uint64_t stream_ptr) {
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    iie_h3::launch_dyn_fp8_quant_bf16(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16_ptr),
        ctx->d_amax_bits,
        reinterpret_cast<float*>(out_scale_ptr),
        ctx->d_inv_scale_a,
        reinterpret_cast<__nv_fp8_e4m3*>(out_fp8_ptr),
        S, M_pad, K, reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

// Phase 6B: Fused TransformerBlock RMSNorm + AdaLN Modulate (zero [S, 5376] index_select copies!)
int iie_openvdn_rmsnorm_adaln_bf16(
    uint64_t x_ptr, uint64_t norm_w_ptr, uint64_t mod_table_ptr, uint64_t mod_indices_ptr,
    uint64_t out_ptr, int S, int M_pad, int D,
    int stride_groups, int shift_grp, int scale_grp, float eps, uint64_t stream_ptr) {
    iie_h3::launch_rmsnorm_adaln_bf16(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(mod_table_ptr),
        reinterpret_cast<const int32_t*>(mod_indices_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        S, M_pad, D, stride_groups, shift_grp, scale_grp, eps,
        reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

// Phase 6B: Fused In-Place Gate-Residual Add: x[s] += gate[mod_idx[s]] * branch[s]
int iie_openvdn_gate_res_inplace_bf16(
    uint64_t x_ptr, uint64_t branch_ptr, uint64_t mod_table_ptr, uint64_t mod_indices_ptr,
    int S, int D, int stride_groups, int gate_grp, uint64_t stream_ptr) {
    iie_h3::launch_gate_residual_bf16(
        reinterpret_cast<__nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(branch_ptr),
        reinterpret_cast<const __nv_bfloat16*>(mod_table_ptr),
        reinterpret_cast<const int32_t*>(mod_indices_ptr),
        S, D, stride_groups, gate_grp,
        reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

// Phase 6B: Fused Gate-Residual + Next RMSNorm + AdaLN + Dynamic FP8 Quantize (eliminates 15 HBM passes!)
int iie_openvdn_gate_res_rmsnorm_adaln_dyn_fp8(
    void* handle,
    uint64_t x_ptr, uint64_t branch_ptr,
    uint64_t mod_table_ptr, uint64_t mod_indices_ptr,
    int stride_groups, int gate_grp,
    uint64_t norm_w_ptr, int shift_grp, int scale_grp,
    uint64_t out_fp8_ptr, uint64_t out_scale_ptr,
    int S, int M_pad, int D, float eps, uint64_t stream_ptr) {
    auto* ctx = reinterpret_cast<iie_openvdn_ctx*>(handle);
    ctx->ensure_rms_inv((size_t)S);
    iie_h3::launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(
        reinterpret_cast<__nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(branch_ptr),
        reinterpret_cast<const __nv_bfloat16*>(mod_table_ptr),
        reinterpret_cast<const int32_t*>(mod_indices_ptr),
        stride_groups, gate_grp,
        reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(mod_table_ptr),
        reinterpret_cast<const int32_t*>(mod_indices_ptr),
        stride_groups, shift_grp, scale_grp,
        ctx->d_rms_inv_ws,
        ctx->d_amax_bits,
        reinterpret_cast<float*>(out_scale_ptr),
        ctx->d_inv_scale_a,
        reinterpret_cast<__nv_fp8_e4m3*>(out_fp8_ptr),
        S, M_pad, D, eps,
        reinterpret_cast<cudaStream_t>(stream_ptr));
    return 0;
}

} // extern "C"
