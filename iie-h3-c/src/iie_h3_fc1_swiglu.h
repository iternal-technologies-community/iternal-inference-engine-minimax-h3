#pragma once
// iie_h3_fc1_swiglu.h — Fused 2-pass CUTLASS SM89 FP8 E4M3 FC1 + SwiGLU for MiniMax-H3 on GB10 sm_121
// Computes out[M_pad, FFN] BF16 = ((scale_a * scale_b) * (x_fp8 @ W_val^T)) * SiLU((scale_a * scale_b) * (x_fp8 @ W_gate^T))
// directly from the existing .iie [W_val; W_gate] layout with ZERO [M_pad, 2*FFN] intermediate buffer,
// ZERO host syncs, and 100% CUDA Graph compatibility!
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_h3 {

// Runs fused 2-pass FP8 FC1 + SwiGLU in-place into d_out [M_pad, ffn_dim] BF16.
// d_fc1_w layout: [W_val (ffn_dim x K); W_gate (ffn_dim x K)] row-major FP8 E4M3.
// d_scale_a, d_scale_b: device pointers to FP32 scalar scales (read inside epilogue, zero host sync!).
// Returns true on success.
bool launch_fused_fp8_fc1_swiglu_sm89(
    const __nv_fp8_e4m3* d_x_fp8,       // [M_pad, K] row-major
    const __nv_fp8_e4m3* d_fc1_w_fp8,   // [2 * FFN, K] row-major ([W_val; W_gate])
    const float*         d_scale_a,     // device float[1]
    const float*         d_scale_b,     // device float[1]
    __nv_bfloat16*       d_out_bf16,    // [M_pad, FFN] row-major (used in-place between Pass 1 & Pass 2!)
    int                  M_pad,         // must be multiple of 16
    int                  ffn_dim,       // 14336
    int                  K,             // 5376
    void*                d_workspace,   // optional (0 bytes needed for split_k=1)
    cudaStream_t         stream);

} // namespace iie_h3
