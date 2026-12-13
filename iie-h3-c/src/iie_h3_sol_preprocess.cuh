#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_h3 {

// Standalone native CUDA replacement for `sol_attn/preprocess.py` (ZERO Triton overhead!).
void launch_sol_attn_preprocess(
    const __nv_bfloat16* d_q,     // [S, H, 128] BF16 BTHD
    const __nv_bfloat16* d_k,     // [S, H, 128] BF16 BTHD
    const __nv_bfloat16* d_v,     // [S, H, 128] BF16 BTHD
    __nv_bfloat16* d_kc,          // [N_blk, H, 128] BF16
    __nv_bfloat16* d_vc,          // [N_blk, H, 128] BF16
    float* d_kc_mean,             // [H, 128] FP32 scratch
    float* d_kc_var,              // [H, 128] FP32 scratch
    float* d_threshold,           // [N_blk, H] FP32
    int S, int H, float softmax_scale, float tau,
    cudaStream_t stream);

// Phase 3 Lever 3.3: Fused QKV Split + Per-Head QK-RMSNorm + 3D Partial RoPE + Sol-Attn Preprocess!
// Eliminates 2.48 GB/layer of Q, K, V global memory re-reads (~10-11 ms/layer saved at 1080p!).
// Computes Q, K, V [S, H, 128] BF16 + kc, vc [N_blk, H, 128] BF16 + threshold [N_blk, H] FP32
// (uses tiny d_q_bar [N_blk, H, 128] FP32 scratch = 26 MB inside Sol-Attn workspace!).
void launch_qkv_split_qknorm_rope_sol_fused(
    const __nv_bfloat16* d_qkv,   // [S, 21504] BF16
    const __nv_bfloat16* norm_q,  // [128] BF16
    const __nv_bfloat16* norm_k,  // [128] BF16
    const __nv_bfloat16* cos96,   // [S, 96] BF16
    const __nv_bfloat16* sin96,   // [S, 96] BF16
    __nv_bfloat16* d_q,           // [S, H, 128] BF16
    __nv_bfloat16* d_k,           // [S, H, 128] BF16
    __nv_bfloat16* d_v,           // [S, H, 128] BF16
    __nv_bfloat16* d_kc,          // [N_blk, H, 128] BF16 (block mean)
    __nv_bfloat16* d_vc,          // [N_blk, H, 128] BF16 (block sum)
    float* d_q_bar,               // [N_blk, H, 128] FP32 scratch
    float* d_kc_mean,             // [H, 128] FP32 scratch
    float* d_kc_var,              // [H, 128] FP32 scratch
    float* d_threshold,           // [N_blk, H] FP32
    int S, int H, float eps, float softmax_scale, float tau,
    cudaStream_t stream);

// Fill exact_block_mask[0 .. N_blk-1] uint8: 1 for b < exact_prefix_blocks, else 0.
void launch_build_exact_block_mask(
    uint8_t* d_mask, int N_blk, int exact_prefix_blocks, cudaStream_t stream);

} // namespace iie_h3
