#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_h3 {

// 1. Standard 0-centered RMSNorm (BF16 -> BF16, eps=1e-5). D must be divisible by 8 (e.g. 5376).
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int S, int D, float eps, cudaStream_t stream);

// 2. Fused RMSNorm + AdaLN Modulate -> BF16 (with zero-padding for rows [S .. M_pad)).
//    mod_table: [num_mod_rows, 6, D] (block) or [M_t, 2, D] (final norm_out, stride_groups=2, shift_grp=0, scale_grp=1).
void launch_rmsnorm_adaln_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* mod_table,
    const int32_t* mod_indices,
    __nv_bfloat16* out,
    int S, int M_pad, int D,
    int stride_groups, int shift_grp, int scale_grp,
    float eps, cudaStream_t stream);

// 3. Zero-Host-Sync Dynamic Per-Tensor FP8 RMSNorm + AdaLN + Quantize (2-pass, zero BF16 scratch!).
//    Requires d_amax_bits initialized to 0 before first call (auto-reset to 0 by finalize kernel).
void launch_rmsnorm_adaln_dyn_fp8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* mod_table,
    const int32_t* mod_indices,
    float* d_rms_inv,        // [S] FP32 scratch
    uint32_t* d_amax_bits,   // [1] uint32 (must start 0, reset to 0 on exit)
    float* d_scale_a,        // [1] FP32 out: amax / 448.0
    float* d_inv_scale_a,    // [1] FP32 out: 448.0 / amax
    __nv_fp8_e4m3* out_fp8,  // [M_pad, D] FP8 out (rows [S..M_pad) zeroed)
    int S, int M_pad, int D,
    int stride_groups, int shift_grp, int scale_grp,
    float eps, cudaStream_t stream);

// 3b. Phase 3 Fused Gate-Residual + Next RMSNorm + AdaLN + Dynamic FP8!
//     Performs: x += gate[prev_mod_idx] * branch, then computes next RMSNorm+AdaLN+DynFP8
//     without re-reading x in Pass 1! (Eliminates 1 full [S, 5376] BF16 global read!)
void launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* branch,
    const __nv_bfloat16* prev_mod_table,
    const int32_t* prev_mod_indices,
    int prev_stride_groups, int prev_gate_grp,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* next_mod_table,
    const int32_t* next_mod_indices,
    int next_stride_groups, int next_shift_grp, int next_scale_grp,
    float* d_rms_inv,
    uint32_t* d_amax_bits,
    float* d_scale_a,
    float* d_inv_scale_a,
    __nv_fp8_e4m3* out_fp8,
    int S, int M_pad, int D, float eps, cudaStream_t stream);

// 4. Zero-Host-Sync Dynamic Per-Tensor FP8 Quantize of arbitrary BF16 matrix [S, K] -> [M_pad, K] FP8.
void launch_dyn_fp8_quant_bf16(
    const __nv_bfloat16* x,
    uint32_t* d_amax_bits,
    float* d_scale_a,
    float* d_inv_scale_a,
    __nv_fp8_e4m3* out_fp8,
    int S, int M_pad, int K, cudaStream_t stream);

// 5. Fused QKV Split + Per-Head QK-RMSNorm + 3D Partial RoPE (rotary_dim=96, passthrough=32, V untouched).
//    If cos96 == nullptr (TokenRefiner), skips RoPE and still applies QK-RMSNorm + split!
void launch_qkv_split_qknorm_rope(
    const __nv_bfloat16* qkv,    // [S, 21504] BF16
    const __nv_bfloat16* norm_q, // [128] BF16
    const __nv_bfloat16* norm_k, // [128] BF16
    const __nv_bfloat16* cos96,  // [S, 96] BF16 or nullptr
    const __nv_bfloat16* sin96,  // [S, 96] BF16 or nullptr
    __nv_bfloat16* q_out,        // [S, 56, 128] BF16 contiguous BTHD (B=1)
    __nv_bfloat16* k_out,        // [S, 56, 128] BF16
    __nv_bfloat16* v_out,        // [S, 56, 128] BF16
    int S, int H, int Dh, float eps, cudaStream_t stream);

// 6. Vectorized Value-First SwiGLU ([S, 2*FFN] -> [M_pad, FFN] BF16, zero-padded [S..M_pad)).
void launch_swiglu_bf16_padded(
    const __nv_bfloat16* fc1_out,
    __nv_bfloat16* out,
    int S, int M_pad, int FFN, cudaStream_t stream);

// 6b. Split-Half In-Place SwiGLU (for boundary BF16 blocks & TokenRefiner — avoids [M_pad, 2*FFN] buffer!):
//     val_inout[row, c] = val_inout[row, c] * SiLU(gate_in[row, c]), zeroing rows [S..M_pad).
void launch_swiglu_split_bf16_inplace(
    __nv_bfloat16* val_inout,
    const __nv_bfloat16* gate_in,
    int S, int M_pad, int FFN, cudaStream_t stream);

// 7. Vectorized In-Place Gate Residual Add: x[row] += gate[mod_idx] * branch[row]
void launch_gate_residual_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* branch,
    const __nv_bfloat16* mod_table,
    const int32_t* mod_indices,
    int S, int D, int stride_groups, int gate_grp,
    cudaStream_t stream);

// 7b. Plain In-Place Residual Add: x += branch (TokenRefiner)
void launch_residual_add_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* branch,
    size_t num_elems,
    cudaStream_t stream);

// 8. Exact FP32-accumulated FoldedAdaLN: mod[m, n] = bf16(sum_{k=0..R-1} z[m,k]*w[n,k] + bias[n])
//    Matches PyTorch F.linear(z, w_folded, bias) without BF16 cancellation! (M_t <= 4, R=24, N=96768)
void launch_folded_adaln_gemm_bias_bf16(
    const __nv_bfloat16* z,        // [M_t, R] BF16
    const __nv_bfloat16* w_folded, // [N, R] BF16
    const __nv_bfloat16* bias,     // [N] BF16
    __nv_bfloat16* out,            // [M_t, N] BF16
    int M_t, int N, int R, cudaStream_t stream);

// 8a. Add BF16 bias [N] to every row of [M, N] BF16 in-place (for context_embedder, norm_out)
void launch_add_bias_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int M, int N, cudaStream_t stream);

// 8a2. Exact FP32-accumulated BF16 bias add: out_bf16[m,n] = bf16(in_f32[m,n] + float(bias_bf16[n]))
void launch_f32_add_bf16_bias_to_bf16(
    const float* in_f32,
    const __nv_bfloat16* bias_bf16,
    __nv_bfloat16* out_bf16,
    int M, int N, cudaStream_t stream);

// 8b. Add FP32 bias [N] to every row of [M, N] FP32 in-place, optional SiLU
void launch_add_bias_silu_f32(
    float* x,
    const float* bias,
    int M, int N, bool apply_silu, cudaStream_t stream);

// 8c. SiLU FP32 -> BF16 (for temb -> z = silu(temb) @ V_24.T)
void launch_silu_f32_to_bf16(
    const float* in_f32,
    __nv_bfloat16* out_bf16,
    int n, cudaStream_t stream);

// 9. Sinusoidal Timestep Embedding (FP32, freq_dim=256, flip_sin_to_cos=True, downscale_freq_shift=0)
void launch_timestep_embed_f32(
    const float* timesteps, // [M_t]
    float* out_emb,         // [M_t, 256]
    int M_t, int freq_dim, float max_period, cudaStream_t stream);

// 10. 3D RoPE cos96/sin96 precomputation from position_ids [S, 3] double -> BF16 [S, 96]
void launch_precompute_rope_3d(
    const double* pos_ids_f64, // [S, 3]
    __nv_bfloat16* cos96,      // [S, 96]
    __nv_bfloat16* sin96,      // [S, 96]
    int S, int rope_freq_dim, float rope_theta, cudaStream_t stream);

// 11. Compute adaln_indices[s] = timestep_indices[s] * 3 + token_tags[s]
void launch_build_adaln_indices(
    const int32_t* timestep_indices,
    const uint8_t* token_tags,
    int32_t* adaln_indices,
    int S, cudaStream_t stream);

// 12. Scatter/Gather packed sequence streams
void launch_scatter_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int num_rows, int D, cudaStream_t stream);

void launch_scatter_rows_f32_to_bf16(
    const float* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int num_rows, int D, cudaStream_t stream);

void launch_gather_rows_bf16_to_f32(
    const __nv_bfloat16* src,
    const int32_t* indices,
    float* dst,
    int num_rows, int D, cudaStream_t stream);

// 13. Runtime-Tunable Exp E1 Audio-Only Orthogonal Residual Projection (BF16 in-place on indexed rows)
//     d_alpha points to a device float so CUDA Graphs can vary e1_alpha (0.0 | 1.0 | 1.25) without recapture!
void launch_e1_project_bf16(
    __nv_bfloat16* x,          // [S, 5376] BF16
    const int32_t* audio_idx,  // [N_ag] indices of GENERATED audio rows ONLY (a_idx[a_start:])
    const float* U_mat,        // [5376, max_k] FP32
    const float* d_alpha,      // [1] FP32 device scalar
    int N_ag, int D, int rank_k, int max_k,
    cudaStream_t stream);

// 13b. Exp E1 projection on contiguous FP32 buffer (for audio_proj_out input x_a[a_start:])
void launch_e1_project_f32_contiguous(
    float* x_a_gen,            // [N_ag, 5376] FP32 in-place
    const float* U_mat,        // [5376, max_k] FP32
    const float* d_alpha,      // [1] FP32 device scalar
    int N_ag, int D, int rank_k, int max_k,
    cudaStream_t stream);

} // namespace iie_h3
