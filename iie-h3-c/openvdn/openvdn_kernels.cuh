#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_openvdn {

// 1. Online-LSE merge for two cuDNN 9.20 SDPA outputs (natural-log LSE [H, S_q] FP32)
//    O_out[q, h, d] = (exp(l1 - m) * O1 + exp(l2 - m) * O2) / (exp(l1 - m) + exp(l2 - m))
void launch_online_lse_merge_bf16(
    const __nv_bfloat16* O1,
    const float*         LSE1, // [H, S_q] FP32
    const __nv_bfloat16* O2,
    const float*         LSE2, // [H, S_q] FP32
    __nv_bfloat16*       O_out,
    int S_q, int H, int D,
    cudaStream_t stream);

// 2. Fast BTHD row gather/scatter for small dense_q and KV_extra slices ([T, H, D] BF16)
void launch_gather_bthd_bf16(
    const __nv_bfloat16* src,
    const int32_t*       indices,
    __nv_bfloat16*       dst,
    int num_rows, int H, int D,
    cudaStream_t stream);

void launch_scatter_bthd_bf16(
    const __nv_bfloat16* src,
    const int32_t*       indices,
    __nv_bfloat16*       dst,
    int num_rows, int H, int D,
    cudaStream_t stream);

// 3. Fused Video DeltaNet frame-statistics prep (replaces 5 passes / torch.compile):
//    Reads [F, S, H, D] BF16 k, v and [F, S, H] BF16 beta ONCE -> writes contiguous [F, H, S, D]:
//      kf16_fhsd (BF16), kf32_fhsd (FP32), scaled32_fhsd (FP32 = k*beta), vb_fhsd (BF16 = v*bf16(beta))
void launch_openvdn_frame_stats_prep(
    const __nv_bfloat16* k_fshd,
    const __nv_bfloat16* v_fshd,
    const __nv_bfloat16* beta_fsh,
    __nv_bfloat16*       kf16_fhsd,
    float*               kf32_fhsd,
    float*               scaled32_fhsd,
    __nv_bfloat16*       vb_fhsd,
    int F, int S, int H, int D,
    cudaStream_t stream);

// 3b. Phase 6B Fast BF16->FP32 Frame Statistics (eliminates 6.2 GiB FP32 scratch + runs 96 TFLOPS BF16 Tensor Cores!):
//     Computes A[F,H,D,D] = 0.5*((k*beta)^T@k + sym) and B[F,H,D,D] = (v*beta)^T@k directly in FP32 accum!
void launch_openvdn_frame_stats_fast(
    cublasHandle_t       handle,
    const __nv_bfloat16* k_fshd,
    const __nv_bfloat16* v_fshd,
    const __nv_bfloat16* beta_fsh,
    __nv_bfloat16*       ws_kf16,  // [chunk_F, H, S, D] BF16
    __nv_bfloat16*       ws_kb16,  // [chunk_F, H, S, D] BF16
    __nv_bfloat16*       ws_vb16,  // [chunk_F, H, S, D] BF16
    float*               A_out,    // [F, H, D, D] FP32
    float*               B_out,    // [F, H, D, D] FP32
    int F, int S, int H, int D, int chunk_F,
    cudaStream_t stream);

// 4. Zero-Python-overhead exact FP32 bidirectional state scan:
//    prefix[f] = (f==0 ? start : prefix[f-1]) @ trans[f] + inj[f]
//    suffix[f] = (f==F-1 ? start : suffix[f+1]) @ trans[f] + inj[f]
void launch_openvdn_bidir_scan(
    cublasHandle_t handle,
    const float*   transitions, // [F, H, D, D] FP32
    const float*   injections,  // [F, H, D, D] FP32
    const float*   text_state,  // [H, D, D] FP32 or nullptr
    float*         prefix_out,  // [F, H, D, D] FP32
    float*         suffix_out,  // [F, H, D, D] FP32
    int F, int H, int D,
    cudaStream_t stream);

// 5. Fused gather_linear_state (prefix + suffix + text_state + alpha log-cumsum bridge -> BF16 [F, H, D, D])
void launch_openvdn_gather_state(
    const float*   prefix_states, // [F, H, D, D] FP32
    const float*   suffix_states, // [F, H, D, D] FP32
    const float*   text_state,    // [H, D, D] FP32 or nullptr
    const float*   alpha_fhd,     // [F, H, D] FP32
    const int32_t* before_idx,    // [F]
    const int32_t* after_idx,     // [F]
    const uint8_t* has_before,    // [F]
    const uint8_t* has_after,     // [F]
    const int32_t* bridge_before, // [F]
    const int32_t* bridge_after,  // [F]
    float*         log_prefix_ws, // [(F+1), H, D] FP32 scratch
    __nv_bfloat16* out_bf16,      // [F, H, D, D] BF16
    int F, int H, int D, bool bridge_alpha,
    cudaStream_t stream);

// 6. Fused linear_epilogue_fhsd: RMSNorm(head_dim=128) + gate + transpose [F, H, S, D] -> [F*S, H*D]
void launch_openvdn_linear_epilogue_fhsd(
    const __nv_bfloat16* readout_fhsd, // [F, H, S, D] BF16
    const __nv_bfloat16* norm_w,       // [D] BF16
    const __nv_bfloat16* gate_fshd,    // [F*S, H*D] BF16
    __nv_bfloat16*       out_flat,     // [F*S, H*D] BF16
    int F, int H, int S, int D, float eps,
    cudaStream_t stream);

// 7. In-place per-head softmax gate multiply: x[t, h, d] *= gate[t, h]
void launch_openvdn_softmax_gate_inplace(
    __nv_bfloat16*       x_thd,
    const __nv_bfloat16* gate_th,
    int T, int H, int D,
    cudaStream_t stream);

// 8. Fused QK-Norm + Partial 3D RoPE on standalone [T, H, 128] BF16 tensor (replaces torch.compile _qk_prep)
void launch_openvdn_qk_norm_rope(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* cos96,
    const __nv_bfloat16* sin96,
    __nv_bfloat16*       x_out,
    int T, int H, float eps,
    cudaStream_t stream);

} // namespace iie_openvdn
