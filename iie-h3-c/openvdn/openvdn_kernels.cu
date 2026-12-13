#include "openvdn_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace iie_openvdn {

static __device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ float bf16_rn(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// ============================================================================
// 1. Online-LSE Merge for cuDNN 9.20 Split-KV Window Attention
//    1 warp per (q, h) -> 4 warps/CTA = 128 threads, uint2 (8B/lane = 256B/warp)
// ============================================================================
__global__ void online_lse_merge_bf16_kernel(
    const __nv_bfloat16* __restrict__ O1,
    const float* __restrict__         LSE1,
    const __nv_bfloat16* __restrict__ O2,
    const float* __restrict__         LSE2,
    __nv_bfloat16* __restrict__       O_out,
    int S_q, int H) {
    int q = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31; // owns dims 4*lane .. 4*lane+3 (D=128)
    int h = blockIdx.y * 4 + warp;
    if (q >= S_q || h >= H) return;

    size_t lse_idx = (size_t)h * S_q + q;
    float l1 = LSE1[lse_idx];
    float l2 = LSE2[lse_idx];
    float m  = fmaxf(l1, l2);
    float e1 = expf(l1 - m);
    float e2 = expf(l2 - m);
    float inv = 1.0f / (e1 + e2);
    float w1 = e1 * inv;
    float w2 = e2 * inv;

    size_t off4 = ((size_t)q * H + h) * 32 + lane;
    uint2 r1 = reinterpret_cast<const uint2*>(O1)[off4];
    uint2 r2 = reinterpret_cast<const uint2*>(O2)[off4];

    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.y));

    __nv_bfloat162 o0 = __floats2bfloat162_rn(w1 * a0.x + w2 * b0.x, w1 * a0.y + w2 * b0.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(w1 * a1.x + w2 * b1.x, w1 * a1.y + w2 * b1.y);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&o0);
    packed.y = *reinterpret_cast<const uint32_t*>(&o1);
    reinterpret_cast<uint2*>(O_out)[off4] = packed;
}

void launch_online_lse_merge_bf16(
    const __nv_bfloat16* O1, const float* LSE1,
    const __nv_bfloat16* O2, const float* LSE2,
    __nv_bfloat16* O_out, int S_q, int H, int D, cudaStream_t stream) {
    (void)D; // fixed D=128
    if (S_q <= 0 || H <= 0) return;
    dim3 grid(S_q, (H + 3) / 4);
    online_lse_merge_bf16_kernel<<<grid, 128, 0, stream>>>(O1, LSE1, O2, LSE2, O_out, S_q, H);
}

// ============================================================================
// 2. Fast BTHD Row Gather / Scatter (uint4 = 8 BF16s/thread)
// ============================================================================
__global__ void gather_bthd_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__       indices,
    __nv_bfloat16* __restrict__       dst,
    int num_rows, int row_vec8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_rows * row_vec8;
    if (idx >= total) return;
    int r = (int)(idx / row_vec8);
    int c = (int)(idx % row_vec8);
    int src_r = indices[r];
    reinterpret_cast<uint4*>(dst)[idx] =
        reinterpret_cast<const uint4*>(src)[(size_t)src_r * row_vec8 + c];
}

__global__ void scatter_bthd_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__       indices,
    __nv_bfloat16* __restrict__       dst,
    int num_rows, int row_vec8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_rows * row_vec8;
    if (idx >= total) return;
    int r = (int)(idx / row_vec8);
    int c = (int)(idx % row_vec8);
    int dst_r = indices[r];
    reinterpret_cast<uint4*>(dst)[(size_t)dst_r * row_vec8 + c] =
        reinterpret_cast<const uint4*>(src)[idx];
}

void launch_gather_bthd_bf16(
    const __nv_bfloat16* src, const int32_t* indices, __nv_bfloat16* dst,
    int num_rows, int H, int D, cudaStream_t stream) {
    if (num_rows <= 0) return;
    int row_vec8 = (H * D) >> 3;
    size_t total = (size_t)num_rows * row_vec8;
    gather_bthd_bf16_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(src, indices, dst, num_rows, row_vec8);
}

void launch_scatter_bthd_bf16(
    const __nv_bfloat16* src, const int32_t* indices, __nv_bfloat16* dst,
    int num_rows, int H, int D, cudaStream_t stream) {
    if (num_rows <= 0) return;
    int row_vec8 = (H * D) >> 3;
    size_t total = (size_t)num_rows * row_vec8;
    scatter_bthd_bf16_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(src, indices, dst, num_rows, row_vec8);
}

// ============================================================================
// 3. Fused Video DeltaNet Frame-Stats Prep ([F, S, H, 128] -> 4x [F, H, S, 128])
//    Reads K, V, beta ONCE from HBM (zero .permute().contiguous() copies!)
// ============================================================================
__global__ void openvdn_frame_stats_prep_kernel(
    const __nv_bfloat16* __restrict__ k_fshd,
    const __nv_bfloat16* __restrict__ v_fshd,
    const __nv_bfloat16* __restrict__ beta_fsh,
    __nv_bfloat16* __restrict__       kf16_fhsd,
    float* __restrict__               kf32_fhsd,
    float* __restrict__               scaled32_fhsd,
    __nv_bfloat16* __restrict__       vb_fhsd,
    int F, int S, int H) {
    int s = blockIdx.x;
    int f = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31; // 4 dims per lane (D=128)
    int h = blockIdx.z * 4 + warp;
    if (s >= S || f >= F || h >= H) return;

    size_t in_tok = (size_t)f * S + s;
    float b_f = __bfloat162float(beta_fsh[in_tok * H + h]);
    float b_bf = bf16_rn(b_f);

    size_t in_off4  = (in_tok * H + h) * 32 + lane;
    size_t out_off4 = (((size_t)f * H + h) * S + s) * 32 + lane;

    uint2 kraw = reinterpret_cast<const uint2*>(k_fshd)[in_off4];
    uint2 vraw = reinterpret_cast<const uint2*>(v_fshd)[in_off4];

    // Write kf16 directly (exact copy transposed to FHSD)
    reinterpret_cast<uint2*>(kf16_fhsd)[out_off4] = kraw;

    float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
    float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
    reinterpret_cast<float4*>(kf32_fhsd)[out_off4] = make_float4(k0.x, k0.y, k1.x, k1.y);
    reinterpret_cast<float4*>(scaled32_fhsd)[out_off4] =
        make_float4(k0.x * b_f, k0.y * b_f, k1.x * b_f, k1.y * b_f);

    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
    __nv_bfloat162 vb0 = __floats2bfloat162_rn(v0.x * b_bf, v0.y * b_bf);
    __nv_bfloat162 vb1 = __floats2bfloat162_rn(v1.x * b_bf, v1.y * b_bf);
    uint2 vbp;
    vbp.x = *reinterpret_cast<const uint32_t*>(&vb0);
    vbp.y = *reinterpret_cast<const uint32_t*>(&vb1);
    reinterpret_cast<uint2*>(vb_fhsd)[out_off4] = vbp;
}

void launch_openvdn_frame_stats_prep(
    const __nv_bfloat16* k_fshd, const __nv_bfloat16* v_fshd, const __nv_bfloat16* beta_fsh,
    __nv_bfloat16* kf16_fhsd, float* kf32_fhsd, float* scaled32_fhsd, __nv_bfloat16* vb_fhsd,
    int F, int S, int H, int D, cudaStream_t stream) {
    (void)D; // fixed D=128
    if (F <= 0 || S <= 0 || H <= 0) return;
    dim3 grid(S, F, (H + 3) / 4);
    openvdn_frame_stats_prep_kernel<<<grid, 128, 0, stream>>>(
        k_fshd, v_fshd, beta_fsh, kf16_fhsd, kf32_fhsd, scaled32_fhsd, vb_fhsd, F, S, H);
}

// ============================================================================
// 3b. Phase 6B Fast BF16->FP32 Frame Statistics (half HBM traffic, 2x Tensor Core throughput!)
// ============================================================================
__global__ void openvdn_frame_stats_prep_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_fshd,
    const __nv_bfloat16* __restrict__ v_fshd,
    const __nv_bfloat16* __restrict__ beta_fsh,
    __nv_bfloat16* __restrict__       kf16_fhsd,
    __nv_bfloat16* __restrict__       kb16_fhsd,
    __nv_bfloat16* __restrict__       vb16_fhsd,
    int F, int S, int H) {
    int s = blockIdx.x;
    int f = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.z * 4 + warp;
    if (s >= S || f >= F || h >= H) return;

    size_t in_tok = (size_t)f * S + s;
    float b_f = __bfloat162float(beta_fsh[in_tok * H + h]);

    size_t in_off4  = (in_tok * H + h) * 32 + lane;
    size_t out_off4 = (((size_t)f * H + h) * S + s) * 32 + lane;

    uint2 kraw = reinterpret_cast<const uint2*>(k_fshd)[in_off4];
    uint2 vraw = reinterpret_cast<const uint2*>(v_fshd)[in_off4];
    reinterpret_cast<uint2*>(kf16_fhsd)[out_off4] = kraw;

    float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
    float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
    __nv_bfloat162 kb0 = __floats2bfloat162_rn(k0.x * b_f, k0.y * b_f);
    __nv_bfloat162 kb1 = __floats2bfloat162_rn(k1.x * b_f, k1.y * b_f);
    uint2 kbp;
    kbp.x = *reinterpret_cast<const uint32_t*>(&kb0);
    kbp.y = *reinterpret_cast<const uint32_t*>(&kb1);
    reinterpret_cast<uint2*>(kb16_fhsd)[out_off4] = kbp;

    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
    __nv_bfloat162 vb0 = __floats2bfloat162_rn(v0.x * b_f, v0.y * b_f);
    __nv_bfloat162 vb1 = __floats2bfloat162_rn(v1.x * b_f, v1.y * b_f);
    uint2 vbp;
    vbp.x = *reinterpret_cast<const uint32_t*>(&vb0);
    vbp.y = *reinterpret_cast<const uint32_t*>(&vb1);
    reinterpret_cast<uint2*>(vb16_fhsd)[out_off4] = vbp;
}

__global__ void symmetrize_batched_f32_kernel(float* __restrict__ A, int N_mats, int D) {
    int m = blockIdx.z;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= N_mats || i >= D || j >= D || i > j) return;
    float* mat = A + (size_t)m * D * D;
    float avg = 0.5f * (mat[i * D + j] + mat[j * D + i]);
    mat[i * D + j] = avg;
    mat[j * D + i] = avg;
}

void launch_openvdn_frame_stats_fast(
    cublasHandle_t handle,
    const __nv_bfloat16* k_fshd, const __nv_bfloat16* v_fshd, const __nv_bfloat16* beta_fsh,
    __nv_bfloat16* ws_kf16, __nv_bfloat16* ws_kb16, __nv_bfloat16* ws_vb16,
    float* A_out, float* B_out,
    int F, int S, int H, int D, int chunk_F, cudaStream_t stream) {
    if (F <= 0 || S <= 0 || H <= 0) return;
    cublasSetStream(handle, stream);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_in = (long long)S * D;
    const long long stride_out = (long long)D * D;

    for (int f0 = 0; f0 < F; f0 += chunk_F) {
        int fc = (f0 + chunk_F <= F) ? chunk_F : (F - f0);
        size_t in_tok_off = (size_t)f0 * S;
        const __nv_bfloat16* kf = k_fshd + in_tok_off * H * D;
        const __nv_bfloat16* vf = v_fshd + in_tok_off * H * D;
        const __nv_bfloat16* bf = beta_fsh + in_tok_off * H;

        dim3 grid(S, fc, (H + 3) / 4);
        openvdn_frame_stats_prep_bf16_kernel<<<grid, 128, 0, stream>>>(
            kf, vf, bf, ws_kf16, ws_kb16, ws_vb16, fc, S, H);

        int batch = fc * H;
        float* Af = A_out + (size_t)f0 * H * D * D;
        float* Bf = B_out + (size_t)f0 * H * D * D;

        // Row-major A = kb^T @ k  <=>  Col-major A_col = K_col @ KB_col^T
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T,
            D, D, S,
            &one,
            ws_kf16, CUDA_R_16BF, D, stride_in,
            ws_kb16, CUDA_R_16BF, D, stride_in,
            &zero,
            Af, CUDA_R_32F, D, stride_out,
            batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // Row-major B = vb^T @ k  <=>  Col-major B_col = K_col @ VB_col^T
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T,
            D, D, S,
            &one,
            ws_kf16, CUDA_R_16BF, D, stride_in,
            ws_vb16, CUDA_R_16BF, D, stride_in,
            &zero,
            Bf, CUDA_R_32F, D, stride_out,
            batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    dim3 sym_blk(16, 16);
    dim3 sym_grid((D + 15) / 16, (D + 15) / 16, F * H);
    symmetrize_batched_f32_kernel<<<sym_grid, sym_blk, 0, stream>>>(A_out, F * H, D);
}

// ============================================================================
// 4. Zero-Python-Overhead Bidirectional FP32 State Scan (cuBLAS StridedBatched)
// ============================================================================
void launch_openvdn_bidir_scan(
    cublasHandle_t handle,
    const float* transitions, const float* injections, const float* text_state,
    float* prefix_out, float* suffix_out,
    int F, int H, int D, cudaStream_t stream) {
    if (F <= 0 || H <= 0 || D <= 0) return;
    cublasSetStream(handle, stream);

    const size_t frame_elems = (size_t)H * D * D;
    const size_t total_bytes = (size_t)F * frame_elems * sizeof(float);
    const long long stride_mat = (long long)D * D;
    const float one = 1.0f;

    // Bulk seed prefix_out and suffix_out with injections (2 fast copies instead of 2*F tiny copies!)
    cudaMemcpyAsync(prefix_out, injections, total_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(suffix_out, injections, total_bytes, cudaMemcpyDeviceToDevice, stream);

    // Forward pass: prefix[f] = prev @ trans[f] + inj[f]
    // Row-major C = A @ B + C  <=>  Col-major C_col = B_col @ A_col + C_col
    for (int f = 0; f < F; ++f) {
        const float* prev = (f == 0) ? text_state : (prefix_out + (size_t)(f - 1) * frame_elems);
        if (prev == nullptr) continue; // prefix[0] already holds injections[0]
        const float* trans_f = transitions + (size_t)f * frame_elems;
        float* dst_f = prefix_out + (size_t)f * frame_elems;
        cublasStatus_t st = cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D, D, D,
            &one,
            trans_f, D, stride_mat,
            prev,    D, stride_mat,
            &one,
            dst_f,   D, stride_mat,
            H);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[iie-openvdn] cublasSgemmStridedBatched fwd failed at f=%d (st=%d)\n", f, (int)st);
            abort();
        }
    }

    // Reverse pass: suffix[f] = next @ trans[f] + inj[f]
    for (int f = F - 1; f >= 0; --f) {
        const float* nxt = (f == F - 1) ? text_state : (suffix_out + (size_t)(f + 1) * frame_elems);
        if (nxt == nullptr) continue;
        const float* trans_f = transitions + (size_t)f * frame_elems;
        float* dst_f = suffix_out + (size_t)f * frame_elems;
        cublasStatus_t st = cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D, D, D,
            &one,
            trans_f, D, stride_mat,
            nxt,     D, stride_mat,
            &one,
            dst_f,   D, stride_mat,
            H);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[iie-openvdn] cublasSgemmStridedBatched bwd failed at f=%d (st=%d)\n", f, (int)st);
            abort();
        }
    }
}

// ============================================================================
// 5. Fused gather_linear_state (1-pass FP32 prefix+suffix+bridge -> BF16 [F,H,D,D])
// ============================================================================
__global__ void log_alpha_prefix_kernel(
    const float* __restrict__ alpha_fhd,     // [F, H, D]
    float* __restrict__       log_prefix_ws, // [F+1, H, D]
    int F, int H, int D) {
    int hd = blockIdx.x * blockDim.x + threadIdx.x;
    int HD = H * D;
    if (hd >= HD) return;
    float acc = 0.0f;
    log_prefix_ws[hd] = 0.0f;
    for (int f = 0; f < F; ++f) {
        float a = fmaxf(alpha_fhd[(size_t)f * HD + hd], 1e-12f);
        acc += logf(a);
        log_prefix_ws[(size_t)(f + 1) * HD + hd] = acc;
    }
}

__global__ void openvdn_gather_state_kernel(
    const float* __restrict__   prefix_states, // [F, H, D, D]
    const float* __restrict__   suffix_states, // [F, H, D, D]
    const float* __restrict__   text_state,    // [H, D, D] or nullptr
    const float* __restrict__   log_prefix_ws, // [F+1, H, D]
    const int32_t* __restrict__ before_idx,
    const int32_t* __restrict__ after_idx,
    const uint8_t* __restrict__ has_before,
    const uint8_t* __restrict__ has_after,
    const int32_t* __restrict__ bridge_before,
    const int32_t* __restrict__ bridge_after,
    __nv_bfloat16* __restrict__ out_bf16,      // [F, H, D, D]
    int F, int H, int D, bool bridge_alpha) {
    // Each CTA handles one (f, h) 128x128 matrix; 128 threads, each owns 1 row v or 4 cols!
    // Coalesced along k (last dim, D=128): 4 warps = 128 threads, warp w handles 32 rows, lane handles 4 cols (float4 -> uint2)!
    int f = blockIdx.x;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31; // owns k = 4*lane .. 4*lane+3
    if (f >= F || h >= H) return;

    int b_i = before_idx[f];
    int a_i = after_idx[f];
    bool hb = (has_before[f] != 0);
    bool ha = (has_after[f] != 0);

    float4 ab_scale = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 aa_scale = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (bridge_alpha) {
        int bb = bridge_before[f];
        int ba = bridge_after[f];
        size_t hd_off4 = (size_t)h * 32 + lane;
        size_t stride4 = (size_t)H * 32;
        float4 lp_f   = reinterpret_cast<const float4*>(log_prefix_ws)[(size_t)f * stride4 + hd_off4];
        float4 lp_fp1 = reinterpret_cast<const float4*>(log_prefix_ws)[(size_t)(f + 1) * stride4 + hd_off4];
        float4 lp_bb  = reinterpret_cast<const float4*>(log_prefix_ws)[(size_t)bb * stride4 + hd_off4];
        float4 lp_ba  = reinterpret_cast<const float4*>(log_prefix_ws)[(size_t)ba * stride4 + hd_off4];
        ab_scale = make_float4(expf(lp_fp1.x - lp_bb.x), expf(lp_fp1.y - lp_bb.y),
                               expf(lp_fp1.z - lp_bb.z), expf(lp_fp1.w - lp_bb.w));
        aa_scale = make_float4(expf(lp_ba.x - lp_f.x), expf(lp_ba.y - lp_f.y),
                               expf(lp_ba.z - lp_f.z), expf(lp_ba.w - lp_f.w));
    }

    const size_t mat4 = (size_t)D * 32; // D=128 -> 4096 float4s per [D, D] matrix
    const float4* pref_m = reinterpret_cast<const float4*>(prefix_states) + ((size_t)b_i * H + h) * mat4;
    const float4* suff_m = reinterpret_cast<const float4*>(suffix_states) + ((size_t)a_i * H + h) * mat4;
    const float4* txt_m  = text_state ? (reinterpret_cast<const float4*>(text_state) + (size_t)h * mat4) : nullptr;
    uint2* out_m         = reinterpret_cast<uint2*>(out_bf16) + ((size_t)f * H + h) * mat4;

    const bool use_txt = (txt_m != nullptr);
    for (int v = warp; v < D; v += 4) {
        size_t idx4 = (size_t)v * 32 + lane;
        float4 sb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (hb) {
            sb = pref_m[idx4];
        } else if (use_txt) {
            sb = txt_m[idx4];
        }
        if (ha) {
            sa = suff_m[idx4];
        } else if (use_txt) {
            sa = txt_m[idx4];
        }
        float r0 = sb.x * ab_scale.x + sa.x * aa_scale.x;
        float r1 = sb.y * ab_scale.y + sa.y * aa_scale.y;
        float r2 = sb.z * ab_scale.z + sa.z * aa_scale.z;
        float r3 = sb.w * ab_scale.w + sa.w * aa_scale.w;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(r0, r1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(r2, r3);
        uint2 p;
        p.x = *reinterpret_cast<const uint32_t*>(&b0);
        p.y = *reinterpret_cast<const uint32_t*>(&b1);
        out_m[idx4] = p;
    }
}

void launch_openvdn_gather_state(
    const float* prefix_states, const float* suffix_states, const float* text_state,
    const float* alpha_fhd, const int32_t* before_idx, const int32_t* after_idx,
    const uint8_t* has_before, const uint8_t* has_after,
    const int32_t* bridge_before, const int32_t* bridge_after,
    float* log_prefix_ws, __nv_bfloat16* out_bf16,
    int F, int H, int D, bool bridge_alpha, cudaStream_t stream) {
    if (F <= 0 || H <= 0) return;
    if (bridge_alpha) {
        int hd = H * D;
        log_alpha_prefix_kernel<<<(hd + 255) / 256, 256, 0, stream>>>(alpha_fhd, log_prefix_ws, F, H, D);
    }
    dim3 grid(F, H);
    openvdn_gather_state_kernel<<<grid, 128, 0, stream>>>(
        prefix_states, suffix_states, text_state, log_prefix_ws,
        before_idx, after_idx, has_before, has_after, bridge_before, bridge_after,
        out_bf16, F, H, D, bridge_alpha);
}

// ============================================================================
// 6. Fused linear_epilogue_fhsd: RMSNorm(128) + Gate + [F,H,S,128]->[F*S,H*128]
//    1 warp per (f,s,h), zero __syncthreads(), uint2 (8B/lane) coalesced!
// ============================================================================
__global__ void openvdn_linear_epilogue_fhsd_kernel(
    const __nv_bfloat16* __restrict__ readout_fhsd,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ gate_fshd,
    __nv_bfloat16* __restrict__       out_flat,
    int F, int H, int S, float eps) {
    int s = blockIdx.x;
    int f = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.z * 4 + warp;
    if (s >= S || f >= F || h >= H) return;

    size_t in_off4  = (((size_t)f * H + h) * S + s) * 32 + lane;
    size_t out_off4 = (((size_t)f * S + s) * H + h) * 32 + lane;

    uint2 rraw = reinterpret_cast<const uint2*>(readout_fhsd)[in_off4];
    uint2 wraw = reinterpret_cast<const uint2*>(norm_w)[lane];
    uint2 graw = reinterpret_cast<const uint2*>(gate_fshd)[out_off4];

    float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rraw.x));
    float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rraw.y));
    float ss = warp_allreduce_sum(r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.x));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.y));
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));

    __nv_bfloat162 o0 = __floats2bfloat162_rn(r0.x * inv * w0.x * g0.x, r0.y * inv * w0.y * g0.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(r1.x * inv * w1.x * g1.x, r1.y * inv * w1.y * g1.y);
    uint2 p;
    p.x = *reinterpret_cast<const uint32_t*>(&o0);
    p.y = *reinterpret_cast<const uint32_t*>(&o1);
    reinterpret_cast<uint2*>(out_flat)[out_off4] = p;
}

void launch_openvdn_linear_epilogue_fhsd(
    const __nv_bfloat16* readout_fhsd, const __nv_bfloat16* norm_w,
    const __nv_bfloat16* gate_fshd, __nv_bfloat16* out_flat,
    int F, int H, int S, int D, float eps, cudaStream_t stream) {
    (void)D;
    if (F <= 0 || H <= 0 || S <= 0) return;
    dim3 grid(S, F, (H + 3) / 4);
    openvdn_linear_epilogue_fhsd_kernel<<<grid, 128, 0, stream>>>(
        readout_fhsd, norm_w, gate_fshd, out_flat, F, H, S, eps);
}

// ============================================================================
// 7. In-Place Softmax Gate Multiply ([T, H, 128] *= [T, H])
// ============================================================================
__global__ void openvdn_softmax_gate_inplace_kernel(
    __nv_bfloat16* __restrict__       x_thd,
    const __nv_bfloat16* __restrict__ gate_th,
    int T, int H) {
    int t = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.y * 4 + warp;
    if (t >= T || h >= H) return;

    float g = __bfloat162float(gate_th[(size_t)t * H + h]);
    size_t off4 = ((size_t)t * H + h) * 32 + lane;
    uint2 raw = reinterpret_cast<uint2*>(x_thd)[off4];
    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    __nv_bfloat162 o0 = __floats2bfloat162_rn(a0.x * g, a0.y * g);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(a1.x * g, a1.y * g);
    uint2 p;
    p.x = *reinterpret_cast<const uint32_t*>(&o0);
    p.y = *reinterpret_cast<const uint32_t*>(&o1);
    reinterpret_cast<uint2*>(x_thd)[off4] = p;
}

void launch_openvdn_softmax_gate_inplace(
    __nv_bfloat16* x_thd, const __nv_bfloat16* gate_th,
    int T, int H, int D, cudaStream_t stream) {
    (void)D;
    if (T <= 0 || H <= 0) return;
    dim3 grid(T, (H + 3) / 4);
    openvdn_softmax_gate_inplace_kernel<<<grid, 128, 0, stream>>>(x_thd, gate_th, T, H);
}

// ============================================================================
// 8. 1-Warp Zero-Sync QK-Norm + 3D Partial RoPE (96 rotated, 32 pass)
// ============================================================================
__global__ void openvdn_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ cos96,
    const __nv_bfloat16* __restrict__ sin96,
    __nv_bfloat16* __restrict__       x_out,
    int T, int H, float eps) {
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.y * 4 + warp;
    if (row >= T || h >= H) return;

    size_t off4 = ((size_t)row * H + h) * 32 + lane;
    uint2 raw  = reinterpret_cast<const uint2*>(x_in)[off4];
    uint2 wraw = reinterpret_cast<const uint2*>(norm_w)[lane];
    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.x));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.y));

    float ss = warp_allreduce_sum(a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float n0 = bf16_rn(a0.x * inv * w0.x);
    float n1 = bf16_rn(a0.y * inv * w0.y);
    float n2 = bf16_rn(a1.x * inv * w1.x);
    float n3 = bf16_rn(a1.y * inv * w1.y);

    float r0 = n0, r1 = n1, r2 = n2, r3 = n3;
    if (cos96 != nullptr) {
        const int partner = (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
        const float rsign = (lane < 12) ? -1.0f : 1.0f;
        const int cs_lane = (lane < 12) ? lane : ((lane < 24) ? (lane - 12) : 0);
        float p0 = __shfl_sync(0xffffffff, n0, partner);
        float p1 = __shfl_sync(0xffffffff, n1, partner);
        float p2 = __shfl_sync(0xffffffff, n2, partner);
        float p3 = __shfl_sync(0xffffffff, n3, partner);
        if (lane < 24) {
            uint2 craw = reinterpret_cast<const uint2*>(cos96 + (size_t)row * 96)[cs_lane];
            uint2 sraw = reinterpret_cast<const uint2*>(sin96 + (size_t)row * 96)[cs_lane];
            float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&craw.x));
            float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&craw.y));
            float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw.x));
            float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw.y));
            r0 = n0 * c0.x + rsign * p0 * s0.x;
            r1 = n1 * c0.y + rsign * p1 * s0.y;
            r2 = n2 * c1.x + rsign * p2 * s1.x;
            r3 = n3 * c1.y + rsign * p3 * s1.y;
        }
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(r0, r1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(r2, r3);
    uint2 p;
    p.x = *reinterpret_cast<const uint32_t*>(&b0);
    p.y = *reinterpret_cast<const uint32_t*>(&b1);
    reinterpret_cast<uint2*>(x_out)[off4] = p;
}

void launch_openvdn_qk_norm_rope(
    const __nv_bfloat16* x_in, const __nv_bfloat16* norm_w,
    const __nv_bfloat16* cos96, const __nv_bfloat16* sin96,
    __nv_bfloat16* x_out, int T, int H, float eps, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    dim3 grid(T, (H + 3) / 4);
    openvdn_qk_norm_rope_kernel<<<grid, 128, 0, stream>>>(x_in, norm_w, cos96, sin96, x_out, T, H, eps);
}

} // namespace iie_openvdn
