#include "iie_h3_kernels.cuh"
#include <cmath>
#include <cstdio>

namespace iie_h3 {

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    }
    return v;
}

static __device__ __forceinline__ float bf16_round_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Helper: pack 8 floats (already scaled & clamped to [-448, 448]) into uint2 (8 FP8 E4M3 bytes)
static __device__ __forceinline__ uint2 pack_8_fp8(const float v[8]) {
    uint8_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 q(v[i]);
        b[i] = *reinterpret_cast<const uint8_t*>(&q);
    }
    uint2 res;
    res.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    res.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
    return res;
}

static __device__ __forceinline__ void unpack_uint4_bf16(uint4 raw, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

static __device__ __forceinline__ uint4 pack_uint4_bf16(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    p[0] = __floats2bfloat162_rn(in[0], in[1]);
    p[1] = __floats2bfloat162_rn(in[2], in[3]);
    p[2] = __floats2bfloat162_rn(in[4], in[5]);
    p[3] = __floats2bfloat162_rn(in[6], in[7]);
    return raw;
}

// ============================================================================
// 1. Standard 0-centered RMSNorm (BF16 -> BF16) — specialized for D=5376 (224 threads * 3 uint4 = 5376!)
// ============================================================================
template <int THREADS>
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int D, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)row * D);
    int D8 = D >> 3;

    // For D=5376, D8=672; THREADS=224 -> exactly 3 iterations, keep x in registers!
    float rx[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            unpack_uint4_bf16(x4[idx], rx[it]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum_sq += rx[it][j] * rx[it][j];
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (THREADS >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rms_inv = smem[0];

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            float nw[8], y[8];
            unpack_uint4_bf16(nw4[idx], nw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) y[j] = rx[it][j] * rms_inv * nw[j];
            o4[idx] = pack_uint4_bf16(y);
        }
    }
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
    int S, int D, float eps, cudaStream_t stream) {
    if (S <= 0) return;
    rmsnorm_bf16_kernel<224><<<S, 224, 0, stream>>>(x, norm_w, out, D, eps);
}

// ============================================================================
// 2. Fused RMSNorm + AdaLN -> BF16 (with zero-padded rows [S .. M_pad))
// ============================================================================
template <int THREADS>
__global__ void rmsnorm_adaln_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ mod_table,
    const int32_t* __restrict__ mod_indices,
    __nv_bfloat16* __restrict__ out,
    int S, int D,
    int stride_groups, int shift_grp, int scale_grp, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int D8 = D >> 3;
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)row * D);

    if (row >= S) {
        uint4 zero = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int idx = tid + it * THREADS;
            if (idx < D8) o4[idx] = zero;
        }
        return;
    }

    int midx = mod_indices[row];
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    const uint4* sh4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + shift_grp) * D);
    const uint4* sc4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + scale_grp) * D);

    float rx[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            unpack_uint4_bf16(x4[idx], rx[it]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum_sq += rx[it][j] * rx[it][j];
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (THREADS >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rms_inv = smem[0];

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            float nw[8], sc[8], sh[8], y[8];
            unpack_uint4_bf16(nw4[idx], nw);
            unpack_uint4_bf16(sc4[idx], sc);
            unpack_uint4_bf16(sh4[idx], sh);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float normed = bf16_round_f32(rx[it][j] * rms_inv * nw[j]);
                float sp1 = bf16_round_f32(1.0f + sc[j]);
                y[j] = bf16_round_f32(bf16_round_f32(normed * sp1) + sh[j]);
            }
            o4[idx] = pack_uint4_bf16(y);
        }
    }
}

void launch_rmsnorm_adaln_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* norm_w,
    const __nv_bfloat16* mod_table, const int32_t* mod_indices,
    __nv_bfloat16* out, int S, int M_pad, int D,
    int stride_groups, int shift_grp, int scale_grp, float eps, cudaStream_t stream) {
    if (M_pad <= 0) return;
    rmsnorm_adaln_bf16_kernel<224><<<M_pad, 224, 0, stream>>>(
        x, norm_w, mod_table, mod_indices, out, S, D, stride_groups, shift_grp, scale_grp, eps);
}

// ============================================================================
// 3. Zero-Host-Sync Dynamic Per-Tensor FP8 RMSNorm + AdaLN + Quantize
// ============================================================================
__global__ void finalize_dynamic_fp8_scale_kernel(
    uint32_t* __restrict__ d_amax_bits,
    float* __restrict__ d_scale_a,
    float* __restrict__ d_inv_scale_a) {
    uint32_t bits = *d_amax_bits;
    float amax = fmaxf(__uint_as_float(bits), 1e-12f);
    *d_scale_a = amax * (1.0f / 448.0f);
    *d_inv_scale_a = 448.0f / amax;
    *d_amax_bits = 0U; // Auto-reset for next call (zero cudaMemsetAsync!)
}

template <int THREADS>
__global__ void rmsnorm_adaln_amax_pass1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ mod_table,
    const int32_t* __restrict__ mod_indices,
    float* __restrict__ d_rms_inv,
    uint32_t* __restrict__ d_amax_bits,
    int D, int stride_groups, int shift_grp, int scale_grp, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int D8 = D >> 3;
    int midx = mod_indices[row];

    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    const uint4* sh4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + shift_grp) * D);
    const uint4* sc4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + scale_grp) * D);

    // Load x ONCE into registers (24 floats/thread for D=5376, THREADS=224!)
    float rx[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            unpack_uint4_bf16(x4[idx], rx[it]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum_sq += rx[it][j] * rx[it][j];
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (THREADS >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float ri = rsqrtf(v / (float)D + eps);
            smem[0] = ri;
            d_rms_inv[row] = ri;
        }
    }
    __syncthreads();
    float rms_inv = smem[0];

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            float nw[8], sc[8], sh[8];
            unpack_uint4_bf16(nw4[idx], nw);
            unpack_uint4_bf16(sc4[idx], sc);
            unpack_uint4_bf16(sh4[idx], sh);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float normed = bf16_round_f32(rx[it][j] * rms_inv * nw[j]);
                float sp1 = bf16_round_f32(1.0f + sc[j]);
                float y = bf16_round_f32(bf16_round_f32(normed * sp1) + sh[j]);
                local_max = fmaxf(local_max, fabsf(y));
            }
        }
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float smem_max[32];
    if (lane == 0) smem_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (THREADS >> 5)) ? smem_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0 && v > 0.0f) {
            atomicMax(d_amax_bits, __float_as_uint(v));
        }
    }
}

template <int THREADS>
__global__ void rmsnorm_adaln_fp8_pass2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ mod_table,
    const int32_t* __restrict__ mod_indices,
    const float* __restrict__ d_rms_inv,
    const float* __restrict__ d_inv_scale_a,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    int S, int D, int stride_groups, int shift_grp, int scale_grp) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int D8 = D >> 3;
    uint2* o8 = reinterpret_cast<uint2*>(out_fp8 + (size_t)row * D);

    if (row >= S) {
        uint2 zero = make_uint2(0, 0);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int idx = tid + it * THREADS;
            if (idx < D8) o8[idx] = zero;
        }
        return;
    }

    int midx = mod_indices[row];
    float rms_inv = d_rms_inv[row];
    float isc = *d_inv_scale_a;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    const uint4* sh4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + shift_grp) * D);
    const uint4* sc4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + scale_grp) * D);

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            float xv[8], nw[8], sc[8], sh[8], qv[8];
            unpack_uint4_bf16(x4[idx], xv);
            unpack_uint4_bf16(nw4[idx], nw);
            unpack_uint4_bf16(sc4[idx], sc);
            unpack_uint4_bf16(sh4[idx], sh);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float normed = bf16_round_f32(xv[j] * rms_inv * nw[j]);
                float sp1 = bf16_round_f32(1.0f + sc[j]);
                float y = bf16_round_f32(bf16_round_f32(normed * sp1) + sh[j]);
                qv[j] = fminf(fmaxf(y * isc, -448.0f), 448.0f);
            }
            o8[idx] = pack_8_fp8(qv);
        }
    }
}

void launch_rmsnorm_adaln_dyn_fp8(
    const __nv_bfloat16* x, const __nv_bfloat16* norm_w,
    const __nv_bfloat16* mod_table, const int32_t* mod_indices,
    float* d_rms_inv, uint32_t* d_amax_bits, float* d_scale_a, float* d_inv_scale_a,
    __nv_fp8_e4m3* out_fp8, int S, int M_pad, int D,
    int stride_groups, int shift_grp, int scale_grp, float eps, cudaStream_t stream) {
    if (S <= 0 || M_pad <= 0) return;
    rmsnorm_adaln_amax_pass1_kernel<224><<<S, 224, 0, stream>>>(
        x, norm_w, mod_table, mod_indices, d_rms_inv, d_amax_bits,
        D, stride_groups, shift_grp, scale_grp, eps);
    finalize_dynamic_fp8_scale_kernel<<<1, 1, 0, stream>>>(d_amax_bits, d_scale_a, d_inv_scale_a);
    rmsnorm_adaln_fp8_pass2_kernel<224><<<M_pad, 224, 0, stream>>>(
        x, norm_w, mod_table, mod_indices, d_rms_inv, d_inv_scale_a, out_fp8,
        S, D, stride_groups, shift_grp, scale_grp);
}

// ============================================================================
// 3b. Fused Gate-Residual + Next RMSNorm + AdaLN + Dynamic Amax Pass 1
// ============================================================================
template <int THREADS>
__global__ void fused_gate_res_rmsnorm_adaln_amax_pass1_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ prev_mod_table,
    const int32_t* __restrict__ prev_mod_indices,
    int prev_stride_groups, int prev_gate_grp,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ next_mod_table,
    const int32_t* __restrict__ next_mod_indices,
    int next_stride_groups, int next_shift_grp, int next_scale_grp,
    float* __restrict__ d_rms_inv,
    uint32_t* __restrict__ d_amax_bits,
    int D, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int D8 = D >> 3;
    int p_midx = prev_mod_indices[row];
    int n_midx = next_mod_indices[row];

    uint4* x4 = reinterpret_cast<uint4*>(x + (size_t)row * D);
    const uint4* b4 = reinterpret_cast<const uint4*>(branch + (size_t)row * D);
    const uint4* pg4 = reinterpret_cast<const uint4*>(prev_mod_table + ((size_t)p_midx * prev_stride_groups + prev_gate_grp) * D);

    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    const uint4* sh4 = reinterpret_cast<const uint4*>(next_mod_table + ((size_t)n_midx * next_stride_groups + next_shift_grp) * D);
    const uint4* sc4 = reinterpret_cast<const uint4*>(next_mod_table + ((size_t)n_midx * next_stride_groups + next_scale_grp) * D);

    float rx[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            float xv[8], bv[8], gv[8];
            unpack_uint4_bf16(x4[idx], xv);
            unpack_uint4_bf16(b4[idx], bv);
            unpack_uint4_bf16(pg4[idx], gv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float updated = bf16_round_f32(xv[j] + gv[j] * bv[j]);
                rx[it][j] = updated;
                sum_sq += updated * updated;
            }
            x4[idx] = pack_uint4_bf16(rx[it]);
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (THREADS >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float ri = rsqrtf(v / (float)D + eps);
            smem[0] = ri;
            d_rms_inv[row] = ri;
        }
    }
    __syncthreads();
    float rms_inv = smem[0];

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int idx = tid + it * THREADS;
        if (idx < D8) {
            float nw[8], sc[8], sh[8];
            unpack_uint4_bf16(nw4[idx], nw);
            unpack_uint4_bf16(sc4[idx], sc);
            unpack_uint4_bf16(sh4[idx], sh);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float normed = bf16_round_f32(rx[it][j] * rms_inv * nw[j]);
                float sp1 = bf16_round_f32(1.0f + sc[j]);
                float y = bf16_round_f32(bf16_round_f32(normed * sp1) + sh[j]);
                local_max = fmaxf(local_max, fabsf(y));
            }
        }
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float smem_max[32];
    if (lane == 0) smem_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (THREADS >> 5)) ? smem_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0 && v > 0.0f) {
            atomicMax(d_amax_bits, __float_as_uint(v));
        }
    }
}

void launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* branch,
    const __nv_bfloat16* prev_mod_table, const int32_t* prev_mod_indices,
    int prev_stride_groups, int prev_gate_grp,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* next_mod_table, const int32_t* next_mod_indices,
    int next_stride_groups, int next_shift_grp, int next_scale_grp,
    float* d_rms_inv, uint32_t* d_amax_bits, float* d_scale_a, float* d_inv_scale_a,
    __nv_fp8_e4m3* out_fp8, int S, int M_pad, int D, float eps, cudaStream_t stream) {
    if (S <= 0 || M_pad <= 0) return;
    fused_gate_res_rmsnorm_adaln_amax_pass1_kernel<224><<<S, 224, 0, stream>>>(
        x, branch, prev_mod_table, prev_mod_indices, prev_stride_groups, prev_gate_grp,
        norm_w, next_mod_table, next_mod_indices, next_stride_groups, next_shift_grp, next_scale_grp,
        d_rms_inv, d_amax_bits, D, eps);
    finalize_dynamic_fp8_scale_kernel<<<1, 1, 0, stream>>>(d_amax_bits, d_scale_a, d_inv_scale_a);
    rmsnorm_adaln_fp8_pass2_kernel<224><<<M_pad, 224, 0, stream>>>(
        x, norm_w, next_mod_table, next_mod_indices, d_rms_inv, d_inv_scale_a, out_fp8,
        S, D, next_stride_groups, next_shift_grp, next_scale_grp);
}

// ============================================================================
// 4. Zero-Host-Sync Dynamic FP8 Quantization of BF16 matrix [S, K] -> [M_pad, K]
// ============================================================================
__global__ void amax_reduce_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    size_t n_vec8,
    uint32_t* __restrict__ d_amax_bits) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float local_max = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_vec8; i += stride) {
        float v[8];
        unpack_uint4_bf16(x4[i], v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_max = fmaxf(local_max, fabsf(v[j]));
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0 && v > 0.0f) atomicMax(d_amax_bits, __float_as_uint(v));
    }
}

__global__ void quant_bf16_to_fp8_padded_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ d_inv_scale_a,
    __nv_fp8_e4m3* __restrict__ out,
    size_t valid_vec8,
    size_t total_vec8) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_vec8) return;
    uint2* o8 = reinterpret_cast<uint2*>(out);
    if (i >= valid_vec8) {
        o8[i] = make_uint2(0, 0);
        return;
    }
    float isc = *d_inv_scale_a;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    float v[8];
    unpack_uint4_bf16(x4[i], v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = fminf(fmaxf(v[j] * isc, -448.0f), 448.0f);
    o8[i] = pack_8_fp8(v);
}

void launch_dyn_fp8_quant_bf16(
    const __nv_bfloat16* x, uint32_t* d_amax_bits, float* d_scale_a, float* d_inv_scale_a,
    __nv_fp8_e4m3* out_fp8, int S, int M_pad, int K, cudaStream_t stream) {
    size_t valid_vec8 = ((size_t)S * K) >> 3;
    size_t total_vec8 = ((size_t)M_pad * K) >> 3;
    int red_blocks = (int)min((size_t)384, (valid_vec8 + 255) / 256);
    if (red_blocks < 1) red_blocks = 1;
    amax_reduce_bf16_vec8_kernel<<<red_blocks, 256, 0, stream>>>(x, valid_vec8, d_amax_bits);
    finalize_dynamic_fp8_scale_kernel<<<1, 1, 0, stream>>>(d_amax_bits, d_scale_a, d_inv_scale_a);
    int q_blocks = (int)((total_vec8 + 255) / 256);
    quant_bf16_to_fp8_padded_vec8_kernel<<<q_blocks, 256, 0, stream>>>(
        x, d_inv_scale_a, out_fp8, valid_vec8, total_vec8);
}

// ============================================================================
// 5. Fused QKV Split + Per-Head QK-RMSNorm + 3D Partial RoPE (96 rotated, 32 pass)
//    Grid: (S, H/4), Block: 128 threads (4 warps, 1 warp per head of 128 dims)
// ============================================================================
__global__ void qkv_split_qknorm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ norm_q,
    const __nv_bfloat16* __restrict__ norm_k,
    const __nv_bfloat16* __restrict__ cos96,
    const __nv_bfloat16* __restrict__ sin96,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int H, float eps) {
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int head = blockIdx.y * 4 + warp;
    if (head >= H) return;

    const int ATTN_D = H * 128; // 7168
    const int QKV_D = 3 * ATTN_D; // 21504
    const __nv_bfloat16* qkv_row = qkv + (size_t)row * QKV_D;
    size_t out_off = ((size_t)row * H + head) * 128;

    __shared__ float sm[4][128];

    auto process_qk = [&](const __nv_bfloat16* src_head, const __nv_bfloat16* nw, __nv_bfloat16* dst_head) {
        // Each lane loads 4 contiguous BF16s (uint2 = 8 bytes -> 256 bytes/warp coalesced!)
        uint2 raw = *reinterpret_cast<const uint2*>(src_head + lane * 4);
        uint2 nraw = *reinterpret_cast<const uint2*>(nw + lane * 4);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nraw);
        float2 x0 = __bfloat1622float2(p[0]);
        float2 x1 = __bfloat1622float2(p[1]);
        float2 w0 = __bfloat1622float2(np[0]);
        float2 w1 = __bfloat1622float2(np[1]);

        float ss = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
        ss = warp_reduce_sum(ss);
        float rms_inv = __shfl_sync(0xffffffff, rsqrtf(ss * (1.0f / 128.0f) + eps), 0);

        sm[warp][lane * 4 + 0] = bf16_round_f32(x0.x * rms_inv * w0.x);
        sm[warp][lane * 4 + 1] = bf16_round_f32(x0.y * rms_inv * w0.y);
        sm[warp][lane * 4 + 2] = bf16_round_f32(x1.x * rms_inv * w1.x);
        sm[warp][lane * 4 + 3] = bf16_round_f32(x1.y * rms_inv * w1.y);
        __syncwarp();

        if (cos96 != nullptr) {
            const __nv_bfloat16* c_row = cos96 + (size_t)row * 96;
            const __nv_bfloat16* s_row = sin96 + (size_t)row * 96;
            // Rotate pairs (d, d+48) for d in [0..47]
            // Lane 0..31 handles d = lane; Lane 0..15 also handles d = lane + 32
            float c0 = __bfloat162float(c_row[lane]);
            float s0 = __bfloat162float(s_row[lane]);
            float a0 = sm[warp][lane];
            float b0 = sm[warp][lane + 48];
            float ra0 = a0 * c0 - b0 * s0;
            float rb0 = b0 * c0 + a0 * s0;

            float ra1 = 0.0f, rb1 = 0.0f;
            if (lane < 16) {
                int d1 = lane + 32;
                float c1 = __bfloat162float(c_row[d1]);
                float s1 = __bfloat162float(s_row[d1]);
                float a1 = sm[warp][d1];
                float b1 = sm[warp][d1 + 48];
                ra1 = a1 * c1 - b1 * s1;
                rb1 = b1 * c1 + a1 * s1;
            }
            __syncwarp();
            sm[warp][lane] = ra0;
            sm[warp][lane + 48] = rb0;
            if (lane < 16) {
                sm[warp][lane + 32] = ra1;
                sm[warp][lane + 80] = rb1;
            }
            __syncwarp();
        }

        // Coalesced 8-byte store back to BTHD output!
        uint2 out_raw;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        op[0] = __floats2bfloat162_rn(sm[warp][lane * 4 + 0], sm[warp][lane * 4 + 1]);
        op[1] = __floats2bfloat162_rn(sm[warp][lane * 4 + 2], sm[warp][lane * 4 + 3]);
        *reinterpret_cast<uint2*>(dst_head + lane * 4) = out_raw;
    };

    process_qk(qkv_row + head * 128, norm_q, q_out + out_off);
    process_qk(qkv_row + ATTN_D + head * 128, norm_k, k_out + out_off);

    // Copy V directly (coalesced 8-byte copy!)
    *reinterpret_cast<uint2*>(v_out + out_off + lane * 4) =
        *reinterpret_cast<const uint2*>(qkv_row + 2 * ATTN_D + head * 128 + lane * 4);
}

void launch_qkv_split_qknorm_rope(
    const __nv_bfloat16* qkv, const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k,
    const __nv_bfloat16* cos96, const __nv_bfloat16* sin96,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int S, int H, int Dh, float eps, cudaStream_t stream) {
    (void)Dh; // fixed 128
    if (S <= 0) return;
    dim3 grid(S, (H + 3) / 4);
    qkv_split_qknorm_rope_kernel<<<grid, 128, 0, stream>>>(
        qkv, norm_q, norm_k, cos96, sin96, q_out, k_out, v_out, H, eps);
}

// ============================================================================
// 6. Vectorized Value-First SwiGLU ([S, 2*FFN] -> [M_pad, FFN] BF16)
// ============================================================================
__global__ void swiglu_bf16_padded_vec8_kernel(
    const __nv_bfloat16* __restrict__ fc1_out,
    __nv_bfloat16* __restrict__ out,
    int S, int M_pad, int FFN) {
    int FFN8 = FFN >> 3;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M_pad * FFN8;
    if (idx >= total) return;
    int row = (int)(idx / FFN8);
    int col8 = (int)(idx % FFN8);

    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)row * FFN);
    if (row >= S) {
        o4[col8] = make_uint4(0, 0, 0, 0);
        return;
    }

    const uint4* v4 = reinterpret_cast<const uint4*>(fc1_out + (size_t)row * (2 * FFN));
    const uint4* g4 = reinterpret_cast<const uint4*>(fc1_out + (size_t)row * (2 * FFN) + FFN);
    float vv[8], gv[8], rv[8];
    unpack_uint4_bf16(v4[col8], vv);
    unpack_uint4_bf16(g4[col8], gv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float silu_g = gv[j] / (1.0f + expf(-gv[j]));
        rv[j] = vv[j] * silu_g;
    }
    o4[col8] = pack_uint4_bf16(rv);
}

void launch_swiglu_bf16_padded(
    const __nv_bfloat16* fc1_out, __nv_bfloat16* out,
    int S, int M_pad, int FFN, cudaStream_t stream) {
    size_t total = ((size_t)M_pad * FFN) >> 3;
    int blocks = (int)((total + 255) / 256);
    swiglu_bf16_padded_vec8_kernel<<<blocks, 256, 0, stream>>>(fc1_out, out, S, M_pad, FFN);
}

__global__ void swiglu_split_bf16_inplace_vec8_kernel(
    __nv_bfloat16* __restrict__ val_inout,
    const __nv_bfloat16* __restrict__ gate_in,
    int S, int M_pad, int FFN) {
    int FFN8 = FFN >> 3;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M_pad * FFN8;
    if (idx >= total) return;
    int row = (int)(idx / FFN8);
    uint4* v4 = reinterpret_cast<uint4*>(val_inout);
    if (row >= S) {
        v4[idx] = make_uint4(0, 0, 0, 0);
        return;
    }
    const uint4* g4 = reinterpret_cast<const uint4*>(gate_in);
    float vv[8], gv[8], rv[8];
    unpack_uint4_bf16(v4[idx], vv);
    unpack_uint4_bf16(g4[idx], gv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float silu_g = gv[j] / (1.0f + expf(-gv[j]));
        rv[j] = vv[j] * silu_g;
    }
    v4[idx] = pack_uint4_bf16(rv);
}

void launch_swiglu_split_bf16_inplace(
    __nv_bfloat16* val_inout, const __nv_bfloat16* gate_in,
    int S, int M_pad, int FFN, cudaStream_t stream) {
    size_t total = ((size_t)M_pad * FFN) >> 3;
    int blocks = (int)((total + 255) / 256);
    swiglu_split_bf16_inplace_vec8_kernel<<<blocks, 256, 0, stream>>>(val_inout, gate_in, S, M_pad, FFN);
}

// ============================================================================
// 7. Vectorized Gate Residual Add & Plain Residual Add
// ============================================================================
__global__ void gate_residual_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ mod_table,
    const int32_t* __restrict__ mod_indices,
    int S, int D, int stride_groups, int gate_grp) {
    int D8 = D >> 3;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S * D8;
    if (idx >= total) return;
    int row = (int)(idx / D8);
    int col8 = (int)(idx % D8);
    int midx = mod_indices[row];

    uint4* x4 = reinterpret_cast<uint4*>(x + (size_t)row * D);
    const uint4* b4 = reinterpret_cast<const uint4*>(branch + (size_t)row * D);
    const uint4* g4 = reinterpret_cast<const uint4*>(mod_table + ((size_t)midx * stride_groups + gate_grp) * D);

    float xv[8], bv[8], gv[8], rv[8];
    unpack_uint4_bf16(x4[col8], xv);
    unpack_uint4_bf16(b4[col8], bv);
    unpack_uint4_bf16(g4[col8], gv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) rv[j] = xv[j] + gv[j] * bv[j];
    x4[col8] = pack_uint4_bf16(rv);
}

void launch_gate_residual_bf16(
    __nv_bfloat16* x, const __nv_bfloat16* branch,
    const __nv_bfloat16* mod_table, const int32_t* mod_indices,
    int S, int D, int stride_groups, int gate_grp, cudaStream_t stream) {
    size_t total = ((size_t)S * D) >> 3;
    int blocks = (int)((total + 255) / 256);
    gate_residual_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        x, branch, mod_table, mod_indices, S, D, stride_groups, gate_grp);
}

__global__ void residual_add_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    size_t total_vec8) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_vec8) return;
    uint4* x4 = reinterpret_cast<uint4*>(x);
    const uint4* b4 = reinterpret_cast<const uint4*>(branch);
    float xv[8], bv[8], rv[8];
    unpack_uint4_bf16(x4[i], xv);
    unpack_uint4_bf16(b4[i], bv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) rv[j] = xv[j] + bv[j];
    x4[i] = pack_uint4_bf16(rv);
}

void launch_residual_add_bf16(
    __nv_bfloat16* x, const __nv_bfloat16* branch, size_t num_elems, cudaStream_t stream) {
    size_t total_vec8 = num_elems >> 3;
    int blocks = (int)((total_vec8 + 255) / 256);
    residual_add_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(x, branch, total_vec8);
}

// ============================================================================
// 8. Exact FP32-accumulated FoldedAdaLN GEMM + Bias (eliminates BF16 cancellation!)
// ============================================================================
__global__ void folded_adaln_gemm_bias_bf16_kernel(
    const __nv_bfloat16* __restrict__ z,        // [M_t, R]
    const __nv_bfloat16* __restrict__ w_folded, // [N, R]
    const __nv_bfloat16* __restrict__ bias,     // [N]
    __nv_bfloat16* __restrict__ out,            // [M_t, N]
    int M_t, int N, int R) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    // Load small z[M_t, R] via L1/constant cache and accumulate all M_t rows while reading w[n, :] ONCE!
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* w_row = w_folded + (size_t)n * R;
    for (int r = 0; r < R; ++r) {
        float wr = __bfloat162float(w_row[r]);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < M_t) acc[m] += __bfloat162float(z[m * R + r]) * wr;
        }
    }
    float b = __bfloat162float(bias[n]);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M_t) out[(size_t)m * N + n] = __float2bfloat16_rn(acc[m] + b);
    }
}

void launch_folded_adaln_gemm_bias_bf16(
    const __nv_bfloat16* z, const __nv_bfloat16* w_folded, const __nv_bfloat16* bias,
    __nv_bfloat16* out, int M_t, int N, int R, cudaStream_t stream) {
    if (M_t <= 0 || N <= 0) return;
    folded_adaln_gemm_bias_bf16_kernel<<<(N + 255) / 256, 256, 0, stream>>>(z, w_folded, bias, out, M_t, N, R);
}

// ============================================================================
// 8a. Bias Add & SiLU Helpers
// ============================================================================
__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = ((size_t)M * N) >> 1;
    if (idx >= total) return;
    int col2 = (int)(idx % (N >> 1));
    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(x);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(bias);
    float2 xv = __bfloat1622float2(x2[idx]);
    float2 bv = __bfloat1622float2(b2[col2]);
    x2[idx] = __floats2bfloat162_rn(xv.x + bv.x, xv.y + bv.y);
}

void launch_add_bias_bf16(
    __nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream) {
    size_t total2 = ((size_t)M * N) >> 1;
    add_bias_bf16_kernel<<<(int)((total2 + 255) / 256), 256, 0, stream>>>(x, bias, M, N);
}

__global__ void f32_add_bf16_bias_to_bf16_kernel(
    const float* __restrict__ in_f32, const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = ((size_t)M * N) >> 1;
    if (idx >= total) return;
    int col2 = (int)(idx % (N >> 1));
    float2 xv = reinterpret_cast<const float2*>(in_f32)[idx];
    float2 bv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(bias_bf16)[col2]);
    reinterpret_cast<__nv_bfloat162*>(out_bf16)[idx] = __floats2bfloat162_rn(xv.x + bv.x, xv.y + bv.y);
}

void launch_f32_add_bf16_bias_to_bf16(
    const float* in_f32, const __nv_bfloat16* bias_bf16, __nv_bfloat16* out_bf16,
    int M, int N, cudaStream_t stream) {
    size_t total2 = ((size_t)M * N) >> 1;
    f32_add_bf16_bias_to_bf16_kernel<<<(int)((total2 + 255) / 256), 256, 0, stream>>>(
        in_f32, bias_bf16, out_bf16, M, N);
}

__global__ void add_bias_silu_f32_kernel(
    float* __restrict__ x, const float* __restrict__ bias, int M, int N, bool apply_silu) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;
    float v = x[idx] + bias[idx % N];
    if (apply_silu) v = v / (1.0f + expf(-v));
    x[idx] = v;
}

void launch_add_bias_silu_f32(
    float* x, const float* bias, int M, int N, bool apply_silu, cudaStream_t stream) {
    size_t total = (size_t)M * N;
    add_bias_silu_f32_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(x, bias, M, N, apply_silu);
}

__global__ void silu_f32_to_bf16_kernel(
    const float* __restrict__ in_f32, __nv_bfloat16* __restrict__ out_bf16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in_f32[i];
    out_bf16[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

void launch_silu_f32_to_bf16(
    const float* in_f32, __nv_bfloat16* out_bf16, int n, cudaStream_t stream) {
    silu_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(in_f32, out_bf16, n);
}

// ============================================================================
// 9. Sinusoidal Timestep Embedding (exact match to FastVideo get_timestep_embedding)
// ============================================================================
__global__ void timestep_embed_f32_kernel(
    const float* __restrict__ timesteps, float* __restrict__ out_emb,
    int M_t, int freq_dim, float max_period) {
    int half = freq_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M_t * half) return;
    int m = idx / half;
    int i = idx % half;
    float exponent = -logf(max_period) * (float)i / (float)half;
    float ang = timesteps[m] * expf(exponent);
    // flip_sin_to_cos = True -> [cos(0..half-1), sin(0..half-1)]
    out_emb[m * freq_dim + i] = cosf(ang);
    out_emb[m * freq_dim + half + i] = sinf(ang);
}

void launch_timestep_embed_f32(
    const float* timesteps, float* out_emb, int M_t, int freq_dim, float max_period, cudaStream_t stream) {
    int total = M_t * (freq_dim >> 1);
    timestep_embed_f32_kernel<<<(total + 127) / 128, 128, 0, stream>>>(timesteps, out_emb, M_t, freq_dim, max_period);
}

// ============================================================================
// 10. 3D RoPE cos96/sin96 Precomputation (matches MiniMaxH3RotaryPosEmbed)
// ============================================================================
__global__ void precompute_rope_3d_kernel(
    const double* __restrict__ pos_ids_f64,
    __nv_bfloat16* __restrict__ cos96,
    __nv_bfloat16* __restrict__ sin96,
    int S, int rope_freq_dim, float rope_theta) {
    int half = 3 * rope_freq_dim; // 48
    int total = S * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int row = idx / half;
    int c = idx % half;
    int axis = c / rope_freq_dim; // 0=t, 1=h, 2=w
    int j = c % rope_freq_dim;    // 0..15

    float pos_f = (float)pos_ids_f64[(size_t)row * 3 + axis];
    float inv_freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)(2 * rope_freq_dim));
    float ang = pos_f * inv_freq;
    __nv_bfloat16 cv = __float2bfloat16_rn(cosf(ang));
    __nv_bfloat16 sv = __float2bfloat16_rn(sinf(ang));
    size_t base = (size_t)row * (2 * half);
    cos96[base + c] = cv;
    cos96[base + half + c] = cv;
    sin96[base + c] = sv;
    sin96[base + half + c] = sv;
}

void launch_precompute_rope_3d(
    const double* pos_ids_f64, __nv_bfloat16* cos96, __nv_bfloat16* sin96,
    int S, int rope_freq_dim, float rope_theta, cudaStream_t stream) {
    int total = S * (3 * rope_freq_dim);
    precompute_rope_3d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        pos_ids_f64, cos96, sin96, S, rope_freq_dim, rope_theta);
}

// ============================================================================
// 11. Build adaln_indices[s] = timestep_indices[s] * 3 + token_tags[s]
// ============================================================================
__global__ void build_adaln_indices_kernel(
    const int32_t* __restrict__ ts_idx, const uint8_t* __restrict__ tags, int32_t* __restrict__ out, int S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S) out[i] = ts_idx[i] * 3 + (int32_t)tags[i];
}

void launch_build_adaln_indices(
    const int32_t* timestep_indices, const uint8_t* token_tags, int32_t* adaln_indices,
    int S, cudaStream_t stream) {
    build_adaln_indices_kernel<<<(S + 255) / 256, 256, 0, stream>>>(timestep_indices, token_tags, adaln_indices, S);
}

// ============================================================================
// 12. Scatter/Gather Packed Streams
// ============================================================================
__global__ void scatter_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst, int num_rows, int D8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_rows * D8;
    if (idx >= total) return;
    int r = (int)(idx / D8);
    int c8 = (int)(idx % D8);
    int dst_r = indices[r];
    reinterpret_cast<uint4*>(dst + (size_t)dst_r * (D8 << 3))[c8] =
        reinterpret_cast<const uint4*>(src + (size_t)r * (D8 << 3))[c8];
}

void launch_scatter_rows_bf16(
    const __nv_bfloat16* src, const int32_t* indices, __nv_bfloat16* dst,
    int num_rows, int D, cudaStream_t stream) {
    if (num_rows <= 0) return;
    int D8 = D >> 3;
    size_t total = (size_t)num_rows * D8;
    scatter_rows_bf16_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(src, indices, dst, num_rows, D8);
}

__global__ void scatter_rows_f32_to_bf16_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst, int num_rows, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = ((size_t)num_rows * D) >> 1;
    if (idx >= total) return;
    int D2 = D >> 1;
    int r = (int)(idx / D2);
    int c2 = (int)(idx % D2);
    int dst_r = indices[r];
    float2 fv = reinterpret_cast<const float2*>(src + (size_t)r * D)[c2];
    reinterpret_cast<__nv_bfloat162*>(dst + (size_t)dst_r * D)[c2] = __floats2bfloat162_rn(fv.x, fv.y);
}

void launch_scatter_rows_f32_to_bf16(
    const float* src, const int32_t* indices, __nv_bfloat16* dst,
    int num_rows, int D, cudaStream_t stream) {
    if (num_rows <= 0) return;
    size_t total2 = ((size_t)num_rows * D) >> 1;
    scatter_rows_f32_to_bf16_kernel<<<(int)((total2 + 255) / 256), 256, 0, stream>>>(src, indices, dst, num_rows, D);
}

__global__ void gather_rows_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ indices,
    float* __restrict__ dst, int num_rows, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total2 = ((size_t)num_rows * D) >> 1;
    if (idx >= total2) return;
    int D2 = D >> 1;
    int r = (int)(idx / D2);
    int c2 = (int)(idx % D2);
    int src_r = indices[r];
    __nv_bfloat162 bv = reinterpret_cast<const __nv_bfloat162*>(src + (size_t)src_r * D)[c2];
    reinterpret_cast<float2*>(dst + (size_t)r * D)[c2] = __bfloat1622float2(bv);
}

void launch_gather_rows_bf16_to_f32(
    const __nv_bfloat16* src, const int32_t* indices, float* dst,
    int num_rows, int D, cudaStream_t stream) {
    if (num_rows <= 0) return;
    size_t total2 = ((size_t)num_rows * D) >> 1;
    gather_rows_bf16_to_f32_kernel<<<(int)((total2 + 255) / 256), 256, 0, stream>>>(src, indices, dst, num_rows, D);
}

// ============================================================================
// 13. Runtime-Tunable Exp E1 Audio-Only Orthogonal Projection (k <= 16)
// ============================================================================
template <typename T>
__global__ void e1_project_kernel(
    T* __restrict__ x,
    const int32_t* __restrict__ audio_idx, // nullptr -> contiguous [0..N_ag-1]
    const float* __restrict__ U_mat,       // [D, max_k]
    const float* __restrict__ d_alpha,
    int D, int rank_k, int max_k) {
    float alpha = *d_alpha;
    if (alpha == 0.0f || rank_k <= 0) return;

    int row = (audio_idx != nullptr) ? audio_idx[blockIdx.x] : blockIdx.x;
    int tid = threadIdx.x;
    T* x_row = x + (size_t)row * D;

    float partial[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) partial[j] = 0.0f;

    for (int d = tid; d < D; d += blockDim.x) {
        float xv = sizeof(T) == 2 ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x_row + d))
                                  : *reinterpret_cast<const float*>(x_row + d);
        const float* u_row = U_mat + (size_t)d * max_k;
        for (int j = 0; j < rank_k; ++j) partial[j] += xv * u_row[j];
    }

    __shared__ float sm_proj[16];
    __shared__ float sm_red[8][16]; // 256 threads = 8 warps
    int lane = tid & 31, warp = tid >> 5;
    for (int j = 0; j < rank_k; ++j) {
        float v = warp_reduce_sum(partial[j]);
        if (lane == 0) sm_red[warp][j] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < rank_k) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_red[w][lane];
        sm_proj[lane] = s * alpha;
    }
    __syncthreads();

    for (int d = tid; d < D; d += blockDim.x) {
        const float* u_row = U_mat + (size_t)d * max_k;
        float delta = 0.0f;
        for (int j = 0; j < rank_k; ++j) delta += sm_proj[j] * u_row[j];
        if constexpr (sizeof(T) == 2) {
            float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x_row + d));
            *reinterpret_cast<__nv_bfloat16*>(x_row + d) = __float2bfloat16_rn(xv - delta);
        } else {
            *reinterpret_cast<float*>(x_row + d) -= delta;
        }
    }
}

void launch_e1_project_bf16(
    __nv_bfloat16* x, const int32_t* audio_idx, const float* U_mat, const float* d_alpha,
    int N_ag, int D, int rank_k, int max_k, cudaStream_t stream) {
    if (N_ag <= 0 || rank_k <= 0) return;
    e1_project_kernel<__nv_bfloat16><<<N_ag, 256, 0, stream>>>(x, audio_idx, U_mat, d_alpha, D, rank_k, max_k);
}

void launch_e1_project_f32_contiguous(
    float* x_a_gen, const float* U_mat, const float* d_alpha,
    int N_ag, int D, int rank_k, int max_k, cudaStream_t stream) {
    if (N_ag <= 0 || rank_k <= 0) return;
    e1_project_kernel<float><<<N_ag, 256, 0, stream>>>(x_a_gen, nullptr, U_mat, d_alpha, D, rank_k, max_k);
}

} // namespace iie_h3
