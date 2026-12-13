/*
 * gpu_cuda.cu - Bare-Metal CUDA 13.0 (sm_121) Execution Engine for Qwen4-35B-A3B on NVIDIA GB10
 *
 * Compiled with: /usr/local/cuda-13.0/bin/nvcc -arch=sm_121 -O3 -Xcompiler -fPIC
 */
#include "gpu_cuda.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define CUDA_CHECK(call) do {                                                        \
    cudaError_t _e = (call);                                                         \
    if (_e != cudaSuccess) {                                                         \
        fprintf(stderr, "[iie-cuda] CUDA error %s:%d: %s (%d)\n",                    \
                __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e);                \
    }                                                                                \
} while (0)

#define CUBLAS_CHECK(call) do {                                                      \
    cublasStatus_t _s = (call);                                                      \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                               \
        fprintf(stderr, "[iie-cuda] cuBLAS error %s:%d: status=%d\n",                \
                __FILE__, __LINE__, (int)_s);                                        \
    }                                                                                \
} while (0)

/* ============================================================================
 * Device Helpers (Warp Reduction, SWAR INT4 Unpack, Activations)
 * ============================================================================ */
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

/*
 * Borrow-free SWAR 4-bit signed two's complement unpackers for __dp4a():
 *   Each byte of p holds lo-nibble = even element (2j), hi-nibble = odd element (2j+1).
 *   For any nibble n in 0..15:
 *     if n < 8:  n & 8 == 0 -> unchanged (0..+7)
 *     if n >= 8: n & 8 == 8 -> 8 * 0x1E = 0xF0 (< 0x100, ZERO inter-byte carry!) -> n | 0xF0 (-8..-1)
 */
__device__ __forceinline__ int unpack_i4_ev(uint32_t p) {
    uint32_t lo = p & 0x0F0F0F0Fu;
    return (int)(lo | ((lo & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ int unpack_i4_od(uint32_t p) {
    uint32_t hi = (p >> 4) & 0x0F0F0F0Fu;
    return (int)(hi | ((hi & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ int pack_i8x4(int q0, int q1, int q2, int q3) {
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

/* ============================================================================
 * 1. Utility Kernels (FP32 <-> FP16, Stream Init, Capture)
 * ============================================================================ */
__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_init_streams_f16(const __half* __restrict__ emb, float* __restrict__ h, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * IIE_HIDDEN_SIZE;
    if (idx >= total) return;
    int t = idx / IIE_HIDDEN_SIZE;
    int d = idx - t * IIE_HIDDEN_SIZE;
    float v = __half2float(emb[idx]);
    float* ht = h + (size_t)t * IIE_HC_HIDDEN;
    ht[d]                        = v;
    ht[IIE_HIDDEN_SIZE + d]      = v;
    ht[2 * IIE_HIDDEN_SIZE + d]  = v;
    ht[3 * IIE_HIDDEN_SIZE + d]  = v;
}

__global__ void k_init_streams_f32(const float* __restrict__ emb, float* __restrict__ h, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * IIE_HIDDEN_SIZE;
    if (idx >= total) return;
    int t = idx / IIE_HIDDEN_SIZE;
    int d = idx - t * IIE_HIDDEN_SIZE;
    float v = emb[idx];
    float* ht = h + (size_t)t * IIE_HC_HIDDEN;
    ht[d]                        = v;
    ht[IIE_HIDDEN_SIZE + d]      = v;
    ht[2 * IIE_HIDDEN_SIZE + d]  = v;
    ht[3 * IIE_HIDDEN_SIZE + d]  = v;
}

/* ============================================================================
 * 2. Coalesced Warp-Reduced FP16 GEMV (T=1) & FP32 Matmul (Small Projections)
 * ============================================================================ */
/*
 * High-bandwidth FP16 GEMV for T=1 decode:
 *   y[M] = W[M, K] (FP16) @ x[K] (FP32)
 *   8 warps/block (256 threads), 1 warp per output row, uint4 (8 FP16s = 16B) coalesced loads!
 *   Requires K divisible by 8 (true for all Qwen4 dense matrices: K in {256, 512, 2048, 4096, 8192}).
 */
__global__ void k_gemv_f16w(
    const float*  __restrict__ x,
    const __half* __restrict__ W,
    float*        __restrict__ y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    int k8 = K >> 3; /* number of 8-element chunks */
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const float4* x4   = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4  wv = w_row[i];
        float4 xa = x4[i * 2];
        float4 xb = x4[i * 2 + 1];

        __half2 h0 = *reinterpret_cast<const __half2*>(&wv.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&wv.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&wv.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&wv.w);

        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2);
        float2 f3 = __half22float2(h3);

        acc = fmaf(f0.x, xa.x, acc);
        acc = fmaf(f0.y, xa.y, acc);
        acc = fmaf(f1.x, xa.z, acc);
        acc = fmaf(f1.y, xa.w, acc);
        acc = fmaf(f2.x, xb.x, acc);
        acc = fmaf(f2.y, xb.y, acc);
        acc = fmaf(f3.x, xb.z, acc);
        acc = fmaf(f3.y, xb.w, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

/* Small FP32 matrix multiply: Y[T, M] = X[T, K] @ W[M, K]^T (K divisible by 4) */
__global__ void k_matmul_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float*       __restrict__ Y,
    int T, int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int m       = blockIdx.x * 8 + warp_id;
    int t       = blockIdx.y;
    if (m >= M || t >= T) return;

    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)t * K);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)m * K);
    int k4 = K >> 2;
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 xv = x4[i];
        float4 wv = w4[i];
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[(size_t)t * M + m] = acc;
}

/* ============================================================================
 * 3. Group RMSNorm & 4-Stream Hyper-Connections
 * ============================================================================ */
/*
 * Group RMSNorm over [T, num_groups, group_size]:
 *   Grid: (num_groups, T), Block: 256 threads.
 *   w_norm has shape [num_groups * group_size] (if shared_w==0) or [group_size] (if shared_w==1).
 */
__global__ void k_group_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ out,
    int num_groups, int group_size, int in_row_stride,
    float eps, int plus_one, int shared_w
) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const float* xg = x + (size_t)t * in_row_stride + (size_t)g * group_size;
    float*       og = out + ((size_t)t * num_groups + g) * group_size;
    const float* wg = shared_w ? w : (w + (size_t)g * group_size);

    float ss = 0.0f;
    for (int d = tid; d < group_size; d += blockDim.x) {
        float v = xg[d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float warp_ss[8];
    __shared__ float s_inv;
    int wid = tid >> 5;
    if ((tid & 31) == 0) warp_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (tid < (blockDim.x >> 5)) ? warp_ss[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_inv = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();
    float inv = s_inv;

    if (plus_one) {
        for (int d = tid; d < group_size; d += blockDim.x) {
            og[d] = xg[d] * inv * (1.0f + wg[d]);
        }
    } else {
        for (int d = tid; d < group_size; d += blockDim.x) {
            og[d] = xg[d] * inv * wg[d];
        }
    }
}

__global__ void k_hc_scale_silu(float* __restrict__ mid, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = mid[i] * 0.25f;
        mid[i] = d_silu(v);
    }
}

__global__ void k_hc_sigmoid_mix(
    const float* __restrict__ up_logits, /* [T, 8192] */
    const float* __restrict__ h_norm,    /* [T, 8192] */
    float*       __restrict__ out_mixed, /* [T, 2048] */
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * IIE_HIDDEN_SIZE;
    if (idx >= total) return;
    int t = idx / IIE_HIDDEN_SIZE;
    int d = idx - t * IIE_HIDDEN_SIZE;
    const float* up = up_logits + (size_t)t * IIE_HC_HIDDEN;
    const float* hn = h_norm    + (size_t)t * IIE_HC_HIDDEN;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        int off = s * IIE_HIDDEN_SIZE + d;
        acc = fmaf(d_sigmoid(up[off]), hn[off], acc);
    }
    out_mixed[idx] = acc * 0.25f;
}

__global__ void k_hc_inject_weights(
    const float* __restrict__ h_norm,   /* [T, 8192] */
    const float* __restrict__ w_inject, /* [4, 8192] */
    float*       __restrict__ out_inj,  /* [T, 4] */
    int T
) {
    int s = blockIdx.x; /* 0..3 */
    int t = blockIdx.y; /* 0..T-1 */
    int tid = threadIdx.x; /* 0..255 */
    const float4* h4 = reinterpret_cast<const float4*>(h_norm + (size_t)t * IIE_HC_HIDDEN);
    const float4* w4 = reinterpret_cast<const float4*>(w_inject + (size_t)s * IIE_HC_HIDDEN);
    float acc = 0.0f;
    for (int i = tid; i < IIE_HC_HIDDEN / 4; i += blockDim.x) {
        float4 hv = h4[i];
        float4 wv = w4[i];
        acc = fmaf(hv.x, wv.x, acc);
        acc = fmaf(hv.y, wv.y, acc);
        acc = fmaf(hv.z, wv.z, acc);
        acc = fmaf(hv.w, wv.w, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float ws[8];
    int wid = tid >> 5;
    if ((tid & 31) == 0) ws[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float tot = (tid < 8) ? ws[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) out_inj[t * 4 + s] = 2.0f * d_sigmoid(tot * 0.25f);
    }
}

__global__ void k_hc_inject_add(
    float*       __restrict__ h,      /* [T, 8192] */
    const float* __restrict__ delta,  /* [T, 2048] */
    const float* __restrict__ inject, /* [T, 4] */
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * IIE_HIDDEN_SIZE;
    if (idx >= total) return;
    int t = idx / IIE_HIDDEN_SIZE;
    int d = idx - t * IIE_HIDDEN_SIZE;
    float dv = delta[idx];
    const float* inj = inject + t * 4;
    float* ht = h + (size_t)t * IIE_HC_HIDDEN;
    ht[d]                       = fmaf(dv, inj[0], ht[d]);
    ht[IIE_HIDDEN_SIZE + d]     = fmaf(dv, inj[1], ht[IIE_HIDDEN_SIZE + d]);
    ht[2 * IIE_HIDDEN_SIZE + d] = fmaf(dv, inj[2], ht[2 * IIE_HIDDEN_SIZE + d]);
    ht[3 * IIE_HIDDEN_SIZE + d] = fmaf(dv, inj[3], ht[3 * IIE_HIDDEN_SIZE + d]);
}

/* ============================================================================
 * 4. Layer-1 PLE / 20B Engram Fusion (Gating + Dilated Conv1D k=4, d=3)
 * ============================================================================ */
/*
 * Compute per-stream PLE gate:
 *   g = dot(key_norm[t, s], qry_norm[t, s]) / sqrt(2048)
 *   g_ss = sign(g) * sqrt(max(|g|, 1e-6))
 *   gated_val[t, s, d] = sigmoid(g_ss) * val[t, d]
 * Grid: (4, T), Block: 256 threads.
 */
__global__ void k_ple_gate_value(
    const float* __restrict__ key_norm,  /* [T, 8192] */
    const float* __restrict__ qry_norm,  /* [T, 8192] */
    const float* __restrict__ kv_10240,  /* [T, 10240]: value starts at +8192 */
    float*       __restrict__ gated_val, /* [T, 8192] */
    int T
) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const float* kn = key_norm + ((size_t)t * 4 + s) * IIE_HIDDEN_SIZE;
    const float* qn = qry_norm + ((size_t)t * 4 + s) * IIE_HIDDEN_SIZE;

    float dot = 0.0f;
    for (int d = tid; d < IIE_HIDDEN_SIZE; d += blockDim.x) {
        dot = fmaf(kn[d], qn[d], dot);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float ws[8];
    __shared__ float s_sig;
    int wid = tid >> 5;
    if ((tid & 31) == 0) ws[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float tot = (tid < 8) ? ws[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) {
            float g = tot * 0.02209708691207961f; /* 1 / sqrt(2048) */
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float g_ss = sgn * sqrtf(fmaxf(fabsf(g), 1e-6f));
            s_sig = d_sigmoid(g_ss);
        }
    }
    __syncthreads();
    float sig = s_sig;
    const float* val = kv_10240 + (size_t)t * 10240 + IIE_HC_HIDDEN;
    float* dst = gated_val + ((size_t)t * 4 + s) * IIE_HIDDEN_SIZE;
    for (int d = tid; d < IIE_HIDDEN_SIZE; d += blockDim.x) {
        dst[d] = sig * val[d];
    }
}

/*
 * Dilated causal depthwise Conv1D (k=4, dilation=3 -> taps at t-9, t-6, t-3, t) + SiLU + Residual Add!
 * Processes an entire batch T >= 1 per channel c in 0..8191, updating ring state[9, 8192] in-place!
 */
__global__ void k_ple_dilated_conv_add(
    const float* __restrict__ gv_norm,    /* [T, 8192] */
    const float* __restrict__ gated_val,  /* [T, 8192] */
    const float* __restrict__ conv_w,     /* [8192, 4] */
    float*       __restrict__ conv_state, /* [9, 8192] ring buffer */
    int state_pos_init,
    int tokens_seen_init,
    int T,
    float*       __restrict__ h           /* [T, 8192] updated in-place: h += gated_val + silu(conv) */
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= IIE_HC_HIDDEN) return;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    /* Load 9-slot history into registers (9 floats -> zero global traffic during batch!) */
    float hist[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) {
        hist[k] = conv_state[(size_t)k * IIE_HC_HIDDEN + c];
    }

    int cur = state_pos_init;
    int seen = tokens_seen_init;
    for (int t = 0; t < T; t++) {
        int idx_m9 = cur;
        int idx_m6 = (cur + 3); if (idx_m6 >= 9) idx_m6 -= 9;
        int idx_m3 = (cur + 6); if (idx_m3 >= 9) idx_m3 -= 9;

        float x_cur = gv_norm[(size_t)t * IIE_HC_HIDDEN + c];
        float acc = x_cur * w3;
        if (seen >= 3) acc = fmaf(hist[idx_m3], w2, acc);
        if (seen >= 6) acc = fmaf(hist[idx_m6], w1, acc);
        if (seen >= 9) acc = fmaf(hist[idx_m9], w0, acc);

        size_t off = (size_t)t * IIE_HC_HIDDEN + c;
        h[off] += gated_val[off] + d_silu(acc);

        hist[cur] = x_cur;
        cur++;
        if (cur == 9) cur = 0;
        seen++;
    }

    #pragma unroll
    for (int k = 0; k < 9; k++) {
        conv_state[(size_t)k * IIE_HC_HIDDEN + c] = hist[k];
    }
}

/* ============================================================================
 * 5. 30-Layer Gated DeltaNet (Causal Conv1D + Register-Resident Recurrence + Gated RMSNorm)
 * ============================================================================ */
__global__ void k_deltanet_conv1d(
    const float* __restrict__ dn_in,      /* [T, 12288] (qkv[8192] + z[4096]) */
    const float* __restrict__ conv_w,     /* [8192, 4] */
    float*       __restrict__ conv_state, /* [3, 8192] */
    float*       __restrict__ qkv_out,    /* [T, 8192] */
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= IIE_DN_QKV_DIM) return;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    float x0 = conv_state[0 * IIE_DN_QKV_DIM + c];
    float x1 = conv_state[1 * IIE_DN_QKV_DIM + c];
    float x2 = conv_state[2 * IIE_DN_QKV_DIM + c];

    for (int t = 0; t < T; t++) {
        float x3 = dn_in[(size_t)t * IIE_DN_IN_DIM + c];
        float acc = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
        qkv_out[(size_t)t * IIE_DN_QKV_DIM + c] = d_silu(acc);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }

    conv_state[0 * IIE_DN_QKV_DIM + c] = x0;
    conv_state[1 * IIE_DN_QKV_DIM + c] = x1;
    conv_state[2 * IIE_DN_QKV_DIM + c] = x2;
}

/*
 * Register-Resident Gated DeltaNet Recurrence on S[32, 128(k), 128(v)] FP32:
 *   Grid:  (4, 32) = 128 blocks -> v_tile = blockIdx.x (0..3 -> 32 V-cols), hv = blockIdx.y (0..31)
 *   Block: (32, 4) = 128 threads -> tx = threadIdx.x (0..31 -> col c = v_tile*32 + tx),
 *                                   ty = threadIdx.y (0..3  -> 32 K-rows [ty*32 .. ty*32+31])
 *   Each thread holds ONLY 32 floats of S in registers across ALL T tokens (ZERO S traffic inside t-loop!)
 *   Exact sequential math: bit-accurate for both T=1 decode and T>1 prefill!
 */
__global__ void k_deltanet_recurrent(
    const float* __restrict__ qkv,     /* [T, 8192]: q[2048], k[2048], v[4096] */
    const float* __restrict__ a_seq,   /* [T, 32] */
    const float* __restrict__ b_seq,   /* [T, 32] */
    const float* __restrict__ A_log,   /* [32] */
    const float* __restrict__ dt_bias, /* [32] */
    float*       __restrict__ S,       /* [32, 128, 128] updated in-place */
    float*       __restrict__ out,     /* [T, 4096] */
    int T,
    int tiled_hk                       /* 0 = HF/vLLM native (hv >> 1), 1 = GGUF tiled (hv & 15) */
) {
    int v_tile = blockIdx.x;
    int hv     = blockIdx.y;
    int tx     = threadIdx.x; /* 0..31 */
    int ty     = threadIdx.y; /* 0..3 */
    int tid    = ty * 32 + tx; /* 0..127 */
    int c      = v_tile * 32 + tx;
    int r_base = ty * 32;
    int hk     = tiled_hk ? (hv & 15) : (hv >> 1);

    float* Sh = S + (size_t)hv * 128 * 128;
    float sr[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        sr[i] = Sh[(r_base + i) * 128 + c];
    }

    float exp_A = expf(A_log[hv]);
    float dtb   = dt_bias[hv];
    const float inv_sqrt_d = 0.08838834764831845f; /* 1 / sqrt(128) */

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_norm[4];
    __shared__ float red_n[4][2];
    __shared__ float red_kv[4][32];
    __shared__ float red_o[4][32];

    for (int t = 0; t < T; t++) {
        const float* qkvt = qkv + (size_t)t * IIE_DN_QKV_DIM;
        float qv = qkvt[hk * 128 + tid];
        float kv = qkvt[IIE_DN_K_DIM + hk * 128 + tid];

        /* L2 norm of q and k across 128 threads (4 warps) */
        float q2 = warp_reduce_sum(qv * qv);
        float k2 = warp_reduce_sum(kv * kv);
        if (tx == 0) {
            red_n[ty][0] = q2;
            red_n[ty][1] = k2;
        }
        __syncthreads();
        if (tid == 0) {
            float qs = red_n[0][0] + red_n[1][0] + red_n[2][0] + red_n[3][0];
            float ks = red_n[0][1] + red_n[1][1] + red_n[2][1] + red_n[3][1];
            s_norm[0] = rsqrtf(qs + 1e-6f) * inv_sqrt_d;
            s_norm[1] = rsqrtf(ks + 1e-6f);
            s_norm[2] = d_sigmoid(b_seq[t * 32 + hv]); /* beta_t */
            s_norm[3] = expf(-exp_A * d_softplus(a_seq[t * 32 + hv] + dtb)); /* decay_t */
        }
        __syncthreads();

        sq[tid] = qv * s_norm[0];
        sk[tid] = kv * s_norm[1];
        float beta_t  = s_norm[2];
        float decay_t = s_norm[3];
        __syncthreads();

        /* Pass 1: kv_mem[c] = sum_r S[r, c] * k_t[r] */
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            kv_part = fmaf(sr[i], sk[r_base + i], kv_part);
        }
        red_kv[ty][tx] = kv_part;
        __syncthreads();

        float kv_mem = red_kv[0][tx] + red_kv[1][tx] + red_kv[2][tx] + red_kv[3][tx];
        float v_c = qkvt[2 * IIE_DN_K_DIM + hv * 128 + c];
        float delta_c = (v_c - kv_mem * decay_t) * beta_t;

        /* Pass 2: S = S * decay_t + k_t * delta AND out = sum_r S[r, c] * q_t[r] */
        float o_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            float s_new = fmaf(sk[r_base + i], delta_c, sr[i] * decay_t);
            sr[i] = s_new;
            o_part = fmaf(s_new, sq[r_base + i], o_part);
        }
        red_o[ty][tx] = o_part;
        __syncthreads();

        if (ty == 0) {
            out[(size_t)t * IIE_DN_V_DIM + hv * 128 + c] =
                red_o[0][tx] + red_o[1][tx] + red_o[2][tx] + red_o[3][tx];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 32; i++) {
        Sh[(r_base + i) * 128 + c] = sr[i];
    }
}

/* Gated RMSNorm with sigmoid(z): weight is NOT +1 folded (Qwen4 output_gate_type="sigmoid") */
__global__ void k_deltanet_gated_rmsnorm(
    float*       __restrict__ x,     /* [T, 4096] updated in-place */
    const float* __restrict__ dn_in, /* [T, 12288]: z starts at +8192 */
    const float* __restrict__ w,     /* [128] */
    float eps
) {
    int hv  = blockIdx.x; /* 0..31 */
    int t   = blockIdx.y; /* 0..T-1 */
    int d   = threadIdx.x; /* 0..127 */
    float* xh = x + (size_t)t * IIE_DN_V_DIM + hv * 128;
    const float* zh = dn_in + (size_t)t * IIE_DN_IN_DIM + IIE_DN_QKV_DIM + hv * 128;

    float v = xh[d];
    float ss = warp_reduce_sum(v * v);
    __shared__ float ws[4];
    __shared__ float s_inv;
    int wid = d >> 5;
    if ((d & 31) == 0) ws[wid] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = ws[0] + ws[1] + ws[2] + ws[3];
        s_inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    xh[d] = v * s_inv * w[d] * d_sigmoid(zh[d]);
}

/* ============================================================================
 * 6. 10-Layer QSA Sparse Attention (Partial RoPE 64/256 + 4-Token Block Indexer)
 * ============================================================================ */
/*
 * Unpack qsa_in[T, 9856] -> q[T, 16, 256] (RMSNorm + RoPE64), gate[T, 16, 256],
 * k_cache[pos0..pos0+T-1, 2, 256] FP16 (RMSNorm + RoPE64), v_cache[...] FP16,
 * and idx_q[T, 4, 128] (RMSNorm + RoPE64).
 * Grid: (16 + 2 + 4, T) = (22, T), Block: 256 threads.
 */
__global__ void k_qsa_prep(
    const float* __restrict__ qsa_in,    /* [T, 9856] */
    const float* __restrict__ q_norm_w,  /* [256] */
    const float* __restrict__ k_norm_w,  /* [256] */
    const float* __restrict__ iq_norm_w, /* [128] */
    const float* __restrict__ rope_cos,  /* [max_ctx, 32] */
    const float* __restrict__ rope_sin,  /* [max_ctx, 32] */
    float eps, int plus_one, int pos0,
    float*       __restrict__ q_out,     /* [T, 16, 256] */
    float*       __restrict__ gate_out,  /* [T, 16, 256] */
    __half*      __restrict__ k_cache,   /* [max_ctx, 2, 256] */
    __half*      __restrict__ v_cache,   /* [max_ctx, 2, 256] */
    float*       __restrict__ idx_q_out  /* [T, 4, 128] */
) {
    int unit = blockIdx.x; /* 0..15 = Q+gate heads, 16..17 = K+V heads, 18..21 = idx_q heads */
    int t    = blockIdx.y;
    int d    = threadIdx.x; /* 0..255 */
    int pos  = pos0 + t;

    const float* row = qsa_in + (size_t)t * IIE_QSA_IN_DIM;
    const float* cs  = rope_cos + (size_t)pos * 32;
    const float* sn  = rope_sin + (size_t)pos * 32;

    __shared__ float sbuf[256];
    __shared__ float ws[8];
    __shared__ float s_inv;

    if (unit < 16) {
        int h = unit;
        const float* src = row + h * 512;
        float v = src[d];
        gate_out[((size_t)t * 16 + h) * 256 + d] = src[256 + d];

        float ss = warp_reduce_sum(v * v);
        int wid = d >> 5;
        if ((d & 31) == 0) ws[wid] = ss;
        __syncthreads();
        if (d == 0) {
            float tot = ws[0]+ws[1]+ws[2]+ws[3]+ws[4]+ws[5]+ws[6]+ws[7];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        float w = plus_one ? (1.0f + q_norm_w[d]) : q_norm_w[d];
        sbuf[d] = v * s_inv * w;
        __syncthreads();

        float res = sbuf[d];
        if (d < 32) {
            res = sbuf[d] * cs[d] - sbuf[d + 32] * sn[d];
        } else if (d < 64) {
            int i = d - 32;
            res = sbuf[d] * cs[i] + sbuf[i] * sn[i];
        }
        q_out[((size_t)t * 16 + h) * 256 + d] = res;
    } else if (unit < 18) {
        int kh = unit - 16;
        const float* ksrc = row + 8192 + kh * 256;
        const float* vsrc = row + 8704 + kh * 256;
        v_cache[((size_t)pos * 2 + kh) * 256 + d] = __float2half_rn(vsrc[d]);

        float v = ksrc[d];
        float ss = warp_reduce_sum(v * v);
        int wid = d >> 5;
        if ((d & 31) == 0) ws[wid] = ss;
        __syncthreads();
        if (d == 0) {
            float tot = ws[0]+ws[1]+ws[2]+ws[3]+ws[4]+ws[5]+ws[6]+ws[7];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        float w = plus_one ? (1.0f + k_norm_w[d]) : k_norm_w[d];
        sbuf[d] = v * s_inv * w;
        __syncthreads();

        float res = sbuf[d];
        if (d < 32) {
            res = sbuf[d] * cs[d] - sbuf[d + 32] * sn[d];
        } else if (d < 64) {
            int i = d - 32;
            res = sbuf[d] * cs[i] + sbuf[i] * sn[i];
        }
        k_cache[((size_t)pos * 2 + kh) * 256 + d] = __float2half_rn(res);
    } else {
        /* Indexer Q head (0..3), head_dim = 128 (all 256 threads hit every __syncthreads!) */
        int ih = unit - 18;
        const float* isrc = row + 9216 + ih * 128;
        float v = (d < 128) ? isrc[d] : 0.0f;
        float ss = warp_reduce_sum(v * v);
        int wid = d >> 5;
        if ((d & 31) == 0) ws[wid] = ss;
        __syncthreads();
        if (d == 0) {
            float tot = ws[0] + ws[1] + ws[2] + ws[3];
            s_inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        if (d < 128) {
            float w = plus_one ? (1.0f + iq_norm_w[d]) : iq_norm_w[d];
            sbuf[d] = v * s_inv * w;
        }
        __syncthreads();

        if (d < 128) {
            float res = sbuf[d];
            if (d < 32) {
                res = sbuf[d] * cs[d] - sbuf[d + 32] * sn[d];
            } else if (d < 64) {
                int i = d - 32;
                res = sbuf[d] * cs[i] + sbuf[i] * sn[i];
            }
            idx_q_out[((size_t)t * 4 + ih) * 128 + d] = res;
        }
    }
}

/* Update 4-token compressed indexer key groups (1 block of 128 threads handles all T tokens sequentially) */
__global__ void k_qsa_update_idx_k(
    const float* __restrict__ qsa_in,       /* [T, 9856]: idx_k at +9728 */
    const float* __restrict__ ik_norm_w,    /* [128] */
    const float* __restrict__ rope_cos,     /* [max_ctx, 32] */
    const float* __restrict__ rope_sin,     /* [max_ctx, 32] */
    float eps, int plus_one, int pos0, int T,
    float*       __restrict__ idx_k_tail,   /* [4, 128] */
    int*         __restrict__ idx_tail_pos, /* [1] */
    __half*      __restrict__ idx_k_groups  /* [max_ctx/4, 128] */
) {
    int d = threadIdx.x; /* 0..127 */
    __shared__ float sbuf[128];
    __shared__ float ws[4];
    int wid = d >> 5;

    for (int t = 0; t < T; t++) {
        int pos  = pos0 + t;
        int slot = pos & 3;
        if (slot == 0 && d == 0) *idx_tail_pos = pos;
        float v_in = qsa_in[(size_t)t * IIE_QSA_IN_DIM + 9728 + d];
        idx_k_tail[slot * 128 + d] = v_in;
        __syncthreads();

        if (slot == 3) {
            float mean_v = 0.25f * (idx_k_tail[0 * 128 + d] + idx_k_tail[1 * 128 + d] +
                                    idx_k_tail[2 * 128 + d] + idx_k_tail[3 * 128 + d]);
            float ss = warp_reduce_sum(mean_v * mean_v);
            if ((d & 31) == 0) ws[wid] = ss;
            __syncthreads();
            if (d == 0) {
                float tot = ws[0] + ws[1] + ws[2] + ws[3];
                ws[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
            }
            __syncthreads();
            float w = plus_one ? (1.0f + ik_norm_w[d]) : ik_norm_w[d];
            sbuf[d] = mean_v * ws[0] * w;
            __syncthreads();

            int gpos = *idx_tail_pos;
            const float* cs = rope_cos + (size_t)gpos * 32;
            const float* sn = rope_sin + (size_t)gpos * 32;
            float res = sbuf[d];
            if (d < 32) {
                res = sbuf[d] * cs[d] - sbuf[d + 32] * sn[d];
            } else if (d < 64) {
                int i = d - 32;
                res = sbuf[d] * cs[i] + sbuf[i] * sn[i];
            }
            idx_k_groups[(size_t)(pos >> 2) * 128 + d] = __float2half_rn(res);
            __syncthreads();
        }
    }
}

/* Score all complete 4-token blocks for one query token t when seq_len > 2048:
 *   score[g] = sum_{h=0..3} max(0, dot(idx_q[h], idx_k_groups[g]))
 * Grid: ceil(n_complete / 8), Block: 256 threads (8 warps, 1 warp per block g). */
__global__ void k_qsa_score_blocks(
    const float*  __restrict__ idx_q,        /* [4, 128] */
    const __half* __restrict__ idx_k_groups, /* [n_complete, 128] */
    int n_complete,
    float*        __restrict__ out_scores    /* [n_complete] */
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int g       = blockIdx.x * 8 + warp_id;
    if (g >= n_complete) return;

    const __half* kg = idx_k_groups + (size_t)g * 128;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int idx = k * 32 + lane;
        float kv = __half2float(kg[idx]);
        d0 = fmaf(idx_q[0 * 128 + idx], kv, d0);
        d1 = fmaf(idx_q[1 * 128 + idx], kv, d1);
        d2 = fmaf(idx_q[2 * 128 + idx], kv, d2);
        d3 = fmaf(idx_q[3 * 128 + idx], kv, d3);
    }
    d0 = warp_reduce_sum(d0);
    d1 = warp_reduce_sum(d1);
    d2 = warp_reduce_sum(d2);
    d3 = warp_reduce_sum(d3);
    if (lane == 0) {
        out_scores[g] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
    }
}

/*
 * Online-Softmax GQA Causal / Sparse Attention + Sigmoid Output Gate:
 *   Grid: (16, T), Block: 256 threads (1 thread per head_dim d in 0..255).
 *   If sel_idx == NULL: attends causally to [0 .. pos0 + t] (exact QSA for seq_len <= 2048!).
 *   If sel_idx != NULL: attends to sel_idx[t * sel_stride + 0 .. n_sel[t]-1] (exact sparse QSA > 2048!).
 */
__global__ void k_qsa_attend(
    const float*  __restrict__ q_all,    /* [T, 16, 256] */
    const float*  __restrict__ gate_all, /* [T, 16, 256] */
    const __half* __restrict__ k_cache,  /* [max_ctx, 2, 256] */
    const __half* __restrict__ v_cache,  /* [max_ctx, 2, 256] */
    const int*    __restrict__ sel_idx,  /* [T, sel_stride] or NULL */
    const int*    __restrict__ sel_cnt,  /* [T] or NULL */
    int sel_stride,
    int pos0,
    float scale,
    float*        __restrict__ out_4096  /* [T, 4096] */
) {
    int h   = blockIdx.x; /* 0..15 */
    int t   = blockIdx.y; /* 0..T-1 */
    int d   = threadIdx.x; /* 0..255 */
    int kv_h = h >> 3; /* 8 Q heads per KV head */

    float q_reg = q_all[((size_t)t * 16 + h) * 256 + d];
    int n_keys = sel_idx ? sel_cnt[t] : (pos0 + t + 1);
    const int* my_sel = sel_idx ? (sel_idx + (size_t)t * sel_stride) : NULL;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    __shared__ float ws[8];
    __shared__ float s_sc;
    int wid = d >> 5;

    for (int s = 0; s < n_keys; s++) {
        int p = my_sel ? my_sel[s] : s;
        size_t kv_off = ((size_t)p * 2 + kv_h) * 256 + d;
        float k_val = __half2float(k_cache[kv_off]);
        float prod  = q_reg * k_val;
        float dot   = warp_reduce_sum(prod);
        if ((d & 31) == 0) ws[wid] = dot;
        __syncthreads();
        if (d == 0) {
            s_sc = (ws[0]+ws[1]+ws[2]+ws[3]+ws[4]+ws[5]+ws[6]+ws[7]) * scale;
        }
        __syncthreads();
        float sc = s_sc;

        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float w     = expf(sc - m_new);
        float v_val = __half2float(v_cache[kv_off]);
        acc   = fmaf(w, v_val, acc * alpha);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
        __syncthreads();
    }

    float attn_val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    float g = gate_all[((size_t)t * 16 + h) * 256 + d];
    out_4096[((size_t)t * 16 + h) * 256 + d] = attn_val * d_sigmoid(g);
}

/* ============================================================================
 * 7. MoE: Router Top-8, RHT-2048 + INT8 EO Quant, SWAR __dp4a() INT4 Experts, Shared Expert
 * ============================================================================ */
/* Top-8 softmax router (1 block of 256 threads per token t) + shared_gate sigmoid */
__global__ void k_moe_route_and_shgate(
    const float* __restrict__ logits,    /* [T, 256] */
    const float* __restrict__ x_mlp,     /* [T, 2048] */
    const float* __restrict__ sh_gate_w, /* [2048] */
    int*         __restrict__ top_idx,   /* [T, 8] */
    float*       __restrict__ top_w,     /* [T, 8] */
    float*       __restrict__ sh_gate    /* [T] */
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    int wid = tid >> 5;
    int lane = tid & 31;

    /* 1. Compute shared_gate = sigmoid(dot(x_mlp[t], sh_gate_w)) */
    const float* xt = x_mlp + (size_t)t * IIE_HIDDEN_SIZE;
    float gd = 0.0f;
    for (int d = tid; d < IIE_HIDDEN_SIZE; d += 256) {
        gd = fmaf(xt[d], sh_gate_w[d], gd);
    }
    gd = warp_reduce_sum(gd);
    __shared__ float ws[8];
    __shared__ float s_max;
    __shared__ float s_sum;
    if (lane == 0) ws[wid] = gd;
    __syncthreads();
    if (tid == 0) {
        float tot = ws[0]+ws[1]+ws[2]+ws[3]+ws[4]+ws[5]+ws[6]+ws[7];
        sh_gate[t] = d_sigmoid(tot);
    }
    __syncthreads();

    /* 2. Softmax over 256 router logits */
    __shared__ float probs[256];
    float l = logits[(size_t)t * 256 + tid];
    float wmax = warp_allreduce_max(l);
    if (lane == 0) ws[wid] = wmax;
    __syncthreads();
    if (tid == 0) {
        float m = ws[0];
        for (int i = 1; i < 8; i++) m = fmaxf(m, ws[i]);
        s_max = m;
    }
    __syncthreads();
    float e = expf(l - s_max);
    float esum = warp_reduce_sum(e);
    if (lane == 0) ws[wid] = esum;
    __syncthreads();
    if (tid == 0) {
        s_sum = ws[0]+ws[1]+ws[2]+ws[3]+ws[4]+ws[5]+ws[6]+ws[7];
    }
    __syncthreads();
    probs[tid] = e / s_sum;
    __syncthreads();

    /* 3. Deterministic top-8 extraction + renormalization (thread 0, 256 elems = <1 us!) */
    if (tid == 0) {
        int   bi[8] = { -1,-1,-1,-1,-1,-1,-1,-1 };
        float bw[8] = { -1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f };
        for (int i = 0; i < 256; i++) {
            float p = probs[i];
            if (p > bw[7]) {
                int pos = 7;
                while (pos > 0 && p > bw[pos - 1]) {
                    bw[pos] = bw[pos - 1];
                    bi[pos] = bi[pos - 1];
                    pos--;
                }
                bw[pos] = p;
                bi[pos] = i;
            }
        }
        float ns = 0.0f;
        for (int k = 0; k < 8; k++) ns += bw[k];
        float inv = (ns > 0.0f) ? (1.0f / ns) : 1.0f;
        for (int k = 0; k < 8; k++) {
            top_idx[t * 8 + k] = bi[k];
            top_w[t * 8 + k]   = bw[k] * inv;
        }
    }
}

/* Shared expert SwiGLU activation: act[t, 512] = SiLU(gu[t, 0..511]) * gu[t, 512..1023] */
__global__ void k_swiglu_512(const float* __restrict__ gu, float* __restrict__ act, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * IIE_MOE_INTER;
    if (idx >= total) return;
    int t = idx / IIE_MOE_INTER;
    int d = idx - t * IIE_MOE_INTER;
    float g = gu[(size_t)t * 1024 + d];
    float u = gu[(size_t)t * 1024 + 512 + d];
    act[idx] = d_silu(g) * u;
}

/* Pure FP32 RHT-2048 kernel (used directly for unit test verification!) */
__global__ void k_rht2048_f32(
    const float* __restrict__ x_in,
    const float* __restrict__ signs,
    float*       __restrict__ x_out
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    __shared__ float smem[2048];

    const float* xt = x_in + (size_t)t * 2048;
    int base = tid * 8;
    float a0 = xt[base+0] * signs[base+0], a1 = xt[base+1] * signs[base+1];
    float a2 = xt[base+2] * signs[base+2], a3 = xt[base+3] * signs[base+3];
    float a4 = xt[base+4] * signs[base+4], a5 = xt[base+5] * signs[base+5];
    float a6 = xt[base+6] * signs[base+6], a7 = xt[base+7] * signs[base+7];
    /* Strides 1, 2, 4 in registers */
    float b0 = a0+a1, b1 = a0-a1, b2 = a2+a3, b3 = a2-a3;
    float b4 = a4+a5, b5 = a4-a5, b6 = a6+a7, b7 = a6-a7;
    float c0 = b0+b2, c1 = b1+b3, c2 = b0-b2, c3 = b1-b3;
    float c4 = b4+b6, c5 = b5+b7, c6 = b4-b6, c7 = b5-b7;
    smem[base+0] = c0+c4; smem[base+1] = c1+c5; smem[base+2] = c2+c6; smem[base+3] = c3+c7;
    smem[base+4] = c0-c4; smem[base+5] = c1-c5; smem[base+6] = c2-c6; smem[base+7] = c3-c7;
    __syncthreads();

    /* Strides 8 .. 1024 in shared memory */
    #pragma unroll
    for (int s = 3; s <= 10; s++) {
        int len  = 1 << s;
        int mask = len - 1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int p  = tid + k * 256;
            int i0 = ((p >> s) << (s + 1)) | (p & mask);
            int i1 = i0 + len;
            float u = smem[i0], v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        __syncthreads();
    }

    const float inv_s = 0.02209708691207961f; /* 1 / sqrt(2048) */
    float* xo = x_out + (size_t)t * 2048;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        xo[base + i] = smem[base + i] * inv_s;
    }
}

/*
 * Fused RHT-2048 + Per-256-Block Symmetric INT8 Even/Odd Quantization!
 *   Grid: T blocks, Block: 256 threads.
 *   Output: qx_eo[T, 512] (int32_t pairs of (ev4, od4)), sx[T, 8] (float scales).
 */
__global__ void k_rht2048_quant_eo(
    const float* __restrict__ x_in,   /* [T, 2048] */
    const float* __restrict__ signs,  /* [2048] */
    int use_rht,
    int*         __restrict__ qx_eo,  /* [T, 512] int32_t */
    float*       __restrict__ sx      /* [T, 8] float */
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    __shared__ float smem[2048];

    const float* xt = x_in + (size_t)t * 2048;
    int base = tid * 8;
    if (use_rht) {
        float a0 = xt[base+0] * signs[base+0], a1 = xt[base+1] * signs[base+1];
        float a2 = xt[base+2] * signs[base+2], a3 = xt[base+3] * signs[base+3];
        float a4 = xt[base+4] * signs[base+4], a5 = xt[base+5] * signs[base+5];
        float a6 = xt[base+6] * signs[base+6], a7 = xt[base+7] * signs[base+7];
        float b0 = a0+a1, b1 = a0-a1, b2 = a2+a3, b3 = a2-a3;
        float b4 = a4+a5, b5 = a4-a5, b6 = a6+a7, b7 = a6-a7;
        float c0 = b0+b2, c1 = b1+b3, c2 = b0-b2, c3 = b1-b3;
        float c4 = b4+b6, c5 = b5+b7, c6 = b4-b6, c7 = b5-b7;
        smem[base+0] = c0+c4; smem[base+1] = c1+c5; smem[base+2] = c2+c6; smem[base+3] = c3+c7;
        smem[base+4] = c0-c4; smem[base+5] = c1-c5; smem[base+6] = c2-c6; smem[base+7] = c3-c7;
        __syncthreads();

        #pragma unroll
        for (int s = 3; s <= 10; s++) {
            int len  = 1 << s;
            int mask = len - 1;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int p  = tid + k * 256;
                int i0 = ((p >> s) << (s + 1)) | (p & mask);
                int i1 = i0 + len;
                float u = smem[i0], v = smem[i1];
                smem[i0] = u + v;
                smem[i1] = u - v;
            }
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) smem[base + i] = xt[base + i];
        __syncthreads();
    }

    const float rht_sc = use_rht ? 0.02209708691207961f : 1.0f;
    int b    = tid >> 5; /* 0..7 (each warp quantizes one 256-elem block!) */
    int lane = tid & 31;
    int k8   = b * 256 + lane * 8;

    float v0 = smem[k8+0] * rht_sc, v1 = smem[k8+1] * rht_sc;
    float v2 = smem[k8+2] * rht_sc, v3 = smem[k8+3] * rht_sc;
    float v4 = smem[k8+4] * rht_sc, v5 = smem[k8+5] * rht_sc;
    float v6 = smem[k8+6] * rht_sc, v7 = smem[k8+7] * rht_sc;

    float mx = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    mx = warp_allreduce_max(mx);

    float sc  = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) sx[t * 8 + b] = sc;

    int q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v0 * inv)));
    int q1 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v1 * inv)));
    int q2 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v2 * inv)));
    int q3 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v3 * inv)));
    int q4 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v4 * inv)));
    int q5 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v5 * inv)));
    int q6 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v6 * inv)));
    int q7 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v7 * inv)));

    int o = t * 512 + b * 64 + lane * 2;
    qx_eo[o + 0] = pack_i8x4(q0, q2, q4, q6);
    qx_eo[o + 1] = pack_i8x4(q1, q3, q5, q7);
}

/* Quantize act[N_pairs, 512] -> per-256-block even/odd INT8:
 *   Grid: N_pairs blocks, Block: 64 threads (2 warps = 2 blocks of 256!). */
__global__ void k_quant_act512_eo(
    const float* __restrict__ act_in, /* [N_pairs, 512] */
    int*         __restrict__ qa_eo,  /* [N_pairs, 128] int32_t */
    float*       __restrict__ sa      /* [N_pairs, 2] */
) {
    int p    = blockIdx.x;
    int tid  = threadIdx.x; /* 0..63 */
    int b    = tid >> 5;    /* 0 or 1 */
    int lane = tid & 31;
    const float* a = act_in + (size_t)p * 512 + b * 256 + lane * 8;

    float v0 = a[0], v1 = a[1], v2 = a[2], v3 = a[3];
    float v4 = a[4], v5 = a[5], v6 = a[6], v7 = a[7];
    float mx = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    mx = warp_allreduce_max(mx);

    float sc  = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) sa[p * 2 + b] = sc;

    int q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v0 * inv)));
    int q1 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v1 * inv)));
    int q2 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v2 * inv)));
    int q3 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v3 * inv)));
    int q4 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v4 * inv)));
    int q5 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v5 * inv)));
    int q6 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v6 * inv)));
    int q7 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v7 * inv)));

    int o = p * 128 + b * 64 + lane * 2;
    qa_eo[o + 0] = pack_i8x4(q0, q2, q4, q6);
    qa_eo[o + 1] = pack_i8x4(q1, q3, q5, q7);
}

/*
 * Fast T=1 Decode SWAR __dp4a() INT4 Gate+Up Kernel (8 routed experts):
 *   Grid: (512 / 8, 8) = (64, 8), Block: 256 threads (8 warps, 1 warp per output row).
 */
__global__ void k_moe_i4_gu_t1(
    const uint4*   __restrict__ qx4,       /* [128] uint4 = 512 int32 = 2048 int8 (even/odd) */
    const float*   __restrict__ sx,        /* [8] */
    const uint8_t* __restrict__ layer_exp, /* [256 * IIE_EXP_RECORD_BYTES] */
    const int*     __restrict__ top_idx,   /* [8] */
    float*         __restrict__ act_out    /* [8, 512] */
) {
    int k_slot = blockIdx.y; /* 0..7 */
    int wid    = threadIdx.x >> 5;
    int lane   = threadIdx.x & 31;
    int row    = blockIdx.x * 8 + wid; /* 0..511 */

    int exp_id = top_idx[k_slot];
    const uint8_t* base = layer_exp + (size_t)exp_id * IIE_EXP_RECORD_BYTES;
    const uint4*  wg = reinterpret_cast<const uint4*>(base + IIE_EXP_W_GU_OFF + (size_t)row * 1024ULL);
    const uint4*  wu = reinterpret_cast<const uint4*>(base + IIE_EXP_W_GU_OFF + (size_t)(row + 512) * 1024ULL);
    const __half* sg = reinterpret_cast<const __half*>(base + IIE_EXP_S_GU_OFF);

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 2; iter++) {
        int idx = iter * 32 + lane; /* 0..63, each uint4 = 32 INT4 weights */
        uint4 pg = wg[idx];
        uint4 pu = wu[idx];
        uint4 xa = qx4[idx * 2];
        uint4 xb = qx4[idx * 2 + 1];

        int ig = 0, iu = 0;
        ig = __dp4a((int)xa.x, unpack_i4_ev(pg.x), ig);
        ig = __dp4a((int)xa.y, unpack_i4_od(pg.x), ig);
        ig = __dp4a((int)xa.z, unpack_i4_ev(pg.y), ig);
        ig = __dp4a((int)xa.w, unpack_i4_od(pg.y), ig);
        ig = __dp4a((int)xb.x, unpack_i4_ev(pg.z), ig);
        ig = __dp4a((int)xb.y, unpack_i4_od(pg.z), ig);
        ig = __dp4a((int)xb.z, unpack_i4_ev(pg.w), ig);
        ig = __dp4a((int)xb.w, unpack_i4_od(pg.w), ig);

        iu = __dp4a((int)xa.x, unpack_i4_ev(pu.x), iu);
        iu = __dp4a((int)xa.y, unpack_i4_od(pu.x), iu);
        iu = __dp4a((int)xa.z, unpack_i4_ev(pu.y), iu);
        iu = __dp4a((int)xa.w, unpack_i4_od(pu.y), iu);
        iu = __dp4a((int)xb.x, unpack_i4_ev(pu.z), iu);
        iu = __dp4a((int)xb.y, unpack_i4_od(pu.z), iu);
        iu = __dp4a((int)xb.z, unpack_i4_ev(pu.w), iu);
        iu = __dp4a((int)xb.w, unpack_i4_od(pu.w), iu);

        float sc = sx[idx >> 3]; /* 256-elem block index in 0..7 */
        ag = fmaf((float)ig, sc, ag);
        au = fmaf((float)iu, sc, au);
    }

    ag = warp_reduce_sum(ag) * __half2float(sg[row]);
    au = warp_reduce_sum(au) * __half2float(sg[row + 512]);
    if (lane == 0) {
        act_out[k_slot * 512 + row] = d_silu(ag) * au;
    }
}

/*
 * Fast T=1 Decode SWAR __dp4a() INT4 Down + Weighted Sum + Shared Expert Add:
 *   Grid: (2048 / 8) = 256 blocks, Block: 256 threads (8 warps, 1 warp per output row).
 */
__global__ void k_moe_i4_dn_t1(
    const uint4*   __restrict__ qa4_all,   /* [8 * 32] uint4 = [8, 128] int32 (even/odd) */
    const float*   __restrict__ sa_all,    /* [8, 2] */
    const uint8_t* __restrict__ layer_exp, /* [256 * IIE_EXP_RECORD_BYTES] */
    const int*     __restrict__ top_idx,   /* [8] */
    const float*   __restrict__ top_w,     /* [8] */
    const float*   __restrict__ sh_out,    /* [2048] FP16 shared expert output */
    const float*   __restrict__ sh_gate,   /* [1] */
    float*         __restrict__ out_2048   /* [2048] */
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid; /* 0..2047 */
    int bh   = lane >> 4; /* 0 for lane 0..15, 1 for lane 16..31 (256-elem block!) */

    float tot = 0.0f;
    for (int k = 0; k < 8; k++) {
        int exp_id = top_idx[k];
        const uint8_t* base = layer_exp + (size_t)exp_id * IIE_EXP_RECORD_BYTES;
        const uint2*  wd = reinterpret_cast<const uint2*>(base + IIE_EXP_W_DN_OFF + (size_t)row * 256ULL);
        const __half* sd = reinterpret_cast<const __half*>(base + IIE_EXP_S_DN_OFF);
        const uint4*  qa = qa4_all + k * 32;

        uint2 pd = wd[lane]; /* 8 bytes = 16 INT4 weights */
        uint4 xa = qa[lane]; /* 16 bytes = 16 INT8 activations (ev0,od0,ev1,od1) */

        int acc = 0;
        acc = __dp4a((int)xa.x, unpack_i4_ev(pd.x), acc);
        acc = __dp4a((int)xa.y, unpack_i4_od(pd.x), acc);
        acc = __dp4a((int)xa.z, unpack_i4_ev(pd.y), acc);
        acc = __dp4a((int)xa.w, unpack_i4_od(pd.y), acc);

        float d = (float)acc * sa_all[k * 2 + bh];
        d = warp_reduce_sum(d) * __half2float(sd[row]);
        tot = fmaf(d, top_w[k], tot);
    }

    if (lane == 0) {
        out_2048[row] = fmaf(sh_gate[0], sh_out[row], tot);
    }
}

/*
 * Grouped-Expert Batched Prefill SWAR __dp4a() INT4 Gate+Up (up to 4 tokens per expert load!):
 *   Grid: (512 / 8, n_tiles), Block: 256 threads.
 */
__global__ void k_moe_i4_gu_batched(
    const uint4*   __restrict__ qx4_all,   /* [T, 128] uint4 */
    const float*   __restrict__ sx_all,    /* [T, 8] */
    const uint8_t* __restrict__ layer_exp, /* [256 * IIE_EXP_RECORD_BYTES] */
    const int*     __restrict__ pair_tok,  /* [T * 8] */
    const int*     __restrict__ tile_start,/* [n_tiles] */
    const int*     __restrict__ tile_cnt,  /* [n_tiles] (1..4) */
    const int*     __restrict__ tile_exp,  /* [n_tiles] */
    float*         __restrict__ act_out    /* [T * 8, 512] */
) {
    int ti   = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;

    int p0 = tile_start[ti];
    int nt = tile_cnt[ti];
    int t0 = pair_tok[p0];
    int t1 = (nt > 1) ? pair_tok[p0 + 1] : t0;
    int t2 = (nt > 2) ? pair_tok[p0 + 2] : t0;
    int t3 = (nt > 3) ? pair_tok[p0 + 3] : t0;

    const uint8_t* base = layer_exp + (size_t)tile_exp[ti] * IIE_EXP_RECORD_BYTES;
    const uint4*  wg = reinterpret_cast<const uint4*>(base + IIE_EXP_W_GU_OFF + (size_t)row * 1024ULL);
    const uint4*  wu = reinterpret_cast<const uint4*>(base + IIE_EXP_W_GU_OFF + (size_t)(row + 512) * 1024ULL);
    const __half* sg = reinterpret_cast<const __half*>(base + IIE_EXP_S_GU_OFF);

    const uint4* q0 = qx4_all + (size_t)t0 * 128;
    const uint4* q1 = qx4_all + (size_t)t1 * 128;
    const uint4* q2 = qx4_all + (size_t)t2 * 128;
    const uint4* q3 = qx4_all + (size_t)t3 * 128;

    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    float ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;

    #pragma unroll
    for (int iter = 0; iter < 2; iter++) {
        int idx = iter * 32 + lane;
        int b   = idx >> 3;
        uint4 pg = wg[idx];
        uint4 pu = wu[idx];
        int g0 = unpack_i4_ev(pg.x), g1 = unpack_i4_od(pg.x), g2 = unpack_i4_ev(pg.y), g3 = unpack_i4_od(pg.y);
        int g4 = unpack_i4_ev(pg.z), g5 = unpack_i4_od(pg.z), g6 = unpack_i4_ev(pg.w), g7 = unpack_i4_od(pg.w);
        int u0 = unpack_i4_ev(pu.x), u1 = unpack_i4_od(pu.x), u2 = unpack_i4_ev(pu.y), u3 = unpack_i4_od(pu.y);
        int u4 = unpack_i4_ev(pu.z), u5 = unpack_i4_od(pu.z), u6 = unpack_i4_ev(pu.w), u7 = unpack_i4_od(pu.w);

        {
            uint4 xa = q0[idx*2], xb = q0[idx*2+1];
            int ig = 0, iu = 0;
            ig = __dp4a((int)xa.x,g0,ig); ig = __dp4a((int)xa.y,g1,ig); ig = __dp4a((int)xa.z,g2,ig); ig = __dp4a((int)xa.w,g3,ig);
            ig = __dp4a((int)xb.x,g4,ig); ig = __dp4a((int)xb.y,g5,ig); ig = __dp4a((int)xb.z,g6,ig); ig = __dp4a((int)xb.w,g7,ig);
            iu = __dp4a((int)xa.x,u0,iu); iu = __dp4a((int)xa.y,u1,iu); iu = __dp4a((int)xa.z,u2,iu); iu = __dp4a((int)xa.w,u3,iu);
            iu = __dp4a((int)xb.x,u4,iu); iu = __dp4a((int)xb.y,u5,iu); iu = __dp4a((int)xb.z,u6,iu); iu = __dp4a((int)xb.w,u7,iu);
            float sc = sx_all[t0 * 8 + b];
            ag0 = fmaf((float)ig, sc, ag0); au0 = fmaf((float)iu, sc, au0);
        }
        if (nt > 1) {
            uint4 xa = q1[idx*2], xb = q1[idx*2+1];
            int ig = 0, iu = 0;
            ig = __dp4a((int)xa.x,g0,ig); ig = __dp4a((int)xa.y,g1,ig); ig = __dp4a((int)xa.z,g2,ig); ig = __dp4a((int)xa.w,g3,ig);
            ig = __dp4a((int)xb.x,g4,ig); ig = __dp4a((int)xb.y,g5,ig); ig = __dp4a((int)xb.z,g6,ig); ig = __dp4a((int)xb.w,g7,ig);
            iu = __dp4a((int)xa.x,u0,iu); iu = __dp4a((int)xa.y,u1,iu); iu = __dp4a((int)xa.z,u2,iu); iu = __dp4a((int)xa.w,u3,iu);
            iu = __dp4a((int)xb.x,u4,iu); iu = __dp4a((int)xb.y,u5,iu); iu = __dp4a((int)xb.z,u6,iu); iu = __dp4a((int)xb.w,u7,iu);
            float sc = sx_all[t1 * 8 + b];
            ag1 = fmaf((float)ig, sc, ag1); au1 = fmaf((float)iu, sc, au1);
        }
        if (nt > 2) {
            uint4 xa = q2[idx*2], xb = q2[idx*2+1];
            int ig = 0, iu = 0;
            ig = __dp4a((int)xa.x,g0,ig); ig = __dp4a((int)xa.y,g1,ig); ig = __dp4a((int)xa.z,g2,ig); ig = __dp4a((int)xa.w,g3,ig);
            ig = __dp4a((int)xb.x,g4,ig); ig = __dp4a((int)xb.y,g5,ig); ig = __dp4a((int)xb.z,g6,ig); ig = __dp4a((int)xb.w,g7,ig);
            iu = __dp4a((int)xa.x,u0,iu); iu = __dp4a((int)xa.y,u1,iu); iu = __dp4a((int)xa.z,u2,iu); iu = __dp4a((int)xa.w,u3,iu);
            iu = __dp4a((int)xb.x,u4,iu); iu = __dp4a((int)xb.y,u5,iu); iu = __dp4a((int)xb.z,u6,iu); iu = __dp4a((int)xb.w,u7,iu);
            float sc = sx_all[t2 * 8 + b];
            ag2 = fmaf((float)ig, sc, ag2); au2 = fmaf((float)iu, sc, au2);
        }
        if (nt > 3) {
            uint4 xa = q3[idx*2], xb = q3[idx*2+1];
            int ig = 0, iu = 0;
            ig = __dp4a((int)xa.x,g0,ig); ig = __dp4a((int)xa.y,g1,ig); ig = __dp4a((int)xa.z,g2,ig); ig = __dp4a((int)xa.w,g3,ig);
            ig = __dp4a((int)xb.x,g4,ig); ig = __dp4a((int)xb.y,g5,ig); ig = __dp4a((int)xb.z,g6,ig); ig = __dp4a((int)xb.w,g7,ig);
            iu = __dp4a((int)xa.x,u0,iu); iu = __dp4a((int)xa.y,u1,iu); iu = __dp4a((int)xa.z,u2,iu); iu = __dp4a((int)xa.w,u3,iu);
            iu = __dp4a((int)xb.x,u4,iu); iu = __dp4a((int)xb.y,u5,iu); iu = __dp4a((int)xb.z,u6,iu); iu = __dp4a((int)xb.w,u7,iu);
            float sc = sx_all[t3 * 8 + b];
            ag3 = fmaf((float)ig, sc, ag3); au3 = fmaf((float)iu, sc, au3);
        }
    }

    float sgr = __half2float(sg[row]);
    float sur = __half2float(sg[row + 512]);
    ag0 = warp_reduce_sum(ag0) * sgr; au0 = warp_reduce_sum(au0) * sur;
    if (lane == 0) act_out[(size_t)(p0 + 0) * 512 + row] = d_silu(ag0) * au0;
    if (nt > 1) {
        ag1 = warp_reduce_sum(ag1) * sgr; au1 = warp_reduce_sum(au1) * sur;
        if (lane == 0) act_out[(size_t)(p0 + 1) * 512 + row] = d_silu(ag1) * au1;
    }
    if (nt > 2) {
        ag2 = warp_reduce_sum(ag2) * sgr; au2 = warp_reduce_sum(au2) * sur;
        if (lane == 0) act_out[(size_t)(p0 + 2) * 512 + row] = d_silu(ag2) * au2;
    }
    if (nt > 3) {
        ag3 = warp_reduce_sum(ag3) * sgr; au3 = warp_reduce_sum(au3) * sur;
        if (lane == 0) act_out[(size_t)(p0 + 3) * 512 + row] = d_silu(ag3) * au3;
    }
}

/* Grouped-Expert Batched Prefill SWAR __dp4a() INT4 Down */
__global__ void k_moe_i4_dn_batched(
    const uint4*   __restrict__ qa4_all,   /* [T*8, 32] uint4 */
    const float*   __restrict__ sa_all,    /* [T*8, 2] */
    const uint8_t* __restrict__ layer_exp, /* [256 * IIE_EXP_RECORD_BYTES] */
    const int*     __restrict__ tile_start,
    const int*     __restrict__ tile_cnt,
    const int*     __restrict__ tile_exp,
    const float*   __restrict__ pair_w,    /* [T*8] */
    float*         __restrict__ pair_out   /* [T*8, 2048] */
) {
    int ti   = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;
    int bh   = lane >> 4;

    int p0 = tile_start[ti];
    int nt = tile_cnt[ti];
    const uint8_t* base = layer_exp + (size_t)tile_exp[ti] * IIE_EXP_RECORD_BYTES;
    const uint2*  wd = reinterpret_cast<const uint2*>(base + IIE_EXP_W_DN_OFF + (size_t)row * 256ULL);
    const __half* sd = reinterpret_cast<const __half*>(base + IIE_EXP_S_DN_OFF);

    uint2 pd = wd[lane];
    int w0 = unpack_i4_ev(pd.x), w1 = unpack_i4_od(pd.x);
    int w2 = unpack_i4_ev(pd.y), w3 = unpack_i4_od(pd.y);
    float sdr = __half2float(sd[row]);

    for (int k = 0; k < nt; k++) {
        int p = p0 + k;
        uint4 xa = qa4_all[(size_t)p * 32 + lane];
        int acc = 0;
        acc = __dp4a((int)xa.x, w0, acc);
        acc = __dp4a((int)xa.y, w1, acc);
        acc = __dp4a((int)xa.z, w2, acc);
        acc = __dp4a((int)xa.w, w3, acc);
        float d = (float)acc * sa_all[p * 2 + bh];
        d = warp_reduce_sum(d) * sdr * pair_w[p];
        if (lane == 0) pair_out[(size_t)p * 2048 + row] = d;
    }
}

__global__ void k_moe_gather_8_plus_shared(
    const float* __restrict__ pair_out, /* [T*8, 2048] */
    const int*   __restrict__ tok_pairs,/* [T, 8] */
    const float* __restrict__ sh_out,   /* [T, 2048] */
    const float* __restrict__ sh_gate,  /* [T] */
    float*       __restrict__ out_all,  /* [T, 2048] */
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * IIE_HIDDEN_SIZE;
    if (idx >= total) return;
    int t = idx / IIE_HIDDEN_SIZE;
    int d = idx - t * IIE_HIDDEN_SIZE;
    const int* tp = tok_pairs + t * 8;
    float s = sh_gate[t] * sh_out[idx];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        s += pair_out[(size_t)tp[k] * IIE_HIDDEN_SIZE + d];
    }
    out_all[idx] = s;
}

/* ============================================================================
 * Host Context & Memory Management
 * ============================================================================ */
struct IieCudaCtx {
    int            device_id;
    int            max_ctx;
    int            max_batch;
    uint32_t       hdr_flags;
    float          rms_eps;
    float          rope_theta;
    float          rope_mscale2;
    int            gdn_tiled_hk; /* 0 = HF/vLLM (hv >> 1), 1 = GGUF (hv & 15) */

    cublasHandle_t cublas;
    cudaStream_t   stream;

    /* Precomputed tables */
    float*         d_rht_signs_2048; /* [2048] */
    float*         d_rope_cos;       /* [max_ctx, 32] */
    float*         d_rope_sin;       /* [max_ctx, 32] */

    /* Persistent per-layer states */
    float*         dn_conv_state[IIE_NUM_LAYERS]; /* [3, 8192] */
    float*         dn_ssm_state[IIE_NUM_LAYERS];  /* [32, 128, 128] */
    __half*        qsa_k_cache[IIE_NUM_LAYERS];   /* [max_ctx, 2, 256] */
    __half*        qsa_v_cache[IIE_NUM_LAYERS];   /* [max_ctx, 2, 256] */
    float*         qsa_idx_tail[IIE_NUM_LAYERS];  /* [4, 128] */
    int*           qsa_idx_tpos[IIE_NUM_LAYERS];  /* [1] */
    __half*        qsa_idx_grps[IIE_NUM_LAYERS];  /* [max_ctx/4 + 4, 128] */

    /* PLE dilated conv state */
    float*         ple_conv_state;   /* [9, 8192] */
    int            ple_conv_pos;
    int            ple_tokens_seen;

    /* Scratch buffers (unified memory for seamless host/GPU access) */
    float*         h_buf;            /* [max_batch, 8192] */
    float*         h_norm_buf;       /* [max_batch, 8192] */
    float*         hc_mid_buf;       /* [max_batch, 256] */
    float*         hc_up_buf;        /* [max_batch, 8192] */
    float*         hc_inject_buf;    /* [max_batch, 4] */
    float*         x_sub_buf;        /* [max_batch, 2048] */
    float*         sub_out_buf;      /* [max_batch, 2048] */
    float*         final_hidden_buf; /* [max_batch, 2048] */
    __half*        x_f16_scratch;    /* [max_batch, 12288] */

    /* PLE scratch */
    float*         ple_emb_buf;      /* [max_batch, 2048] */
    float*         ple_kv_buf;       /* [max_batch, 10240] */
    float*         ple_kn_buf;       /* [max_batch, 8192] */
    float*         ple_qn_buf;       /* [max_batch, 8192] */
    float*         ple_gv_buf;       /* [max_batch, 8192] */
    float*         ple_gvn_buf;      /* [max_batch, 8192] */

    /* DeltaNet scratch */
    float*         dn_in_buf;        /* [max_batch, 12288] */
    float*         dn_qkv_buf;       /* [max_batch, 8192] */
    float*         dn_core_buf;      /* [max_batch, 4096] */
    float*         dn_a_buf;         /* [max_batch, 32] */
    float*         dn_b_buf;         /* [max_batch, 32] */

    /* QSA scratch */
    float*         qsa_in_buf;       /* [max_batch, 9856] */
    float*         qsa_q_buf;        /* [max_batch, 4096] */
    float*         qsa_gate_buf;     /* [max_batch, 4096] */
    float*         qsa_idx_q_buf;    /* [max_batch, 512] */
    float*         qsa_out_buf;      /* [max_batch, 4096] */
    float*         qsa_idx_scores;   /* [max_ctx/4 + 4] */
    int*           qsa_sel_idx;      /* [max_batch, IIE_QSA_IDX_BUDGET + 8] */
    int*           qsa_sel_cnt;      /* [max_batch] */

    /* MoE scratch */
    float*         moe_logits_buf;   /* [max_batch, 256] */
    int*           moe_top_idx;      /* [max_batch, 8] */
    float*         moe_top_w;        /* [max_batch, 8] */
    float*         moe_sh_gate;      /* [max_batch] */
    float*         moe_sh_gu;        /* [max_batch, 1024] */
    float*         moe_sh_act;       /* [max_batch, 512] */
    float*         moe_sh_out;       /* [max_batch, 2048] */
    int*           moe_qx_eo;        /* [max_batch, 512] */
    float*         moe_sx;           /* [max_batch, 8] */
    float*         moe_act;          /* [max_batch * 8, 512] */
    int*           moe_qa_eo;        /* [max_batch * 8, 128] */
    float*         moe_sa;           /* [max_batch * 8, 2] */
    float*         moe_pair_out;     /* [max_batch * 8, 2048] */
    /* Batched MoE bucket metadata (unified memory) */
    int*           moe_pair_tok;     /* [max_batch * 8] */
    float*         moe_pair_w;       /* [max_batch * 8] */
    int*           moe_tok_pairs;    /* [max_batch * 8] */
    int*           moe_tile_start;   /* [max_batch * 8] */
    int*           moe_tile_cnt;     /* [max_batch * 8] */
    int*           moe_tile_exp;     /* [max_batch * 8] */

    /* LM head logits */
    float*         logits_buf;       /* [IIE_VOCAB_SIZE] */
};

void* iie_cuda_alloc_unified(size_t bytes, int device_id) {
    if (bytes == 0) return NULL;
    void* ptr = NULL;
    cudaError_t err = cudaMallocManaged(&ptr, bytes, cudaMemAttachGlobal);
    if (err != cudaSuccess) {
        fprintf(stderr, "[iie-cuda] cudaMallocManaged(%.2f MiB) failed: %s\n",
                bytes / (1024.0 * 1024.0), cudaGetErrorString(err));
        return NULL;
    }
    struct cudaMemLocation loc;
    loc.type = cudaMemLocationTypeDevice;
    loc.id   = device_id;
    cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, loc);
    return ptr;
}

void iie_cuda_free_unified(void* ptr) {
    if (ptr) cudaFree(ptr);
}

bool iie_cuda_get_device_info(int device_id, char* out_name, size_t cap, int* out_sm_count, size_t* out_total_mem) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return false;
    if (out_name && cap > 0) snprintf(out_name, cap, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    if (out_sm_count) *out_sm_count = prop.multiProcessorCount;
    if (out_total_mem) *out_total_mem = prop.totalGlobalMem;
    return true;
}

static uint64_t splitmix64_next(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_rope_tables(IieCudaCtx* ctx) {
    int max_pos = ctx->max_ctx + 64;
    ctx->d_rope_cos = (float*)iie_cuda_alloc_unified((size_t)max_pos * 32 * sizeof(float), ctx->device_id);
    ctx->d_rope_sin = (float*)iie_cuda_alloc_unified((size_t)max_pos * 32 * sizeof(float), ctx->device_id);
    ctx->rope_mscale2 = 1.0f;

    double inv_freq[32];
    for (int i = 0; i < 32; i++) {
        inv_freq[i] = 1.0 / pow((double)ctx->rope_theta, (double)(2 * i) / 64.0);
    }

    /* Automatic YaRN NTK-by-parts scaling beyond native 262,144 ctx */
    const double orig_ctx = 262144.0;
    if ((double)max_pos > orig_ctx) {
        double factor = (double)max_pos / orig_ctx;
        const double beta_fast = 32.0, beta_slow = 1.0;
        const double two_pi = 6.28318530717958647692;
        double low  = floor((64.0 * log(orig_ctx / (two_pi * beta_fast))) / (2.0 * log((double)ctx->rope_theta)));
        double high = ceil((64.0 * log(orig_ctx / (two_pi * beta_slow))) / (2.0 * log((double)ctx->rope_theta)));
        if (low < 0.0) low = 0.0;
        if (high > 31.0) high = 31.0;
        double span = (high - low > 1e-3) ? (high - low) : 1e-3;
        for (int i = 0; i < 32; i++) {
            double ramp = ((double)i - low) / span;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            double gamma = 1.0 - ramp;
            inv_freq[i] = inv_freq[i] * ((1.0 - gamma) / factor + gamma);
        }
        double mscale = 0.1 * log(factor) + 1.0;
        ctx->rope_mscale2 = (float)(mscale * mscale);
    }

    for (int p = 0; p < max_pos; p++) {
        size_t base = (size_t)p * 32;
        for (int i = 0; i < 32; i++) {
            double ang = (double)p * inv_freq[i];
            ctx->d_rope_cos[base + i] = (float)cos(ang);
            ctx->d_rope_sin[base + i] = (float)sin(ang);
        }
    }
}

IieCudaCtx* iie_cuda_create(int device_id, int max_ctx, int max_batch, uint64_t rht_seed,
                            float rope_theta, float rms_eps, uint32_t hdr_flags) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        fprintf(stderr, "[iie-cuda] cudaSetDevice(%d) failed\n", device_id);
        return NULL;
    }

    IieCudaCtx* ctx = (IieCudaCtx*)calloc(1, sizeof(IieCudaCtx));
    if (!ctx) return NULL;
    ctx->device_id  = device_id;
    ctx->max_ctx    = (max_ctx > 0) ? max_ctx : 8192;
    ctx->max_batch  = (max_batch > 0) ? max_batch : 256;
    ctx->hdr_flags  = hdr_flags;
    ctx->rms_eps    = (rms_eps > 0.0f) ? rms_eps : 1e-6f;
    ctx->rope_theta = (rope_theta > 0.0f) ? rope_theta : 10000000.0f;

    const char* tiled_env = getenv("IIE_GDN_TILED_HK");
    ctx->gdn_tiled_hk = (tiled_env && strcmp(tiled_env, "1") == 0) ? 1 : 0;

    CUDA_CHECK(cudaStreamCreate(&ctx->stream));
    CUBLAS_CHECK(cublasCreate(&ctx->cublas));
    CUBLAS_CHECK(cublasSetStream(ctx->cublas, ctx->stream));
    CUBLAS_CHECK(cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH));

    /* RHT-2048 deterministic sign vector */
    ctx->d_rht_signs_2048 = (float*)iie_cuda_alloc_unified(2048 * sizeof(float), device_id);
    uint64_t s = rht_seed ? rht_seed : 0x5157454E34524854ULL;
    for (int i = 0; i < 2048; i++) {
        ctx->d_rht_signs_2048[i] = (splitmix64_next(&s) & 1) ? 1.0f : -1.0f;
    }

    init_rope_tables(ctx);

    /* Allocate persistent states for 30 DeltaNet + 10 QSA layers */
    for (int l = 0; l < IIE_NUM_LAYERS; l++) {
        if ((l % 4) != 3) {
            ctx->dn_conv_state[l] = (float*)iie_cuda_alloc_unified(3ULL * IIE_DN_QKV_DIM * sizeof(float), device_id);
            ctx->dn_ssm_state[l]  = (float*)iie_cuda_alloc_unified((size_t)IIE_DN_V_HEADS * 128 * 128 * sizeof(float), device_id);
        } else {
            ctx->qsa_k_cache[l]  = (__half*)iie_cuda_alloc_unified((size_t)ctx->max_ctx * IIE_QSA_KV_DIM * sizeof(__half), device_id);
            ctx->qsa_v_cache[l]  = (__half*)iie_cuda_alloc_unified((size_t)ctx->max_ctx * IIE_QSA_KV_DIM * sizeof(__half), device_id);
            ctx->qsa_idx_tail[l] = (float*)iie_cuda_alloc_unified(4ULL * 128 * sizeof(float), device_id);
            ctx->qsa_idx_tpos[l] = (int*)iie_cuda_alloc_unified(sizeof(int), device_id);
            ctx->qsa_idx_grps[l] = (__half*)iie_cuda_alloc_unified((size_t)(ctx->max_ctx / 4 + 4) * 128 * sizeof(__half), device_id);
        }
    }
    ctx->ple_conv_state = (float*)iie_cuda_alloc_unified((size_t)IIE_PLE_CONV_STATE_LEN * IIE_HC_HIDDEN * sizeof(float), device_id);

    /* Allocate scratch buffers */
    size_t B = (size_t)ctx->max_batch;
    #define UALLOC(T, cnt) ((T*)iie_cuda_alloc_unified((size_t)(cnt) * sizeof(T), device_id))
    ctx->h_buf            = UALLOC(float,  B * IIE_HC_HIDDEN);
    ctx->h_norm_buf       = UALLOC(float,  B * IIE_HC_HIDDEN);
    ctx->hc_mid_buf       = UALLOC(float,  B * IIE_HC_LOWRANK);
    ctx->hc_up_buf        = UALLOC(float,  B * IIE_HC_HIDDEN);
    ctx->hc_inject_buf    = UALLOC(float,  B * 4);
    ctx->x_sub_buf        = UALLOC(float,  B * IIE_HIDDEN_SIZE);
    ctx->sub_out_buf      = UALLOC(float,  B * IIE_HIDDEN_SIZE);
    ctx->final_hidden_buf = UALLOC(float,  B * IIE_HIDDEN_SIZE);
    ctx->x_f16_scratch    = UALLOC(__half, B * IIE_DN_IN_DIM);

    ctx->ple_emb_buf      = UALLOC(float,  B * IIE_PLE_EMBED_DIM);
    ctx->ple_kv_buf       = UALLOC(float,  B * 10240);
    ctx->ple_kn_buf       = UALLOC(float,  B * IIE_HC_HIDDEN);
    ctx->ple_qn_buf       = UALLOC(float,  B * IIE_HC_HIDDEN);
    ctx->ple_gv_buf       = UALLOC(float,  B * IIE_HC_HIDDEN);
    ctx->ple_gvn_buf      = UALLOC(float,  B * IIE_HC_HIDDEN);

    ctx->dn_in_buf        = UALLOC(float,  B * IIE_DN_IN_DIM);
    ctx->dn_qkv_buf       = UALLOC(float,  B * IIE_DN_QKV_DIM);
    ctx->dn_core_buf      = UALLOC(float,  B * IIE_DN_V_DIM);
    ctx->dn_a_buf         = UALLOC(float,  B * 32);
    ctx->dn_b_buf         = UALLOC(float,  B * 32);

    ctx->qsa_in_buf       = UALLOC(float,  B * IIE_QSA_IN_DIM);
    ctx->qsa_q_buf        = UALLOC(float,  B * IIE_QSA_Q_DIM);
    ctx->qsa_gate_buf     = UALLOC(float,  B * IIE_QSA_Q_DIM);
    ctx->qsa_idx_q_buf    = UALLOC(float,  B * 512);
    ctx->qsa_out_buf      = UALLOC(float,  B * IIE_QSA_Q_DIM);
    ctx->qsa_idx_scores   = UALLOC(float,  (size_t)(ctx->max_ctx / 4 + 4));
    ctx->qsa_sel_idx      = UALLOC(int,    B * (IIE_QSA_IDX_BUDGET + 8));
    ctx->qsa_sel_cnt      = UALLOC(int,    B);

    ctx->moe_logits_buf   = UALLOC(float,  B * IIE_NUM_EXPERTS);
    ctx->moe_top_idx      = UALLOC(int,    B * IIE_TOP_K);
    ctx->moe_top_w        = UALLOC(float,  B * IIE_TOP_K);
    ctx->moe_sh_gate      = UALLOC(float,  B);
    ctx->moe_sh_gu        = UALLOC(float,  B * 1024);
    ctx->moe_sh_act       = UALLOC(float,  B * IIE_MOE_INTER);
    ctx->moe_sh_out       = UALLOC(float,  B * IIE_HIDDEN_SIZE);
    ctx->moe_qx_eo        = UALLOC(int,    B * 512);
    ctx->moe_sx           = UALLOC(float,  B * 8);
    ctx->moe_act          = UALLOC(float,  B * IIE_TOP_K * IIE_MOE_INTER);
    ctx->moe_qa_eo        = UALLOC(int,    B * IIE_TOP_K * 128);
    ctx->moe_sa           = UALLOC(float,  B * IIE_TOP_K * 2);
    ctx->moe_pair_out     = UALLOC(float,  B * IIE_TOP_K * IIE_HIDDEN_SIZE);
    ctx->moe_pair_tok     = UALLOC(int,    B * IIE_TOP_K);
    ctx->moe_pair_w       = UALLOC(float,  B * IIE_TOP_K);
    ctx->moe_tok_pairs    = UALLOC(int,    B * IIE_TOP_K);
    ctx->moe_tile_start   = UALLOC(int,    B * IIE_TOP_K);
    ctx->moe_tile_cnt     = UALLOC(int,    B * IIE_TOP_K);
    ctx->moe_tile_exp     = UALLOC(int,    B * IIE_TOP_K);

    ctx->logits_buf       = UALLOC(float,  IIE_VOCAB_SIZE);
    #undef UALLOC

    iie_cuda_reset_state(ctx);
    return ctx;
}

void iie_cuda_destroy(IieCudaCtx* ctx) {
    if (!ctx) return;
    cudaStreamSynchronize(ctx->stream);
    for (int l = 0; l < IIE_NUM_LAYERS; l++) {
        iie_cuda_free_unified(ctx->dn_conv_state[l]);
        iie_cuda_free_unified(ctx->dn_ssm_state[l]);
        iie_cuda_free_unified(ctx->qsa_k_cache[l]);
        iie_cuda_free_unified(ctx->qsa_v_cache[l]);
        iie_cuda_free_unified(ctx->qsa_idx_tail[l]);
        iie_cuda_free_unified(ctx->qsa_idx_tpos[l]);
        iie_cuda_free_unified(ctx->qsa_idx_grps[l]);
    }
    iie_cuda_free_unified(ctx->ple_conv_state);
    iie_cuda_free_unified(ctx->d_rht_signs_2048);
    iie_cuda_free_unified(ctx->d_rope_cos);
    iie_cuda_free_unified(ctx->d_rope_sin);

    iie_cuda_free_unified(ctx->h_buf);
    iie_cuda_free_unified(ctx->h_norm_buf);
    iie_cuda_free_unified(ctx->hc_mid_buf);
    iie_cuda_free_unified(ctx->hc_up_buf);
    iie_cuda_free_unified(ctx->hc_inject_buf);
    iie_cuda_free_unified(ctx->x_sub_buf);
    iie_cuda_free_unified(ctx->sub_out_buf);
    iie_cuda_free_unified(ctx->final_hidden_buf);
    iie_cuda_free_unified(ctx->x_f16_scratch);
    iie_cuda_free_unified(ctx->ple_emb_buf);
    iie_cuda_free_unified(ctx->ple_kv_buf);
    iie_cuda_free_unified(ctx->ple_kn_buf);
    iie_cuda_free_unified(ctx->ple_qn_buf);
    iie_cuda_free_unified(ctx->ple_gv_buf);
    iie_cuda_free_unified(ctx->ple_gvn_buf);
    iie_cuda_free_unified(ctx->dn_in_buf);
    iie_cuda_free_unified(ctx->dn_qkv_buf);
    iie_cuda_free_unified(ctx->dn_core_buf);
    iie_cuda_free_unified(ctx->dn_a_buf);
    iie_cuda_free_unified(ctx->dn_b_buf);
    iie_cuda_free_unified(ctx->qsa_in_buf);
    iie_cuda_free_unified(ctx->qsa_q_buf);
    iie_cuda_free_unified(ctx->qsa_gate_buf);
    iie_cuda_free_unified(ctx->qsa_idx_q_buf);
    iie_cuda_free_unified(ctx->qsa_out_buf);
    iie_cuda_free_unified(ctx->qsa_idx_scores);
    iie_cuda_free_unified(ctx->qsa_sel_idx);
    iie_cuda_free_unified(ctx->qsa_sel_cnt);
    iie_cuda_free_unified(ctx->moe_logits_buf);
    iie_cuda_free_unified(ctx->moe_top_idx);
    iie_cuda_free_unified(ctx->moe_top_w);
    iie_cuda_free_unified(ctx->moe_sh_gate);
    iie_cuda_free_unified(ctx->moe_sh_gu);
    iie_cuda_free_unified(ctx->moe_sh_act);
    iie_cuda_free_unified(ctx->moe_sh_out);
    iie_cuda_free_unified(ctx->moe_qx_eo);
    iie_cuda_free_unified(ctx->moe_sx);
    iie_cuda_free_unified(ctx->moe_act);
    iie_cuda_free_unified(ctx->moe_qa_eo);
    iie_cuda_free_unified(ctx->moe_sa);
    iie_cuda_free_unified(ctx->moe_pair_out);
    iie_cuda_free_unified(ctx->moe_pair_tok);
    iie_cuda_free_unified(ctx->moe_pair_w);
    iie_cuda_free_unified(ctx->moe_tok_pairs);
    iie_cuda_free_unified(ctx->moe_tile_start);
    iie_cuda_free_unified(ctx->moe_tile_cnt);
    iie_cuda_free_unified(ctx->moe_tile_exp);
    iie_cuda_free_unified(ctx->logits_buf);

    cublasDestroy(ctx->cublas);
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}

void iie_cuda_reset_state(IieCudaCtx* ctx) {
    if (!ctx) return;
    for (int l = 0; l < IIE_NUM_LAYERS; l++) {
        if (ctx->dn_conv_state[l]) cudaMemsetAsync(ctx->dn_conv_state[l], 0, 3ULL * IIE_DN_QKV_DIM * sizeof(float), ctx->stream);
        if (ctx->dn_ssm_state[l])  cudaMemsetAsync(ctx->dn_ssm_state[l],  0, (size_t)IIE_DN_V_HEADS * 128 * 128 * sizeof(float), ctx->stream);
        if (ctx->qsa_idx_tail[l])  cudaMemsetAsync(ctx->qsa_idx_tail[l],  0, 4ULL * 128 * sizeof(float), ctx->stream);
        if (ctx->qsa_idx_tpos[l])  cudaMemsetAsync(ctx->qsa_idx_tpos[l],  0, sizeof(int), ctx->stream);
    }
    if (ctx->ple_conv_state) {
        cudaMemsetAsync(ctx->ple_conv_state, 0, (size_t)IIE_PLE_CONV_STATE_LEN * IIE_HC_HIDDEN * sizeof(float), ctx->stream);
    }
    ctx->ple_conv_pos    = 0;
    ctx->ple_tokens_seen = 0;
    cudaStreamSynchronize(ctx->stream);
}

void iie_cuda_sync(IieCudaCtx* ctx) {
    if (ctx) CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
}

void iie_cuda_set_gdn_tiled_hk(IieCudaCtx* ctx, int tiled_hk) {
    if (ctx) ctx->gdn_tiled_hk = tiled_hk ? 1 : 0;
}

float* iie_cuda_h_buf(IieCudaCtx* ctx)            { return ctx->h_buf; }
float* iie_cuda_final_hidden_buf(IieCudaCtx* ctx) { return ctx->final_hidden_buf; }
float* iie_cuda_ple_emb_buf(IieCudaCtx* ctx)      { return ctx->ple_emb_buf; }
float* iie_cuda_logits_buf(IieCudaCtx* ctx)       { return ctx->logits_buf; }
int    iie_cuda_max_batch(const IieCudaCtx* ctx)  { return ctx->max_batch; }

/* ============================================================================
 * Host Dispatch Functions
 * ============================================================================ */
void iie_cuda_linear_f16w(IieCudaCtx* ctx, const float* x_f32, const uint16_t* w_f16, float* out_f32, int T, int M, int K) {
    const __half* wh = reinterpret_cast<const __half*>(w_f16);
    if (T == 1) {
        int blocks = (M + 7) / 8;
        k_gemv_f16w<<<blocks, 256, 0, ctx->stream>>>(x_f32, wh, out_f32, M, K);
    } else {
        size_t n = (size_t)T * (size_t)K;
        int blocks = (int)((n + 255) / 256);
        k_f32_to_f16<<<blocks, 256, 0, ctx->stream>>>(x_f32, ctx->x_f16_scratch, n);
        float alpha = 1.0f, beta = 0.0f;
        /* Row-major Y[T, M] = X[T, K] @ W[M, K]^T <=> Col-major Y^T[M, T] = W_col^T[M, K] @ X_col[K, T] */
        CUBLAS_CHECK(cublasGemmEx(
            ctx->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            M, T, K,
            &alpha,
            wh, CUDA_R_16F, K,
            ctx->x_f16_scratch, CUDA_R_16F, K,
            &beta,
            out_f32, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }
}

void iie_cuda_rht2048_f32(IieCudaCtx* ctx, const float* in_f32, float* out_f32, int T) {
    k_rht2048_f32<<<T, 256, 0, ctx->stream>>>(in_f32, ctx->d_rht_signs_2048, out_f32);
}

void iie_cuda_init_streams_from_f16(IieCudaCtx* ctx, const uint16_t* emb_f16, int T) {
    int total = T * IIE_HIDDEN_SIZE;
    k_init_streams_f16<<<(total + 255) / 256, 256, 0, ctx->stream>>>(
        reinterpret_cast<const __half*>(emb_f16), ctx->h_buf, T);
}

void iie_cuda_init_streams_from_f32(IieCudaCtx* ctx, const float* emb_f32, int T) {
    int total = T * IIE_HIDDEN_SIZE;
    k_init_streams_f32<<<(total + 255) / 256, 256, 0, ctx->stream>>>(emb_f32, ctx->h_buf, T);
}

void iie_cuda_capture_h(IieCudaCtx* ctx, int T, int dst_fp16, void* dst) {
    size_t n = (size_t)T * IIE_HC_HIDDEN;
    if (!dst_fp16) {
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        memcpy(dst, ctx->h_buf, n * sizeof(float));
    } else {
        /* Convert into x_f16_scratch (if fits) or direct on host after sync */
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        uint16_t* out = (uint16_t*)dst;
        const float* src = ctx->h_buf;
        for (size_t i = 0; i < n; i++) {
            __half h = __float2half_rn(src[i]);
            memcpy(&out[i], &h, sizeof(uint16_t));
        }
    }
}

void iie_cuda_hc_forward_raw(
    IieCudaCtx*     ctx,
    const float*    h_in,
    const float*    hc_norm_w,
    const uint16_t* w_down_f16,
    const uint16_t* w_up_f16,
    const float*    w_inject_f32,
    int             T,
    float*          out_mixed,
    float*          out_inject
) {
    int plus1 = !(ctx->hdr_flags & IIE_FLAG_NORM_PLUS1);
    dim3 g_norm(IIE_HC_COUNT, T);
    k_group_rmsnorm<<<g_norm, 256, 0, ctx->stream>>>(
        h_in, hc_norm_w, ctx->h_norm_buf, IIE_HC_COUNT, IIE_HIDDEN_SIZE, IIE_HC_HIDDEN, ctx->rms_eps, plus1, 0);

    if (w_inject_f32 && out_inject) {
        dim3 g_inj(4, T);
        k_hc_inject_weights<<<g_inj, 256, 0, ctx->stream>>>(ctx->h_norm_buf, w_inject_f32, out_inject, T);
    }

    iie_cuda_linear_f16w(ctx, ctx->h_norm_buf, w_down_f16, ctx->hc_mid_buf, T, IIE_HC_LOWRANK, IIE_HC_HIDDEN);
    int n_mid = T * IIE_HC_LOWRANK;
    k_hc_scale_silu<<<(n_mid + 255) / 256, 256, 0, ctx->stream>>>(ctx->hc_mid_buf, n_mid);

    iie_cuda_linear_f16w(ctx, ctx->hc_mid_buf, w_up_f16, ctx->hc_up_buf, T, IIE_HC_HIDDEN, IIE_HC_LOWRANK);
    int n_out = T * IIE_HIDDEN_SIZE;
    k_hc_sigmoid_mix<<<(n_out + 255) / 256, 256, 0, ctx->stream>>>(ctx->hc_up_buf, ctx->h_norm_buf, out_mixed, T);
}

void iie_cuda_hc_inject_raw(IieCudaCtx* ctx, float* h_io, const float* delta, const float* inject, int T) {
    int total = T * IIE_HIDDEN_SIZE;
    k_hc_inject_add<<<(total + 255) / 256, 256, 0, ctx->stream>>>(h_io, delta, inject, T);
}

void iie_cuda_ple_forward(
    IieCudaCtx*            ctx,
    const uint8_t*         dense_arena,
    const IiePleDenseDesc* ple_desc,
    int                    T
) {
    int plus1 = !(ctx->hdr_flags & IIE_FLAG_NORM_PLUS1);
    const uint16_t* w_kv      = (const uint16_t*)(dense_arena + ple_desc->w_kv_off);
    const float*    norm_key  = (const float*)(dense_arena + ple_desc->norm_key_off);
    const float*    norm_qry  = (const float*)(dense_arena + ple_desc->norm_qry_off);
    const float*    norm_conv = (const float*)(dense_arena + ple_desc->norm_conv_off);
    const float*    conv_w    = (const float*)(dense_arena + ple_desc->conv1d_w_off);

    iie_cuda_linear_f16w(ctx, ctx->ple_emb_buf, w_kv, ctx->ple_kv_buf, T, 10240, IIE_PLE_EMBED_DIM);

    dim3 gn(4, T);
    k_group_rmsnorm<<<gn, 256, 0, ctx->stream>>>(
        ctx->ple_kv_buf, norm_key, ctx->ple_kn_buf, 4, IIE_HIDDEN_SIZE, 10240, ctx->rms_eps, plus1, 0);

    k_group_rmsnorm<<<gn, 256, 0, ctx->stream>>>(
        ctx->h_buf, norm_qry, ctx->ple_qn_buf, 4, IIE_HIDDEN_SIZE, IIE_HC_HIDDEN, ctx->rms_eps, plus1, 0);

    k_ple_gate_value<<<gn, 256, 0, ctx->stream>>>(
        ctx->ple_kn_buf, ctx->ple_qn_buf, ctx->ple_kv_buf, ctx->ple_gv_buf, T);

    k_group_rmsnorm<<<gn, 256, 0, ctx->stream>>>(
        ctx->ple_gv_buf, norm_conv, ctx->ple_gvn_buf, 4, IIE_HIDDEN_SIZE, IIE_HC_HIDDEN, ctx->rms_eps, plus1, 0);

    k_ple_dilated_conv_add<<<(IIE_HC_HIDDEN + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->ple_gvn_buf, ctx->ple_gv_buf, conv_w, ctx->ple_conv_state,
        ctx->ple_conv_pos, ctx->ple_tokens_seen, T, ctx->h_buf);

    ctx->ple_conv_pos    = (ctx->ple_conv_pos + T) % IIE_PLE_CONV_STATE_LEN;
    ctx->ple_tokens_seen += T;
}

void iie_cuda_deltanet_raw(
    IieCudaCtx*     ctx,
    int             layer_idx,
    const float*    x_in,
    const uint16_t* w_in_f16,
    const uint16_t* w_out_f16,
    const float*    dn_wa,
    const float*    dn_wb,
    const float*    dn_conv,
    const float*    dn_alog,
    const float*    dn_dtbias,
    const float*    dn_norm,
    int             T,
    float*          out_2048
) {
    iie_cuda_linear_f16w(ctx, x_in, w_in_f16, ctx->dn_in_buf, T, IIE_DN_IN_DIM, IIE_HIDDEN_SIZE);

    dim3 g_ab((32 + 7) / 8, T);
    k_matmul_f32<<<g_ab, 256, 0, ctx->stream>>>(x_in, dn_wa, ctx->dn_a_buf, T, 32, IIE_HIDDEN_SIZE);
    k_matmul_f32<<<g_ab, 256, 0, ctx->stream>>>(x_in, dn_wb, ctx->dn_b_buf, T, 32, IIE_HIDDEN_SIZE);

    k_deltanet_conv1d<<<(IIE_DN_QKV_DIM + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->dn_in_buf, dn_conv, ctx->dn_conv_state[layer_idx], ctx->dn_qkv_buf, T);

    dim3 g_rec(4, IIE_DN_V_HEADS);
    dim3 b_rec(32, 4);
    k_deltanet_recurrent<<<g_rec, b_rec, 0, ctx->stream>>>(
        ctx->dn_qkv_buf, ctx->dn_a_buf, ctx->dn_b_buf,
        dn_alog, dn_dtbias,
        ctx->dn_ssm_state[layer_idx], ctx->dn_core_buf,
        T, ctx->gdn_tiled_hk
    );

    dim3 g_gn(IIE_DN_V_HEADS, T);
    k_deltanet_gated_rmsnorm<<<g_gn, 128, 0, ctx->stream>>>(
        ctx->dn_core_buf, ctx->dn_in_buf, dn_norm, ctx->rms_eps);

    iie_cuda_linear_f16w(ctx, ctx->dn_core_buf, w_out_f16, out_2048, T, IIE_HIDDEN_SIZE, IIE_DN_V_DIM);
}

/* Host min-heap helper for exact top-512 compressed block selection when seq_len > 2048 */
static inline void heap_sift_down(float* hs, int* hg, int n, int i) {
    float s = hs[i];
    int   g = hg[i];
    for (;;) {
        int l = (i << 1) + 1;
        if (l >= n) break;
        int r = l + 1;
        int m = (r < n && hs[r] < hs[l]) ? r : l;
        if (s <= hs[m]) break;
        hs[i] = hs[m];
        hg[i] = hg[m];
        i = m;
    }
    hs[i] = s;
    hg[i] = g;
}

static int select_top512_blocks(const float* scores, int n_complete, int n_tail, int* out_sel) {
    enum { GBUDGET = IIE_QSA_IDX_BUDGET / 4 }; /* 512 */
    float hs[GBUDGET];
    int   hg[GBUDGET];
    for (int g = 0; g < n_complete; g++) {
        float sc = scores[g];
        if (g < GBUDGET) {
            hs[g] = sc;
            hg[g] = g;
            if (g == GBUDGET - 1) {
                for (int i = (GBUDGET >> 1) - 1; i >= 0; i--) heap_sift_down(hs, hg, GBUDGET, i);
            }
        } else if (sc > hs[0]) {
            hs[0] = sc;
            hg[0] = g;
            heap_sift_down(hs, hg, GBUDGET, 0);
        }
    }
    int k = 0;
    for (int i = 0; i < GBUDGET; i++) {
        int base = hg[i] << 2;
        out_sel[k++] = base;
        out_sel[k++] = base + 1;
        out_sel[k++] = base + 2;
        out_sel[k++] = base + 3;
    }
    for (int t = 0; t < n_tail; t++) out_sel[k++] = (n_complete << 2) + t;
    return k;
}

void iie_cuda_qsa_raw(
    IieCudaCtx*     ctx,
    int             layer_idx,
    const float*    x_in,
    const uint16_t* w_in_f16,
    const uint16_t* w_out_f16,
    const float*    q_norm,
    const float*    k_norm,
    const float*    idx_qnorm,
    const float*    idx_knorm,
    int             pos0,
    int             T,
    float*          out_2048
) {
    int plus1 = !(ctx->hdr_flags & IIE_FLAG_NORM_PLUS1);

    iie_cuda_linear_f16w(ctx, x_in, w_in_f16, ctx->qsa_in_buf, T, IIE_QSA_IN_DIM, IIE_HIDDEN_SIZE);

    dim3 g_prep(22, T);
    k_qsa_prep<<<g_prep, 256, 0, ctx->stream>>>(
        ctx->qsa_in_buf, q_norm, k_norm, idx_qnorm,
        ctx->d_rope_cos, ctx->d_rope_sin,
        ctx->rms_eps, plus1, pos0,
        ctx->qsa_q_buf, ctx->qsa_gate_buf,
        ctx->qsa_k_cache[layer_idx], ctx->qsa_v_cache[layer_idx],
        ctx->qsa_idx_q_buf
    );

    k_qsa_update_idx_k<<<1, 128, 0, ctx->stream>>>(
        ctx->qsa_in_buf, idx_knorm,
        ctx->d_rope_cos, ctx->d_rope_sin,
        ctx->rms_eps, plus1, pos0, T,
        ctx->qsa_idx_tail[layer_idx], ctx->qsa_idx_tpos[layer_idx], ctx->qsa_idx_grps[layer_idx]
    );

    float scale = 0.0625f * ctx->rope_mscale2; /* (1 / sqrt(256)) * YaRN mscale^2 */
    int max_seq = pos0 + T;
    int sel_stride = IIE_QSA_IDX_BUDGET + 8;

    if (max_seq <= IIE_QSA_IDX_BUDGET) {
        dim3 g_att(IIE_QSA_Q_HEADS, T);
        k_qsa_attend<<<g_att, 256, 0, ctx->stream>>>(
            ctx->qsa_q_buf, ctx->qsa_gate_buf,
            ctx->qsa_k_cache[layer_idx], ctx->qsa_v_cache[layer_idx],
            NULL, NULL, 0, pos0, scale, ctx->qsa_out_buf
        );
    } else {
        /* Sparse block indexer path for tokens where seq_len > 2048 */
        for (int t = 0; t < T; t++) {
            int seq_len = pos0 + t + 1;
            int* dst_sel = ctx->qsa_sel_idx + (size_t)t * sel_stride;
            if (seq_len <= IIE_QSA_IDX_BUDGET) {
                for (int p = 0; p < seq_len; p++) dst_sel[p] = p;
                ctx->qsa_sel_cnt[t] = seq_len;
            } else {
                int n_complete = seq_len >> 2;
                int n_tail     = seq_len & 3;
                int blks = (n_complete + 7) / 8;
                k_qsa_score_blocks<<<blks, 256, 0, ctx->stream>>>(
                    ctx->qsa_idx_q_buf + (size_t)t * 512,
                    ctx->qsa_idx_grps[layer_idx],
                    n_complete,
                    ctx->qsa_idx_scores
                );
                CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
                ctx->qsa_sel_cnt[t] = select_top512_blocks(ctx->qsa_idx_scores, n_complete, n_tail, dst_sel);
            }
        }
        dim3 g_att(IIE_QSA_Q_HEADS, T);
        k_qsa_attend<<<g_att, 256, 0, ctx->stream>>>(
            ctx->qsa_q_buf, ctx->qsa_gate_buf,
            ctx->qsa_k_cache[layer_idx], ctx->qsa_v_cache[layer_idx],
            ctx->qsa_sel_idx, ctx->qsa_sel_cnt, sel_stride, pos0, scale, ctx->qsa_out_buf
        );
    }

    iie_cuda_linear_f16w(ctx, ctx->qsa_out_buf, w_out_f16, out_2048, T, IIE_HIDDEN_SIZE, IIE_QSA_Q_DIM);
}

void iie_cuda_moe_raw(
    IieCudaCtx*     ctx,
    const float*    x_in,
    const uint16_t* router_w_f16,
    const uint16_t* sh_gu_w_f16,
    const uint16_t* sh_dn_w_f16,
    const float*    sh_gate_w_f32,
    const uint8_t*  layer_experts,
    int             T,
    float*          out_2048
) {
    int use_rht = (ctx->hdr_flags & IIE_FLAG_EXP_RHT_2048) ? 1 : 0;

    /* 1. Router logits + Top-8 softmax + Shared gate */
    iie_cuda_linear_f16w(ctx, x_in, router_w_f16, ctx->moe_logits_buf, T, IIE_NUM_EXPERTS, IIE_HIDDEN_SIZE);
    k_moe_route_and_shgate<<<T, 256, 0, ctx->stream>>>(
        ctx->moe_logits_buf, x_in, sh_gate_w_f32,
        ctx->moe_top_idx, ctx->moe_top_w, ctx->moe_sh_gate
    );

    /* 2. Native FP16 Shared Expert (unrotated x_in!) */
    iie_cuda_linear_f16w(ctx, x_in, sh_gu_w_f16, ctx->moe_sh_gu, T, 2 * IIE_MOE_INTER, IIE_HIDDEN_SIZE);
    int n_sh = T * IIE_MOE_INTER;
    k_swiglu_512<<<(n_sh + 255) / 256, 256, 0, ctx->stream>>>(ctx->moe_sh_gu, ctx->moe_sh_act, T);
    iie_cuda_linear_f16w(ctx, ctx->moe_sh_act, sh_dn_w_f16, ctx->moe_sh_out, T, IIE_HIDDEN_SIZE, IIE_MOE_INTER);

    /* 3. Fused RHT-2048 + Even/Odd Per-256-Block INT8 Quantization */
    k_rht2048_quant_eo<<<T, 256, 0, ctx->stream>>>(
        x_in, ctx->d_rht_signs_2048, use_rht, ctx->moe_qx_eo, ctx->moe_sx);

    if (T == 1) {
        /* Ultra-fast zero-sync T=1 decode path (100% GPU!) */
        dim3 g_gu(IIE_MOE_INTER / 8, IIE_TOP_K);
        k_moe_i4_gu_t1<<<g_gu, 256, 0, ctx->stream>>>(
            reinterpret_cast<const uint4*>(ctx->moe_qx_eo),
            ctx->moe_sx, layer_experts, ctx->moe_top_idx, ctx->moe_act
        );
        k_quant_act512_eo<<<IIE_TOP_K, 64, 0, ctx->stream>>>(
            ctx->moe_act, ctx->moe_qa_eo, ctx->moe_sa
        );
        k_moe_i4_dn_t1<<<IIE_HIDDEN_SIZE / 8, 256, 0, ctx->stream>>>(
            reinterpret_cast<const uint4*>(ctx->moe_qa_eo),
            ctx->moe_sa, layer_experts, ctx->moe_top_idx, ctx->moe_top_w,
            ctx->moe_sh_out, ctx->moe_sh_gate, out_2048
        );
    } else {
        /* Grouped-Expert Batched Prefill: bucket (T * 8) pairs by expert_id -> up to 4x weight reuse! */
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

        int head[IIE_NUM_EXPERTS];
        int count[IIE_NUM_EXPERTS];
        for (int e = 0; e < IIE_NUM_EXPERTS; e++) { head[e] = 0; count[e] = 0; }
        int total_pairs = T * IIE_TOP_K;
        for (int i = 0; i < total_pairs; i++) {
            int e = ctx->moe_top_idx[i];
            if (e >= 0 && e < IIE_NUM_EXPERTS) count[e]++;
        }
        int cur = 0;
        for (int e = 0; e < IIE_NUM_EXPERTS; e++) {
            head[e] = cur;
            cur += count[e];
        }
        int pos_e[IIE_NUM_EXPERTS];
        memcpy(pos_e, head, sizeof(pos_e));

        for (int t = 0; t < T; t++) {
            for (int k = 0; k < IIE_TOP_K; k++) {
                int e = ctx->moe_top_idx[t * 8 + k];
                int p = pos_e[e]++;
                ctx->moe_pair_tok[p] = t;
                ctx->moe_pair_w[p]   = ctx->moe_top_w[t * 8 + k];
                ctx->moe_tok_pairs[t * 8 + k] = p;
            }
        }

        int n_tiles = 0;
        for (int e = 0; e < IIE_NUM_EXPERTS; e++) {
            int c = count[e];
            int st = head[e];
            while (c > 0) {
                int take = (c > 4) ? 4 : c;
                ctx->moe_tile_start[n_tiles] = st;
                ctx->moe_tile_cnt[n_tiles]   = take;
                ctx->moe_tile_exp[n_tiles]   = e;
                n_tiles++;
                st += take;
                c  -= take;
            }
        }

        dim3 g_gu(IIE_MOE_INTER / 8, n_tiles);
        k_moe_i4_gu_batched<<<g_gu, 256, 0, ctx->stream>>>(
            reinterpret_cast<const uint4*>(ctx->moe_qx_eo),
            ctx->moe_sx, layer_experts,
            ctx->moe_pair_tok, ctx->moe_tile_start, ctx->moe_tile_cnt, ctx->moe_tile_exp,
            ctx->moe_act
        );
        k_quant_act512_eo<<<total_pairs, 64, 0, ctx->stream>>>(
            ctx->moe_act, ctx->moe_qa_eo, ctx->moe_sa
        );
        dim3 g_dn(IIE_HIDDEN_SIZE / 8, n_tiles);
        k_moe_i4_dn_batched<<<g_dn, 256, 0, ctx->stream>>>(
            reinterpret_cast<const uint4*>(ctx->moe_qa_eo),
            ctx->moe_sa, layer_experts,
            ctx->moe_tile_start, ctx->moe_tile_cnt, ctx->moe_tile_exp,
            ctx->moe_pair_w, ctx->moe_pair_out
        );
        int n_g = T * IIE_HIDDEN_SIZE;
        k_moe_gather_8_plus_shared<<<(n_g + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->moe_pair_out, ctx->moe_tok_pairs, ctx->moe_sh_out, ctx->moe_sh_gate, out_2048, T
        );
    }
}

void iie_cuda_decoder_layer(
    IieCudaCtx*              ctx,
    int                      layer_idx,
    const uint8_t*           dense_arena,
    const IieLayerDenseDesc* L,
    const uint8_t*           layer_experts,
    int                      pos0,
    int                      T
) {
    /* 1. Attention / DeltaNet Hyper-Connection */
    iie_cuda_hc_forward_raw(
        ctx, ctx->h_buf,
        (const float*)(dense_arena + L->attn_hc.hc_norm_off),
        (const uint16_t*)(dense_arena + L->attn_hc.w_down_off),
        (const uint16_t*)(dense_arena + L->attn_hc.w_up_off),
        (const float*)(dense_arena + L->attn_hc.w_inject_off),
        T, ctx->x_sub_buf, ctx->hc_inject_buf
    );

    /* 2. Gated DeltaNet or QSA Sparse Attention */
    if (!L->is_full_attn) {
        iie_cuda_deltanet_raw(
            ctx, layer_idx, ctx->x_sub_buf,
            (const uint16_t*)(dense_arena + L->w_in_off),
            (const uint16_t*)(dense_arena + L->w_out_off),
            (const float*)(dense_arena + L->dn_wa_off),
            (const float*)(dense_arena + L->dn_wb_off),
            (const float*)(dense_arena + L->dn_conv_off),
            (const float*)(dense_arena + L->dn_alog_off),
            (const float*)(dense_arena + L->dn_dtbias_off),
            (const float*)(dense_arena + L->dn_norm_off),
            T, ctx->sub_out_buf
        );
    } else {
        iie_cuda_qsa_raw(
            ctx, layer_idx, ctx->x_sub_buf,
            (const uint16_t*)(dense_arena + L->w_in_off),
            (const uint16_t*)(dense_arena + L->w_out_off),
            (const float*)(dense_arena + L->qsa_qnorm_off),
            (const float*)(dense_arena + L->qsa_knorm_off),
            (const float*)(dense_arena + L->qsa_idxqnorm_off),
            (const float*)(dense_arena + L->qsa_idxknorm_off),
            pos0, T, ctx->sub_out_buf
        );
    }

    iie_cuda_hc_inject_raw(ctx, ctx->h_buf, ctx->sub_out_buf, ctx->hc_inject_buf, T);

    /* 3. MLP Hyper-Connection */
    iie_cuda_hc_forward_raw(
        ctx, ctx->h_buf,
        (const float*)(dense_arena + L->mlp_hc.hc_norm_off),
        (const uint16_t*)(dense_arena + L->mlp_hc.w_down_off),
        (const uint16_t*)(dense_arena + L->mlp_hc.w_up_off),
        (const float*)(dense_arena + L->mlp_hc.w_inject_off),
        T, ctx->x_sub_buf, ctx->hc_inject_buf
    );

    /* 4. MoE (256 Routed RHT-INT4 Experts + 1 Native FP16 Shared Expert) */
    iie_cuda_moe_raw(
        ctx, ctx->x_sub_buf,
        (const uint16_t*)(dense_arena + L->router_w_off),
        (const uint16_t*)(dense_arena + L->sh_gu_w_off),
        (const uint16_t*)(dense_arena + L->sh_dn_w_off),
        (const float*)(dense_arena + L->sh_gate_w_off),
        layer_experts, T, ctx->sub_out_buf
    );

    iie_cuda_hc_inject_raw(ctx, ctx->h_buf, ctx->sub_out_buf, ctx->hc_inject_buf, T);
}

void iie_cuda_final_hc(
    IieCudaCtx*         ctx,
    const uint8_t*      dense_arena,
    const IieHcOffsets* final_hc,
    int                 T
) {
    iie_cuda_hc_forward_raw(
        ctx, ctx->h_buf,
        (const float*)(dense_arena + final_hc->hc_norm_off),
        (const uint16_t*)(dense_arena + final_hc->w_down_off),
        (const uint16_t*)(dense_arena + final_hc->w_up_off),
        NULL, T, ctx->final_hidden_buf, NULL
    );
}

void iie_cuda_lm_head_single(
    IieCudaCtx*     ctx,
    const uint16_t* lm_head_f16,
    int             token_idx
) {
    const float* x = ctx->final_hidden_buf + (size_t)token_idx * IIE_HIDDEN_SIZE;
    iie_cuda_linear_f16w(ctx, x, lm_head_f16, ctx->logits_buf, 1, IIE_VOCAB_SIZE, IIE_HIDDEN_SIZE);
}
