#include "iie_h3_sol_preprocess.cuh"
#include <cmath>

namespace iie_h3 {

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

static __device__ __forceinline__ float bf16_rn(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Kernel P1: Fused kc (block MEAN) + vc (block SUM) over 64-token tiles!
__global__ void sol_reduce_kv_kernel(
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    int S, int H) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..63 -> dims (tid*2, tid*2+1)

    int t_start = b * 64;
    int block_len = S - t_start;
    if (block_len > 64) block_len = 64;
    if (block_len <= 0) return;

    size_t row_stride2 = ((size_t)H * 128) >> 1;
    size_t head_off2 = (size_t)h * 64 + tid;

    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(K) + (size_t)t_start * row_stride2 + head_off2;
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(V) + (size_t)t_start * row_stride2 + head_off2;

    float kx = 0.0f, ky = 0.0f;
    float vx = 0.0f, vy = 0.0f;
    for (int t = 0; t < block_len; ++t) {
        float2 kf = __bfloat1622float2(k2[(size_t)t * row_stride2]);
        float2 vf = __bfloat1622float2(v2[(size_t)t * row_stride2]);
        kx += kf.x; ky += kf.y;
        vx += vf.x; vy += vf.y;
    }

    float inv_len = 1.0f / (float)block_len;
    size_t out_off2 = ((size_t)b * H + h) * 64 + tid;
    reinterpret_cast<__nv_bfloat162*>(kc)[out_off2] = __floats2bfloat162_rn(kx * inv_len, ky * inv_len);
    reinterpret_cast<__nv_bfloat162*>(vc)[out_off2] = __floats2bfloat162_rn(vx, vy);
}

// Kernel P2: Compute kc_mean[H, 128] and kc_var_diag[H, 128] across all N_blk blocks
__global__ void sol_kc_stats_kernel(
    const __nv_bfloat16* __restrict__ kc,
    float* __restrict__ kc_mean,
    float* __restrict__ kc_var_diag,
    int N_blk, int H) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    size_t blk_stride2 = (size_t)H * 64;
    const __nv_bfloat162* kc2 = reinterpret_cast<const __nv_bfloat162*>(kc) + (size_t)h * 64 + tid;

    float sx = 0.0f, sy = 0.0f;
    float sqx = 0.0f, sqy = 0.0f;
    for (int b = 0; b < N_blk; ++b) {
        float2 f = __bfloat1622float2(kc2[(size_t)b * blk_stride2]);
        sx += f.x; sy += f.y;
        sqx += f.x * f.x; sqy += f.y * f.y;
    }

    float inv_n = 1.0f / (float)N_blk;
    float mx = sx * inv_n, my = sy * inv_n;
    float vx = fmaxf(sqx * inv_n - mx * mx, 0.0f);
    float vy = fmaxf(sqy * inv_n - my * my, 0.0f);

    size_t out_off = (size_t)h * 128 + tid * 2;
    kc_mean[out_off]     = mx;
    kc_mean[out_off + 1] = my;
    kc_var_diag[out_off]     = vx;
    kc_var_diag[out_off + 1] = vy;
}

// Kernel P3 (standalone): Compute diagonal Gaussian threshold[N_blk, H] directly from Q
__global__ void sol_diag_threshold_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const float* __restrict__ kc_mean,
    const float* __restrict__ kc_var_diag,
    float* __restrict__ threshold,
    int S, int N_blk, int H,
    float softmax_scale, float tau) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;

    int q_start = b * 64;
    int q_len = S - q_start;
    if (q_len > 64) q_len = 64;
    if (q_len <= 0) return;

    size_t row_stride2 = ((size_t)H * 128) >> 1;
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(Q) + (size_t)q_start * row_stride2 + (size_t)h * 64 + tid;

    float qx = 0.0f, qy = 0.0f;
    for (int t = 0; t < q_len; ++t) {
        float2 qf = __bfloat1622float2(q2[(size_t)t * row_stride2]);
        qx += qf.x; qy += qf.y;
    }
    float inv_q = 1.0f / (float)q_len;
    qx *= inv_q;
    qy *= inv_q;

    size_t stat_off = (size_t)h * 128 + tid * 2;
    float mx = kc_mean[stat_off],     my = kc_mean[stat_off + 1];
    float vx = kc_var_diag[stat_off], vy = kc_var_diag[stat_off + 1];

    float part_mean = qx * mx + qy * my;
    float part_var  = (qx * qx) * vx + (qy * qy) * vy;

    part_mean = warp_sum(part_mean);
    part_var  = warp_sum(part_var);

    __shared__ float sm_m[2], sm_v[2];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        sm_m[warp] = part_mean;
        sm_v[warp] = part_var;
    }
    __syncthreads();

    if (tid == 0) {
        float log2_scale = softmax_scale * 1.4426950408889634f;
        float mean = (sm_m[0] + sm_m[1]) * log2_scale;
        float var  = (sm_v[0] + sm_v[1]) * (log2_scale * log2_scale);
        float std  = sqrtf(fmaxf(var, 0.0f) + 1.0e-6f);
        threshold[(size_t)b * H + h] = mean + tau * std;
    }
}

static __device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// ============================================================================
// Phase 3 Lever 3.3b: 1-Warp Zero-Sync Vectorized (`uint2`, 8B/lane = 256B/warp)
// Fused QKV Split + QKNorm + 3D Partial RoPE + Sol-Attn (q_bar, kc, vc)!
// 4 warps/CTA (= 4 heads/block), ZERO __syncthreads(), ZERO shared memory for RoPE!
// RoPE partner swap uses __shfl_sync(lane +/- 12) since 48 dims / 4 dims-per-lane = 12!
// Eliminates 384 __syncthreads() per CTA and doubles memory transaction width to 256B!
// ============================================================================
__global__ void qkv_split_qknorm_rope_sol_fused_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ norm_q,
    const __nv_bfloat16* __restrict__ norm_k,
    const __nv_bfloat16* __restrict__ cos96,
    const __nv_bfloat16* __restrict__ sin96,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    float* __restrict__ q_bar,
    int S, int H, float eps) {
    int b = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31; // owns dims 4*lane .. 4*lane+3
    int h = blockIdx.y * 4 + warp;
    if (h >= H) return;

    int t_start = b * 64;
    int block_len = S - t_start;
    if (block_len > 64) block_len = 64;
    if (block_len <= 0) return;

    const int ATTN_D = H * 128;      // 7168
    const int QKV_D  = 3 * ATTN_D;   // 21504
    const size_t qkv_stride4 = QKV_D >> 2;
    const size_t out_stride4 = ATTN_D >> 2;

    // Preload 4 norm_q, norm_k weights ONCE into registers for all 64 tokens
    uint2 nq_raw = reinterpret_cast<const uint2*>(norm_q)[lane];
    uint2 nk_raw = reinterpret_cast<const uint2*>(norm_k)[lane];
    float2 nq0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nq_raw.x));
    float2 nq1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nq_raw.y));
    float2 nk0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nk_raw.x));
    float2 nk1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nk_raw.y));

    const int partner = (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
    const float rsign = (lane < 12) ? -1.0f : 1.0f;
    const int cs_lane = (lane < 12) ? lane : ((lane < 24) ? (lane - 12) : 0);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

    const uint2* qkv4 = reinterpret_cast<const uint2*>(qkv);
    uint2* q_out4 = reinterpret_cast<uint2*>(q_out);
    uint2* k_out4 = reinterpret_cast<uint2*>(k_out);
    uint2* v_out4 = reinterpret_cast<uint2*>(v_out);

    for (int t = 0; t < block_len; ++t) {
        int row = t_start + t;
        const uint2* qkv_row4 = qkv4 + (size_t)row * qkv_stride4;
        size_t out_off4 = (size_t)row * out_stride4 + (size_t)h * 32 + lane;

        float2 c0{1.0f, 1.0f}, c1{1.0f, 1.0f}, s0{0.0f, 0.0f}, s1{0.0f, 0.0f};
        if (cos96 != nullptr && lane < 24) {
            // cos96/sin96 row has 96 BF16s = 24 uint2s; first 48 BF16s = 12 uint2s (cs_lane in 0..11)
            uint2 craw = reinterpret_cast<const uint2*>(cos96 + (size_t)row * 96)[cs_lane];
            uint2 sraw = reinterpret_cast<const uint2*>(sin96 + (size_t)row * 96)[cs_lane];
            c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&craw.x));
            c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&craw.y));
            s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw.x));
            s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw.y));
        }

        // --- Q: 8B load -> Warp AllReduce RMSNorm -> Warp Shuffle RoPE -> 8B store + q_bar accum ---
        {
            uint2 raw = qkv_row4[(size_t)h * 32 + lane];
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float ss = warp_allreduce_sum(a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y);
            float rms_inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            float n0 = bf16_rn(a0.x * rms_inv * nq0.x);
            float n1 = bf16_rn(a0.y * rms_inv * nq0.y);
            float n2 = bf16_rn(a1.x * rms_inv * nq1.x);
            float n3 = bf16_rn(a1.y * rms_inv * nq1.y);
            float r0 = n0, r1 = n1, r2 = n2, r3 = n3;
            if (cos96 != nullptr) {
                float p0 = __shfl_sync(0xffffffff, n0, partner);
                float p1 = __shfl_sync(0xffffffff, n1, partner);
                float p2 = __shfl_sync(0xffffffff, n2, partner);
                float p3 = __shfl_sync(0xffffffff, n3, partner);
                if (lane < 24) {
                    r0 = n0 * c0.x + rsign * p0 * s0.x;
                    r1 = n1 * c0.y + rsign * p1 * s0.y;
                    r2 = n2 * c1.x + rsign * p2 * s1.x;
                    r3 = n3 * c1.y + rsign * p3 * s1.y;
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(r0, r1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(r2, r3);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&b0);
            packed.y = *reinterpret_cast<const uint32_t*>(&b1);
            q_out4[out_off4] = packed;
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            q0 += f0.x; q1 += f0.y; q2 += f1.x; q3 += f1.y;
        }

        // --- K: 8B load -> Warp AllReduce RMSNorm -> Warp Shuffle RoPE -> 8B store + kc accum ---
        {
            uint2 raw = qkv_row4[(size_t)(H + h) * 32 + lane];
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float ss = warp_allreduce_sum(a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y);
            float rms_inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            float n0 = bf16_rn(a0.x * rms_inv * nk0.x);
            float n1 = bf16_rn(a0.y * rms_inv * nk0.y);
            float n2 = bf16_rn(a1.x * rms_inv * nk1.x);
            float n3 = bf16_rn(a1.y * rms_inv * nk1.y);
            float r0 = n0, r1 = n1, r2 = n2, r3 = n3;
            if (cos96 != nullptr) {
                float p0 = __shfl_sync(0xffffffff, n0, partner);
                float p1 = __shfl_sync(0xffffffff, n1, partner);
                float p2 = __shfl_sync(0xffffffff, n2, partner);
                float p3 = __shfl_sync(0xffffffff, n3, partner);
                if (lane < 24) {
                    r0 = n0 * c0.x + rsign * p0 * s0.x;
                    r1 = n1 * c0.y + rsign * p1 * s0.y;
                    r2 = n2 * c1.x + rsign * p2 * s1.x;
                    r3 = n3 * c1.y + rsign * p3 * s1.y;
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(r0, r1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(r2, r3);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&b0);
            packed.y = *reinterpret_cast<const uint32_t*>(&b1);
            k_out4[out_off4] = packed;
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            k0 += f0.x; k1 += f0.y; k2 += f1.x; k3 += f1.y;
        }

        // --- V: 8B load -> 8B store + vc SUM accum ---
        {
            uint2 raw = qkv_row4[(size_t)(2 * H + h) * 32 + lane];
            v_out4[out_off4] = raw;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            v0 += f0.x; v1 += f0.y; v2 += f1.x; v3 += f1.y;
        }
    }

    float inv_len = 1.0f / (float)block_len;
    size_t blk_off4 = ((size_t)b * H + h) * 32 + lane;
    {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(k0 * inv_len, k1 * inv_len);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(k2 * inv_len, k3 * inv_len);
        uint2 p; p.x = *reinterpret_cast<const uint32_t*>(&b0); p.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(kc)[blk_off4] = p;
    }
    {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
        uint2 p; p.x = *reinterpret_cast<const uint32_t*>(&b0); p.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(vc)[blk_off4] = p;
    }
    size_t qbar_off4 = ((size_t)b * H + h) * 32 + lane;
    reinterpret_cast<float4*>(q_bar)[qbar_off4] = make_float4(q0 * inv_len, q1 * inv_len, q2 * inv_len, q3 * inv_len);
}

// Kernel P3-fast: Compute threshold[N_blk, H] from precomputed q_bar [N_blk, H, 128] FP32 (reads only 26 MB instead of 828 MB!)
__global__ void sol_diag_threshold_from_qbar_kernel(
    const float* __restrict__ q_bar,
    const float* __restrict__ kc_mean,
    const float* __restrict__ kc_var_diag,
    float* __restrict__ threshold,
    int H, float softmax_scale, float tau) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..63

    size_t q_off = ((size_t)b * H + h) * 128 + tid * 2;
    size_t s_off = (size_t)h * 128 + tid * 2;
    float qx = q_bar[q_off],     qy = q_bar[q_off + 1];
    float mx = kc_mean[s_off],   my = kc_mean[s_off + 1];
    float vx = kc_var_diag[s_off], vy = kc_var_diag[s_off + 1];

    float pm = warp_sum(qx * mx + qy * my);
    float pv = warp_sum((qx * qx) * vx + (qy * qy) * vy);

    __shared__ float sm_m[2], sm_v[2];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { sm_m[warp] = pm; sm_v[warp] = pv; }
    __syncthreads();
    if (tid == 0) {
        float log2_scale = softmax_scale * 1.4426950408889634f;
        float mean = (sm_m[0] + sm_m[1]) * log2_scale;
        float var  = (sm_v[0] + sm_v[1]) * (log2_scale * log2_scale);
        float std  = sqrtf(fmaxf(var, 0.0f) + 1.0e-6f);
        threshold[(size_t)b * H + h] = mean + tau * std;
    }
}

__global__ void build_exact_block_mask_kernel(uint8_t* __restrict__ mask, int N_blk, int exact_prefix_blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N_blk) mask[i] = (i < exact_prefix_blocks) ? 1 : 0;
}

void launch_sol_attn_preprocess(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    __nv_bfloat16* d_kc, __nv_bfloat16* d_vc,
    float* d_kc_mean, float* d_kc_var, float* d_threshold,
    int S, int H, float softmax_scale, float tau, cudaStream_t stream) {
    int N_blk = (S + 63) / 64;
    dim3 g_kv(N_blk, H);
    sol_reduce_kv_kernel<<<g_kv, 64, 0, stream>>>(d_k, d_v, d_kc, d_vc, S, H);
    sol_kc_stats_kernel<<<H, 64, 0, stream>>>(d_kc, d_kc_mean, d_kc_var, N_blk, H);
    sol_diag_threshold_kernel<<<g_kv, 64, 0, stream>>>(
        d_q, d_kc_mean, d_kc_var, d_threshold, S, N_blk, H, softmax_scale, tau);
}

void launch_qkv_split_qknorm_rope_sol_fused(
    const __nv_bfloat16* d_qkv, const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k,
    const __nv_bfloat16* cos96, const __nv_bfloat16* sin96,
    __nv_bfloat16* d_q, __nv_bfloat16* d_k, __nv_bfloat16* d_v,
    __nv_bfloat16* d_kc, __nv_bfloat16* d_vc, float* d_q_bar,
    float* d_kc_mean, float* d_kc_var, float* d_threshold,
    int S, int H, float eps, float softmax_scale, float tau, cudaStream_t stream) {
    int N_blk = (S + 63) / 64;
    dim3 g_fused(N_blk, (H + 3) / 4);
    qkv_split_qknorm_rope_sol_fused_kernel<<<g_fused, 128, 0, stream>>>(
        d_qkv, norm_q, norm_k, cos96, sin96, d_q, d_k, d_v, d_kc, d_vc, d_q_bar, S, H, eps);
    sol_kc_stats_kernel<<<H, 64, 0, stream>>>(d_kc, d_kc_mean, d_kc_var, N_blk, H);
    dim3 g_th(N_blk, H);
    sol_diag_threshold_from_qbar_kernel<<<g_th, 64, 0, stream>>>(
        d_q_bar, d_kc_mean, d_kc_var, d_threshold, H, softmax_scale, tau);
}

void launch_build_exact_block_mask(
    uint8_t* d_mask, int N_blk, int exact_prefix_blocks, cudaStream_t stream) {
    build_exact_block_mask_kernel<<<(N_blk + 255) / 256, 256, 0, stream>>>(d_mask, N_blk, exact_prefix_blocks);
}

} // namespace iie_h3
