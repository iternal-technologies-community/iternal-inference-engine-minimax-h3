#include "iie_h3_solver.cuh"
#include <cmath>
#include <cstdio>

namespace iie_h3 {

__global__ void update_step_indices_kernel(
    const uint8_t* __restrict__ row_class,
    const uint8_t* __restrict__ token_tags,
    const int32_t* __restrict__ class_to_ts,
    int32_t* __restrict__ ts_idx,
    int32_t* __restrict__ adaln_idx,
    int S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S) return;
    int32_t ti = class_to_ts[row_class[i]];
    ts_idx[i] = ti;
    adaln_idx[i] = ti * 3 + (int32_t)token_tags[i];
}

void launch_update_step_indices(
    const uint8_t* d_row_class, const uint8_t* d_token_tags,
    const int32_t* d_class_to_ts, int32_t* d_timestep_indices, int32_t* d_adaln_indices,
    int S, cudaStream_t stream) {
    update_step_indices_kernel<<<(S + 255) / 256, 256, 0, stream>>>(
        d_row_class, d_token_tags, d_class_to_ts, d_timestep_indices, d_adaln_indices, S);
}

__global__ void minimax_euler_step_kernel(
    float* __restrict__ x,
    const float* __restrict__ v_pred,
    float sigma_t,
    float ratio,
    size_t n_elems) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float xi = x[i];
    float x0 = xi + sigma_t * v_pred[i]; // DATA-WARD '+' SIGN!
    x[i] = ratio * xi + (1.0f - ratio) * x0;
}

void launch_minimax_euler_step(
    float* d_x, const float* d_v_pred, float t_val, float sigma_cur, float sigma_next,
    size_t n_elems, cudaStream_t stream) {
    if (n_elems == 0) return;
    float sigma_t = 1.0f - t_val;
    float ratio = (sigma_cur > 1e-12f) ? (sigma_next / sigma_cur) : 0.0f;
    minimax_euler_step_kernel<<<(int)((n_elems + 255) / 256), 256, 0, stream>>>(
        d_x, d_v_pred, sigma_t, ratio, n_elems);
}

__global__ void postcache_correct_kernel(
    float* __restrict__ x,
    const float* __restrict__ v_pred,
    const float* __restrict__ v_hat,
    float coeff,
    size_t n_elems) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    x[i] += coeff * (v_pred[i] - v_hat[i]);
}

void launch_postcache_correct(
    float* d_x, const float* d_v_pred, const float* d_v_hat,
    float coeff, size_t n_elems, cudaStream_t stream) {
    if (n_elems == 0 || coeff == 0.0f) return;
    postcache_correct_kernel<<<(int)((n_elems + 255) / 256), 256, 0, stream>>>(
        d_x, d_v_pred, d_v_hat, coeff, n_elems);
}

__global__ void geoshrink_dots_kernel(
    const float* __restrict__ y0,
    const float* __restrict__ y1,
    const float* __restrict__ y2,
    float inv_dt_prev,
    float inv_dt_curr,
    double* __restrict__ d_dot3,
    size_t n_elems) {
    double s_dot = 0.0, s_n1 = 0.0, s_n0 = 0.0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += stride) {
        double dv_c = (double)((y2[i] - y1[i]) * inv_dt_curr);
        double dv_p = (double)((y1[i] - y0[i]) * inv_dt_prev);
        s_dot += dv_c * dv_p;
        s_n1  += dv_c * dv_c;
        s_n0  += dv_p * dv_p;
    }
    __shared__ double sm_dot[8], sm_n1[8], sm_n0[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_dot += __shfl_down_sync(0xffffffff, s_dot, off);
        s_n1  += __shfl_down_sync(0xffffffff, s_n1,  off);
        s_n0  += __shfl_down_sync(0xffffffff, s_n0,  off);
    }
    if (lane == 0) {
        sm_dot[warp] = s_dot;
        sm_n1[warp]  = s_n1;
        sm_n0[warp]  = s_n0;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        double td = 0.0, t1 = 0.0, t0 = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { td += sm_dot[w]; t1 += sm_n1[w]; t0 += sm_n0[w]; }
        atomicAdd(&d_dot3[0], td);
        atomicAdd(&d_dot3[1], t1);
        atomicAdd(&d_dot3[2], t0);
    }
}

__global__ void geoshrink_apply_kernel(
    const float* __restrict__ y1,
    const float* __restrict__ y2,
    const double* __restrict__ d_dot3, // nullptr -> use fixed_omega
    float fixed_omega,
    float dt_ratio, // (t_target - t2) / (t2 - t1)
    float rho_sq,
    float* __restrict__ out,
    size_t n_elems) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float omega = fixed_omega;
    if (d_dot3 != nullptr) {
        double dot = d_dot3[0];
        double denom = fmax(sqrt(d_dot3[1]) * sqrt(d_dot3[2]), 1e-12);
        double cos_ang = fmin(1.0, fmax(-1.0, dot / denom));
        double sin2 = fmax(0.0, 1.0 - cos_ang * cos_ang);
        omega = (float)(1.0 / (1.0 + (double)rho_sq * sin2));
    }
    out[i] = y2[i] + (omega * dt_ratio) * (y2[i] - y1[i]);
}

void launch_geoshrink_extrapolate(
    const float* y0, float t0,
    const float* y1, float t1,
    const float* y2, float t2,
    int hist_len, float t_target, float rho,
    double* d_dot3, float* d_out, size_t n_elems, cudaStream_t stream) {
    if (n_elems == 0) return;
    if (hist_len <= 1 || fabsf(t2 - t1) < 1e-7f) {
        cudaMemcpyAsync(d_out, y2, n_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        return;
    }
    float dt_curr = t2 - t1;
    float dt_ratio = (t_target - t2) / dt_curr;
    int blocks = (int)((n_elems + 255) / 256);

    if (hist_len == 2) {
        geoshrink_apply_kernel<<<blocks, 256, 0, stream>>>(
            y1, y2, nullptr, 0.5f, dt_ratio, 0.0f, d_out, n_elems);
        return;
    }
    float dt_prev = t1 - t0;
    if (fabsf(dt_prev) < 1e-7f) {
        geoshrink_apply_kernel<<<blocks, 256, 0, stream>>>(
            y1, y2, nullptr, 1.0f, dt_ratio, 0.0f, d_out, n_elems);
        return;
    }

    cudaMemsetAsync(d_dot3, 0, 3 * sizeof(double), stream);
    int red_blocks = (int)min((size_t)256, (n_elems + 255) / 256);
    geoshrink_dots_kernel<<<red_blocks, 256, 0, stream>>>(
        y0, y1, y2, 1.0f / dt_prev, 1.0f / dt_curr, d_dot3, n_elems);
    geoshrink_apply_kernel<<<blocks, 256, 0, stream>>>(
        y1, y2, d_dot3, 1.0f, dt_ratio, rho * rho, d_out, n_elems);
}

} // namespace iie_h3
