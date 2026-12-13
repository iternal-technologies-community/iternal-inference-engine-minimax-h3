#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_h3 {

// Update per-row timestep_indices & adaln_indices on GPU from fixed row_class[S] + 4-entry LUT.
// row_class: 0=text_or_gen_video, 1=cond_video, 2=gen_audio, 3=cond_audio
void launch_update_step_indices(
    const uint8_t* d_row_class,
    const uint8_t* d_token_tags,
    const int32_t* d_class_to_ts, // [4]
    int32_t* d_timestep_indices,
    int32_t* d_adaln_indices,
    int S, cudaStream_t stream);

// Exact MiniMaxH3Scheduler Euler step (DATA-WARD '+' SIGN!):
//   x0 = x + (1 - t) * v_pred
//   x  = (sigma_next / sigma_cur) * x + (1 - sigma_next / sigma_cur) * x0
void launch_minimax_euler_step(
    float* d_x,
    const float* d_v_pred,
    float t_val,
    float sigma_cur,
    float sigma_next,
    size_t n_elems,
    cudaStream_t stream);

// PoSTCache retrospective correction: x += coeff * (v_pred - v_hat)
void launch_postcache_correct(
    float* d_x,
    const float* d_v_pred,
    const float* d_v_hat,
    float coeff,
    size_t n_elems,
    cudaStream_t stream);

// GeoShrink chordal extrapolation (exact match to sprint2_ops._geoshrink_extrapolate).
// Uses a 3-double device scratch buffer `d_dot3` for zero-drift cosine turning-angle computation.
void launch_geoshrink_extrapolate(
    const float* y0, float t0,
    const float* y1, float t1,
    const float* y2, float t2,
    int hist_len,
    float t_target,
    float rho,
    double* d_dot3, // [3] device double scratch
    float* d_out,
    size_t n_elems,
    cudaStream_t stream);

} // namespace iie_h3
