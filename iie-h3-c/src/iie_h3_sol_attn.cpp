#include "iie_h3_sol_attn.h"
#include "iie_h3_sol_preprocess.cuh"

#include "sol_attn_sm120_masked.h"
#include "sol_attn_sm120_unmasked.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace iie_h3 {

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

struct SolAttnRunner::Impl {
    bool loaded = false;
    sol_attn_sm120_masked_Kernel_Module_t mod_masked{};
    sol_attn_sm120_unmasked_Kernel_Module_t mod_unmasked{};
};

SolAttnRunner::SolAttnRunner() : impl_(new Impl()) {}
SolAttnRunner::~SolAttnRunner() { destroy(); delete impl_; }

void SolAttnRunner::init() {
    if (impl_->loaded) return;
    sol_attn_sm120_masked_Kernel_Module_Load(&impl_->mod_masked);
    sol_attn_sm120_unmasked_Kernel_Module_Load(&impl_->mod_unmasked);
    impl_->loaded = true;
}

void SolAttnRunner::destroy() {
    if (!impl_ || !impl_->loaded) return;
    sol_attn_sm120_masked_Kernel_Module_Unload(&impl_->mod_masked);
    sol_attn_sm120_unmasked_Kernel_Module_Unload(&impl_->mod_unmasked);
    impl_->loaded = false;
}

size_t SolAttnRunner::workspace_bytes(int max_seq_len, int H, int D) {
    size_t n_blk = (size_t)((max_seq_len + 63) / 64);
    size_t off = 0;
    off += align256(n_blk * H * D * 2);           // d_kc
    off += align256(n_blk * H * D * 2);           // d_vc
    off += align256(n_blk * H * 4);               // d_threshold
    off += align256((size_t)max_seq_len * H * 4); // d_lse
    off += align256((size_t)H * D * 4);           // d_kc_mean
    off += align256((size_t)H * D * 4);           // d_kc_var
    off += align256(n_blk * H * D * 4);           // d_q_bar
    off += align256(n_blk);                       // d_exact_mask
    return off;
}

SolAttnRunner::Workspace SolAttnRunner::slice_workspace(void* base_ptr, int max_seq_len, int H, int D) {
    Workspace ws{};
    uint8_t* p = reinterpret_cast<uint8_t*>(base_ptr);
    size_t n_blk = (size_t)((max_seq_len + 63) / 64);
    size_t off = 0;

    ws.d_kc = reinterpret_cast<__nv_bfloat16*>(p + off);
    off += align256(n_blk * H * D * 2);

    ws.d_vc = reinterpret_cast<__nv_bfloat16*>(p + off);
    off += align256(n_blk * H * D * 2);

    ws.d_threshold = reinterpret_cast<float*>(p + off);
    off += align256(n_blk * H * 4);

    ws.d_lse = reinterpret_cast<float*>(p + off);
    off += align256((size_t)max_seq_len * H * 4);

    ws.d_kc_mean = reinterpret_cast<float*>(p + off);
    off += align256((size_t)H * D * 4);

    ws.d_kc_var = reinterpret_cast<float*>(p + off);
    off += align256((size_t)H * D * 4);

    ws.d_q_bar = reinterpret_cast<float*>(p + off);
    off += align256(n_blk * H * D * 4);

    ws.d_exact_mask = reinterpret_cast<uint8_t*>(p + off);
    return ws;
}

void SolAttnRunner::run(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    __nv_bfloat16* d_o, const Workspace& ws,
    int S, int video_start, float tau, cudaStream_t stream) {
    const int H = 56;
    const float scale = 1.0f / std::sqrt(128.0f);
    int n_blk = (S + 63) / 64;

    launch_sol_attn_preprocess(
        d_q, d_k, d_v, ws.d_kc, ws.d_vc,
        ws.d_kc_mean, ws.d_kc_var, ws.d_threshold,
        S, H, scale, tau, stream);

    if (video_start > 0) {
        int sink_end = (video_start + 63) / 64;
        if (sink_end > n_blk) sink_end = n_blk;
        launch_build_exact_block_mask(ws.d_exact_mask, n_blk, sink_end, stream);
    }

    run_kernel_only(d_q, d_k, d_v, d_o, ws, S, video_start, stream);
}

void SolAttnRunner::run_kernel_only(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    __nv_bfloat16* d_o, const Workspace& ws,
    int S, int video_start, cudaStream_t stream) {
    if (!impl_->loaded) init();

    const int H = 56;
    const int D = 128;
    const float scale = 1.0f / std::sqrt(128.0f);
    int n_blk = (S + 63) / 64;
    int64_t b_stride_tok = (int64_t)S * H * D;
    int64_t b_stride_blk = (int64_t)n_blk * H * D;
    int64_t b_stride_thr = (int64_t)n_blk * H;
    int64_t b_stride_lse = (int64_t)S * H;

    if (video_start > 0) {
        int32_t sink_start_blk = 0;
        int32_t sink_end_blk = (video_start + 63) / 64;
        if (sink_end_blk > n_blk) sink_end_blk = n_blk;

        sol_attn_sm120_masked_Tensor_q_t tq{const_cast<__nv_bfloat16*>(d_q), {S}, {b_stride_tok}};
        sol_attn_sm120_masked_Tensor_k_t tk{const_cast<__nv_bfloat16*>(d_k), {S}, {b_stride_tok}};
        sol_attn_sm120_masked_Tensor_v_t tv{const_cast<__nv_bfloat16*>(d_v), {S}, {b_stride_tok}};
        sol_attn_sm120_masked_Tensor_o_t to{d_o, {S}, {b_stride_tok}};
        sol_attn_sm120_masked_Tensor_kc_t tkc{ws.d_kc, {n_blk}, {b_stride_blk}};
        sol_attn_sm120_masked_Tensor_vc_t tvc{ws.d_vc, {n_blk}, {b_stride_blk}};
        sol_attn_sm120_masked_Tensor_threshold_t tth{ws.d_threshold, {n_blk}, {b_stride_thr}};
        sol_attn_sm120_masked_Tensor_lse_t tlse{ws.d_lse, {S}, {b_stride_lse}};
        sol_attn_sm120_masked_Tensor_exact_block_mask_t tmask{ws.d_exact_mask, {n_blk}};

        int32_t rc = cute_dsl_sol_attn_sm120_masked_wrapper(
            &impl_->mod_masked, &tq, &tk, &tv, &to, &tkc, &tvc, &tth, &tlse,
            scale, sink_start_blk, sink_end_blk, &tmask, stream);
        if (rc != 0) {
            fprintf(stderr, "[iie-h3-c] Sol-Attn SM120 masked kernel failed: rc=%d (S=%d)\n", rc, S);
            abort();
        }
    } else {
        sol_attn_sm120_unmasked_Tensor_q_t tq{const_cast<__nv_bfloat16*>(d_q), {S}, {b_stride_tok}};
        sol_attn_sm120_unmasked_Tensor_k_t tk{const_cast<__nv_bfloat16*>(d_k), {S}, {b_stride_tok}};
        sol_attn_sm120_unmasked_Tensor_v_t tv{const_cast<__nv_bfloat16*>(d_v), {S}, {b_stride_tok}};
        sol_attn_sm120_unmasked_Tensor_o_t to{d_o, {S}, {b_stride_tok}};
        sol_attn_sm120_unmasked_Tensor_kc_t tkc{ws.d_kc, {n_blk}, {b_stride_blk}};
        sol_attn_sm120_unmasked_Tensor_vc_t tvc{ws.d_vc, {n_blk}, {b_stride_blk}};
        sol_attn_sm120_unmasked_Tensor_threshold_t tth{ws.d_threshold, {n_blk}, {b_stride_thr}};
        sol_attn_sm120_unmasked_Tensor_lse_t tlse{ws.d_lse, {S}, {b_stride_lse}};

        int32_t rc = cute_dsl_sol_attn_sm120_unmasked_wrapper(
            &impl_->mod_unmasked, &tq, &tk, &tv, &to, &tkc, &tvc, &tth, &tlse,
            scale, n_blk, n_blk, stream);
        if (rc != 0) {
            fprintf(stderr, "[iie-h3-c] Sol-Attn SM120 unmasked kernel failed: rc=%d (S=%d)\n", rc, S);
            abort();
        }
    }
}

} // namespace iie_h3
