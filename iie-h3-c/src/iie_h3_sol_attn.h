#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_h3 {

// Native C++/CUDA Sol-Attn SM120 Runner (CuTe AOT + CUDA Preprocess — ZERO Python/Triton!).
class SolAttnRunner {
public:
    SolAttnRunner();
    ~SolAttnRunner();
    SolAttnRunner(const SolAttnRunner&) = delete;
    SolAttnRunner& operator=(const SolAttnRunner&) = delete;

    void init();
    void destroy();

    // Scratch memory needed for a given max sequence length S:
    //   kc [N_blk, H, 128] BF16 + vc [N_blk, H, 128] BF16
    //   + threshold [N_blk, H] FP32 + lse [S, H] FP32
    //   + kc_mean [H, 128] FP32 + kc_var [H, 128] FP32 + exact_mask [N_blk] uint8
    struct Workspace {
        __nv_bfloat16* d_kc = nullptr;        // [N_blk, 56, 128] BF16
        __nv_bfloat16* d_vc = nullptr;        // [N_blk, 56, 128] BF16
        float*         d_threshold = nullptr; // [N_blk, 56] FP32
        float*         d_lse = nullptr;       // [S, 56] FP32
        float*         d_kc_mean = nullptr;   // [56, 128] FP32
        float*         d_kc_var = nullptr;    // [56, 128] FP32
        float*         d_q_bar = nullptr;     // [N_blk, 56, 128] FP32 (for fused QKV+SolPre!)
        uint8_t*       d_exact_mask = nullptr;// [N_blk] uint8
    };

    static size_t workspace_bytes(int max_seq_len, int H = 56, int D = 128);
    static Workspace slice_workspace(void* base_ptr, int max_seq_len, int H = 56, int D = 128);

    // Run full preprocess + SolAttnForwardSm120 directly on `stream` (100% CUDA Graph safe!).
    // If `video_start > 0`, enforces the Exact-Prefix Safety Contract:
    //   sink_start_block = 0, sink_end_block = ceil(video_start / 64),
    //   exact_block_mask[0 .. sink_end_block - 1] = 1.
    void run(
        const __nv_bfloat16* d_q, // [1, S, 56, 128] BF16 BTHD
        const __nv_bfloat16* d_k,
        const __nv_bfloat16* d_v,
        __nv_bfloat16*       d_o,
        const Workspace&     ws,
        int                  S,
        int                  video_start,
        float                tau,
        cudaStream_t         stream);

    // Run ONLY the CuTe AOT kernel (when preprocess was already called / for microbenchmarking)
    void run_kernel_only(
        const __nv_bfloat16* d_q,
        const __nv_bfloat16* d_k,
        const __nv_bfloat16* d_v,
        __nv_bfloat16*       d_o,
        const Workspace&     ws,
        int                  S,
        int                  video_start,
        cudaStream_t         stream);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace iie_h3
