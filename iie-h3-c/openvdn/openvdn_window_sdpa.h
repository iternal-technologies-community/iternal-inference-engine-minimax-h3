#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_openvdn {

// Chunk descriptor for zero-copy split-KV online-LSE window softmax
struct WindowChunkDesc {
    int32_t q_start;      // start row in [0..T) of contiguous query slice
    int32_t q_len;        // number of query rows in this chunk
    int32_t win_k_start;  // start row in [0..T) of contiguous window KV slice (zero-copy!)
    int32_t win_k_len;    // number of window KV rows
    int32_t ext_k_start;  // start row in KV_extra [frame0 | globals | frameF-1] (zero-copy slice!)
    int32_t ext_k_len;    // number of extra KV rows (0 -> skip Block 2!)
};

// Zero-Copy Online-LSE cuDNN 9.20 Local Window Softmax Runner for OpenVDN sm_121.
// Eliminates PyTorch's 11.5-20 GiB per-layer `kv_gather` copies and replaces FA2-lineage
// `varlen_attn` with 96.7%-ceiling cuDNN 9.20 BTHD SDPA + 1-pass Online-LSE merge!
class CudnnWindowSdpaRunner {
public:
    CudnnWindowSdpaRunner();
    ~CudnnWindowSdpaRunner();
    CudnnWindowSdpaRunner(const CudnnWindowSdpaRunner&) = delete;
    CudnnWindowSdpaRunner& operator=(const CudnnWindowSdpaRunner&) = delete;

    void init();
    void destroy();

    // Direct single-call BTHD SDPA (optional FP32 LSE output [H, S_q])
    void run_sdpa_bthd(
        const __nv_bfloat16* d_q, // [S_q, H, D]
        const __nv_bfloat16* d_k, // [S_kv, H, D]
        const __nv_bfloat16* d_v, // [S_kv, H, D]
        __nv_bfloat16*       d_o, // [S_q, H, D]
        float*               d_lse, // [H, S_q] FP32 or nullptr
        int S_q, int S_kv, int H, int D, float scale,
        cudaStream_t stream);

    // Full OpenVDN window softmax ([T, H, D] BF16 -> [T, H, D] BF16) with ZERO full KV copy:
    //   1. Dense-Q leg: gather `dense_q_idx[0..n_dense_q)` -> cuDNN SDPA vs full K/V -> scatter into out
    //   2. Gather `KV_extra` ONCE per layer (`extra_kv_idx[0..n_extra_kv)` = [frame0 | globals | frameF-1])
    //   3. For each chunk in `chunks[0..n_chunks)`:
    //        - Block 1: cuDNN SDPA(Q[q0:q1], K[w0:w1], V[w0:w1]) -> (out[q0:q1], LSE1)
    //        - Block 2: cuDNN SDPA(Q[q0:q1], K_extra[e0:e1], V_extra[e0:e1]) -> (O2, LSE2)
    //        - Online-LSE merge in-place into out[q0:q1]!
    void run_window_softmax(
        const __nv_bfloat16*   d_q,
        const __nv_bfloat16*   d_k,
        const __nv_bfloat16*   d_v,
        __nv_bfloat16*         d_out,
        int T, int H, int D, float scale,
        const int32_t*         d_dense_q_idx, int n_dense_q,
        const int32_t*         d_extra_kv_idx, int n_extra_kv,
        const WindowChunkDesc* h_chunks, int n_chunks,
        cudaStream_t           stream);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace iie_openvdn
