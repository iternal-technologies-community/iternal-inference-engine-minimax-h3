// iie_h3_engine.cu — Complete 50-Layer Bare-Metal C++/CUDA MiniMax-H3 33B Engine (`libiie_h3_c.so`)
//
// Features:
//   - Single 24.52 GiB contiguous GPU WeightArena (O_DIRECT 6-thread loader + in-place preset reload)
//   - Persistent 2-slab aliased scratch arena (<= 6.1 GiB at max_seq_len=60000 -> <= 30.6 GiB total!)
//   - Cached 2-layer BF16 TokenRefiner + 3D Partial RoPE precomputation
//   - Boundary blocks {0, 1, 48, 49}: Pure BF16 + cuDNN 9.20 zero-transpose BTHD SDPA (96.7% ceiling)
//   - Middle blocks {2..47}: Zero-host-sync dynamic FP8 (qkv, to_out, fused SM89 FC1+SwiGLU) + Pure BF16 fc2
//     + Rank-24 FoldedAdaLN (FP32 bias acc) + Fused GateRes+Norm+DynFP8 + 1-warp Fused QKV+RoPE+SolPre
//     + CuTe AOT SolAttnForwardSm120 with Exact-Prefix Safety Contract (video_start)
//   - Runtime-tunable Exp E1 audio-only music abliteration (0.0 | 1.0 | 1.25 via device scalar)
//   - Full GPU GeoShrink + PoSTCache + data-ward '+' MiniMaxH3 Euler solver
//   - Per-(geometry, sparse) CUDA Graph capture & replay with fixed M_t=4 timestep padding
#include "iie_h3_api.h"
#include "iie_h3_format.h"
#include "iie_h3_loader.cuh"
#include "iie_h3_cublaslt.cuh"
#include "iie_h3_kernels.cuh"
#include "iie_h3_sol_preprocess.cuh"
#include "iie_h3_sol_attn.h"
#include "iie_h3_cudnn_sdpa.h"
#include "iie_h3_fc1_swiglu.h"
#include "iie_h3_solver.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace iie_h3;

namespace {

static constexpr size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

struct GraphKey {
    int seq_len;
    int num_text;
    int num_video;
    int num_audio;
    int v_start;
    int a_start;
    int video_start;
    int use_sparse;
    int m_t;
    bool operator==(const GraphKey& o) const {
        return seq_len == o.seq_len && num_text == o.num_text &&
               num_video == o.num_video && num_audio == o.num_audio &&
               v_start == o.v_start && a_start == o.a_start &&
               video_start == o.video_start && use_sparse == o.use_sparse && m_t == o.m_t;
    }
};

struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const {
        uint64_t h = (uint64_t)k.seq_len * 1315423911ULL;
        h ^= (uint64_t)k.num_text * 2654435761ULL;
        h ^= (uint64_t)k.num_video * 97531ULL;
        h ^= (uint64_t)k.num_audio * 7919ULL;
        h ^= (uint64_t)(k.v_start * 31 + k.a_start) * 104729ULL;
        h ^= (uint64_t)(k.video_start * 17 + k.use_sparse * 3 + k.m_t) * 65537ULL;
        return (size_t)h;
    }
};

struct CachedGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

static uint64_t fnv1a_64(const void* data, size_t bytes) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    // Stride-sample + full edge coverage for fast (<0.3 ms) exact-enough cache check,
    // actually 5 MB sequential 64-bit FNV takes <0.5 ms on Grace ARMv9! Hash 8-byte words!
    const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
    size_t nw = bytes >> 3;
    for (size_t i = 0; i < nw; ++i) {
        h ^= w[i];
        h *= 1099511628211ULL;
    }
    for (size_t i = nw << 3; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

__global__ void set_f32_1_kernel(float* dst, float v0) {
    dst[0] = v0;
}

__global__ void set_f32_4_kernel(float* dst, float v0, float v1, float v2, float v3) {
    dst[0] = v0;
    dst[1] = v1;
    dst[2] = v2;
    dst[3] = v3;
}

} // namespace

struct iie_h3_engine {
    iie_h3_params_t params{};
    std::string model_path;
    std::string model_info_str;

    WeightArena arena;
    LtGemmCache gemm;
    CudnnSdpaRunner cudnn_sdpa;
    SolAttnRunner sol_attn;
    cudaStream_t stream = nullptr;

    // Persistent aliased scratch arena
    uint8_t* d_scratch = nullptr;
    size_t scratch_bytes = 0;
    int max_seq_len = 0;
    int max_text_len = 4096;
    int max_audio_len = 8192;

    // Permanent views inside d_scratch
    __nv_bfloat16* d_x = nullptr;             // [M_max, 5376] BF16
    __nv_bfloat16* d_cos96 = nullptr;         // [M_max, 96] BF16
    __nv_bfloat16* d_sin96 = nullptr;         // [M_max, 96] BF16
    __nv_bfloat16* d_text_cached = nullptr;   // [max_text, 5376] BF16
    __nv_bfloat16* d_mod_buf[2] = {nullptr, nullptr}; // 2 x [8, 96768] BF16
    __nv_bfloat16* d_norm_out_mod = nullptr;  // [8, 10752] BF16
    float*         d_norm_out_f32 = nullptr;  // [8, 10752] FP32
    __nv_bfloat16* d_z = nullptr;             // [8, 24] BF16
    __nv_bfloat16* d_temb_silu_bf16 = nullptr;// [8, 2688] BF16
    float*         d_temb_f32 = nullptr;      // [8, 2688] FP32
    float*         d_t_freq = nullptr;        // [8, 256] FP32
    float*         d_t_h = nullptr;           // [8, 5376] FP32
    float*         d_unique_ts = nullptr;     // [8] FP32

    int32_t*       d_t_idx = nullptr;         // [max_text]
    int32_t*       d_v_idx = nullptr;         // [M_max]
    int32_t*       d_a_idx = nullptr;         // [max_audio]
    int32_t*       d_ts_idx = nullptr;        // [M_max]
    int32_t*       d_adaln_idx = nullptr;     // [M_max]
    uint8_t*       d_token_tags = nullptr;    // [M_max]
    uint8_t*       d_row_class = nullptr;     // [M_max]
    int32_t*       d_class_to_ts = nullptr;   // [4]
    double*        d_pos_f64 = nullptr;       // [M_max, 3]

    float*         d_rms_inv = nullptr;       // [M_max]
    uint32_t*      d_amax_bits = nullptr;     // [1]
    float*         d_scale_a = nullptr;       // [1]
    float*         d_inv_scale_a = nullptr;   // [1]
    float*         d_e1_alpha = nullptr;      // [1]
    double*        d_dot3 = nullptr;          // [3]
    uint8_t*       d_exact_mask_perm = nullptr; // [max_N_blk] permanent (NEVER aliased in Slab B!)

    // Latent + velocity + GeoShrink/PoSTCache solver buffers
    float*         d_v_rows = nullptr;        // [M_max, 96] FP32
    float*         d_a_rows = nullptr;        // [max_audio, 32] FP32
    float*         d_v_vel = nullptr;         // [M_max, 96] FP32
    float*         d_a_vel = nullptr;         // [max_audio, 32] FP32
    float*         d_v_hist[3] = {nullptr, nullptr, nullptr}; // 3 x [M_max, 96] FP32
    float*         d_a_hist[3] = {nullptr, nullptr, nullptr}; // 3 x [max_audio, 32] FP32
    float*         d_v_hat = nullptr;         // [M_max, 96] FP32
    float*         d_a_hat = nullptr;         // [max_audio, 32] FP32

    // Slab A (aliases d_qkv_out [2.58 GB] <-> d_attn_out [0.86 GB] <-> d_gate_bf16 [1.72 GB] <-> d_gather_f32 [1.29 GB])
    uint8_t*       d_slab_a = nullptr;
    __nv_bfloat16* d_qkv_out = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_gate_bf16 = nullptr;
    float*         d_gather_f32 = nullptr;

    // Slab B (Attention view: Q+K+V+SolWS [2.79 GB] <-> Linear/FFN view: branch+x_norm+swiglu_out [3.01 GB])
    uint8_t*       d_slab_b = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    SolAttnRunner::Workspace sol_ws{};
    __nv_bfloat16* d_branch = nullptr;
    __nv_bfloat16* d_x_norm = nullptr;
    __nv_fp8_e4m3* d_x_fp8 = nullptr;
    __nv_fp8_e4m3* d_attn_fp8 = nullptr;
    __nv_bfloat16* d_swiglu_out = nullptr;

    // E1 block hook lookup table (block_idx -> offset into arena, UINT64_MAX if none)
    uint64_t e1_block_u_off[IIE_H3_NUM_LAYERS];

    // TokenRefiner host hash cache
    bool has_cached_text = false;
    int cached_num_text = 0;
    uint64_t cached_text_hash = 0;

    // Cached CUDA Graphs
    std::unordered_map<GraphKey, CachedGraph, GraphKeyHash> graph_cache;

    void clear_graphs() {
        for (auto& kv : graph_cache) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        graph_cache.clear();
    }

    void rebuild_e1_table() {
        for (int i = 0; i < IIE_H3_NUM_LAYERS; ++i) e1_block_u_off[i] = UINT64_MAX;
        if (arena.has_e1) {
            for (uint32_t h = 0; h < arena.e1.num_block_hooks && h < IIE_H3_E1_MAX_HOOKS; ++h) {
                int bi = arena.e1.hook_blocks[h];
                if (bi >= 0 && bi < IIE_H3_NUM_LAYERS) {
                    e1_block_u_off[bi] = arena.e1.block_u_off[h];
                }
            }
        }
    }

    void update_model_info() {
        char buf[1024];
        snprintf(buf, sizeof(buf),
                 "tag=%s | layers=%u | weight_arena=%.2f GiB | scratch=%.2f GiB | max_S=%d | e1=%s | cold_load=%.0f ms",
                 arena.header.model_tag, arena.header.num_layers,
                 (double)arena.arena_bytes / (1024.0 * 1024.0 * 1024.0),
                 (double)scratch_bytes / (1024.0 * 1024.0 * 1024.0),
                 max_seq_len, arena.has_e1 ? "yes" : "no", arena.cold_load_ms);
        model_info_str = buf;
    }

    bool allocate_scratch(int req_max_seq, int req_max_text = 4096, int req_max_audio = 8192) {
        int M_max = (req_max_seq + 15) & ~15;
        if (M_max < 1024) M_max = 1024;
        if (req_max_text < 4096) req_max_text = 4096;
        if (req_max_audio < 8192) req_max_audio = 8192;

        if (d_scratch && M_max <= max_seq_len && req_max_text <= max_text_len && req_max_audio <= max_audio_len) {
            return true;
        }

        clear_graphs();
        if (d_scratch) { cudaFree(d_scratch); d_scratch = nullptr; scratch_bytes = 0; }

        max_seq_len = M_max;
        max_text_len = req_max_text;
        max_audio_len = req_max_audio;

        const size_t D = IIE_H3_HIDDEN_SIZE;      // 5376
        const size_t ATTN_D = IIE_H3_ATTN_DIM;    // 7168
        const size_t QKV_D = IIE_H3_QKV_DIM;      // 21504
        const size_t FFN = IIE_H3_FFN_DIM;        // 14336

        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = align256(off + bytes);
            return cur;
        };

        // Permanent buffers
        size_t o_x            = alloc((size_t)M_max * D * 2);
        size_t o_cos96        = alloc((size_t)M_max * 96 * 2);
        size_t o_sin96        = alloc((size_t)M_max * 96 * 2);
        size_t o_text_cached  = alloc((size_t)max_text_len * D * 2);
        size_t o_mod0         = alloc((size_t)8 * IIE_H3_ADALN_OUT_DIM * 2);
        size_t o_mod1         = alloc((size_t)8 * IIE_H3_ADALN_OUT_DIM * 2);
        size_t o_norm_out_mod = alloc((size_t)8 * (2 * D) * 2);
        size_t o_norm_out_f32 = alloc((size_t)8 * (2 * D) * 4);
        size_t o_z            = alloc((size_t)8 * IIE_H3_ADALN_RANK * 2);
        size_t o_temb_s_bf16  = alloc((size_t)8 * IIE_H3_TIME_EMBED_DIM * 2);
        size_t o_temb_f32     = alloc((size_t)8 * IIE_H3_TIME_EMBED_DIM * 4);
        size_t o_t_freq       = alloc((size_t)8 * IIE_H3_FREQ_DIM * 4);
        size_t o_t_h          = alloc((size_t)8 * IIE_H3_TIME_EMBED_HIDDEN * 4);
        size_t o_unique_ts    = alloc((size_t)8 * 4);

        size_t o_t_idx        = alloc((size_t)max_text_len * 4);
        size_t o_v_idx        = alloc((size_t)M_max * 4);
        size_t o_a_idx        = alloc((size_t)max_audio_len * 4);
        size_t o_ts_idx       = alloc((size_t)M_max * 4);
        size_t o_adaln_idx    = alloc((size_t)M_max * 4);
        size_t o_token_tags   = alloc((size_t)M_max);
        size_t o_row_class    = alloc((size_t)M_max);
        size_t o_class_to_ts  = alloc(4 * 4);
        size_t o_pos_f64      = alloc((size_t)M_max * 3 * 8);

        size_t o_rms_inv      = alloc((size_t)M_max * 4);
        size_t o_amax_bits    = alloc(4);
        size_t o_scale_a      = alloc(4);
        size_t o_inv_scale_a  = alloc(4);
        size_t o_e1_alpha     = alloc(4);
        size_t o_dot3         = alloc(3 * 8);
        size_t o_exact_mask   = alloc((size_t)((M_max + 63) / 64));

        size_t o_v_rows       = alloc((size_t)M_max * IIE_H3_VIDEO_PATCH_DIM * 4);
        size_t o_a_rows       = alloc((size_t)max_audio_len * IIE_H3_AUDIO_IN_CHANNELS * 4);
        size_t o_v_vel        = alloc((size_t)M_max * IIE_H3_VIDEO_PATCH_DIM * 4);
        size_t o_a_vel        = alloc((size_t)max_audio_len * IIE_H3_AUDIO_IN_CHANNELS * 4);
        size_t o_v_h0         = alloc((size_t)M_max * IIE_H3_VIDEO_PATCH_DIM * 4);
        size_t o_v_h1         = alloc((size_t)M_max * IIE_H3_VIDEO_PATCH_DIM * 4);
        size_t o_v_h2         = alloc((size_t)M_max * IIE_H3_VIDEO_PATCH_DIM * 4);
        size_t o_a_h0         = alloc((size_t)max_audio_len * IIE_H3_AUDIO_IN_CHANNELS * 4);
        size_t o_a_h1         = alloc((size_t)max_audio_len * IIE_H3_AUDIO_IN_CHANNELS * 4);
        size_t o_a_h2         = alloc((size_t)max_audio_len * IIE_H3_AUDIO_IN_CHANNELS * 4);
        size_t o_v_hat        = alloc((size_t)M_max * IIE_H3_VIDEO_PATCH_DIM * 4);
        size_t o_a_hat        = alloc((size_t)max_audio_len * IIE_H3_AUDIO_IN_CHANNELS * 4);

        // Slab A: max(d_qkv_out, d_attn_out, d_gate_bf16, d_gather_f32)
        size_t slab_a_bytes = std::max({
            (size_t)M_max * QKV_D * 2,
            (size_t)M_max * FFN * 2,
            (size_t)M_max * D * 4
        });
        size_t o_slab_a = alloc(slab_a_bytes);

        // Slab B: max(Q+K+V+SolWS, branch + x_norm + swiglu_out)
        size_t sol_ws_sz = SolAttnRunner::workspace_bytes(M_max, IIE_H3_NUM_HEADS, IIE_H3_HEAD_DIM);
        size_t view1_bytes = align256((size_t)M_max * ATTN_D * 2) * 3 + align256(sol_ws_sz);
        size_t off_branch = 0;
        size_t off_xnorm  = align256((size_t)M_max * D * 2);
        size_t off_swiglu = off_xnorm + align256((size_t)M_max * D * 2);
        size_t view2_bytes = off_swiglu + align256(std::max((size_t)M_max * FFN * 2, (size_t)M_max * ATTN_D));
        size_t slab_b_bytes = std::max(view1_bytes, view2_bytes);
        size_t o_slab_b = alloc(slab_b_bytes);

        scratch_bytes = off;
        cudaError_t ce = cudaMalloc(&d_scratch, scratch_bytes);
        if (ce != cudaSuccess) {
            fprintf(stderr, "[iie-h3-c] Scratch cudaMalloc(%.2f GiB) failed: %s\n",
                    (double)scratch_bytes / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(ce));
            return false;
        }

        auto p = [&](size_t offset) -> uint8_t* { return d_scratch + offset; };
        d_x              = reinterpret_cast<__nv_bfloat16*>(p(o_x));
        d_cos96          = reinterpret_cast<__nv_bfloat16*>(p(o_cos96));
        d_sin96          = reinterpret_cast<__nv_bfloat16*>(p(o_sin96));
        d_text_cached    = reinterpret_cast<__nv_bfloat16*>(p(o_text_cached));
        d_mod_buf[0]     = reinterpret_cast<__nv_bfloat16*>(p(o_mod0));
        d_mod_buf[1]     = reinterpret_cast<__nv_bfloat16*>(p(o_mod1));
        d_norm_out_mod   = reinterpret_cast<__nv_bfloat16*>(p(o_norm_out_mod));
        d_norm_out_f32   = reinterpret_cast<float*>(p(o_norm_out_f32));
        d_z              = reinterpret_cast<__nv_bfloat16*>(p(o_z));
        d_temb_silu_bf16 = reinterpret_cast<__nv_bfloat16*>(p(o_temb_s_bf16));
        d_temb_f32       = reinterpret_cast<float*>(p(o_temb_f32));
        d_t_freq         = reinterpret_cast<float*>(p(o_t_freq));
        d_t_h            = reinterpret_cast<float*>(p(o_t_h));
        d_unique_ts      = reinterpret_cast<float*>(p(o_unique_ts));

        d_t_idx          = reinterpret_cast<int32_t*>(p(o_t_idx));
        d_v_idx          = reinterpret_cast<int32_t*>(p(o_v_idx));
        d_a_idx          = reinterpret_cast<int32_t*>(p(o_a_idx));
        d_ts_idx         = reinterpret_cast<int32_t*>(p(o_ts_idx));
        d_adaln_idx      = reinterpret_cast<int32_t*>(p(o_adaln_idx));
        d_token_tags     = reinterpret_cast<uint8_t*>(p(o_token_tags));
        d_row_class      = reinterpret_cast<uint8_t*>(p(o_row_class));
        d_class_to_ts    = reinterpret_cast<int32_t*>(p(o_class_to_ts));
        d_pos_f64        = reinterpret_cast<double*>(p(o_pos_f64));

        d_rms_inv        = reinterpret_cast<float*>(p(o_rms_inv));
        d_amax_bits      = reinterpret_cast<uint32_t*>(p(o_amax_bits));
        d_scale_a        = reinterpret_cast<float*>(p(o_scale_a));
        d_inv_scale_a    = reinterpret_cast<float*>(p(o_inv_scale_a));
        d_e1_alpha       = reinterpret_cast<float*>(p(o_e1_alpha));
        d_dot3           = reinterpret_cast<double*>(p(o_dot3));
        d_exact_mask_perm = p(o_exact_mask);

        d_v_rows         = reinterpret_cast<float*>(p(o_v_rows));
        d_a_rows         = reinterpret_cast<float*>(p(o_a_rows));
        d_v_vel          = reinterpret_cast<float*>(p(o_v_vel));
        d_a_vel          = reinterpret_cast<float*>(p(o_a_vel));
        d_v_hist[0]      = reinterpret_cast<float*>(p(o_v_h0));
        d_v_hist[1]      = reinterpret_cast<float*>(p(o_v_h1));
        d_v_hist[2]      = reinterpret_cast<float*>(p(o_v_h2));
        d_a_hist[0]      = reinterpret_cast<float*>(p(o_a_h0));
        d_a_hist[1]      = reinterpret_cast<float*>(p(o_a_h1));
        d_a_hist[2]      = reinterpret_cast<float*>(p(o_a_h2));
        d_v_hat          = reinterpret_cast<float*>(p(o_v_hat));
        d_a_hat          = reinterpret_cast<float*>(p(o_a_hat));

        // Slab A pointers
        d_slab_a         = p(o_slab_a);
        d_qkv_out        = reinterpret_cast<__nv_bfloat16*>(d_slab_a);
        d_attn_out       = reinterpret_cast<__nv_bfloat16*>(d_slab_a);
        d_gate_bf16      = reinterpret_cast<__nv_bfloat16*>(d_slab_a);
        d_gather_f32     = reinterpret_cast<float*>(d_slab_a);

        // Slab B pointers (View 1: Attention, View 2: Linear/FFN)
        d_slab_b         = p(o_slab_b);
        size_t qkv_one   = align256((size_t)M_max * ATTN_D * 2);
        d_q              = reinterpret_cast<__nv_bfloat16*>(d_slab_b);
        d_k              = reinterpret_cast<__nv_bfloat16*>(d_slab_b + qkv_one);
        d_v              = reinterpret_cast<__nv_bfloat16*>(d_slab_b + 2 * qkv_one);
        sol_ws           = SolAttnRunner::slice_workspace(d_slab_b + 3 * qkv_one, M_max, IIE_H3_NUM_HEADS, IIE_H3_HEAD_DIM);
        // CRITICAL: keep d_exact_mask in permanent memory (never overwritten by d_swiglu_out in Slab B!)
        sol_ws.d_exact_mask = d_exact_mask_perm;

        d_branch         = reinterpret_cast<__nv_bfloat16*>(d_slab_b + off_branch);
        d_x_norm         = reinterpret_cast<__nv_bfloat16*>(d_slab_b + off_xnorm);
        d_x_fp8          = reinterpret_cast<__nv_fp8_e4m3*>(d_slab_b + off_xnorm);
        d_attn_fp8       = reinterpret_cast<__nv_fp8_e4m3*>(d_slab_b + off_swiglu);
        d_swiglu_out     = reinterpret_cast<__nv_bfloat16*>(d_slab_b + off_swiglu);

        IIE_CUDA_CHECK(cudaMemset(d_amax_bits, 0, sizeof(uint32_t)));
        has_cached_text = false;
        update_model_info();
        fprintf(stderr, "[iie-h3-c] Allocated persistent aliased scratch: %.2f GiB (max_S=%d, total=%.2f GiB)\n",
                (double)scratch_bytes / (1024.0 * 1024.0 * 1024.0), M_max,
                (double)(arena.arena_bytes + scratch_bytes + gemm.ws_bytes) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    // Run 2-layer TokenRefiner ONCE per prompt (caches d_text_cached across identical enc_bf16)
    double ensure_refined_text(const uint16_t* enc_bf16, int num_text) {
        if (num_text <= 0) return 0.0;
        uint64_t h = fnv1a_64(enc_bf16, (size_t)num_text * IIE_H3_TEXT_DIM * 2);
        if (has_cached_text && cached_num_text == num_text && cached_text_hash == h) {
            return 0.0;
        }
        auto t0 = std::chrono::steady_clock::now();
        const int D = IIE_H3_HIDDEN_SIZE;
        const int H = IIE_H3_NUM_HEADS;
        const int ATTN_D = IIE_H3_ATTN_DIM;
        const int QKV_D = IIE_H3_QKV_DIM;
        const int FFN = IIE_H3_FFN_DIM;

        // Upload enc_bf16 [num_text, 5120] -> d_x_norm (Slab B), project via context_embedder (FP32 bias acc!) -> d_text_cached
        IIE_CUDA_CHECK(cudaMemcpyAsync(d_x_norm, enc_bf16, (size_t)num_text * IIE_H3_TEXT_DIM * 2, cudaMemcpyHostToDevice, stream));
        gemm.run_gemm(num_text, D, IIE_H3_TEXT_DIM, 3,
                      arena.ptr<void>(arena.globals.context_embed_w_off),
                      d_x_norm, d_gather_f32, nullptr, nullptr, stream);
        launch_f32_add_bf16_bias_to_bf16(d_gather_f32,
                                         arena.ptr<__nv_bfloat16>(arena.globals.context_embed_b_off),
                                         d_text_cached, num_text, D, stream);

        cudnn_sdpa.prepare(num_text, H, IIE_H3_HEAD_DIM);

        for (int rl = 0; rl < IIE_H3_NUM_REFINER_LAYERS; ++rl) {
            const IieH3RefinerBlockDesc& rb = arena.refiner.blocks[rl];
            // Attention subblock (no RoPE, plain RMSNorm, pure BF16)
            launch_rmsnorm_bf16(d_text_cached, arena.ptr<__nv_bfloat16>(rb.norm1_w_off), d_x_norm,
                                num_text, D, arena.header.norm_eps, stream);
            gemm.run_gemm(num_text, QKV_D, D, 1, arena.ptr<void>(rb.qkv_w_off), d_x_norm, d_qkv_out, nullptr, nullptr, stream);
            launch_qkv_split_qknorm_rope(d_qkv_out,
                                         arena.ptr<__nv_bfloat16>(rb.norm_q_w_off),
                                         arena.ptr<__nv_bfloat16>(rb.norm_k_w_off),
                                         nullptr, nullptr,
                                         d_q, d_k, d_v, num_text, H, IIE_H3_HEAD_DIM, arena.header.qk_norm_eps, stream);
            cudnn_sdpa.run_bthd_bf16(d_q, d_k, d_v, d_attn_out, num_text, H, IIE_H3_HEAD_DIM, stream);
            gemm.run_gemm(num_text, D, ATTN_D, 1, arena.ptr<void>(rb.out_w_off), d_attn_out, d_branch, nullptr, nullptr, stream);
            launch_residual_add_bf16(d_text_cached, d_branch, (size_t)num_text * D, stream);

            // FFN subblock (split-half BF16 FC1 + SwiGLU -> FC2)
            launch_rmsnorm_bf16(d_text_cached, arena.ptr<__nv_bfloat16>(rb.norm2_w_off), d_x_norm,
                                num_text, D, arena.header.norm_eps, stream);
            const __nv_bfloat16* fc1_val_w  = arena.ptr<__nv_bfloat16>(rb.fc1_w_off);
            const __nv_bfloat16* fc1_gate_w = fc1_val_w + (size_t)FFN * D;
            gemm.run_gemm(num_text, FFN, D, 1, fc1_val_w,  d_x_norm, d_swiglu_out, nullptr, nullptr, stream);
            gemm.run_gemm(num_text, FFN, D, 1, fc1_gate_w, d_x_norm, d_gate_bf16,  nullptr, nullptr, stream);
            launch_swiglu_split_bf16_inplace(d_swiglu_out, d_gate_bf16, num_text, num_text, FFN, stream);
            gemm.run_gemm(num_text, D, FFN, 1, arena.ptr<void>(rb.fc2_w_off), d_swiglu_out, d_branch, nullptr, nullptr, stream);
            launch_residual_add_bf16(d_text_cached, d_branch, (size_t)num_text * D, stream);
        }

        // Final norm on refiner output
        launch_rmsnorm_bf16(d_text_cached, arena.ptr<__nv_bfloat16>(arena.refiner.final_norm_w_off),
                            d_text_cached, num_text, D, arena.header.final_norm_eps, stream);
        IIE_CUDA_CHECK(cudaStreamSynchronize(stream));

        has_cached_text = true;
        cached_num_text = num_text;
        cached_text_hash = h;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Record / execute ONE full 50-layer DiT forward on `stream` (100% CUDA Graph safe when algos & plans are pre-warmed!).
    // Reads: d_text_cached, d_v_rows, d_a_rows, d_cos96, d_sin96, d_t_idx, d_v_idx, d_a_idx,
    //        d_unique_ts[0..M_t), d_ts_idx[0..S), d_adaln_idx[0..S), d_e1_alpha[0].
    // Writes: d_v_vel[0..num_video, 96], d_a_vel[0..num_audio, 32].
    void emit_50layer_forward(
        int S, int num_text, int num_video, int num_audio,
        int a_start, int video_start, int M_t, bool use_sparse,
        cudaStream_t st) {
        const int D = IIE_H3_HIDDEN_SIZE;      // 5376
        const int H = IIE_H3_NUM_HEADS;        // 56
        const int ATTN_D = IIE_H3_ATTN_DIM;    // 7168
        const int QKV_D = IIE_H3_QKV_DIM;      // 21504
        const int FFN = IIE_H3_FFN_DIM;        // 14336
        const int M_pad = (S + 15) & ~15;
        const int N_blk = (S + 63) / 64;
        const int exact_prefix_blks = (video_start > 0) ? std::min(N_blk, (video_start + 63) / 64) : 0;
        const float attn_scale = 1.0f / sqrtf((float)IIE_H3_HEAD_DIM);
        const int N_ag = std::max(0, num_audio - a_start);
        const int rank_k = (arena.has_e1 && params.e1_rank_k > 0)
                           ? std::min(params.e1_rank_k, (int)arena.e1.max_k) : 0;

        // 1. Pack inputs into d_x [S, 5376] BF16
        if (num_text > 0) {
            launch_scatter_rows_bf16(d_text_cached, d_t_idx, d_x, num_text, D, st);
        }
        if (num_video > 0) {
            gemm.run_gemm(num_video, D, IIE_H3_VIDEO_PATCH_DIM, 2,
                          arena.ptr<void>(arena.globals.proj_in_w_off),
                          d_v_rows, d_gather_f32, nullptr, nullptr, st);
            launch_add_bias_silu_f32(d_gather_f32, arena.ptr<float>(arena.globals.proj_in_b_off),
                                     num_video, D, false, st);
            launch_scatter_rows_f32_to_bf16(d_gather_f32, d_v_idx, d_x, num_video, D, st);
        }
        if (num_audio > 0) {
            gemm.run_gemm(num_audio, D, IIE_H3_AUDIO_IN_CHANNELS, 2,
                          arena.ptr<void>(arena.globals.audio_proj_in_w_off),
                          d_a_rows, d_gather_f32, nullptr, nullptr, st);
            launch_add_bias_silu_f32(d_gather_f32, arena.ptr<float>(arena.globals.audio_proj_in_b_off),
                                     num_audio, D, false, st);
            launch_scatter_rows_f32_to_bf16(d_gather_f32, d_a_idx, d_x, num_audio, D, st);
        }

        // 2. Time embedding (FP32) + Rank-24 AdaLN latent z [M_t, 24] BF16
        launch_timestep_embed_f32(d_unique_ts, d_t_freq, M_t, IIE_H3_FREQ_DIM, 10000.0f, st);
        gemm.run_gemm(M_t, IIE_H3_TIME_EMBED_HIDDEN, IIE_H3_FREQ_DIM, 2,
                      arena.ptr<void>(arena.globals.time_fc1_w_off), d_t_freq, d_t_h, nullptr, nullptr, st);
        launch_add_bias_silu_f32(d_t_h, arena.ptr<float>(arena.globals.time_fc1_b_off),
                                 M_t, IIE_H3_TIME_EMBED_HIDDEN, true, st);
        gemm.run_gemm(M_t, IIE_H3_TIME_EMBED_DIM, IIE_H3_TIME_EMBED_HIDDEN, 2,
                      arena.ptr<void>(arena.globals.time_fc2_w_off), d_t_h, d_temb_f32, nullptr, nullptr, st);
        launch_add_bias_silu_f32(d_temb_f32, arena.ptr<float>(arena.globals.time_fc2_b_off),
                                 M_t, IIE_H3_TIME_EMBED_DIM, false, st);
        launch_silu_f32_to_bf16(d_temb_f32, d_temb_silu_bf16, M_t * IIE_H3_TIME_EMBED_DIM, st);
        // z [M_t, 24] = temb_silu_bf16 [M_t, 2688] @ V_24 [24, 2688]^T
        gemm.run_gemm(M_t, IIE_H3_ADALN_RANK, IIE_H3_TIME_EMBED_DIM, 1,
                      arena.ptr<void>(arena.globals.adaln_v_basis_bf16_off),
                      d_temb_silu_bf16, d_z, nullptr, nullptr, st);

        // Prebuild Sol-Attn exact prefix block mask ONCE per step if sparse
        if (use_sparse) {
            launch_build_exact_block_mask(sol_ws.d_exact_mask, N_blk, exact_prefix_blks, st);
        }

        // 3. 50 Transformer Blocks
        bool pending_fp8_res2 = false;
        __nv_bfloat16* d_mod_prev = nullptr;

        for (int b = 0; b < (int)arena.header.num_layers; ++b) {
            const IieH3BlockDesc& blk = arena.blocks[b];
            __nv_bfloat16* d_mod_cur = d_mod_buf[b & 1];

            // Compute Rank-24 FoldedAdaLN [M_t, 96768] BF16 with FP32-accumulated bias!
            for (int m0 = 0; m0 < M_t; m0 += 4) {
                int mc = std::min(4, M_t - m0);
                launch_folded_adaln_gemm_bias_bf16(
                    d_z + (size_t)m0 * IIE_H3_ADALN_RANK,
                    arena.ptr<__nv_bfloat16>(blk.adaln_w_folded_off),
                    arena.ptr<__nv_bfloat16>(blk.adaln_bias_off),
                    d_mod_cur + (size_t)m0 * IIE_H3_ADALN_OUT_DIM,
                    mc, IIE_H3_ADALN_OUT_DIM, IIE_H3_ADALN_RANK, st);
            }

            bool has_e1_here = (rank_k > 0 && N_ag > 0 && e1_block_u_off[b] != UINT64_MAX);
            bool next_is_fp8 = (b + 1 < (int)arena.header.num_layers) && (arena.blocks[b + 1].is_fp8 != 0);

            if (!blk.is_fp8) {
                // ---- Boundary Block ({0, 1, 48, 49}): Pure BF16 (M_pad-aligned GEMMs!) + Dense cuDNN SDPA ----
                if (pending_fp8_res2) {
                    launch_gate_residual_bf16(d_x, d_branch, d_mod_prev, d_adaln_idx, S, D, 6, 5, st);
                    pending_fp8_res2 = false;
                }
                launch_rmsnorm_adaln_bf16(d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off),
                                          d_mod_cur, d_adaln_idx, d_x_norm,
                                          S, M_pad, D, 6, 0, 1, arena.header.norm_eps, st);
                gemm.run_gemm(M_pad, QKV_D, D, 1, arena.ptr<void>(blk.qkv_w_off), d_x_norm, d_qkv_out, nullptr, nullptr, st);
                launch_qkv_split_qknorm_rope(d_qkv_out,
                                             arena.ptr<__nv_bfloat16>(blk.norm_q_w_off),
                                             arena.ptr<__nv_bfloat16>(blk.norm_k_w_off),
                                             d_cos96, d_sin96,
                                             d_q, d_k, d_v, S, H, IIE_H3_HEAD_DIM, arena.header.qk_norm_eps, st);
                cudnn_sdpa.run_bthd_bf16(d_q, d_k, d_v, d_attn_out, S, H, IIE_H3_HEAD_DIM, st);
                // Zero-pad rows [S..M_pad) of d_attn_out? Not needed: out_proj only reads S rows of output via gate_residual(S)!
                gemm.run_gemm(M_pad, D, ATTN_D, 1, arena.ptr<void>(blk.out_w_off), d_attn_out, d_branch, nullptr, nullptr, st);
                launch_gate_residual_bf16(d_x, d_branch, d_mod_cur, d_adaln_idx, S, D, 6, 2, st);

                launch_rmsnorm_adaln_bf16(d_x, arena.ptr<__nv_bfloat16>(blk.norm2_w_off),
                                          d_mod_cur, d_adaln_idx, d_x_norm,
                                          S, M_pad, D, 6, 3, 4, arena.header.norm_eps, st);
                // Split-half BF16 FC1 + SwiGLU (keeps Slab A <= 2.58 GB!)
                const __nv_bfloat16* fc1_val_w  = arena.ptr<__nv_bfloat16>(blk.fc1_w_off);
                const __nv_bfloat16* fc1_gate_w = fc1_val_w + (size_t)FFN * D;
                gemm.run_gemm(M_pad, FFN, D, 1, fc1_val_w,  d_x_norm, d_swiglu_out, nullptr, nullptr, st);
                gemm.run_gemm(M_pad, FFN, D, 1, fc1_gate_w, d_x_norm, d_gate_bf16,  nullptr, nullptr, st);
                launch_swiglu_split_bf16_inplace(d_swiglu_out, d_gate_bf16, S, M_pad, FFN, st);
                gemm.run_gemm(M_pad, D, FFN, 1, arena.ptr<void>(blk.fc2_w_off), d_swiglu_out, d_branch, nullptr, nullptr, st);
                launch_gate_residual_bf16(d_x, d_branch, d_mod_cur, d_adaln_idx, S, D, 6, 5, st);

                if (has_e1_here) {
                    launch_e1_project_bf16(d_x, d_a_idx + a_start,
                                           arena.ptr<float>(e1_block_u_off[b]),
                                           d_e1_alpha, N_ag, D, rank_k, (int)arena.e1.max_k, st);
                }
            } else {
                // ---- Middle Block ({2..47}): Dynamic FP8 + Fused Kernels + Pure BF16 fc2 ----
                if (pending_fp8_res2) {
                    launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(
                        d_x, d_branch, d_mod_prev, d_adaln_idx, 6, 5,
                        arena.ptr<__nv_bfloat16>(blk.norm1_w_off),
                        d_mod_cur, d_adaln_idx, 6, 0, 1,
                        d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a, d_x_fp8,
                        S, M_pad, D, arena.header.norm_eps, st);
                    pending_fp8_res2 = false;
                } else {
                    launch_rmsnorm_adaln_dyn_fp8(
                        d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off),
                        d_mod_cur, d_adaln_idx,
                        d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a, d_x_fp8,
                        S, M_pad, D, 6, 0, 1, arena.header.norm_eps, st);
                }

                // QKV FP8 GEMM
                gemm.run_gemm(M_pad, QKV_D, D, 0,
                              arena.ptr<void>(blk.qkv_w_off), d_x_fp8, d_qkv_out,
                              d_scale_a, arena.ptr<float>(blk.qkv_scale_off), st);

                // QKV Split + QKNorm + RoPE + Attention (Sol-Attn fused on sparse steps, cuDNN on dense)
                if (use_sparse) {
                    launch_qkv_split_qknorm_rope_sol_fused(
                        d_qkv_out,
                        arena.ptr<__nv_bfloat16>(blk.norm_q_w_off),
                        arena.ptr<__nv_bfloat16>(blk.norm_k_w_off),
                        d_cos96, d_sin96,
                        d_q, d_k, d_v,
                        sol_ws.d_kc, sol_ws.d_vc, sol_ws.d_q_bar,
                        sol_ws.d_kc_mean, sol_ws.d_kc_var, sol_ws.d_threshold,
                        S, H, arena.header.qk_norm_eps, attn_scale, params.sol_tau, st);
                    sol_attn.run_kernel_only(d_q, d_k, d_v, d_attn_out, sol_ws, S, video_start, st);
                } else {
                    launch_qkv_split_qknorm_rope(
                        d_qkv_out,
                        arena.ptr<__nv_bfloat16>(blk.norm_q_w_off),
                        arena.ptr<__nv_bfloat16>(blk.norm_k_w_off),
                        d_cos96, d_sin96,
                        d_q, d_k, d_v, S, H, IIE_H3_HEAD_DIM, arena.header.qk_norm_eps, st);
                    cudnn_sdpa.run_bthd_bf16(d_q, d_k, d_v, d_attn_out, S, H, IIE_H3_HEAD_DIM, st);
                }

                // AttnOut dynamic FP8 quant + OutProj FP8 GEMM
                launch_dyn_fp8_quant_bf16(d_attn_out, d_amax_bits, d_scale_a, d_inv_scale_a, d_attn_fp8, S, M_pad, ATTN_D, st);
                gemm.run_gemm(M_pad, D, ATTN_D, 0,
                              arena.ptr<void>(blk.out_w_off), d_attn_fp8, d_branch,
                              d_scale_a, arena.ptr<float>(blk.out_scale_off), st);

                // Fused GateRes1 + Norm2 + AdaLN + Dynamic FP8 quant
                launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(
                    d_x, d_branch, d_mod_cur, d_adaln_idx, 6, 2,
                    arena.ptr<__nv_bfloat16>(blk.norm2_w_off),
                    d_mod_cur, d_adaln_idx, 6, 3, 4,
                    d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a, d_x_fp8,
                    S, M_pad, D, arena.header.norm_eps, st);

                // Fused 2-pass CUTLASS SM89 FP8 FC1 + SwiGLU (in-place into d_swiglu_out!)
                if (!launch_fused_fp8_fc1_swiglu_sm89(
                        d_x_fp8, arena.ptr<__nv_fp8_e4m3>(blk.fc1_w_off),
                        d_scale_a, arena.ptr<float>(blk.fc1_scale_off),
                        d_swiglu_out, M_pad, FFN, D, nullptr, st)) {
                    fprintf(stderr, "[iie-h3-c] Fused FC1+SwiGLU failed at block %d\n", b);
                    abort();
                }

                // Pure BF16 FC2 (NEVER quantized!)
                gemm.run_gemm(M_pad, D, FFN, 1,
                              arena.ptr<void>(blk.fc2_w_off), d_swiglu_out, d_branch, nullptr, nullptr, st);

                // Defer GateRes2 into Block b+1 Norm1 ONLY if next block is FP8 AND no E1 hook fires here!
                if (!has_e1_here && next_is_fp8) {
                    pending_fp8_res2 = true;
                    d_mod_prev = d_mod_cur;
                } else {
                    launch_gate_residual_bf16(d_x, d_branch, d_mod_cur, d_adaln_idx, S, D, 6, 5, st);
                    if (has_e1_here) {
                        launch_e1_project_bf16(d_x, d_a_idx + a_start,
                                               arena.ptr<float>(e1_block_u_off[b]),
                                               d_e1_alpha, N_ag, D, rank_k, (int)arena.e1.max_k, st);
                    }
                }
            }
        }
        if (pending_fp8_res2) {
            launch_gate_residual_bf16(d_x, d_branch, d_mod_prev, d_adaln_idx, S, D, 6, 5, st);
            pending_fp8_res2 = false;
        }

        // 4. Final norm_out (indexed by timestep_indices ONLY, NOT adaln_indices!)
        gemm.run_gemm(M_t, 2 * D, IIE_H3_TIME_EMBED_DIM, 3,
                      arena.ptr<void>(arena.globals.norm_out_lin_w_off),
                      d_temb_silu_bf16, d_norm_out_f32, nullptr, nullptr, st);
        launch_f32_add_bf16_bias_to_bf16(d_norm_out_f32,
                                         arena.ptr<__nv_bfloat16>(arena.globals.norm_out_lin_b_off),
                                         d_norm_out_mod, M_t, 2 * D, st);
        launch_rmsnorm_adaln_bf16(d_x, arena.ptr<__nv_bfloat16>(arena.globals.norm_out_w_off),
                                  d_norm_out_mod, d_ts_idx, d_x_norm,
                                  S, S, D, 2, 0, 1, arena.header.final_norm_eps, st);

        // 5. Video velocity head (FP32, gathered rows ONLY!)
        if (num_video > 0) {
            launch_gather_rows_bf16_to_f32(d_x_norm, d_v_idx, d_gather_f32, num_video, D, st);
            gemm.run_gemm(num_video, IIE_H3_VIDEO_PATCH_DIM, D, 2,
                          arena.ptr<void>(arena.globals.proj_out_w_off),
                          d_gather_f32, d_v_vel, nullptr, nullptr, st);
            launch_add_bias_silu_f32(d_v_vel, arena.ptr<float>(arena.globals.proj_out_b_off),
                                     num_video, IIE_H3_VIDEO_PATCH_DIM, false, st);
        }

        // 6. Audio velocity head (FP32, gathered rows ONLY + optional final E1 hook on generated audio!)
        if (num_audio > 0) {
            launch_gather_rows_bf16_to_f32(d_x_norm, d_a_idx, d_gather_f32, num_audio, D, st);
            if (rank_k > 0 && N_ag > 0 && arena.e1.out_u_off != UINT64_MAX) {
                launch_e1_project_f32_contiguous(d_gather_f32 + (size_t)a_start * D,
                                                 arena.ptr<float>(arena.e1.out_u_off),
                                                 d_e1_alpha, N_ag, D, rank_k, (int)arena.e1.max_k, st);
            }
            gemm.run_gemm(num_audio, IIE_H3_AUDIO_IN_CHANNELS, D, 2,
                          arena.ptr<void>(arena.globals.audio_proj_out_w_off),
                          d_gather_f32, d_a_vel, nullptr, nullptr, st);
            launch_add_bias_silu_f32(d_a_vel, arena.ptr<float>(arena.globals.audio_proj_out_b_off),
                                     num_audio, IIE_H3_AUDIO_IN_CHANNELS, false, st);
        }
    }

    // Execute one 50-layer step using cached CUDA Graph (if enabled) or eager fallback.
    // On the FIRST call for a new GraphKey, runs 1 warm eager step (pre-warming cuBLASLt autotune + cuDNN plan)
    // and then captures the graph for all subsequent calls of that key!
    bool run_50layer_step(
        int S, int num_text, int num_video, int num_audio,
        int v_start, int a_start, int video_start, int M_t, bool use_sparse,
        bool allow_graph) {
        GraphKey key{S, num_text, num_video, num_audio, v_start, a_start, video_start, use_sparse ? 1 : 0, M_t};
        if (allow_graph && params.enable_cuda_graph) {
            auto it = graph_cache.find(key);
            if (it != graph_cache.end() && it->second.exec != nullptr) {
                IIE_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
                return true;
            }
            // First time seeing this geometry: pre-build cuDNN plan & run 1 eager step so all cuBLASLt algos are cached
            cudnn_sdpa.prepare(S, IIE_H3_NUM_HEADS, IIE_H3_HEAD_DIM);
            emit_50layer_forward(S, num_text, num_video, num_audio, a_start, video_start, M_t, use_sparse, stream);
            IIE_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Now capture CUDA Graph cleanly on this stream!
            cudaGraph_t gr = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                emit_50layer_forward(S, num_text, num_video, num_audio, a_start, video_start, M_t, use_sparse, stream);
                ce = cudaStreamEndCapture(stream, &gr);
            }
            if (ce == cudaSuccess && gr != nullptr) {
                cudaGraphExec_t exec = nullptr;
                ce = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                if (ce == cudaSuccess && exec != nullptr) {
                    graph_cache[key] = CachedGraph{gr, exec};
                    fprintf(stderr, "[iie-h3-c] Captured CUDA Graph (S=%d sparse=%d M_t=%d)\n", S, (int)use_sparse, M_t);
                    return true;
                }
                if (gr) cudaGraphDestroy(gr);
            }
            // Capture failed gracefully — mark nullptr so we don't retry capture every step
            cudaGetLastError();
            fprintf(stderr, "[iie-h3-c] CUDA Graph capture unavailable for (S=%d sparse=%d), using eager stream\n",
                    S, (int)use_sparse);
            graph_cache[key] = CachedGraph{nullptr, nullptr};
            return false;
        }

        cudnn_sdpa.prepare(S, IIE_H3_NUM_HEADS, IIE_H3_HEAD_DIM);
        emit_50layer_forward(S, num_text, num_video, num_audio, a_start, video_start, M_t, use_sparse, stream);
        return false;
    }
};

// ============================================================================
// Public C ABI Implementation
// ============================================================================
extern "C" {

IIE_H3_API iie_h3_params_t iie_h3_default_params(void) {
    iie_h3_params_t p{};
    p.model_iie_path    = nullptr;
    p.device_id         = 0;
    p.max_seq_len       = 60000;
    p.sol_dense_steps   = 10;
    p.sol_min_seq_len   = 10000;
    p.sol_tau           = 1.0f;
    p.e1_rank_k         = 8;
    p.e1_alpha          = 1.0f;
    p.enable_cuda_graph = 1;
    return p;
}

IIE_H3_API iie_h3_engine_t* iie_h3_create(const iie_h3_params_t* params) {
    if (!params || !params->model_iie_path) {
        fprintf(stderr, "[iie-h3-c] iie_h3_create: null params or model_iie_path\n");
        return nullptr;
    }
    auto* eng = new iie_h3_engine();
    eng->params = *params;
    eng->model_path = params->model_iie_path;

    if (cudaSetDevice(params->device_id) != cudaSuccess) {
        fprintf(stderr, "[iie-h3-c] cudaSetDevice(%d) failed\n", params->device_id);
        delete eng;
        return nullptr;
    }

    if (!eng->arena.load(params->model_iie_path, 6)) {
        delete eng;
        return nullptr;
    }
    eng->rebuild_e1_table();

    IIE_CUDA_CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));
    eng->gemm.init(64ULL * 1024ULL * 1024ULL, true);
    eng->cudnn_sdpa.init();
    eng->sol_attn.init();

    int cap_s = (params->max_seq_len > 0) ? params->max_seq_len : 60000;
    if (!eng->allocate_scratch(cap_s)) {
        iie_h3_destroy(eng);
        return nullptr;
    }
    return eng;
}

IIE_H3_API int iie_h3_reload(iie_h3_engine_t* eng, const char* model_iie_path, double* out_reload_ms) {
    if (!eng || !model_iie_path) return -1;
    IIE_CUDA_CHECK(cudaSetDevice(eng->params.device_id));
    IIE_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    eng->clear_graphs();
    eng->has_cached_text = false;
    if (!eng->arena.load(model_iie_path, 6)) return -2;
    eng->model_path = model_iie_path;
    eng->rebuild_e1_table();
    eng->update_model_info();
    if (out_reload_ms) *out_reload_ms = eng->arena.cold_load_ms;
    return 0;
}

IIE_H3_API void iie_h3_destroy(iie_h3_engine_t* eng) {
    if (!eng) return;
    cudaSetDevice(eng->params.device_id);
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    eng->clear_graphs();
    if (eng->d_scratch) { cudaFree(eng->d_scratch); eng->d_scratch = nullptr; }
    eng->sol_attn.destroy();
    eng->cudnn_sdpa.destroy();
    eng->gemm.destroy();
    eng->arena.destroy();
    if (eng->stream) { cudaStreamDestroy(eng->stream); eng->stream = nullptr; }
    delete eng;
}

IIE_H3_API int iie_h3_denoise(
    iie_h3_engine_t*            eng,
    const uint16_t*             enc_bf16,
    const float*                v_rows_init,
    const float*                a_rows_init,
    const iie_h3_denoise_req_t* req,
    float*                      v_rows_out,
    float*                      a_rows_out,
    iie_h3_stats_t*             out_stats) {
    if (!eng || !req || !enc_bf16 || !v_rows_init || !a_rows_init || !v_rows_out || !a_rows_out) return -1;
    IIE_CUDA_CHECK(cudaSetDevice(eng->params.device_id));

    const int S         = req->seq_len;
    const int num_text  = req->num_text;
    const int num_video = req->num_video;
    const int num_audio = req->num_audio;
    const int v_start   = req->v_start;
    const int a_start   = req->a_start;
    const int N_vg      = num_video - v_start;
    const int N_ag      = num_audio - a_start;
    const int num_steps = req->num_steps;
    if (S <= 0 || num_steps <= 0 || N_vg < 0 || N_ag < 0) return -2;

    if (!eng->allocate_scratch(S, std::max(num_text, 2048), std::max(num_audio, 8192))) return -3;

    // 1. Run cached 2-layer TokenRefiner ONCE
    double refiner_ms = eng->ensure_refined_text(enc_bf16, num_text);

    auto t_denoise_0 = std::chrono::steady_clock::now();

    // 2. Build fixed row_class[S] -> fixed M_t=4 timestep_indices & adaln_indices!
    //    Class 0: text + gen_video (tv)
    //    Class 1: cond_video       (max(tv, cond_video_noise_aug))
    //    Class 2: gen_audio        (ta)
    //    Class 3: cond_audio       (1.0)
    std::vector<uint8_t> h_row_class(S, 0);
    for (int i = 0; i < v_start && i < num_video; ++i) {
        int idx = req->video_indices[i];
        if (idx >= 0 && idx < S) h_row_class[idx] = 1;
    }
    for (int i = a_start; i < num_audio; ++i) {
        int idx = req->audio_indices[i];
        if (idx >= 0 && idx < S) h_row_class[idx] = 2;
    }
    for (int i = 0; i < a_start && i < num_audio; ++i) {
        int idx = req->audio_indices[i];
        if (idx >= 0 && idx < S) h_row_class[idx] = 3;
    }

    int video_start = (v_start < num_video) ? req->video_indices[v_start] : num_text;

    // Upload static trajectory arrays ONCE
    if (num_text > 0)  IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_t_idx, req->text_indices, (size_t)num_text * 4, cudaMemcpyHostToDevice, eng->stream));
    if (num_video > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_v_idx, req->video_indices, (size_t)num_video * 4, cudaMemcpyHostToDevice, eng->stream));
    if (num_audio > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_a_idx, req->audio_indices, (size_t)num_audio * 4, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_token_tags, req->token_tags, (size_t)S, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_row_class, h_row_class.data(), (size_t)S, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_f64, req->position_ids_f64, (size_t)S * 3 * sizeof(double), cudaMemcpyHostToDevice, eng->stream));

    static const int32_t h_c2t[4] = {0, 1, 2, 3};
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_class_to_ts, h_c2t, sizeof(h_c2t), cudaMemcpyHostToDevice, eng->stream));
    launch_update_step_indices(eng->d_row_class, eng->d_token_tags, eng->d_class_to_ts,
                               eng->d_ts_idx, eng->d_adaln_idx, S, eng->stream);

    // Precompute 3D RoPE cos96/sin96 ONCE
    launch_precompute_rope_3d(eng->d_pos_f64, eng->d_cos96, eng->d_sin96,
                              S, (int)eng->arena.header.rope_freq_dim, eng->arena.header.rope_theta, eng->stream);

    // Upload initial latents & runtime-tunable E1 alpha scalar
    if (num_video > 0) {
        IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_v_rows, v_rows_init,
                                       (size_t)num_video * IIE_H3_VIDEO_PATCH_DIM * 4, cudaMemcpyHostToDevice, eng->stream));
    }
    if (num_audio > 0) {
        IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_a_rows, a_rows_init,
                                       (size_t)num_audio * IIE_H3_AUDIO_IN_CHANNELS * 4, cudaMemcpyHostToDevice, eng->stream));
    }
    float e1_alpha = (req->e1_alpha >= 0.0f) ? req->e1_alpha : eng->params.e1_alpha;
    set_f32_1_kernel<<<1, 1, 0, eng->stream>>>(eng->d_e1_alpha, e1_alpha);

    const int sol_dense_steps = (req->sol_dense_steps_override >= 0)
                                ? req->sol_dense_steps_override : eng->params.sol_dense_steps;
    const size_t nv_elems = (size_t)N_vg * IIE_H3_VIDEO_PATCH_DIM;
    const size_t na_elems = (size_t)N_ag * IIE_H3_AUDIO_IN_CHANNELS;
    float* d_v_gen = eng->d_v_rows + (size_t)v_start * IIE_H3_VIDEO_PATCH_DIM;
    float* d_a_gen = eng->d_a_rows + (size_t)a_start * IIE_H3_AUDIO_IN_CHANNELS;
    float* d_v_vel_gen = eng->d_v_vel + (size_t)v_start * IIE_H3_VIDEO_PATCH_DIM;
    float* d_a_vel_gen = eng->d_a_vel + (size_t)a_start * IIE_H3_AUDIO_IN_CHANNELS;

    // GeoShrink + PoSTCache state (3-slot rolling history, exact match to sprint2_ops.py)
    int hist_len = 0;
    int hist_order[3] = {0, 1, 2}; // logical oldest -> newest slot indices
    float tv_hist[3] = {0, 0, 0};
    float ta_hist[3] = {0, 0, 0};
    float skipped_dv_span = 0.0f;
    float skipped_da_span = 0.0f;

    int n_computed = 0, n_skipped = 0;
    int dense_layer_calls = 0, sparse_layer_calls = 0;
    int used_graph_any = 0;

    for (int si = 0; si < num_steps; ++si) {
        float sv_cur = req->sigmas_v[si];
        float sv_nxt = req->sigmas_v[si + 1];
        float sa_cur = req->sigmas_a[si];
        float sa_nxt = req->sigmas_a[si + 1];
        float tv_val = 1.0f - sv_cur;
        float ta_val = 1.0f - sa_cur;

        bool is_anchor = (req->anchor_mask == nullptr) || (req->anchor_mask[si] != 0);
        bool should_skip = (!is_anchor) && (hist_len >= 2);

        const float* v_pred_ptr = nullptr;
        const float* a_pred_ptr = nullptr;

        if (should_skip) {
            // GeoShrink chordal extrapolation completely on GPU!
            int i0 = hist_order[0];
            int i1 = (hist_len == 2) ? hist_order[0] : hist_order[1];
            int i2 = (hist_len == 2) ? hist_order[1] : hist_order[2];
            float tv0 = tv_hist[0], tv1 = (hist_len == 2) ? tv_hist[0] : tv_hist[1], tv2 = (hist_len == 2) ? tv_hist[1] : tv_hist[2];
            float ta0 = ta_hist[0], ta1 = (hist_len == 2) ? ta_hist[0] : ta_hist[1], ta2 = (hist_len == 2) ? ta_hist[1] : ta_hist[2];

            launch_geoshrink_extrapolate(eng->d_v_hist[i0], tv0, eng->d_v_hist[i1], tv1, eng->d_v_hist[i2], tv2,
                                         hist_len, tv_val, req->geoshrink_rho, eng->d_dot3, eng->d_v_hat, nv_elems, eng->stream);
            launch_geoshrink_extrapolate(eng->d_a_hist[i0], ta0, eng->d_a_hist[i1], ta1, eng->d_a_hist[i2], ta2,
                                         hist_len, ta_val, req->geoshrink_rho, eng->d_dot3, eng->d_a_hat, na_elems, eng->stream);
            v_pred_ptr = eng->d_v_hat;
            a_pred_ptr = eng->d_a_hat;
            skipped_dv_span += (sv_cur - sv_nxt);
            skipped_da_span += (sa_cur - sa_nxt);
            ++n_skipped;
        } else {
            // Exact 50-layer DiT forward!
            set_f32_4_kernel<<<1, 1, 0, eng->stream>>>(
                eng->d_unique_ts, tv_val, fmaxf(tv_val, req->cond_video_noise_aug), ta_val, 1.0f);

            bool use_sparse = (si >= sol_dense_steps) && (S >= eng->params.sol_min_seq_len);
            bool used_g = eng->run_50layer_step(S, num_text, num_video, num_audio,
                                                v_start, a_start, video_start, 4, use_sparse, true);
            if (used_g) used_graph_any = 1;

            if (use_sparse) {
                dense_layer_calls += 4;
                sparse_layer_calls += 46;
            } else {
                dense_layer_calls += 50;
            }

            v_pred_ptr = d_v_vel_gen;
            a_pred_ptr = d_a_vel_gen;
            ++n_computed;

            // PoSTCache retrospective anchor correction
            if (req->postcache_alpha > 0.0f && skipped_dv_span > 0.0f && hist_len >= 2) {
                int i0 = hist_order[0];
                int i1 = (hist_len == 2) ? hist_order[0] : hist_order[1];
                int i2 = (hist_len == 2) ? hist_order[1] : hist_order[2];
                float tv0 = tv_hist[0], tv1 = (hist_len == 2) ? tv_hist[0] : tv_hist[1], tv2 = (hist_len == 2) ? tv_hist[1] : tv_hist[2];
                float ta0 = ta_hist[0], ta1 = (hist_len == 2) ? ta_hist[0] : ta_hist[1], ta2 = (hist_len == 2) ? ta_hist[1] : ta_hist[2];

                launch_geoshrink_extrapolate(eng->d_v_hist[i0], tv0, eng->d_v_hist[i1], tv1, eng->d_v_hist[i2], tv2,
                                             hist_len, tv_val, req->geoshrink_rho, eng->d_dot3, eng->d_v_hat, nv_elems, eng->stream);
                launch_geoshrink_extrapolate(eng->d_a_hist[i0], ta0, eng->d_a_hist[i1], ta1, eng->d_a_hist[i2], ta2,
                                             hist_len, ta_val, req->geoshrink_rho, eng->d_dot3, eng->d_a_hat, na_elems, eng->stream);
                launch_postcache_correct(d_v_gen, d_v_vel_gen, eng->d_v_hat, req->postcache_alpha * skipped_dv_span, nv_elems, eng->stream);
                launch_postcache_correct(d_a_gen, d_a_vel_gen, eng->d_a_hat, req->postcache_alpha * skipped_da_span, na_elems, eng->stream);
                skipped_dv_span = 0.0f;
                skipped_da_span = 0.0f;
            }

            // Push newest velocity prediction into 3-slot history
            int dst_slot = 0;
            if (hist_len < 3) {
                dst_slot = hist_order[hist_len];
                tv_hist[hist_len] = tv_val;
                ta_hist[hist_len] = ta_val;
                ++hist_len;
            } else {
                dst_slot = hist_order[0];
                hist_order[0] = hist_order[1];
                hist_order[1] = hist_order[2];
                hist_order[2] = dst_slot;
                tv_hist[0] = tv_hist[1]; tv_hist[1] = tv_hist[2]; tv_hist[2] = tv_val;
                ta_hist[0] = ta_hist[1]; ta_hist[1] = ta_hist[2]; ta_hist[2] = ta_val;
            }
            if (nv_elems > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_v_hist[dst_slot], d_v_vel_gen, nv_elems * 4, cudaMemcpyDeviceToDevice, eng->stream));
            if (na_elems > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_a_hist[dst_slot], d_a_vel_gen, na_elems * 4, cudaMemcpyDeviceToDevice, eng->stream));
        }

        // Data-ward '+' MiniMaxH3 Euler step!
        launch_minimax_euler_step(d_v_gen, v_pred_ptr, tv_val, sv_cur, sv_nxt, nv_elems, eng->stream);
        launch_minimax_euler_step(d_a_gen, a_pred_ptr, ta_val, sa_cur, sa_nxt, na_elems, eng->stream);
    }

    // Copy generated video & audio latents back to host
    if (nv_elems > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(v_rows_out, d_v_gen, nv_elems * 4, cudaMemcpyDeviceToHost, eng->stream));
    if (na_elems > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(a_rows_out, d_a_gen, na_elems * 4, cudaMemcpyDeviceToHost, eng->stream));
    IIE_CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    double denoise_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_denoise_0).count();

    if (out_stats) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        double w_gib = (double)eng->arena.arena_bytes / (1024.0 * 1024.0 * 1024.0);
        double s_gib = (double)(eng->scratch_bytes + eng->gemm.ws_bytes) / (1024.0 * 1024.0 * 1024.0);
        out_stats->seq_len            = S;
        out_stats->num_steps          = num_steps;
        out_stats->computed_steps     = n_computed;
        out_stats->skipped_steps      = n_skipped;
        out_stats->dense_layer_calls  = dense_layer_calls;
        out_stats->sparse_layer_calls = sparse_layer_calls;
        out_stats->cold_load_ms       = eng->arena.cold_load_ms;
        out_stats->refiner_ms         = refiner_ms;
        out_stats->denoise_ms         = denoise_ms;
        out_stats->sec_per_nfe        = (n_computed > 0) ? (denoise_ms / 1000.0 / (double)n_computed) : 0.0;
        out_stats->weight_arena_gib   = w_gib;
        out_stats->scratch_arena_gib  = s_gib;
        out_stats->peak_cuda_gib      = w_gib + s_gib;
        out_stats->used_cuda_graph    = used_graph_any;
    }
    return 0;
}

IIE_H3_API int iie_h3_forward_step(
    iie_h3_engine_t*  eng,
    const uint16_t*   enc_bf16,
    const float*      v_rows_f32,
    const float*      a_rows_f32,
    int               seq_len,
    int               num_text,
    int               num_video,
    int               num_audio,
    int               v_start,
    int               a_start,
    const int32_t*    text_indices,
    const int32_t*    video_indices,
    const int32_t*    audio_indices,
    const uint8_t*    token_tags,
    const double*     position_ids_f64,
    int               num_unique_ts,
    const float*      unique_ts,
    const int32_t*    timestep_indices,
    int               use_sparse_attn,
    float             e1_alpha,
    float*            v_vel_out,
    float*            a_vel_out,
    double*           out_step_ms) {
    if (!eng || !enc_bf16 || !v_rows_f32 || !a_rows_f32 || !v_vel_out || !a_vel_out) return -1;
    if (num_unique_ts <= 0 || num_unique_ts > 8) return -2;
    IIE_CUDA_CHECK(cudaSetDevice(eng->params.device_id));
    if (!eng->allocate_scratch(seq_len, std::max(num_text, 2048), std::max(num_audio, 8192))) return -3;

    eng->ensure_refined_text(enc_bf16, num_text);

    auto t0 = std::chrono::steady_clock::now();
    if (num_text > 0)  IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_t_idx, text_indices, (size_t)num_text * 4, cudaMemcpyHostToDevice, eng->stream));
    if (num_video > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_v_idx, video_indices, (size_t)num_video * 4, cudaMemcpyHostToDevice, eng->stream));
    if (num_audio > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_a_idx, audio_indices, (size_t)num_audio * 4, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_token_tags, token_tags, (size_t)seq_len, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_ts_idx, timestep_indices, (size_t)seq_len * 4, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_unique_ts, unique_ts, (size_t)num_unique_ts * 4, cudaMemcpyHostToDevice, eng->stream));
    IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_f64, position_ids_f64, (size_t)seq_len * 3 * sizeof(double), cudaMemcpyHostToDevice, eng->stream));

    launch_build_adaln_indices(eng->d_ts_idx, eng->d_token_tags, eng->d_adaln_idx, seq_len, eng->stream);
    launch_precompute_rope_3d(eng->d_pos_f64, eng->d_cos96, eng->d_sin96,
                              seq_len, (int)eng->arena.header.rope_freq_dim, eng->arena.header.rope_theta, eng->stream);

    if (num_video > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_v_rows, v_rows_f32, (size_t)num_video * IIE_H3_VIDEO_PATCH_DIM * 4, cudaMemcpyHostToDevice, eng->stream));
    if (num_audio > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(eng->d_a_rows, a_rows_f32, (size_t)num_audio * IIE_H3_AUDIO_IN_CHANNELS * 4, cudaMemcpyHostToDevice, eng->stream));
    set_f32_1_kernel<<<1, 1, 0, eng->stream>>>(eng->d_e1_alpha, e1_alpha);

    int video_start = (v_start < num_video) ? video_indices[v_start] : num_text;
    bool sparse = (use_sparse_attn != 0) && (seq_len >= eng->params.sol_min_seq_len);
    eng->run_50layer_step(seq_len, num_text, num_video, num_audio, v_start, a_start, video_start, num_unique_ts, sparse, false);

    if (num_video > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(v_vel_out, eng->d_v_vel, (size_t)num_video * IIE_H3_VIDEO_PATCH_DIM * 4, cudaMemcpyDeviceToHost, eng->stream));
    if (num_audio > 0) IIE_CUDA_CHECK(cudaMemcpyAsync(a_vel_out, eng->d_a_vel, (size_t)num_audio * IIE_H3_AUDIO_IN_CHANNELS * 4, cudaMemcpyDeviceToHost, eng->stream));
    IIE_CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    if (out_step_ms) {
        *out_step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
}

IIE_H3_API const char* iie_h3_version(void) {
    return "iie-h3-c/1.0.0-sm121";
}

IIE_H3_API const char* iie_h3_model_info(iie_h3_engine_t* eng) {
    return eng ? eng->model_info_str.c_str() : "null";
}

} // extern "C"
