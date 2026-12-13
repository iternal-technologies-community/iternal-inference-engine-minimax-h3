#include "openvdn_window_sdpa.h"
#include "openvdn_kernels.cuh"

#include <cudnn.h>
#include <cudnn_frontend.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>

namespace iie_openvdn {

namespace fe = cudnn_frontend;

namespace {

struct SdpaPlanKey {
    int s_q, s_kv, h, d, with_stats;
    uint32_t scale_bits;
    bool operator==(const SdpaPlanKey& o) const {
        return s_q == o.s_q && s_kv == o.s_kv && h == o.h && d == o.d &&
               with_stats == o.with_stats && scale_bits == o.scale_bits;
    }
};

struct SdpaPlanKeyHash {
    size_t operator()(const SdpaPlanKey& k) const {
        uint64_t h = (uint64_t)k.s_q * 1315423911ULL ^ ((uint64_t)k.s_kv * 2654435761ULL);
        h ^= ((uint64_t)k.h << 20) ^ ((uint64_t)k.d << 8) ^ (uint64_t)k.with_stats ^ ((uint64_t)k.scale_bits << 32);
        return (size_t)h;
    }
};

static inline uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

} // namespace

struct CudnnWindowSdpaRunner::Impl {
    cudnnHandle_t handle = nullptr;
    void* ws_cudnn = nullptr;
    size_t ws_cudnn_cap = 0;

    // Reusable tiny scratch buffers (<= 300 MB total vs 11.5-20 GiB in PyTorch!)
    __nv_bfloat16* d_tmp_q = nullptr;   // max(n_dense_q, max_chunk_q) * H * D
    __nv_bfloat16* d_tmp_o2 = nullptr;  // max(n_dense_q, max_chunk_q) * H * D
    size_t tmp_rows_cap = 0;

    __nv_bfloat16* d_k_extra = nullptr; // n_extra_kv * H * D
    __nv_bfloat16* d_v_extra = nullptr; // n_extra_kv * H * D
    size_t extra_rows_cap = 0;

    float* d_lse1 = nullptr; // H * max_chunk_q
    float* d_lse2 = nullptr; // H * max_chunk_q
    size_t lse_elems_cap = 0;

    struct PlanEntry {
        std::shared_ptr<fe::graph::Graph> graph;
        std::shared_ptr<fe::graph::Tensor_attributes> q, k, v, o, stats;
    };
    std::unordered_map<SdpaPlanKey, PlanEntry, SdpaPlanKeyHash> plans;

    void ensure_scratch(size_t req_tmp_rows, size_t req_extra_rows, size_t req_lse_elems, int H, int D) {
        if (req_tmp_rows > tmp_rows_cap) {
            if (d_tmp_q) cudaFree(d_tmp_q);
            if (d_tmp_o2) cudaFree(d_tmp_o2);
            tmp_rows_cap = req_tmp_rows;
            size_t bytes = tmp_rows_cap * (size_t)H * D * sizeof(__nv_bfloat16);
            if (cudaMalloc(&d_tmp_q, bytes) != cudaSuccess || cudaMalloc(&d_tmp_o2, bytes) != cudaSuccess) {
                fprintf(stderr, "[iie-openvdn] Failed to allocate window SDPA tmp scratch (%zu B)\n", bytes);
                abort();
            }
        }
        if (req_extra_rows > extra_rows_cap) {
            if (d_k_extra) cudaFree(d_k_extra);
            if (d_v_extra) cudaFree(d_v_extra);
            extra_rows_cap = req_extra_rows;
            size_t bytes = extra_rows_cap * (size_t)H * D * sizeof(__nv_bfloat16);
            if (cudaMalloc(&d_k_extra, bytes) != cudaSuccess || cudaMalloc(&d_v_extra, bytes) != cudaSuccess) {
                fprintf(stderr, "[iie-openvdn] Failed to allocate KV_extra scratch (%zu B)\n", bytes);
                abort();
            }
        }
        if (req_lse_elems > lse_elems_cap) {
            if (d_lse1) cudaFree(d_lse1);
            if (d_lse2) cudaFree(d_lse2);
            lse_elems_cap = req_lse_elems;
            size_t bytes = lse_elems_cap * sizeof(float);
            if (cudaMalloc(&d_lse1, bytes) != cudaSuccess || cudaMalloc(&d_lse2, bytes) != cudaSuccess) {
                fprintf(stderr, "[iie-openvdn] Failed to allocate LSE scratch (%zu B)\n", bytes);
                abort();
            }
        }
    }

    PlanEntry& get_or_build_plan(int S_q, int S_kv, int H, int D, float scale, bool with_stats) {
        SdpaPlanKey key{S_q, S_kv, H, D, with_stats ? 1 : 0, f32_bits(scale)};
        auto it = plans.find(key);
        if (it != plans.end()) return it->second;

        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::BFLOAT16)
             .set_intermediate_data_type(fe::DataType_t::FLOAT)
             .set_compute_data_type(fe::DataType_t::FLOAT);

        // BTHD contiguous physical layout: [1, S, H, D]
        int64_t s_d = 1;
        int64_t s_h = D;
        int64_t s_s = (int64_t)H * D;
        int64_t s_bq  = (int64_t)S_q * H * D;
        int64_t s_bkv = (int64_t)S_kv * H * D;

        auto Q = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("Q").set_uid(1)
            .set_dim({1, H, S_q, D}).set_stride({s_bq, s_h, s_s, s_d}));
        auto K = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("K").set_uid(2)
            .set_dim({1, H, S_kv, D}).set_stride({s_bkv, s_h, s_s, s_d}));
        auto V = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("V").set_uid(3)
            .set_dim({1, H, S_kv, D}).set_stride({s_bkv, s_h, s_s, s_d}));

        auto sdpa_opts = fe::graph::SDPA_attributes()
            .set_name("openvdn_sdpa")
            .set_generate_stats(with_stats)
            .set_attn_scale(scale);

        auto [O, stats] = graph->sdpa(Q, K, V, sdpa_opts);
        O->set_output(true)
          .set_uid(4)
          .set_dim({1, H, S_q, D})
          .set_stride({s_bq, s_h, s_s, s_d});

        if (with_stats && stats) {
            stats->set_output(true)
                 .set_uid(5)
                 .set_data_type(fe::DataType_t::FLOAT)
                 .set_dim({1, H, S_q, 1})
                 .set_stride({(int64_t)H * S_q, (int64_t)S_q, 1, 1});
        }

        auto st = graph->validate();
        if (st.is_bad()) {
            fprintf(stderr, "[iie-openvdn] cuDNN SDPA validate failed (Sq=%d Skv=%d stats=%d): %s\n",
                    S_q, S_kv, (int)with_stats, st.get_message().c_str());
            abort();
        }
        st = graph->build_operation_graph(handle);
        if (st.is_bad()) {
            fprintf(stderr, "[iie-openvdn] cuDNN SDPA build_operation_graph failed: %s\n", st.get_message().c_str());
            abort();
        }
        st = graph->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
        if (st.is_bad()) {
            fprintf(stderr, "[iie-openvdn] cuDNN SDPA create_execution_plans failed: %s\n", st.get_message().c_str());
            abort();
        }
        st = graph->check_support(handle);
        if (st.is_bad()) {
            fprintf(stderr, "[iie-openvdn] cuDNN SDPA check_support failed: %s\n", st.get_message().c_str());
            abort();
        }
        st = graph->build_plans(handle);
        if (st.is_bad()) {
            fprintf(stderr, "[iie-openvdn] cuDNN SDPA build_plans failed: %s\n", st.get_message().c_str());
            abort();
        }

        int64_t ws_needed = 0;
        st = graph->get_workspace_size(ws_needed);
        if (st.is_good() && ws_needed > (int64_t)ws_cudnn_cap) {
            if (ws_cudnn) cudaFree(ws_cudnn);
            ws_cudnn_cap = (size_t)ws_needed;
            if (cudaMalloc(&ws_cudnn, ws_cudnn_cap) != cudaSuccess) {
                fprintf(stderr, "[iie-openvdn] cuDNN workspace cudaMalloc(%zu) failed\n", ws_cudnn_cap);
                abort();
            }
        }

        PlanEntry entry{graph, Q, K, V, O, with_stats ? stats : nullptr};
        auto [ins_it, _] = plans.emplace(key, std::move(entry));
        return ins_it->second;
    }
};

CudnnWindowSdpaRunner::CudnnWindowSdpaRunner() : impl_(new Impl()) {}
CudnnWindowSdpaRunner::~CudnnWindowSdpaRunner() { destroy(); delete impl_; }

void CudnnWindowSdpaRunner::init() {
    if (impl_->handle) return;
    cudnnStatus_t st = cudnnCreate(&impl_->handle);
    if (st != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "[iie-openvdn] cudnnCreate failed: %s\n", cudnnGetErrorString(st));
        abort();
    }
}

void CudnnWindowSdpaRunner::destroy() {
    if (!impl_) return;
    impl_->plans.clear();
    if (impl_->d_tmp_q)  { cudaFree(impl_->d_tmp_q);  impl_->d_tmp_q = nullptr; }
    if (impl_->d_tmp_o2) { cudaFree(impl_->d_tmp_o2); impl_->d_tmp_o2 = nullptr; }
    if (impl_->d_k_extra){ cudaFree(impl_->d_k_extra);impl_->d_k_extra = nullptr; }
    if (impl_->d_v_extra){ cudaFree(impl_->d_v_extra);impl_->d_v_extra = nullptr; }
    if (impl_->d_lse1)   { cudaFree(impl_->d_lse1);   impl_->d_lse1 = nullptr; }
    if (impl_->d_lse2)   { cudaFree(impl_->d_lse2);   impl_->d_lse2 = nullptr; }
    impl_->tmp_rows_cap = impl_->extra_rows_cap = impl_->lse_elems_cap = 0;
    if (impl_->ws_cudnn) { cudaFree(impl_->ws_cudnn); impl_->ws_cudnn = nullptr; impl_->ws_cudnn_cap = 0; }
    if (impl_->handle)   { cudnnDestroy(impl_->handle); impl_->handle = nullptr; }
}

void CudnnWindowSdpaRunner::run_sdpa_bthd(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    __nv_bfloat16* d_o, float* d_lse,
    int S_q, int S_kv, int H, int D, float scale, cudaStream_t stream) {
    if (!impl_->handle) init();
    bool with_stats = (d_lse != nullptr);
    Impl::PlanEntry& plan = impl_->get_or_build_plan(S_q, S_kv, H, D, scale, with_stats);
    cudnnSetStream(impl_->handle, stream);
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void*> vp = {
        {plan.q, const_cast<__nv_bfloat16*>(d_q)},
        {plan.k, const_cast<__nv_bfloat16*>(d_k)},
        {plan.v, const_cast<__nv_bfloat16*>(d_v)},
        {plan.o, d_o},
    };
    if (with_stats && plan.stats) {
        vp[plan.stats] = d_lse;
    }
    auto st = plan.graph->execute(impl_->handle, vp, impl_->ws_cudnn);
    if (st.is_bad()) {
        fprintf(stderr, "[iie-openvdn] cuDNN SDPA execute failed (Sq=%d Skv=%d stats=%d): %s\n",
                S_q, S_kv, (int)with_stats, st.get_message().c_str());
        abort();
    }
}

void CudnnWindowSdpaRunner::run_window_softmax(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    __nv_bfloat16* d_out, int T, int H, int D, float scale,
    const int32_t* d_dense_q_idx, int n_dense_q,
    const int32_t* d_extra_kv_idx, int n_extra_kv,
    const WindowChunkDesc* h_chunks, int n_chunks,
    cudaStream_t stream) {
    if (!impl_->handle) init();

    int max_chunk_q = 0;
    for (int i = 0; i < n_chunks; ++i) {
        if (h_chunks[i].q_len > max_chunk_q) max_chunk_q = h_chunks[i].q_len;
    }
    size_t req_tmp = (size_t)std::max(n_dense_q, max_chunk_q);
    size_t req_ext = (size_t)std::max(1, n_extra_kv);
    size_t req_lse = (size_t)std::max(1, max_chunk_q) * (size_t)H;
    impl_->ensure_scratch(req_tmp, req_ext, req_lse, H, D);

    const size_t row_elems = (size_t)H * D;

    // 1. Dense-Q leg: globals + anchor frames attend densely to FULL zero-copy K, V
    if (n_dense_q > 0 && d_dense_q_idx != nullptr) {
        launch_gather_bthd_bf16(d_q, d_dense_q_idx, impl_->d_tmp_q, n_dense_q, H, D, stream);
        run_sdpa_bthd(impl_->d_tmp_q, d_k, d_v, impl_->d_tmp_o2, nullptr, n_dense_q, T, H, D, scale, stream);
        launch_scatter_bthd_bf16(impl_->d_tmp_o2, d_dense_q_idx, d_out, n_dense_q, H, D, stream);
    }

    // 2. Gather tiny shared KV_extra = [frame 0 | globals | frame F-1] ONCE per layer!
    if (n_extra_kv > 0 && d_extra_kv_idx != nullptr) {
        launch_gather_bthd_bf16(d_k, d_extra_kv_idx, impl_->d_k_extra, n_extra_kv, H, D, stream);
        launch_gather_bthd_bf16(d_v, d_extra_kv_idx, impl_->d_v_extra, n_extra_kv, H, D, stream);
    }

    // 3. Zero-copy split-KV window chunks with online-LSE merge!
    for (int i = 0; i < n_chunks; ++i) {
        const WindowChunkDesc& c = h_chunks[i];
        if (c.q_len <= 0) continue;

        const __nv_bfloat16* q_ptr  = d_q   + (size_t)c.q_start * row_elems;
        __nv_bfloat16*       o1_ptr = d_out + (size_t)c.q_start * row_elems;
        const __nv_bfloat16* kw_ptr = d_k   + (size_t)c.win_k_start * row_elems;
        const __nv_bfloat16* vw_ptr = d_v   + (size_t)c.win_k_start * row_elems;

        if (c.ext_k_len <= 0) {
            // Single block: pure window KV, no merge needed!
            run_sdpa_bthd(q_ptr, kw_ptr, vw_ptr, o1_ptr, nullptr, c.q_len, c.win_k_len, H, D, scale, stream);
        } else {
            // Block 1: contiguous window frames (ZERO COPY!) -> (o1_ptr, d_lse1)
            run_sdpa_bthd(q_ptr, kw_ptr, vw_ptr, o1_ptr, impl_->d_lse1, c.q_len, c.win_k_len, H, D, scale, stream);
            // Block 2: contiguous slice of KV_extra -> (d_tmp_o2, d_lse2)
            const __nv_bfloat16* ke_ptr = impl_->d_k_extra + (size_t)c.ext_k_start * row_elems;
            const __nv_bfloat16* ve_ptr = impl_->d_v_extra + (size_t)c.ext_k_start * row_elems;
            run_sdpa_bthd(q_ptr, ke_ptr, ve_ptr, impl_->d_tmp_o2, impl_->d_lse2, c.q_len, c.ext_k_len, H, D, scale, stream);
            // Online-LSE exact merge in-place into o1_ptr!
            launch_online_lse_merge_bf16(o1_ptr, impl_->d_lse1, impl_->d_tmp_o2, impl_->d_lse2, o1_ptr, c.q_len, H, D, stream);
        }
    }
}

} // namespace iie_openvdn
