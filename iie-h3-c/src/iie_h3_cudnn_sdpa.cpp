#include "iie_h3_cudnn_sdpa.h"

#include <cudnn.h>
#include <cudnn_frontend.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>

namespace iie_h3 {

namespace fe = cudnn_frontend;

struct CudnnSdpaRunner::Impl {
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t ws_capacity = 0;

    struct PlanEntry {
        std::shared_ptr<fe::graph::Graph> graph;
        std::shared_ptr<fe::graph::Tensor_attributes> q, k, v, o;
    };
    std::unordered_map<uint64_t, PlanEntry> plans;

    PlanEntry& get_or_build_plan(int S, int H, int D) {
        uint64_t key = ((uint64_t)S << 20) | ((uint64_t)H << 10) | (uint64_t)D;
        auto it = plans.find(key);
        if (it != plans.end()) return it->second;

        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::BFLOAT16)
             .set_intermediate_data_type(fe::DataType_t::FLOAT)
             .set_compute_data_type(fe::DataType_t::FLOAT);

        // Logical shape [B=1, H, S, D], physical memory layout BTHD [1, S, H, D]
        int64_t s_d = 1;
        int64_t s_h = D;
        int64_t s_s = (int64_t)H * D;
        int64_t s_b = (int64_t)S * H * D;

        auto Q = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("Q").set_uid(1)
            .set_dim({1, H, S, D}).set_stride({s_b, s_h, s_s, s_d}));
        auto K = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("K").set_uid(2)
            .set_dim({1, H, S, D}).set_stride({s_b, s_h, s_s, s_d}));
        auto V = graph->tensor(fe::graph::Tensor_attributes()
            .set_name("V").set_uid(3)
            .set_dim({1, H, S, D}).set_stride({s_b, s_h, s_s, s_d}));

        auto sdpa_opts = fe::graph::SDPA_attributes()
            .set_name("h3_dense_sdpa")
            .set_generate_stats(false)
            .set_attn_scale(1.0f / std::sqrt((float)D));

        auto [O, stats] = graph->sdpa(Q, K, V, sdpa_opts);
        (void)stats;
        O->set_output(true)
          .set_uid(4)
          .set_dim({1, H, S, D})
          .set_stride({s_b, s_h, s_s, s_d});

        auto st = graph->validate();
        if (st.is_bad()) {
            fprintf(stderr, "[iie-h3-c] cuDNN SDPA validate failed (S=%d): %s\n", S, st.get_message().c_str());
            abort();
        }
        st = graph->build_operation_graph(handle);
        if (st.is_bad()) {
            fprintf(stderr, "[iie-h3-c] cuDNN SDPA build_operation_graph failed: %s\n", st.get_message().c_str());
            abort();
        }
        st = graph->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
        if (st.is_bad()) {
            fprintf(stderr, "[iie-h3-c] cuDNN SDPA create_execution_plans failed: %s\n", st.get_message().c_str());
            abort();
        }
        st = graph->check_support(handle);
        if (st.is_bad()) {
            fprintf(stderr, "[iie-h3-c] cuDNN SDPA check_support failed: %s\n", st.get_message().c_str());
            abort();
        }
        st = graph->build_plans(handle);
        if (st.is_bad()) {
            fprintf(stderr, "[iie-h3-c] cuDNN SDPA build_plans failed: %s\n", st.get_message().c_str());
            abort();
        }

        int64_t ws_needed = 0;
        st = graph->get_workspace_size(ws_needed);
        if (st.is_good() && ws_needed > (int64_t)ws_capacity) {
            if (workspace) cudaFree(workspace);
            ws_capacity = (size_t)ws_needed;
            cudaError_t ce = cudaMalloc(&workspace, ws_capacity);
            if (ce != cudaSuccess) {
                fprintf(stderr, "[iie-h3-c] cuDNN SDPA workspace cudaMalloc(%zu) failed: %s\n",
                        ws_capacity, cudaGetErrorString(ce));
                abort();
            }
        }

        PlanEntry entry{graph, Q, K, V, O};
        auto [ins_it, _] = plans.emplace(key, std::move(entry));
        return ins_it->second;
    }
};

CudnnSdpaRunner::CudnnSdpaRunner() : impl_(new Impl()) {}
CudnnSdpaRunner::~CudnnSdpaRunner() { destroy(); delete impl_; }

void CudnnSdpaRunner::init() {
    if (impl_->handle) return;
    cudnnStatus_t st = cudnnCreate(&impl_->handle);
    if (st != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "[iie-h3-c] cudnnCreate failed: %s\n", cudnnGetErrorString(st));
        abort();
    }
}

void CudnnSdpaRunner::destroy() {
    if (!impl_) return;
    impl_->plans.clear();
    if (impl_->workspace) { cudaFree(impl_->workspace); impl_->workspace = nullptr; impl_->ws_capacity = 0; }
    if (impl_->handle) { cudnnDestroy(impl_->handle); impl_->handle = nullptr; }
}

void CudnnSdpaRunner::prepare(int S, int H, int D) {
    (void)impl_->get_or_build_plan(S, H, D);
}

void CudnnSdpaRunner::run_bthd_bf16(void* d_q, void* d_k, void* d_v, void* d_o,
                                    int S, int H, int D, cudaStream_t stream) {
    Impl::PlanEntry& plan = impl_->get_or_build_plan(S, H, D);
    cudnnSetStream(impl_->handle, stream);
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void*> vp = {
        {plan.q, d_q},
        {plan.k, d_k},
        {plan.v, d_v},
        {plan.o, d_o},
    };
    auto st = plan.graph->execute(impl_->handle, vp, impl_->workspace);
    if (st.is_bad()) {
        fprintf(stderr, "[iie-h3-c] cuDNN SDPA execute failed (S=%d H=%d D=%d): %s\n",
                S, H, D, st.get_message().c_str());
        abort();
    }
}

} // namespace iie_h3
