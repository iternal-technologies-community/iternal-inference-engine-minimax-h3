#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace iie_h3 {

class CudnnSdpaRunner {
public:
    CudnnSdpaRunner();
    ~CudnnSdpaRunner();
    CudnnSdpaRunner(const CudnnSdpaRunner&) = delete;
    CudnnSdpaRunner& operator=(const CudnnSdpaRunner&) = delete;

    void init();
    void destroy();
    void prepare(int S, int H, int D);
    void run_bthd_bf16(void* d_q, void* d_k, void* d_v, void* d_o,
                       int S, int H, int D, cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace iie_h3
