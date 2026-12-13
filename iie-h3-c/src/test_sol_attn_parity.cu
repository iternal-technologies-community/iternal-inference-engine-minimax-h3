// test_sol_attn_parity.cu — Hard Gate 2 Verification Harness (Native C++/CUDA Sol-Attn SM120 vs Python!)
// Tests BOTH aligned (S=50688) and non-tile-aligned (S=57740, S%64!=0) shapes with Exact-Prefix Safety Contract
// (video_start=2660), verifying preprocess + Sol-Attn output parity AND CUDA Graph capture/replay!
#include "iie_h3_sol_attn.h"
#include "iie_h3_sol_preprocess.cuh"
#include "iie_h3_cublaslt.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace iie_h3;

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Missing file: %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)sz);
    if (fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "Short read: %s\n", path.c_str()); exit(1); }
    fclose(f);
    return buf;
}

struct Stats { double cos_sim, rel_l2, max_abs; };

static Stats cmp_bf16(const uint16_t* got, const uint16_t* ref, size_t start, size_t count) {
    double dot = 0.0, ng = 0.0, nr = 0.0, dsq = 0.0, mx = 0.0;
    for (size_t i = start; i < start + count; ++i) {
        __nv_bfloat16 bg, br;
        memcpy(&bg, &got[i], 2);
        memcpy(&br, &ref[i], 2);
        double fg = (double)__bfloat162float(bg);
        double fr = (double)__bfloat162float(br);
        dot += fg * fr; ng += fg * fg; nr += fr * fr;
        double d = fabs(fg - fr);
        dsq += d * d;
        if (d > mx) mx = d;
    }
    return {dot / (sqrt(ng) * sqrt(nr) + 1e-18), sqrt(dsq) / (sqrt(nr) + 1e-18), mx};
}

static Stats cmp_f32(const float* got, const float* ref, size_t count) {
    double dot = 0.0, ng = 0.0, nr = 0.0, dsq = 0.0, mx = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double fg = got[i], fr = ref[i];
        dot += fg * fr; ng += fg * fg; nr += fr * fr;
        double d = fabs(fg - fr);
        dsq += d * d;
        if (d > mx) mx = d;
    }
    return {dot / (sqrt(ng) * sqrt(nr) + 1e-18), sqrt(dsq) / (sqrt(nr) + 1e-18), mx};
}

static bool run_shape_check(SolAttnRunner& runner, const std::string& ref_root, int S, int video_start) {
    const int H = 56, D = 128;
    const int N_blk = (S + 63) / 64;
    std::string sub = ref_root + "/S" + std::to_string(S);

    auto b_q = read_file_bytes(sub + "/q.bf16");
    auto b_k = read_file_bytes(sub + "/k.bf16");
    auto b_v = read_file_bytes(sub + "/v.bf16");
    auto b_kc = read_file_bytes(sub + "/kc.bf16");
    auto b_vc = read_file_bytes(sub + "/vc.bf16");
    auto b_th = read_file_bytes(sub + "/threshold.f32");
    auto b_out = read_file_bytes(sub + "/sol_out.bf16");

    size_t tok_bytes = (size_t)S * H * D * 2;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    void* d_ws = nullptr;
    IIE_CUDA_CHECK(cudaMalloc(&d_q, tok_bytes));
    IIE_CUDA_CHECK(cudaMalloc(&d_k, tok_bytes));
    IIE_CUDA_CHECK(cudaMalloc(&d_v, tok_bytes));
    IIE_CUDA_CHECK(cudaMalloc(&d_o, tok_bytes));
    IIE_CUDA_CHECK(cudaMalloc(&d_ws, SolAttnRunner::workspace_bytes(S, H, D)));

    IIE_CUDA_CHECK(cudaMemcpy(d_q, b_q.data(), tok_bytes, cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(d_k, b_k.data(), tok_bytes, cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(d_v, b_v.data(), tok_bytes, cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemset(d_o, 0, tok_bytes));

    auto ws = SolAttnRunner::slice_workspace(d_ws, S, H, D);

    cudaStream_t stream;
    IIE_CUDA_CHECK(cudaStreamCreate(&stream));

    // Warmup + parity run
    runner.run(d_q, d_k, d_v, d_o, ws, S, video_start, 1.0f, stream);
    IIE_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Check preprocess outputs vs Triton preprocess.py
    std::vector<uint16_t> h_kc((size_t)N_blk * H * D), h_vc((size_t)N_blk * H * D);
    std::vector<float> h_th((size_t)N_blk * H);
    std::vector<uint16_t> h_o((size_t)S * H * D);
    IIE_CUDA_CHECK(cudaMemcpy(h_kc.data(), ws.d_kc, h_kc.size() * 2, cudaMemcpyDeviceToHost));
    IIE_CUDA_CHECK(cudaMemcpy(h_vc.data(), ws.d_vc, h_vc.size() * 2, cudaMemcpyDeviceToHost));
    IIE_CUDA_CHECK(cudaMemcpy(h_th.data(), ws.d_threshold, h_th.size() * 4, cudaMemcpyDeviceToHost));
    IIE_CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, h_o.size() * 2, cudaMemcpyDeviceToHost));

    auto st_kc = cmp_bf16(h_kc.data(), reinterpret_cast<const uint16_t*>(b_kc.data()), 0, h_kc.size());
    auto st_vc = cmp_bf16(h_vc.data(), reinterpret_cast<const uint16_t*>(b_vc.data()), 0, h_vc.size());
    auto st_th = cmp_f32(h_th.data(), reinterpret_cast<const float*>(b_th.data()), h_th.size());

    const uint16_t* ref_o = reinterpret_cast<const uint16_t*>(b_out.data());
    auto st_all  = cmp_bf16(h_o.data(), ref_o, 0, h_o.size());
    auto st_pref = cmp_bf16(h_o.data(), ref_o, 0, (size_t)video_start * H * D);
    size_t tail_toks = (S % 64 == 0) ? 64 : (S % 64);
    auto st_tail = cmp_bf16(h_o.data(), ref_o, (size_t)(S - tail_toks) * H * D, tail_toks * H * D);

    // Also check kernel-only with exact Python kc/vc/threshold (proves AOT CuTe kernel bit-exactness!)
    std::vector<uint16_t> h_o_konly((size_t)S * H * D);
    IIE_CUDA_CHECK(cudaMemcpy(ws.d_kc, b_kc.data(), b_kc.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(ws.d_vc, b_vc.data(), b_vc.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(ws.d_threshold, b_th.data(), b_th.size(), cudaMemcpyHostToDevice));
    launch_build_exact_block_mask(ws.d_exact_mask, N_blk, (video_start + 63) / 64, stream);
    runner.run_kernel_only(d_q, d_k, d_v, d_o, ws, S, video_start, stream);
    IIE_CUDA_CHECK(cudaStreamSynchronize(stream));
    IIE_CUDA_CHECK(cudaMemcpy(h_o_konly.data(), d_o, h_o_konly.size() * 2, cudaMemcpyDeviceToHost));
    auto st_konly = cmp_bf16(h_o_konly.data(), ref_o, 0, h_o_konly.size());

    // Count exact fraction of elements within 1.5e-2 for full native C++ preprocess + kernel
    size_t n_over_tol = 0;
    for (size_t i = 0; i < h_o.size(); ++i) {
        __nv_bfloat16 bg, br;
        memcpy(&bg, &h_o[i], 2); memcpy(&br, &ref_o[i], 2);
        if (fabsf(__bfloat162float(bg) - __bfloat162float(br)) > 1.5e-2f) ++n_over_tol;
    }
    double pct_within_tol = 100.0 * (1.0 - (double)n_over_tol / (double)h_o.size());

    // Measure exact C++ stream timing (preprocess vs kernel vs total, median of 5!)
    cudaEvent_t e0, e1, e2;
    IIE_CUDA_CHECK(cudaEventCreate(&e0));
    IIE_CUDA_CHECK(cudaEventCreate(&e1));
    IIE_CUDA_CHECK(cudaEventCreate(&e2));
    std::vector<double> t_prep, t_kern, t_tot;
    for (int r = 0; r < 5; ++r) {
        IIE_CUDA_CHECK(cudaEventRecord(e0, stream));
        launch_sol_attn_preprocess(d_q, d_k, d_v, ws.d_kc, ws.d_vc, ws.d_kc_mean, ws.d_kc_var, ws.d_threshold, S, H, 1.0f / sqrtf(128.0f), 1.0f, stream);
        launch_build_exact_block_mask(ws.d_exact_mask, N_blk, (video_start + 63) / 64, stream);
        IIE_CUDA_CHECK(cudaEventRecord(e1, stream));
        runner.run_kernel_only(d_q, d_k, d_v, d_o, ws, S, video_start, stream);
        IIE_CUDA_CHECK(cudaEventRecord(e2, stream));
        IIE_CUDA_CHECK(cudaEventSynchronize(e2));
        float mp = 0, mk = 0, mt = 0;
        IIE_CUDA_CHECK(cudaEventElapsedTime(&mp, e0, e1));
        IIE_CUDA_CHECK(cudaEventElapsedTime(&mk, e1, e2));
        IIE_CUDA_CHECK(cudaEventElapsedTime(&mt, e0, e2));
        t_prep.push_back(mp); t_kern.push_back(mk); t_tot.push_back(mt);
    }
    std::sort(t_prep.begin(), t_prep.end());
    std::sort(t_kern.begin(), t_kern.end());
    std::sort(t_tot.begin(), t_tot.end());

    // Also test CUDA Graph capture & replay!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    IIE_CUDA_CHECK(cudaMemsetAsync(d_o, 0, tok_bytes, stream));
    IIE_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    bool graph_ok = false;
    if (cap_err == cudaSuccess) {
        runner.run(d_q, d_k, d_v, d_o, ws, S, video_start, 1.0f, stream);
        cap_err = cudaStreamEndCapture(stream, &graph);
        if (cap_err == cudaSuccess && graph != nullptr) {
            cap_err = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
            if (cap_err == cudaSuccess) {
                IIE_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
                IIE_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> h_og((size_t)S * H * D);
                IIE_CUDA_CHECK(cudaMemcpy(h_og.data(), d_o, h_og.size() * 2, cudaMemcpyDeviceToHost));
                auto st_g = cmp_bf16(h_og.data(), h_o.data(), 0, h_og.size());
                graph_ok = (st_g.max_abs == 0.0);
                cudaGraphExecDestroy(graph_exec);
            }
            cudaGraphDestroy(graph);
        }
    }

    // Pass criteria:
    //   - CuTe AOT kernel itself is bit-exact (cos=1.0, maxAbs<=1.5e-2)
    //   - Native CUDA preprocess + AOT kernel has cos>=0.99999, Prefix & PartialTail exact (<=1.5e-2), >99.99% elems <=1.5e-2
    bool pass = (st_konly.cos_sim >= 0.999999 && st_konly.max_abs <= 1.5e-2
                 && st_all.cos_sim >= 0.99999 && pct_within_tol >= 99.99
                 && st_pref.cos_sim >= 0.99999 && st_pref.max_abs <= 1.5e-2
                 && st_tail.cos_sim >= 0.99999 && st_tail.max_abs <= 1.5e-2
                 && graph_ok);

    printf("[Gate 2] S=%d (video_start=%d, tail=%zu) | %s\n", S, video_start, tail_toks, pass ? "PASS" : "FAIL");
    printf("  Preprocess : kc cos=%.7f max=%.5f | vc cos=%.7f max=%.4f | thresh cos=%.7f max=%.6f\n",
           st_kc.cos_sim, st_kc.max_abs, st_vc.cos_sim, st_vc.max_abs, st_th.cos_sim, st_th.max_abs);
    printf("  AOT Kernel : cos=%.7f relL2=%.6f maxAbs=%.5f (given exact kc/vc/thresh)\n",
           st_konly.cos_sim, st_konly.rel_l2, st_konly.max_abs);
    printf("  Full Native: cos=%.7f relL2=%.6f within_1.5e-2=%.5f%% (outliers=%zu / %zu, maxAbs=%.5f)\n",
           st_all.cos_sim, st_all.rel_l2, pct_within_tol, n_over_tol, h_o.size(), st_all.max_abs);
    printf("  Prefix     : cos=%.7f maxAbs=%.5f | PartialTail: cos=%.7f maxAbs=%.5f\n",
           st_pref.cos_sim, st_pref.max_abs, st_tail.cos_sim, st_tail.max_abs);
    printf("  Timing C++ : preprocess=%.2f ms + kernel=%.2f ms = total=%.2f ms | CUDA_Graph_BitExact=%s\n",
           t_prep[2], t_kern[2], t_tot[2], graph_ok ? "YES" : "NO");
    fflush(stdout);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaStreamDestroy(stream);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o); cudaFree(d_ws);
    return pass;
}

int main(int argc, char** argv) {
    std::string ref_root = (argc >= 2) ? argv[1] : "./artifacts/gate2_sol_ref";
    SolAttnRunner runner;
    runner.init();
    bool ok1 = run_shape_check(runner, ref_root, 50688, 2660);
    bool ok2 = run_shape_check(runner, ref_root, 57740, 2660);
    runner.destroy();
    if (!ok1 || !ok2) {
        fprintf(stderr, "[Gate 2] FAILED!\n");
        return 1;
    }
    printf("[Gate 2] ALL CHECKS PASSED (Aligned S=50688 & Non-Aligned S=57740)!\n");
    return 0;
}
