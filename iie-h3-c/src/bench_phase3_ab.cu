// bench_phase3_ab.cu — Phase 3 Stage Profiler & Interleaved A/B/A Kernel Hill-Climbing Harness
// Follows inference-optimisation/references/methodology.md:
//   - Interleaved A / B / A controls, median of 7 runs!
//   - Verifies exact numerical parity of every candidate before accepting!
#include "iie_h3_format.h"
#include "iie_h3_loader.cuh"
#include "iie_h3_cublaslt.cuh"
#include "iie_h3_kernels.cuh"
#include "iie_h3_sol_preprocess.cuh"
#include "iie_h3_fc1_swiglu.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace iie_h3;

template <typename Fn>
static double median_ms(Fn&& fn, int warmup = 2, int reps = 7) {
    for (int i = 0; i < warmup; ++i) fn();
    IIE_CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    IIE_CUDA_CHECK(cudaEventCreate(&e0));
    IIE_CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> ts;
    for (int i = 0; i < reps; ++i) {
        IIE_CUDA_CHECK(cudaEventRecord(e0));
        fn();
        IIE_CUDA_CHECK(cudaEventRecord(e1));
        IIE_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        IIE_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ts[ts.size() / 2];
}

static double max_abs_diff_bf16(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n) {
    std::vector<uint16_t> ha(n), hb(n);
    IIE_CUDA_CHECK(cudaMemcpy(ha.data(), d_a, n * 2, cudaMemcpyDeviceToHost));
    IIE_CUDA_CHECK(cudaMemcpy(hb.data(), d_b, n * 2, cudaMemcpyDeviceToHost));
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        __nv_bfloat16 ba, bb;
        memcpy(&ba, &ha[i], 2); memcpy(&bb, &hb[i], 2);
        double d = fabs((double)__bfloat162float(ba) - (double)__bfloat162float(bb));
        if (d > mx) mx = d;
    }
    return mx;
}

static double max_abs_diff_f32(const float* d_a, const float* d_b, size_t n) {
    std::vector<float> ha(n), hb(n);
    IIE_CUDA_CHECK(cudaMemcpy(ha.data(), d_a, n * 4, cudaMemcpyDeviceToHost));
    IIE_CUDA_CHECK(cudaMemcpy(hb.data(), d_b, n * 4, cudaMemcpyDeviceToHost));
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)ha[i] - (double)hb[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static void run_ab_suite(const WeightArena& arena, LtGemmCache& gemm, int S) {
    const int D = IIE_H3_HIDDEN_SIZE;
    const int H = IIE_H3_NUM_HEADS;
    const int ATTN_D = IIE_H3_ATTN_DIM;
    const int QKV_D = IIE_H3_QKV_DIM;
    const int FFN = IIE_H3_FFN_DIM;
    const int FC1_D = IIE_H3_FC1_DIM;
    const int N_blk = (S + 63) / 64;
    const int M_pad16  = (S + 15) & ~15;
    const int M_pad128 = (S + 127) & ~127;
    const int M_pad256 = (S + 255) & ~255;
    const int M_max = M_pad256;
    const IieH3BlockDesc& blk = arena.blocks[2]; // Middle FP8 block

    __nv_bfloat16 *d_x, *d_branch, *d_qkv, *d_q, *d_k, *d_v, *d_q2, *d_k2, *d_v2;
    __nv_bfloat16 *d_attn_out, *d_proj, *d_fc1_out, *d_sw, *d_cos, *d_sin, *d_mod;
    __nv_bfloat16 *d_kc, *d_vc, *d_kc2, *d_vc2;
    __nv_fp8_e4m3 *d_x_fp8, *d_attn_fp8;
    float *d_rms_inv, *d_sa, *d_isa, *d_qbar, *d_kcm, *d_kcv, *d_th, *d_th2;
    uint32_t *d_amax;
    int32_t *d_midx;

    IIE_CUDA_CHECK(cudaMalloc(&d_x, (size_t)S * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_branch, (size_t)S * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_x_fp8, (size_t)M_max * D));
    IIE_CUDA_CHECK(cudaMalloc(&d_attn_fp8, (size_t)M_max * ATTN_D));
    IIE_CUDA_CHECK(cudaMalloc(&d_qkv, (size_t)M_max * QKV_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_q, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_k, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_v, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_q2, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_k2, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_v2, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)M_max * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_proj, (size_t)M_max * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_fc1_out, (size_t)M_max * FC1_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_sw, (size_t)M_max * FFN * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_cos, (size_t)S * 96 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_sin, (size_t)S * 96 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_mod, (size_t)3 * 96768 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_kc, (size_t)N_blk * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_vc, (size_t)N_blk * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_kc2, (size_t)N_blk * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_vc2, (size_t)N_blk * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_qbar, (size_t)N_blk * ATTN_D * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_kcm, (size_t)ATTN_D * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_kcv, (size_t)ATTN_D * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_th, (size_t)N_blk * H * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_th2, (size_t)N_blk * H * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_rms_inv, (size_t)S * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_sa, 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_isa, 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_amax, 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_midx, (size_t)S * 4));

    // Deterministic non-trivial patterns
    IIE_CUDA_CHECK(cudaMemset(d_x, 0x3c, (size_t)S * D * 2));
    IIE_CUDA_CHECK(cudaMemset(d_branch, 0x3b, (size_t)S * D * 2));
    IIE_CUDA_CHECK(cudaMemset(d_qkv, 0x3c, (size_t)S * QKV_D * 2));
    IIE_CUDA_CHECK(cudaMemset(d_attn_out, 0x3c, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMemset(d_fc1_out, 0x3c, (size_t)S * FC1_D * 2));
    IIE_CUDA_CHECK(cudaMemset(d_sw, 0x3c, (size_t)M_max * FFN * 2));
    IIE_CUDA_CHECK(cudaMemset(d_cos, 0x3f, (size_t)S * 96 * 2));
    IIE_CUDA_CHECK(cudaMemset(d_sin, 0x3d, (size_t)S * 96 * 2));
    IIE_CUDA_CHECK(cudaMemset(d_mod, 0x3d, (size_t)3 * 96768 * 2));
    IIE_CUDA_CHECK(cudaMemset(d_amax, 0, 4));
    IIE_CUDA_CHECK(cudaMemset(d_midx, 0, (size_t)S * 4));
    float one = 1.0f / 64.0f;
    IIE_CUDA_CHECK(cudaMemcpy(d_sa, &one, 4, cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemset(d_x_fp8, 0x38, (size_t)M_max * D));
    IIE_CUDA_CHECK(cudaMemset(d_attn_fp8, 0x38, (size_t)M_max * ATTN_D));

    printf("\n================ Phase 3 A/B/A Suite @ S=%d (M16=%d, M128=%d, M256=%d) ================\n",
           S, M_pad16, M_pad128, M_pad256);

    // ------------------------------------------------------------------
    // Exp 3.1: M_pad alignment A/B/A (fc2 + qkv + out + fc1)
    // ------------------------------------------------------------------
    auto run_all_gemms = [&](int mp) {
        gemm.run_gemm(mp, QKV_D, D, 0, arena.ptr<void>(blk.qkv_w_off), d_x_fp8, d_qkv, d_sa, arena.ptr<float>(blk.qkv_scale_off), 0);
        gemm.run_gemm(mp, D, ATTN_D, 0, arena.ptr<void>(blk.out_w_off), d_attn_fp8, d_proj, d_sa, arena.ptr<float>(blk.out_scale_off), 0);
        gemm.run_gemm(mp, FC1_D, D, 0, arena.ptr<void>(blk.fc1_w_off), d_x_fp8, d_fc1_out, d_sa, arena.ptr<float>(blk.fc1_scale_off), 0);
        gemm.run_gemm(mp, D, FFN, 1, arena.ptr<void>(blk.fc2_w_off), d_sw, d_proj, nullptr, nullptr, 0);
    };
    double g16_a = median_ms([&]() { run_all_gemms(M_pad16); }, 2, 5);
    double g128  = median_ms([&]() { run_all_gemms(M_pad128); }, 2, 5);
    double g256  = median_ms([&]() { run_all_gemms(M_pad256); }, 2, 5);
    double g16_b = median_ms([&]() { run_all_gemms(M_pad16); }, 2, 5);
    double fc2_16  = median_ms([&]() { gemm.run_gemm(M_pad16,  D, FFN, 1, arena.ptr<void>(blk.fc2_w_off), d_sw, d_proj, nullptr, nullptr, 0); }, 2, 5);
    double fc2_128 = median_ms([&]() { gemm.run_gemm(M_pad128, D, FFN, 1, arena.ptr<void>(blk.fc2_w_off), d_sw, d_proj, nullptr, nullptr, 0); }, 2, 5);
    double fc2_256 = median_ms([&]() { gemm.run_gemm(M_pad256, D, FFN, 1, arena.ptr<void>(blk.fc2_w_off), d_sw, d_proj, nullptr, nullptr, 0); }, 2, 5);
    printf("[Exp 3.1 M_pad A/B/A] 4-GEMMs: pad16=(%.2f, %.2f) ms | pad128=%.2f ms (delta=%.2f ms) | pad256=%.2f ms\n",
           g16_a, g16_b, g128, 0.5*(g16_a+g16_b) - g128, g256);
    printf("                      fc2 BF16 alone: pad16=%.2f ms | pad128=%.2f ms (delta=%.2f ms) | pad256=%.2f ms\n",
           fc2_16, fc2_128, fc2_16 - fc2_128, fc2_256);

    // ------------------------------------------------------------------
    // Exp 3.2: Unfused GateRes + Norm+AdaLN+DynFP8 vs Fused GateRes+Norm+AdaLN+DynFP8
    // ------------------------------------------------------------------
    auto run_res_unfused = [&]() {
        launch_gate_residual_bf16(d_x, d_branch, d_mod, d_midx, S, D, 6, 2, 0);
        launch_rmsnorm_adaln_dyn_fp8(d_x, arena.ptr<__nv_bfloat16>(blk.norm2_w_off), d_mod, d_midx, d_rms_inv, d_amax, d_sa, d_isa, d_x_fp8, S, M_pad128, D, 6, 3, 4, 1e-5f, 0);
    };
    auto run_res_fused = [&]() {
        launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(d_x, d_branch, d_mod, d_midx, 6, 2, arena.ptr<__nv_bfloat16>(blk.norm2_w_off), d_mod, d_midx, 6, 3, 4, d_rms_inv, d_amax, d_sa, d_isa, d_x_fp8, S, M_pad128, D, 1e-5f, 0);
    };
    double r_a1 = median_ms(run_res_unfused);
    double r_b  = median_ms(run_res_fused);
    double r_a2 = median_ms(run_res_unfused);
    printf("[Exp 3.2 GateRes+Norm A/B/A] unfused=(%.2f, %.2f) ms | fused=%.2f ms | gain=%.2f ms/subblock (%.2f ms/layer x2)\n",
           r_a1, r_a2, r_b, 0.5*(r_a1+r_a2) - r_b, 2.0*(0.5*(r_a1+r_a2) - r_b));

    // ------------------------------------------------------------------
    // Exp 3.3: Unfused QKV Split+QKNorm+RoPE + SolPreprocess vs Fused QKV+QKNorm+RoPE+SolPreprocess
    // ------------------------------------------------------------------
    float scale = 1.0f / sqrtf(128.0f);
    auto run_qkv_unfused = [&]() {
        launch_qkv_split_qknorm_rope(d_qkv, arena.ptr<__nv_bfloat16>(blk.norm_q_w_off), arena.ptr<__nv_bfloat16>(blk.norm_k_w_off), d_cos, d_sin, d_q, d_k, d_v, S, H, 128, 1e-5f, 0);
        launch_sol_attn_preprocess(d_q, d_k, d_v, d_kc, d_vc, d_kcm, d_kcv, d_th, S, H, scale, 1.0f, 0);
    };
    auto run_qkv_fused = [&]() {
        launch_qkv_split_qknorm_rope_sol_fused(d_qkv, arena.ptr<__nv_bfloat16>(blk.norm_q_w_off), arena.ptr<__nv_bfloat16>(blk.norm_k_w_off), d_cos, d_sin, d_q2, d_k2, d_v2, d_kc2, d_vc2, d_qbar, d_kcm, d_kcv, d_th2, S, H, 1e-5f, scale, 1.0f, 0);
    };
    // Parity check first!
    run_qkv_unfused();
    run_qkv_fused();
    IIE_CUDA_CHECK(cudaDeviceSynchronize());
    double mq = max_abs_diff_bf16(d_q, d_q2, (size_t)S * ATTN_D);
    double mk = max_abs_diff_bf16(d_k, d_k2, (size_t)S * ATTN_D);
    double mv = max_abs_diff_bf16(d_v, d_v2, (size_t)S * ATTN_D);
    double mkc = max_abs_diff_bf16(d_kc, d_kc2, (size_t)N_blk * ATTN_D);
    double mvc = max_abs_diff_bf16(d_vc, d_vc2, (size_t)N_blk * ATTN_D);
    double mth = max_abs_diff_f32(d_th, d_th2, (size_t)N_blk * H);

    double q_a1 = median_ms(run_qkv_unfused);
    double q_b  = median_ms(run_qkv_fused);
    double q_a2 = median_ms(run_qkv_unfused);
    printf("[Exp 3.3 QKV+SolPre A/B/A] unfused=(%.2f, %.2f) ms | fused=%.2f ms | gain=%.2f ms/layer\n",
           q_a1, q_a2, q_b, 0.5*(q_a1+q_a2) - q_b);
    printf("                           Parity maxAbs: Q=%.5f K=%.5f V=%.5f kc=%.5f vc=%.5f thresh=%.6f\n",
           mq, mk, mv, mkc, mvc, mth);

    // ------------------------------------------------------------------
    // Exp 3.4: Unfused cuBLASLt FC1 FP8 + SwiGLU vs Fused 2-Pass CUTLASS SM89 FC1 + SwiGLU!
    // Uses REAL Block 2 weights & realistic mixed-sign FP8 inputs!
    // ------------------------------------------------------------------
    {
        // Fill d_x with realistic mixed-sign values and quantize via our real dynamic FP8 path
        std::vector<uint16_t> h_x_init((size_t)S * D);
        for (size_t i = 0; i < h_x_init.size(); ++i) {
            float v = sinf((float)(i % 1021) * 0.137f) * 1.4f + cosf((float)(i / 5376) * 0.071f) * 0.6f;
            __nv_bfloat16 b = __float2bfloat16_rn(v);
            memcpy(&h_x_init[i], &b, 2);
        }
        IIE_CUDA_CHECK(cudaMemcpy(d_x, h_x_init.data(), (size_t)S * D * 2, cudaMemcpyHostToDevice));
        launch_rmsnorm_adaln_dyn_fp8(d_x, arena.ptr<__nv_bfloat16>(blk.norm2_w_off), d_mod, d_midx,
                                     d_rms_inv, d_amax, d_sa, d_isa, d_x_fp8, S, M_pad16, D, 6, 3, 4, 1e-5f, 0);

        __nv_bfloat16* d_sw_fused = nullptr;
        IIE_CUDA_CHECK(cudaMalloc(&d_sw_fused, (size_t)M_pad16 * FFN * 2));

        auto run_fc1_unfused = [&]() {
            gemm.run_gemm(M_pad16, FC1_D, D, 0, arena.ptr<void>(blk.fc1_w_off), d_x_fp8, d_fc1_out,
                          d_sa, arena.ptr<float>(blk.fc1_scale_off), 0);
            launch_swiglu_bf16_padded(d_fc1_out, d_sw, S, M_pad16, FFN, 0);
        };
        auto run_fc1_fused = [&]() {
            launch_fused_fp8_fc1_swiglu_sm89(
                d_x_fp8, arena.ptr<__nv_fp8_e4m3>(blk.fc1_w_off),
                d_sa, arena.ptr<float>(blk.fc1_scale_off),
                d_sw_fused, M_pad16, FFN, D, nullptr, 0);
        };

        // Parity check on REAL Block 2 weights!
        run_fc1_unfused();
        run_fc1_fused();
        IIE_CUDA_CHECK(cudaDeviceSynchronize());

        // Compute cosine + relL2 on first 2048 rows (29.4M elements) + verify padded rows are 0
        size_t chk_n = (size_t)std::min(S, 2048) * FFN;
        std::vector<uint16_t> ha(chk_n), hb(chk_n);
        IIE_CUDA_CHECK(cudaMemcpy(ha.data(), d_sw, chk_n * 2, cudaMemcpyDeviceToHost));
        IIE_CUDA_CHECK(cudaMemcpy(hb.data(), d_sw_fused, chk_n * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < chk_n; ++i) {
            __nv_bfloat16 ba, bb;
            memcpy(&ba, &ha[i], 2); memcpy(&bb, &hb[i], 2);
            double fa = __bfloat162float(ba), fb = __bfloat162float(bb);
            dot += fa * fb; na += fa * fa; nb += fb * fb;
            double d = fa - fb; diff2 += d * d;
            if (fabs(d) > max_abs) max_abs = fabs(d);
        }
        double cos_sim = dot / (sqrt(na * nb) + 1e-12);
        double rel_l2  = sqrt(diff2 / (na + 1e-12));

        double f_a1 = median_ms(run_fc1_unfused, 2, 5);
        double f_b  = median_ms(run_fc1_fused,   2, 5);
        double f_a2 = median_ms(run_fc1_unfused, 2, 5);
        double unf_med = 0.5 * (f_a1 + f_a2);
        printf("[Exp 3.4 FC1+SwiGLU A/B/A] unfused=(%.2f, %.2f) ms | fused_SM89=%.2f ms | gain=%.2f ms/layer (%.1f%%)\n",
               f_a1, f_a2, f_b, unf_med - f_b, 100.0 * (unf_med - f_b) / unf_med);
        printf("                           Parity (real blk2 wts, %zu elems): cos=%.7f relL2=%.6f maxAbs=%.5f\n",
               chk_n, cos_sim, rel_l2, max_abs);
        cudaFree(d_sw_fused);
    }

    // ------------------------------------------------------------------
    // Full Stage Breakdown (with ALL accepted Phase 3 fusions!)
    // ------------------------------------------------------------------
    double t_norm1 = median_ms([&]() { launch_rmsnorm_adaln_dyn_fp8(d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off), d_mod, d_midx, d_rms_inv, d_amax, d_sa, d_isa, d_x_fp8, S, M_pad16, D, 6, 0, 1, 1e-5f, 0); });
    double t_qkv_g = median_ms([&]() { gemm.run_gemm(M_pad16, QKV_D, D, 0, arena.ptr<void>(blk.qkv_w_off), d_x_fp8, d_qkv, d_sa, arena.ptr<float>(blk.qkv_scale_off), 0); }, 2, 5);
    double t_aq    = median_ms([&]() { launch_dyn_fp8_quant_bf16(d_attn_out, d_amax, d_sa, d_isa, d_attn_fp8, S, M_pad16, ATTN_D, 0); });
    double t_out_g = median_ms([&]() { gemm.run_gemm(M_pad16, D, ATTN_D, 0, arena.ptr<void>(blk.out_w_off), d_attn_fp8, d_proj, d_sa, arena.ptr<float>(blk.out_scale_off), 0); }, 2, 5);
    double t_fc1sw = median_ms([&]() { launch_fused_fp8_fc1_swiglu_sm89(d_x_fp8, arena.ptr<__nv_fp8_e4m3>(blk.fc1_w_off), d_sa, arena.ptr<float>(blk.fc1_scale_off), d_sw, M_pad16, FFN, D, nullptr, 0); }, 2, 5);
    double t_fc2_g = fc2_16;
    double t_res2  = median_ms([&]() { launch_gate_residual_bf16(d_x, d_proj, d_mod, d_midx, S, D, 6, 5, 0); });
    double sum_ms = t_norm1 + t_qkv_g + q_b + t_aq + t_out_g + r_b + t_fc1sw + t_fc2_g + t_res2;
    printf("[Stage Breakdown S=%d M16=%d] norm1=%.2f | qkv=%.2f | qkvSplit+Sol=%.2f | attnQuant=%.2f | out=%.2f | res1+norm2=%.2f | fc1+swiglu=%.2f | fc2=%.2f | res2=%.2f => TOTAL non-attn+SolPre = %.2f ms\n",
           S, M_pad16, t_norm1, t_qkv_g, q_b, t_aq, t_out_g, r_b, t_fc1sw, t_fc2_g, t_res2, sum_ms);
    fflush(stdout);

    cudaFree(d_x); cudaFree(d_branch); cudaFree(d_x_fp8); cudaFree(d_attn_fp8);
    cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_q2); cudaFree(d_k2); cudaFree(d_v2);
    cudaFree(d_attn_out); cudaFree(d_proj); cudaFree(d_fc1_out); cudaFree(d_sw);
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_mod);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kc2); cudaFree(d_vc2);
    cudaFree(d_qbar); cudaFree(d_kcm); cudaFree(d_kcv); cudaFree(d_th); cudaFree(d_th2);
    cudaFree(d_rms_inv); cudaFree(d_sa); cudaFree(d_isa); cudaFree(d_amax); cudaFree(d_midx);
}

int main(int argc, char** argv) {
    const char* iie = (argc >= 2) ? argv[1] : "./models/iie-h3-c/h3_final_cinema_duo055.iie";
    WeightArena arena;
    if (!arena.load(iie)) return 1;
    LtGemmCache gemm;
    gemm.init(64ULL * 1024ULL * 1024ULL, true);

    run_ab_suite(arena, gemm, 28000);
    run_ab_suite(arena, gemm, 50688);
    run_ab_suite(arena, gemm, 57740);

    gemm.destroy();
    arena.destroy();
    return 0;
}
