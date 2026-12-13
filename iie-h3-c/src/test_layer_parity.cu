// test_layer_parity.cu — Hard Gate 1 Verification Harness + M_pad Alignment A/B Microbenchmark
// Loads a real `.iie` binary, executes Block 0 (BF16) and Block 2 (FP8 nvlabs_fp8_no_fc2)
// with ZERO host syncs inside the block forward, checks cosine similarity & rel_L2 against PyTorch,
// and reports exact stage-by-stage timing.
#include "iie_h3_format.h"
#include "iie_h3_loader.cuh"
#include "iie_h3_cublaslt.cuh"
#include "iie_h3_kernels.cuh"
#include "iie_h3_cudnn_sdpa.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
    if (fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Short read: %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
    return buf;
}

struct ParityStats {
    double cos_sim;
    double rel_l2;
    double max_abs;
};

static ParityStats compare_bf16_device_vs_file(const __nv_bfloat16* d_got, const std::string& ref_path, size_t n_elems) {
    std::vector<uint8_t> ref_b = read_file_bytes(ref_path);
    if (ref_b.size() != n_elems * 2) {
        fprintf(stderr, "Size mismatch on %s: %zu vs %zu\n", ref_path.c_str(), ref_b.size(), n_elems * 2);
        exit(1);
    }
    std::vector<uint16_t> got_h(n_elems);
    IIE_CUDA_CHECK(cudaMemcpy(got_h.data(), d_got, n_elems * 2, cudaMemcpyDeviceToHost));
    const uint16_t* ref_h = reinterpret_cast<const uint16_t*>(ref_b.data());

    double dot = 0.0, ng = 0.0, nr = 0.0, diff_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        __nv_bfloat16 bg, br;
        memcpy(&bg, &got_h[i], 2);
        memcpy(&br, &ref_h[i], 2);
        double fg = (double)__bfloat162float(bg);
        double fr = (double)__bfloat162float(br);
        dot += fg * fr;
        ng += fg * fg;
        nr += fr * fr;
        double d = fabs(fg - fr);
        diff_sq += d * d;
        if (d > max_abs) max_abs = d;
    }
    double cos_sim = dot / (sqrt(ng) * sqrt(nr) + 1e-18);
    double rel_l2 = sqrt(diff_sq) / (sqrt(nr) + 1e-18);
    return {cos_sim, rel_l2, max_abs};
}

static bool test_shape(
    const WeightArena& arena,
    LtGemmCache& gemm,
    CudnnSdpaRunner& sdpa,
    const std::string& ref_dir,
    int S,
    int pad_align,
    bool check_intermediates
) {
    const int D = IIE_H3_HIDDEN_SIZE;      // 5376
    const int H = IIE_H3_NUM_HEADS;        // 56
    const int Dh = IIE_H3_HEAD_DIM;        // 128
    const int ATTN_D = IIE_H3_ATTN_DIM;    // 7168
    const int QKV_D = IIE_H3_QKV_DIM;      // 21504
    const int FFN = IIE_H3_FFN_DIM;        // 14336
    const int FC1_D = IIE_H3_FC1_DIM;      // 28672
    const int M_t = 3;
    const int M_pad = (S + pad_align - 1) & ~(pad_align - 1);

    std::string sub = ref_dir + "/S" + std::to_string(S);
    auto b_x = read_file_bytes(sub + "/x_in.bf16");
    auto b_temb = read_file_bytes(sub + "/temb.f32");
    auto b_adaln_idx = read_file_bytes(sub + "/adaln_idx.i32");
    auto b_cos = read_file_bytes(sub + "/cos96.bf16");
    auto b_sin = read_file_bytes(sub + "/sin96.bf16");

    // Allocate scratch buffers
    __nv_bfloat16 *d_x = nullptr, *d_x_init = nullptr, *d_h_bf16 = nullptr;
    __nv_fp8_e4m3 *d_x_fp8 = nullptr, *d_attn_fp8 = nullptr;
    __nv_bfloat16 *d_qkv_out = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_attn_out = nullptr, *d_proj_out = nullptr;
    __nv_bfloat16 *d_fc1_out = nullptr, *d_swiglu_out = nullptr;
    __nv_bfloat16 *d_cos = nullptr, *d_sin = nullptr;
    __nv_bfloat16 *d_temb_silu = nullptr, *d_z_adaln = nullptr, *d_mod_table = nullptr;
    float *d_temb = nullptr, *d_rms_inv = nullptr, *d_scale_a = nullptr, *d_inv_scale_a = nullptr;
    uint32_t *d_amax_bits = nullptr;
    int32_t *d_adaln_idx = nullptr;

    IIE_CUDA_CHECK(cudaMalloc(&d_x_init, (size_t)S * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_x, (size_t)S * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_h_bf16, (size_t)M_pad * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_x_fp8, (size_t)M_pad * D));
    IIE_CUDA_CHECK(cudaMalloc(&d_attn_fp8, (size_t)M_pad * ATTN_D));

    // Alias large slabs just like Phase 4!
    size_t slab_a_bytes = (size_t)M_pad * FC1_D * 2;
    void* d_slab_a = nullptr;
    IIE_CUDA_CHECK(cudaMalloc(&d_slab_a, slab_a_bytes));
    d_qkv_out = reinterpret_cast<__nv_bfloat16*>(d_slab_a);
    d_fc1_out = reinterpret_cast<__nv_bfloat16*>(d_slab_a);

    IIE_CUDA_CHECK(cudaMalloc(&d_q, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_k, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_v, (size_t)S * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)M_pad * ATTN_D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_proj_out, (size_t)M_pad * D * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_swiglu_out, (size_t)M_pad * FFN * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_cos, (size_t)S * 96 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_sin, (size_t)S * 96 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_temb, (size_t)M_t * 2688 * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_temb_silu, (size_t)M_t * 2688 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_z_adaln, (size_t)M_t * 24 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_mod_table, (size_t)M_t * 96768 * 2));
    IIE_CUDA_CHECK(cudaMalloc(&d_rms_inv, (size_t)S * 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_amax_bits, 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_scale_a, 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_inv_scale_a, 4));
    IIE_CUDA_CHECK(cudaMalloc(&d_adaln_idx, (size_t)S * 4));

    IIE_CUDA_CHECK(cudaMemcpy(d_x_init, b_x.data(), b_x.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(d_temb, b_temb.data(), b_temb.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(d_adaln_idx, b_adaln_idx.data(), b_adaln_idx.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(d_cos, b_cos.data(), b_cos.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemcpy(d_sin, b_sin.data(), b_sin.size(), cudaMemcpyHostToDevice));
    IIE_CUDA_CHECK(cudaMemset(d_amax_bits, 0, 4));

    // Precompute z = silu(temb) @ V_24.T ONCE
    cudaStream_t st = 0;
    launch_silu_f32_to_bf16(d_temb, d_temb_silu, M_t * 2688, st);
    gemm.run_gemm(M_t, 24, 2688, 1,
                  arena.ptr<void>(arena.globals.adaln_v_basis_bf16_off),
                  d_temb_silu, d_z_adaln, nullptr, nullptr, st);
    sdpa.prepare(S, H, Dh);
    IIE_CUDA_CHECK(cudaDeviceSynchronize());

    bool all_ok = true;
    int test_blocks[2] = {0, 2};
    for (int bi : test_blocks) {
        const IieH3BlockDesc& blk = arena.blocks[bi];
        bool is_fp8 = (blk.is_fp8 != 0);

        auto run_one_block = [&](bool dump_stage_checks) {
            IIE_CUDA_CHECK(cudaMemcpyAsync(d_x, d_x_init, (size_t)S * D * 2, cudaMemcpyDeviceToDevice, st));

            // 1. FoldedAdaLN: mod_table = z @ w_folded.T + bias (exact FP32 accum + bias!)
            launch_folded_adaln_gemm_bias_bf16(
                d_z_adaln, arena.ptr<__nv_bfloat16>(blk.adaln_w_folded_off),
                arena.ptr<__nv_bfloat16>(blk.adaln_bias_off),
                d_mod_table, M_t, IIE_H3_ADALN_OUT_DIM, 24, st);

            // 2. Norm1 + AdaLN + QKV
            if (is_fp8) {
                launch_rmsnorm_adaln_dyn_fp8(
                    d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off),
                    d_mod_table, d_adaln_idx, d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a,
                    d_x_fp8, S, M_pad, D, 6, 0, 1, 1e-5f, st);
                if (dump_stage_checks) {
                    launch_rmsnorm_adaln_bf16(
                        d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off),
                        d_mod_table, d_adaln_idx, d_h_bf16, S, M_pad, D, 6, 0, 1, 1e-5f, st);
                    IIE_CUDA_CHECK(cudaDeviceSynchronize());
                    float h_sa = 0.0f;
                    IIE_CUDA_CHECK(cudaMemcpy(&h_sa, d_scale_a, 4, cudaMemcpyDeviceToHost));
                    auto ph1 = compare_bf16_device_vs_file(d_h_bf16, sub + "/blk" + std::to_string(bi) + "_h1.bf16", (size_t)S * D);
                    printf("  [Stage blk%d] h1: cos=%.6f relL2=%.5f max=%.4f | scale_a=%.6f (amax=%.4f)\n",
                           bi, ph1.cos_sim, ph1.rel_l2, ph1.max_abs, h_sa, h_sa * 448.0f);
                }
                gemm.run_gemm(M_pad, QKV_D, D, 0,
                              arena.ptr<void>(blk.qkv_w_off), d_x_fp8, d_qkv_out,
                              d_scale_a, arena.ptr<float>(blk.qkv_scale_off), st);
            } else {
                launch_rmsnorm_adaln_bf16(
                    d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off),
                    d_mod_table, d_adaln_idx, d_h_bf16, S, M_pad, D, 6, 0, 1, 1e-5f, st);
                if (dump_stage_checks) {
                    IIE_CUDA_CHECK(cudaDeviceSynchronize());
                    auto ph1 = compare_bf16_device_vs_file(d_h_bf16, sub + "/blk" + std::to_string(bi) + "_h1.bf16", (size_t)S * D);
                    printf("  [Stage blk%d] h1: cos=%.6f relL2=%.5f max=%.4f\n",
                           bi, ph1.cos_sim, ph1.rel_l2, ph1.max_abs);
                }
                gemm.run_gemm(M_pad, QKV_D, D, 1,
                              arena.ptr<void>(blk.qkv_w_off), d_h_bf16, d_qkv_out,
                              nullptr, nullptr, st);
            }

            // 3. Fused QKV split + QKNorm + 3D partial RoPE
            launch_qkv_split_qknorm_rope(
                d_qkv_out, arena.ptr<__nv_bfloat16>(blk.norm_q_w_off), arena.ptr<__nv_bfloat16>(blk.norm_k_w_off),
                d_cos, d_sin, d_q, d_k, d_v, S, H, Dh, 1e-5f, st);

            if (dump_stage_checks) {
                IIE_CUDA_CHECK(cudaDeviceSynchronize());
                auto pq = compare_bf16_device_vs_file(d_q, sub + "/blk" + std::to_string(bi) + "_q.bf16", (size_t)S * ATTN_D);
                auto pk = compare_bf16_device_vs_file(d_k, sub + "/blk" + std::to_string(bi) + "_k.bf16", (size_t)S * ATTN_D);
                auto pv = compare_bf16_device_vs_file(d_v, sub + "/blk" + std::to_string(bi) + "_v.bf16", (size_t)S * ATTN_D);
                printf("  [Stage blk%d] Q: cos=%.6f relL2=%.5f max=%.4f | K: cos=%.6f | V: cos=%.6f\n",
                       bi, pq.cos_sim, pq.rel_l2, pq.max_abs, pk.cos_sim, pv.cos_sim);
            }

            // 4. Dense Non-Causal BF16 FlashAttention via cuDNN 9.20 SDPA
            sdpa.run_bthd_bf16(d_q, d_k, d_v, d_attn_out, S, H, Dh, st);

            if (dump_stage_checks) {
                IIE_CUDA_CHECK(cudaDeviceSynchronize());
                auto pa = compare_bf16_device_vs_file(d_attn_out, sub + "/blk" + std::to_string(bi) + "_attn_out.bf16", (size_t)S * ATTN_D);
                printf("  [Stage blk%d] AttnOut: cos=%.6f relL2=%.5f max=%.4f\n", bi, pa.cos_sim, pa.rel_l2, pa.max_abs);
            }

            // 5. to_out projection
            if (is_fp8) {
                launch_dyn_fp8_quant_bf16(d_attn_out, d_amax_bits, d_scale_a, d_inv_scale_a, d_attn_fp8, S, M_pad, ATTN_D, st);
                gemm.run_gemm(M_pad, D, ATTN_D, 0,
                              arena.ptr<void>(blk.out_w_off), d_attn_fp8, d_proj_out,
                              d_scale_a, arena.ptr<float>(blk.out_scale_off), st);
            } else {
                if (M_pad > S) IIE_CUDA_CHECK(cudaMemsetAsync(d_attn_out + (size_t)S * ATTN_D, 0, (size_t)(M_pad - S) * ATTN_D * 2, st));
                gemm.run_gemm(M_pad, D, ATTN_D, 1,
                              arena.ptr<void>(blk.out_w_off), d_attn_out, d_proj_out,
                              nullptr, nullptr, st);
            }

            // 6. Residual 1 + Norm2 + AdaLN + FC1
            if (is_fp8) {
                launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(
                    d_x, d_proj_out, d_mod_table, d_adaln_idx, 6, 2,
                    arena.ptr<__nv_bfloat16>(blk.norm2_w_off),
                    d_mod_table, d_adaln_idx, 6, 3, 4,
                    d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a, d_x_fp8,
                    S, M_pad, D, 1e-5f, st);
                gemm.run_gemm(M_pad, FC1_D, D, 0,
                              arena.ptr<void>(blk.fc1_w_off), d_x_fp8, d_fc1_out,
                              d_scale_a, arena.ptr<float>(blk.fc1_scale_off), st);
            } else {
                launch_gate_residual_bf16(d_x, d_proj_out, d_mod_table, d_adaln_idx, S, D, 6, 2, st);
                launch_rmsnorm_adaln_bf16(
                    d_x, arena.ptr<__nv_bfloat16>(blk.norm2_w_off),
                    d_mod_table, d_adaln_idx, d_h_bf16, S, M_pad, D, 6, 3, 4, 1e-5f, st);
                gemm.run_gemm(M_pad, FC1_D, D, 1,
                              arena.ptr<void>(blk.fc1_w_off), d_h_bf16, d_fc1_out,
                              nullptr, nullptr, st);
            }

            if (dump_stage_checks) {
                IIE_CUDA_CHECK(cudaDeviceSynchronize());
                auto px1 = compare_bf16_device_vs_file(d_x, sub + "/blk" + std::to_string(bi) + "_x1.bf16", (size_t)S * D);
                printf("  [Stage blk%d] x1 (post-attn res): cos=%.6f relL2=%.5f max=%.4f\n", bi, px1.cos_sim, px1.rel_l2, px1.max_abs);
            }

            // 7. Value-first SwiGLU + FC2 (ALWAYS BF16!) + Residual 2
            launch_swiglu_bf16_padded(d_fc1_out, d_swiglu_out, S, M_pad, FFN, st);
            if (dump_stage_checks) {
                IIE_CUDA_CHECK(cudaDeviceSynchronize());
                auto psw = compare_bf16_device_vs_file(d_swiglu_out, sub + "/blk" + std::to_string(bi) + "_sw.bf16", (size_t)S * FFN);
                printf("  [Stage blk%d] SwiGLU: cos=%.6f relL2=%.5f max=%.4f\n", bi, psw.cos_sim, psw.rel_l2, psw.max_abs);
            }

            gemm.run_gemm(M_pad, D, FFN, 1,
                          arena.ptr<void>(blk.fc2_w_off), d_swiglu_out, d_proj_out,
                          nullptr, nullptr, st);
            launch_gate_residual_bf16(d_x, d_proj_out, d_mod_table, d_adaln_idx, S, D, 6, 5, st);
        };

        // Run once for parity (also autotunes cuBLASLt!)
        run_one_block(check_intermediates);
        IIE_CUDA_CHECK(cudaDeviceSynchronize());

        auto py = compare_bf16_device_vs_file(d_x, sub + "/blk" + std::to_string(bi) + "_y_out.bf16", (size_t)S * D);
        double min_cos = is_fp8 ? 0.998 : 0.9999;
        double max_rel = is_fp8 ? 0.03 : 0.005;
        bool pass = (py.cos_sim >= min_cos && py.rel_l2 < max_rel);
        if (!pass) all_ok = false;

        // Warm timing (no host sync inside block forward!)
        cudaEvent_t e0, e1, e_attn0, e_attn1;
        IIE_CUDA_CHECK(cudaEventCreate(&e0));
        IIE_CUDA_CHECK(cudaEventCreate(&e1));
        IIE_CUDA_CHECK(cudaEventCreate(&e_attn0));
        IIE_CUDA_CHECK(cudaEventCreate(&e_attn1));

        // 1 warmup + 3 timed runs
        run_one_block(false);
        IIE_CUDA_CHECK(cudaDeviceSynchronize());
        int n_rep = (S >= 40000) ? 3 : 5;
        std::vector<double> tot_ms, attn_ms;
        for (int r = 0; r < n_rep; ++r) {
            IIE_CUDA_CHECK(cudaMemcpyAsync(d_x, d_x_init, (size_t)S * D * 2, cudaMemcpyDeviceToDevice, st));
            IIE_CUDA_CHECK(cudaEventRecord(e0, st));
            // Time just attention inside the stream too? Measure total block here (includes D2D x copy ~2.4ms at 50688; subtract or exclude!)
            // Wait: run block in-place on d_x directly without copying d_x_init for clean kernel timing!
            launch_folded_adaln_gemm_bias_bf16(d_z_adaln, arena.ptr<__nv_bfloat16>(blk.adaln_w_folded_off), arena.ptr<__nv_bfloat16>(blk.adaln_bias_off), d_mod_table, M_t, IIE_H3_ADALN_OUT_DIM, 24, st);
            if (is_fp8) {
                launch_rmsnorm_adaln_dyn_fp8(d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off), d_mod_table, d_adaln_idx, d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a, d_x_fp8, S, M_pad, D, 6, 0, 1, 1e-5f, st);
                gemm.run_gemm(M_pad, QKV_D, D, 0, arena.ptr<void>(blk.qkv_w_off), d_x_fp8, d_qkv_out, d_scale_a, arena.ptr<float>(blk.qkv_scale_off), st);
            } else {
                launch_rmsnorm_adaln_bf16(d_x, arena.ptr<__nv_bfloat16>(blk.norm1_w_off), d_mod_table, d_adaln_idx, d_h_bf16, S, M_pad, D, 6, 0, 1, 1e-5f, st);
                gemm.run_gemm(M_pad, QKV_D, D, 1, arena.ptr<void>(blk.qkv_w_off), d_h_bf16, d_qkv_out, nullptr, nullptr, st);
            }
            launch_qkv_split_qknorm_rope(d_qkv_out, arena.ptr<__nv_bfloat16>(blk.norm_q_w_off), arena.ptr<__nv_bfloat16>(blk.norm_k_w_off), d_cos, d_sin, d_q, d_k, d_v, S, H, Dh, 1e-5f, st);
            IIE_CUDA_CHECK(cudaEventRecord(e_attn0, st));
            sdpa.run_bthd_bf16(d_q, d_k, d_v, d_attn_out, S, H, Dh, st);
            IIE_CUDA_CHECK(cudaEventRecord(e_attn1, st));
            if (is_fp8) {
                launch_dyn_fp8_quant_bf16(d_attn_out, d_amax_bits, d_scale_a, d_inv_scale_a, d_attn_fp8, S, M_pad, ATTN_D, st);
                gemm.run_gemm(M_pad, D, ATTN_D, 0, arena.ptr<void>(blk.out_w_off), d_attn_fp8, d_proj_out, d_scale_a, arena.ptr<float>(blk.out_scale_off), st);
                launch_fused_gate_res_rmsnorm_adaln_dyn_fp8(d_x, d_proj_out, d_mod_table, d_adaln_idx, 6, 2, arena.ptr<__nv_bfloat16>(blk.norm2_w_off), d_mod_table, d_adaln_idx, 6, 3, 4, d_rms_inv, d_amax_bits, d_scale_a, d_inv_scale_a, d_x_fp8, S, M_pad, D, 1e-5f, st);
                gemm.run_gemm(M_pad, FC1_D, D, 0, arena.ptr<void>(blk.fc1_w_off), d_x_fp8, d_fc1_out, d_scale_a, arena.ptr<float>(blk.fc1_scale_off), st);
            } else {
                gemm.run_gemm(M_pad, D, ATTN_D, 1, arena.ptr<void>(blk.out_w_off), d_attn_out, d_proj_out, nullptr, nullptr, st);
                launch_gate_residual_bf16(d_x, d_proj_out, d_mod_table, d_adaln_idx, S, D, 6, 2, st);
                launch_rmsnorm_adaln_bf16(d_x, arena.ptr<__nv_bfloat16>(blk.norm2_w_off), d_mod_table, d_adaln_idx, d_h_bf16, S, M_pad, D, 6, 3, 4, 1e-5f, st);
                gemm.run_gemm(M_pad, FC1_D, D, 1, arena.ptr<void>(blk.fc1_w_off), d_h_bf16, d_fc1_out, nullptr, nullptr, st);
            }
            launch_swiglu_bf16_padded(d_fc1_out, d_swiglu_out, S, M_pad, FFN, st);
            gemm.run_gemm(M_pad, D, FFN, 1, arena.ptr<void>(blk.fc2_w_off), d_swiglu_out, d_proj_out, nullptr, nullptr, st);
            launch_gate_residual_bf16(d_x, d_proj_out, d_mod_table, d_adaln_idx, S, D, 6, 5, st);
            IIE_CUDA_CHECK(cudaEventRecord(e1, st));
            IIE_CUDA_CHECK(cudaEventSynchronize(e1));
            float t_tot = 0.0f, t_at = 0.0f;
            IIE_CUDA_CHECK(cudaEventElapsedTime(&t_tot, e0, e1));
            IIE_CUDA_CHECK(cudaEventElapsedTime(&t_at, e_attn0, e_attn1));
            tot_ms.push_back(t_tot);
            attn_ms.push_back(t_at);
        }
        std::sort(tot_ms.begin(), tot_ms.end());
        std::sort(attn_ms.begin(), attn_ms.end());
        double med_tot = tot_ms[tot_ms.size() / 2];
        double med_attn = attn_ms[attn_ms.size() / 2];

        printf("[Gate 1] S=%d (M_pad=%d) blk=%d (%s) | cos=%.6f (req>=%.4f) relL2=%.5f (req<%.3f) maxAbs=%.4f | %s | total=%.2f ms (dense_sdpa=%.2f ms, non_attn=%.2f ms)\n",
               S, M_pad, bi, is_fp8 ? "FP8" : "BF16",
               py.cos_sim, min_cos, py.rel_l2, max_rel, py.max_abs,
               pass ? "PASS" : "FAIL",
               med_tot, med_attn, med_tot - med_attn);
        fflush(stdout);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaEventDestroy(e_attn0); cudaEventDestroy(e_attn1);
    }

    cudaFree(d_x_init); cudaFree(d_x); cudaFree(d_h_bf16); cudaFree(d_x_fp8); cudaFree(d_attn_fp8);
    cudaFree(d_slab_a); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn_out); cudaFree(d_proj_out); cudaFree(d_swiglu_out);
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_temb); cudaFree(d_temb_silu);
    cudaFree(d_z_adaln); cudaFree(d_mod_table); cudaFree(d_rms_inv);
    cudaFree(d_amax_bits); cudaFree(d_scale_a); cudaFree(d_inv_scale_a); cudaFree(d_adaln_idx);
    return all_ok;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.iie> <ref_dir> [pad_align=128]\n", argv[0]);
        return 1;
    }
    const char* iie_path = argv[1];
    std::string ref_dir = argv[2];
    int pad_align = (argc >= 4) ? atoi(argv[3]) : 128;

    WeightArena arena;
    if (!arena.load(iie_path)) return 1;

    LtGemmCache gemm;
    gemm.init(64ULL * 1024ULL * 1024ULL, true);

    CudnnSdpaRunner sdpa;
    sdpa.init();

    bool ok1 = test_shape(arena, gemm, sdpa, ref_dir, 1024, pad_align, true);
    bool ok2 = test_shape(arena, gemm, sdpa, ref_dir, 50688, pad_align, false);

    sdpa.destroy();
    gemm.destroy();
    arena.destroy();

    if (!ok1 || !ok2) {
        fprintf(stderr, "[Gate 1] FAILED!\n");
        return 1;
    }
    printf("[Gate 1] ALL CHECKS PASSED (Layer-0 BF16 & Layer-2 FP8 at S=1024 & S=50688)!\n");
    return 0;
}
