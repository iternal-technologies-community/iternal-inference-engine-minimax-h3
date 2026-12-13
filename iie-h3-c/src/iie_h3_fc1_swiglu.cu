#include "iie_h3_fc1_swiglu.h"

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"

#include <cmath>
#include <cstdio>

namespace iie_h3 {
namespace {

// Custom CUTLASS 2.x Epilogue Functor reading BOTH device-resident scale_a and scale_b pointers!
//   Pass 1 (IsSiLU == true):  D = bf16(SiLU((*scale_a * *scale_b) * acc))
//   Pass 2 (IsSiLU == false): D = bf16(((*scale_a * *scale_b) * acc) * float(C))
template <
    typename ElementOutput_,
    int Count,
    typename ElementAccumulator_ = float,
    typename ElementCompute_ = float,
    bool IsSiLU = true
>
class LinearCombinationDualScaleSwiGLU {
public:
    using ElementOutput = ElementOutput_;
    using ElementAccumulator = ElementAccumulator_;
    using ElementCompute = ElementCompute_;
    using ElementC = ElementOutput_;
    using ElementD = ElementOutput_;

    static int const kCount = Count;
    using FragmentOutput = cutlass::Array<ElementOutput, kCount>;
    using FragmentSource = cutlass::Array<ElementC, kCount>;
    using FragmentAccumulator = cutlass::Array<ElementAccumulator, kCount>;
    using FragmentCompute = cutlass::Array<ElementCompute, kCount>;

    struct Params {
        ElementCompute const* scale_a_ptr;
        ElementCompute const* scale_b_ptr;

        CUTLASS_HOST_DEVICE
        Params() : scale_a_ptr(nullptr), scale_b_ptr(nullptr) {}

        CUTLASS_HOST_DEVICE
        Params(ElementCompute const* sa, ElementCompute const* sb)
            : scale_a_ptr(sa), scale_b_ptr(sb) {}
    };

private:
    ElementCompute alpha_;

public:
    CUTLASS_HOST_DEVICE
    LinearCombinationDualScaleSwiGLU(Params const& params) {
        ElementCompute sa = params.scale_a_ptr ? *params.scale_a_ptr : ElementCompute(1.0f);
        ElementCompute sb = params.scale_b_ptr ? *params.scale_b_ptr : ElementCompute(1.0f);
        alpha_ = sa * sb;
    }

    CUTLASS_HOST_DEVICE
    bool is_source_needed() const {
        return !IsSiLU;
    }

    CUTLASS_HOST_DEVICE
    void set_k_partition(int /*k_partition*/, int /*k_partition_count*/) {}

    // Pass 2: D = (alpha * acc) * source (in-place safe: each CTA owns a disjoint output tile)
    CUTLASS_HOST_DEVICE
    FragmentOutput operator()(FragmentAccumulator const& acc, FragmentSource const& src) const {
        cutlass::NumericArrayConverter<ElementCompute, ElementAccumulator, kCount> acc_conv;
        cutlass::NumericArrayConverter<ElementCompute, ElementC, kCount> src_conv;
        cutlass::NumericArrayConverter<ElementOutput, ElementCompute, kCount> out_conv;

        FragmentCompute a = acc_conv(acc);
        FragmentCompute s = src_conv(src);
        FragmentCompute out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount; ++i) {
            out[i] = (alpha_ * a[i]) * s[i];
        }
        return out_conv(out);
    }

    // Pass 1: D = SiLU(alpha * acc)
    CUTLASS_HOST_DEVICE
    FragmentOutput operator()(FragmentAccumulator const& acc) const {
        cutlass::NumericArrayConverter<ElementCompute, ElementAccumulator, kCount> acc_conv;
        cutlass::NumericArrayConverter<ElementOutput, ElementCompute, kCount> out_conv;

        FragmentCompute a = acc_conv(acc);
        FragmentCompute out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount; ++i) {
            float x = alpha_ * a[i];
            out[i] = x / (1.0f + expf(-x));
        }
        return out_conv(out);
    }
};

using EpiSiLU = LinearCombinationDualScaleSwiGLU<cutlass::bfloat16_t, 8, float, float, true>;
using EpiMul  = LinearCombinationDualScaleSwiGLU<cutlass::bfloat16_t, 8, float, float, false>;

using GemmSiLU = cutlass::gemm::device::GemmUniversal<
    cutlass::float_e4m3_t, cutlass::layout::RowMajor,
    cutlass::float_e4m3_t, cutlass::layout::ColumnMajor,
    cutlass::bfloat16_t,   cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    EpiSiLU,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3,
    16,
    16,
    cutlass::arch::OpMultiplyAddFastAccum
>;

using GemmMul = cutlass::gemm::device::GemmUniversal<
    cutlass::float_e4m3_t, cutlass::layout::RowMajor,
    cutlass::float_e4m3_t, cutlass::layout::ColumnMajor,
    cutlass::bfloat16_t,   cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    EpiMul,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3,
    16,
    16,
    cutlass::arch::OpMultiplyAddFastAccum
>;

} // namespace

bool launch_fused_fp8_fc1_swiglu_sm89(
    const __nv_fp8_e4m3* d_x_fp8,
    const __nv_fp8_e4m3* d_fc1_w_fp8,
    const float*         d_scale_a,
    const float*         d_scale_b,
    __nv_bfloat16*       d_out_bf16,
    int                  M_pad,
    int                  ffn_dim,
    int                  K,
    void*                d_workspace,
    cudaStream_t         stream) {
    if (M_pad <= 0 || ffn_dim <= 0 || K <= 0) return true;

    const auto* A      = reinterpret_cast<const cutlass::float_e4m3_t*>(d_x_fp8);
    const auto* W_val  = reinterpret_cast<const cutlass::float_e4m3_t*>(d_fc1_w_fp8);
    const auto* W_gate = W_val + (size_t)ffn_dim * K;
    auto*       D      = reinterpret_cast<cutlass::bfloat16_t*>(d_out_bf16);

    // Pass 1: D = SiLU((scale_a * scale_b) * (A @ W_gate^T))
    {
        typename GemmSiLU::Arguments args1(
            cutlass::gemm::GemmUniversalMode::kGemm,
            {M_pad, ffn_dim, K},
            1,
            typename EpiSiLU::Params(d_scale_a, d_scale_b),
            A, W_gate, D, D,
            (int64_t)M_pad * K, (int64_t)ffn_dim * K, (int64_t)M_pad * ffn_dim, (int64_t)M_pad * ffn_dim,
            K, K, ffn_dim, ffn_dim
        );
        GemmSiLU g1;
        cutlass::Status st = g1.initialize(args1, d_workspace, stream);
        if (st != cutlass::Status::kSuccess) {
            fprintf(stderr, "[iie-h3-c] Fused FC1+SwiGLU Pass 1 initialize failed (%d)\n", (int)st);
            return false;
        }
        st = g1(stream);
        if (st != cutlass::Status::kSuccess) {
            fprintf(stderr, "[iie-h3-c] Fused FC1+SwiGLU Pass 1 launch failed (%d)\n", (int)st);
            return false;
        }
    }

    // Pass 2: D = ((scale_a * scale_b) * (A @ W_val^T)) * D  (in-place!)
    {
        typename GemmMul::Arguments args2(
            cutlass::gemm::GemmUniversalMode::kGemm,
            {M_pad, ffn_dim, K},
            1,
            typename EpiMul::Params(d_scale_a, d_scale_b),
            A, W_val, D, D,
            (int64_t)M_pad * K, (int64_t)ffn_dim * K, (int64_t)M_pad * ffn_dim, (int64_t)M_pad * ffn_dim,
            K, K, ffn_dim, ffn_dim
        );
        GemmMul g2;
        cutlass::Status st = g2.initialize(args2, d_workspace, stream);
        if (st != cutlass::Status::kSuccess) {
            fprintf(stderr, "[iie-h3-c] Fused FC1+SwiGLU Pass 2 initialize failed (%d)\n", (int)st);
            return false;
        }
        st = g2(stream);
        if (st != cutlass::Status::kSuccess) {
            fprintf(stderr, "[iie-h3-c] Fused FC1+SwiGLU Pass 2 launch failed (%d)\n", (int)st);
            return false;
        }
    }

    return true;
}

} // namespace iie_h3
