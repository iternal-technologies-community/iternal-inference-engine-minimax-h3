/*
 * rht_quant_helper.c - Portable C + OpenMP RHT-2048 & Optimal-MSE INT4 Quantizer for iie-gb10
 *
 * Compiled on NVIDIA Dell GB10 (20 ARMv9 cores):
 *   gcc -O3 -march=native -fopenmp -shared -fPIC -o librht_quant_helper.so rht_quant_helper.c -lm
 *
 * EXACT BIT-FOR-BIT COMPATIBILITY CONTRACT:
 *   1. RHT-2048 PRNG (prior RHT-2048 layout specification):
 *        uint64_t splitmix64_next(uint64_t* state):
 *          z = (*state += 0x9E3779B97F4A7C15ULL);
 *          z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
 *          z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
 *          return z ^ (z >> 31);
 *        signs_2048[i] = (splitmix64_next(&s) & 1) ? 1.0f : -1.0f;  // i = 0..2047
 *        Default seed: 0x5157454E34524854ULL ("QWEN4RHT")
 *   2. FWHT-2048 (prior RHT-2048 layout specification):
 *        Step 0: x[i] *= signs_2048[i]
 *        Stages len = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024:
 *          u = x[i+j]; v = x[i+j+len]; x[i+j] = u + v; x[i+j+len] = u - v;
 *        Scale: x[i] *= 0.02209708691207961f  (1.0f / sqrtf(2048.0f))
 *   3. 7-alpha Optimal-MSE Signed INT4 Quantizer (prior RHT-2048 layout specification):
 *        ALPHAS[7] = { 1.00f, 0.95f, 0.90f, 0.86f, 0.82f, 0.78f, 0.74f }
 *        Quantized range: [-8, +7], lo-nibble first: (q0 & 0x0F) | ((q1 & 0x0F) << 4)
 *        Scale rounded to exact IEEE-754 binary16 (round-to-nearest-even) BEFORE final quantize.
 *   4. FP8 E4M3FN block-128x128 dequantization (matches vLLM dequant_block_fp8):
 *        w_f32[r, c] = lut_e4m3fn[w_fp8[r, c]] * scale_inv[r / 128, c / 128]
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define IIE_HIDDEN_SIZE      2048
#define IIE_MOE_INTER        512
#define IIE_EXP_W_GU_OFF     0ULL
#define IIE_EXP_W_DN_OFF     1048576ULL
#define IIE_EXP_S_GU_OFF     1572864ULL
#define IIE_EXP_S_DN_OFF     1574912ULL
#define IIE_EXP_RECORD_BYTES 1581056ULL

static float g_rht_sign_2048[2048];
static int   g_rht_ready = 0;

static float g_fp8_e4m3fn_lut[256];
static int   g_fp8_ready = 0;

/* Exact SplitMix64 (prior RHT-2048 layout) */
static inline uint64_t splitmix64_next(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void iie_rht_init(uint64_t seed) {
    uint64_t s = seed;
    for (int i = 0; i < 2048; i++) {
        g_rht_sign_2048[i] = (splitmix64_next(&s) & 1ULL) ? 1.0f : -1.0f;
    }
    g_rht_ready = 1;
}

void iie_rht_get_signs_2048(float* out_2048) {
    memcpy(out_2048, g_rht_sign_2048, sizeof(g_rht_sign_2048));
}

void iie_fp8_init(void) {
    for (int b = 0; b < 256; b++) {
        int s = (b >> 7) & 1;
        int e = (b >> 3) & 0xF;
        int m = b & 0x7;
        float val;
        if (e == 15 && m == 7) {
            val = NAN;
        } else if (e == 0) {
            /* Subnormal (includes +-0 when m == 0): (-1)^s * m * 2^-9 */
            val = ldexpf((float)m, -9);
            if (s) val = -val;
        } else {
            /* Normal: (-1)^s * (1 + m/8) * 2^(e - 7) = (-1)^s * (8 + m) * 2^(e - 10) */
            val = ldexpf((float)(8 + m), e - 10);
            if (s) val = -val;
        }
        g_fp8_e4m3fn_lut[b] = val;
    }
    g_fp8_ready = 1;
}

void iie_fp8_get_lut(float* out_256) {
    if (!g_fp8_ready) iie_fp8_init();
    memcpy(out_256, g_fp8_e4m3fn_lut, sizeof(g_fp8_e4m3fn_lut));
}

/* Exact IEEE-754 binary16 <-> binary32 (round-to-nearest-even) */
static inline uint16_t f32_to_f16_exact(float f) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 h = (_Float16)f;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000U;
    uint32_t exp  = (x >> 23) & 0xFFU;
    uint32_t mant = x & 0x7FFFFFU;

    if (exp == 0xFFU) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00U); /* Inf */
        uint16_t nan_m = (uint16_t)(mant >> 13);
        return (uint16_t)(sign | 0x7E00U | (nan_m ? nan_m : 1U)); /* qNaN */
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00U); /* Overflow -> Inf */
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign; /* Underflow -> +-0 */
        mant |= 0x800000U;
        int shift = 14 - new_exp;
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1U << shift) - 1U);
        uint32_t half = 1U << (shift - 1);
        if (rem > half || (rem == half && (half_mant & 1U))) {
            half_mant++;
        }
        return (uint16_t)(sign | half_mant);
    }
    /* Normal: round-to-nearest-even */
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U))) {
        half_mant++;
        if (half_mant == 0x400U) {
            half_mant = 0;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00U);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_mant);
#endif
}

static inline float f16_to_f32_exact(uint16_t h) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 fh;
    memcpy(&fh, &h, sizeof(fh));
    return (float)fh;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFU;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline float bf16_to_f32_exact(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Pure FWHT-2048 butterfly + 1/sqrt(2048) normalization (without sign multiplication) */
static inline void fwht_core_2048(float* x) {
    /* Stride 1, 2, 4 unrolled inside 8-wide blocks (identical order to cpu_kernels.c!) */
    for (int i = 0; i < 2048; i += 8) {
        float a0 = x[i + 0], a1 = x[i + 1], a2 = x[i + 2], a3 = x[i + 3];
        float a4 = x[i + 4], a5 = x[i + 5], a6 = x[i + 6], a7 = x[i + 7];
        float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        float b4 = a4 + a5, b5 = a4 - a5, b6 = a6 + a7, b7 = a6 - a7;
        float c0 = b0 + b2, c1 = b1 + b3, c2 = b0 - b2, c3 = b1 - b3;
        float c4 = b4 + b6, c5 = b5 + b7, c6 = b4 - b6, c7 = b5 - b7;
        x[i + 0] = c0 + c4; x[i + 1] = c1 + c5; x[i + 2] = c2 + c6; x[i + 3] = c3 + c7;
        x[i + 4] = c0 - c4; x[i + 5] = c1 - c5; x[i + 6] = c2 - c6; x[i + 7] = c3 - c7;
    }

    /* Strides 8 .. 1024 */
    for (int len = 8; len < 2048; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 2048; i += step) {
            float* p0 = x + i;
            float* p1 = x + i + len;
            for (int j = 0; j < len; j++) {
                float u = p0[j];
                float v = p1[j];
                p0[j] = u + v;
                p1[j] = u - v;
            }
        }
    }

    const float inv_sqrt_2048 = 0.02209708691207961f; /* 1 / sqrt(2048) */
    for (int i = 0; i < 2048; i++) {
        x[i] *= inv_sqrt_2048;
    }
}

void iie_rht_apply_2048(float* x) {
    for (int i = 0; i < 2048; i++) {
        x[i] *= g_rht_sign_2048[i];
    }
    fwht_core_2048(x);
}

void iie_rht_inverse_2048(float* x) {
    /* H = (1/sqrt(2048)) * W * D  ==>  H^{-1} = H^T = D * (1/sqrt(2048)) * W */
    fwht_core_2048(x);
    for (int i = 0; i < 2048; i++) {
        x[i] *= g_rht_sign_2048[i];
    }
}

/* Exact 7-alpha Optimal-MSE Signed INT4 Quantizer (prior RHT-2048 layout) */
uint16_t iie_quantize_row_i4_mse(const float* w, int K, uint8_t* dst_packed) {
    float max_abs = 0.0f;
    for (int i = 0; i < K; i++) {
        float a = fabsf(w[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(dst_packed, 0, (size_t)(K >> 1));
        return 0;
    }

    static const float ALPHAS[7] = { 1.00f, 0.95f, 0.90f, 0.86f, 0.82f, 0.78f, 0.74f };
    float best_scale = max_abs / 7.0f;
    float best_mse = 1e30f;

    for (int a = 0; a < 7; a++) {
        float sc = (max_abs * ALPHAS[a]) / 7.0f;
        float inv_sc = 1.0f / sc;
        float mse = 0.0f;
        for (int i = 0; i < K; i++) {
            float v = w[i] * inv_sc;
            int q = (int)lrintf(v);
            if (q < -8) q = -8;
            if (q > 7)  q = 7;
            float err = w[i] - (float)q * sc;
            mse += err * err;
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_scale = sc;
        }
    }

    uint16_t sc_h = f32_to_f16_exact(best_scale);
    float exact_sc = f16_to_f32_exact(sc_h);
    if (exact_sc <= 0.0f) {
        memset(dst_packed, 0, (size_t)(K >> 1));
        return 0;
    }
    float inv_sc = 1.0f / exact_sc;
    for (int i = 0; i < K; i += 2) {
        int q0 = (int)lrintf(w[i] * inv_sc);
        int q1 = (int)lrintf(w[i + 1] * inv_sc);
        if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
        if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
        dst_packed[i >> 1] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
    return sc_h;
}

/* OpenMP BF16 -> IEEE FP16 converter with NaN/Inf/FP16-overflow counter */
void iie_bf16_to_fp16(
    const uint16_t* src,
    uint16_t* dst,
    size_t n,
    uint64_t* out_nonfinite,
    float* out_maxabs
) {
    uint64_t nonfin = 0;
    float maxa = 0.0f;
    #pragma omp parallel for reduction(+:nonfin) reduction(max:maxa) schedule(static)
    for (size_t i = 0; i < n; i++) {
        float f = bf16_to_f32_exact(src[i]);
        if (!isfinite(f)) {
            nonfin++;
        } else {
            float a = fabsf(f);
            if (a > maxa) maxa = a;
            if (a > 65504.0f) nonfin++;
        }
        dst[i] = f32_to_f16_exact(f);
    }
    if (out_nonfinite) *out_nonfinite = nonfin;
    if (out_maxabs) *out_maxabs = maxa;
}

/* OpenMP BF16 -> FP32 converter with optional +1.0f pre-folding and NaN/Inf check */
void iie_bf16_to_fp32(
    const uint16_t* src,
    float* dst,
    size_t n,
    float add_bias,
    uint64_t* out_nonfinite
) {
    uint64_t nonfin = 0;
    #pragma omp parallel for reduction(+:nonfin) schedule(static)
    for (size_t i = 0; i < n; i++) {
        float f = bf16_to_f32_exact(src[i]) + add_bias;
        if (!isfinite(f)) nonfin++;
        dst[i] = f;
    }
    if (out_nonfinite) *out_nonfinite = nonfin;
}

/*
 * OpenMP batch packer for N MoE experts directly from raw 128x128 block-FP8 bytes + F32 scales!
 *
 * Per-expert input strides (contiguous arrays of N experts):
 *   gate_fp8   : [N, 512, 2048] uint8   (1,048,576 B/expert)
 *   gate_scale : [N, 4, 16]     float   (256 B/expert)
 *   up_fp8     : [N, 512, 2048] uint8   (1,048,576 B/expert)
 *   up_scale   : [N, 4, 16]     float   (256 B/expert)
 *   down_fp8   : [N, 2048, 512] uint8   (1,048,576 B/expert)
 *   down_scale : [N, 16, 4]     float   (256 B/expert)
 * Output:
 *   out_records: [N, 1581056]   uint8   (zero-padded 4KB-aligned expert records)
 * Returns total count of non-finite values encountered (must be 0!).
 */
uint64_t iie_pack_experts_batch_fp8(
    int num_experts,
    const uint8_t* gate_fp8,
    const float*   gate_scale,
    const uint8_t* up_fp8,
    const float*   up_scale,
    const uint8_t* down_fp8,
    const float*   down_scale,
    uint8_t*       out_records
) {
    if (!g_fp8_ready) iie_fp8_init();
    uint64_t total_nonfin = 0;

    #pragma omp parallel for reduction(+:total_nonfin) schedule(dynamic, 1)
    for (int e = 0; e < num_experts; e++) {
        uint8_t* rec = out_records + (size_t)e * IIE_EXP_RECORD_BYTES;
        /* Zero tail padding (bytes 1,579,008 .. 1,581,055) */
        memset(rec + IIE_EXP_S_DN_OFF + IIE_HIDDEN_SIZE * 2, 0,
               IIE_EXP_RECORD_BYTES - (IIE_EXP_S_DN_OFF + IIE_HIDDEN_SIZE * 2));

        uint8_t*  w_gu = rec + IIE_EXP_W_GU_OFF;
        uint8_t*  w_dn = rec + IIE_EXP_W_DN_OFF;
        uint16_t* s_gu = (uint16_t*)(rec + IIE_EXP_S_GU_OFF);
        uint16_t* s_dn = (uint16_t*)(rec + IIE_EXP_S_DN_OFF);

        const uint8_t* g_src = gate_fp8   + (size_t)e * (512ULL * 2048ULL);
        const float*   g_sc  = gate_scale + (size_t)e * 64ULL;
        const uint8_t* u_src = up_fp8     + (size_t)e * (512ULL * 2048ULL);
        const float*   u_sc  = up_scale   + (size_t)e * 64ULL;
        const uint8_t* d_src = down_fp8   + (size_t)e * (2048ULL * 512ULL);
        const float*   d_sc  = down_scale + (size_t)e * 64ULL;

        float row2048[2048];
        float row512[512];
        uint64_t local_nonfin = 0;

        /* Gate rows 0..511 (RHT-2048 rotated!) */
        for (int r = 0; r < 512; r++) {
            const uint8_t* rp = g_src + (size_t)r * 2048ULL;
            const float*   sr = g_sc  + (size_t)(r >> 7) * 16ULL;
            for (int cb = 0; cb < 16; cb++) {
                float sc = sr[cb];
                if (!isfinite(sc)) local_nonfin++;
                const uint8_t* bp = rp + (size_t)cb * 128ULL;
                float* dst = row2048 + (size_t)cb * 128ULL;
                for (int j = 0; j < 128; j++) {
                    float v = g_fp8_e4m3fn_lut[bp[j]] * sc;
                    if (!isfinite(v)) local_nonfin++;
                    dst[j] = v;
                }
            }
            iie_rht_apply_2048(row2048);
            s_gu[r] = iie_quantize_row_i4_mse(row2048, 2048, w_gu + (size_t)r * 1024ULL);
        }

        /* Up rows 512..1023 (RHT-2048 rotated!) */
        for (int r = 0; r < 512; r++) {
            const uint8_t* rp = u_src + (size_t)r * 2048ULL;
            const float*   sr = u_sc  + (size_t)(r >> 7) * 16ULL;
            for (int cb = 0; cb < 16; cb++) {
                float sc = sr[cb];
                if (!isfinite(sc)) local_nonfin++;
                const uint8_t* bp = rp + (size_t)cb * 128ULL;
                float* dst = row2048 + (size_t)cb * 128ULL;
                for (int j = 0; j < 128; j++) {
                    float v = g_fp8_e4m3fn_lut[bp[j]] * sc;
                    if (!isfinite(v)) local_nonfin++;
                    dst[j] = v;
                }
            }
            iie_rht_apply_2048(row2048);
            s_gu[512 + r] = iie_quantize_row_i4_mse(row2048, 2048, w_gu + (size_t)(512 + r) * 1024ULL);
        }

        /* Down rows 0..2047 (UNROTATED K=512!) */
        for (int r = 0; r < 2048; r++) {
            const uint8_t* rp = d_src + (size_t)r * 512ULL;
            const float*   sr = d_sc  + (size_t)(r >> 7) * 4ULL;
            for (int cb = 0; cb < 4; cb++) {
                float sc = sr[cb];
                if (!isfinite(sc)) local_nonfin++;
                const uint8_t* bp = rp + (size_t)cb * 128ULL;
                float* dst = row512 + (size_t)cb * 128ULL;
                for (int j = 0; j < 128; j++) {
                    float v = g_fp8_e4m3fn_lut[bp[j]] * sc;
                    if (!isfinite(v)) local_nonfin++;
                    dst[j] = v;
                }
            }
            s_dn[r] = iie_quantize_row_i4_mse(row512, 512, w_dn + (size_t)r * 256ULL);
        }

        total_nonfin += local_nonfin;
    }

    return total_nonfin;
}

/* Reconstruct one packed expert record back to unrotated FP32 gate/up/down for validation */
void iie_dequant_expert_record(
    const uint8_t* rec,
    float* out_gate_512x2048,
    float* out_up_512x2048,
    float* out_down_2048x512
) {
    const uint8_t*  w_gu = rec + IIE_EXP_W_GU_OFF;
    const uint8_t*  w_dn = rec + IIE_EXP_W_DN_OFF;
    const uint16_t* s_gu = (const uint16_t*)(rec + IIE_EXP_S_GU_OFF);
    const uint16_t* s_dn = (const uint16_t*)(rec + IIE_EXP_S_DN_OFF);

    for (int r = 0; r < 1024; r++) {
        float sc = f16_to_f32_exact(s_gu[r]);
        const uint8_t* src = w_gu + (size_t)r * 1024ULL;
        float* dst = (r < 512)
            ? (out_gate_512x2048 + (size_t)r * 2048ULL)
            : (out_up_512x2048 + (size_t)(r - 512) * 2048ULL);
        for (int j = 0; j < 1024; j++) {
            uint8_t byte = src[j];
            int q0 = (int)(byte & 0x0F); if (q0 >= 8) q0 -= 16;
            int q1 = (int)(byte >> 4);   if (q1 >= 8) q1 -= 16;
            dst[2 * j]     = (float)q0 * sc;
            dst[2 * j + 1] = (float)q1 * sc;
        }
        iie_rht_inverse_2048(dst);
    }

    for (int r = 0; r < 2048; r++) {
        float sc = f16_to_f32_exact(s_dn[r]);
        const uint8_t* src = w_dn + (size_t)r * 256ULL;
        float* dst = out_down_2048x512 + (size_t)r * 512ULL;
        for (int j = 0; j < 256; j++) {
            uint8_t byte = src[j];
            int q0 = (int)(byte & 0x0F); if (q0 >= 8) q0 -= 16;
            int q1 = (int)(byte >> 4);   if (q1 >= 8) q1 -= 16;
            dst[2 * j]     = (float)q0 * sc;
            dst[2 * j + 1] = (float)q1 * sc;
        }
    }
}
