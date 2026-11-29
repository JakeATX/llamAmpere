// AI6.5NL-s32i4 (Base-45 Sign-Magnitude Paired Non-Linear INT8 + 4-bit/32 sub-scales, SPAN=128, 6.750 bpw) host codec & format spec.
//
// Format (GGML_TYPE_AI65NL):
//   - Tensor [K, M], K % 128 == 0, M % 16 == 0 (expert stacks [K, M, E] supported natively).
//   - Rotated basis along K: w' = (1/sqrt(rb)) H_rb D w, where rb = (K % 256 == 0) ? 256 : 128 and D uses
//     ai4_sign_bits (matching ggml-ai4.h). Activations use the exact same rotation, so W x = W' x'.
//   - 45-level symmetric Block-128-tuned INT8 magnitude codebook MAG45[45] in [1..121] (90 core levels)
//     plus 23 Bonus-2D outlier magnitude pairs in u11=[2025..2047] (100% of 2048 LUT slots used, hi=127):
//       * u11 in [   0..2024]: (MAG45[u11 % 45], MAG45[u11 / 45])
//       * u11 in [2025..2035]: (127, BONUS11[u11 - 2025])
//       * u11 in [2036..2046]: (BONUS11[u11 - 2036], 127)
//       * u11 == 2047        : (127, 127)
//   - 16-row x 128-K slab unit = 1,728 bytes (108 x 16B = 27 x 64B exact 64B aligned = 108 B/row = 6.750 bpw):
//       * bytes    0..  63: uint32_t ds[16]           (interleaved per-row header, r = 0..15):
//           - bits [15: 0]: uint16_t d_top            (IEEE FP16 super-scale ~ d_max; NEVER divided by 16!)
//           - bits [19:16]: m0 - 1                    (k =  0.. 31, decoded m0 in {1..16})
//           - bits [23:20]: m1 - 1                    (k = 32.. 63, decoded m1 in {1..16})
//           - bits [27:24]: m2 - 1                    (k = 64.. 95, decoded m2 in {1..16})
//           - bits [31:28]: m3 - 1                    (k = 96..127, decoded m3 in {1..16})
//       * bytes   64..1727: uint32_t words[2][13][16] (h=0..1 half-chunk, wi=0..12 word, r=0..15 row)
//     Each half-chunk (64 weights = 32 pairs) packs 32 x 13-bit codes into 13 x uint32_t (416 bits, 0 wasted):
//       code = (s1 << 12) | (s0 << 11) | u11, u11 in [0..2047], s0/s1 in {0, 1}.
//       Decoded value: w'[r][k] = (s ? -1.0f : +1.0f) * (d_top[r] * (m[k >> 5] / 16.0f)) * mag_u11.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-ai4.h"
#include "ggml-ai65nl-lut.inc"

#define AI65NL_SPAN           128
#define AI65NL_SLAB_ROWS      16
#define AI65NL_HEADER_BYTES   64
#define AI65NL_UNIT_BYTES     1728
#define AI65NL_ROW_BYTES      108
#define AI65NL_WORDS_PER_HALF 13
#define AI65NL_BONUS_HI       127
#define AI65NL_SIGMA_LM90     42.3610f

#ifdef __cplusplus
extern "C" {
#endif

static const uint8_t ai65nl_mag45[45] = {
     1,  3,  5,  7,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 47, 49, 51, 54, 56, 59, 61,
    64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121
};

static const uint8_t ai65nl_bonus11[11] = {
    4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105
};

static const uint8_t ai65nl_nearest_lut256[256] = AI65NL_NEAREST_LUT256_INIT;

static inline uint16_t ai65nl_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx > 0x7F800000u) {
        return (uint16_t) (sign | 0x7E00u | ((absx >> 13) & 0x03FFu) | 1u); // NaN
    }
    if (absx >= 0x477FF000u) { // >= 65520 -> clamp to max finite FP16 for quant scales, or Inf if input was Inf
        if (absx >= 0x7F800000u) {
            return (uint16_t) (sign | 0x7C00u);
        }
        return (uint16_t) (sign | 0x7BFFu);
    }
    if (absx < 0x38800000u) { // subnormal or zero in FP16
        if (absx < 0x33000000u) {
            return (uint16_t) sign;
        }
        const uint32_t shift = 125u - (absx >> 23);
        const uint32_t mant = 0x00800000u | (absx & 0x007FFFFFu);
        uint32_t res = mant >> (shift + 1);
        const uint32_t rem = mant & ((1u << (shift + 1)) - 1u);
        const uint32_t half = 1u << shift;
        if (rem > half || (rem == half && (res & 1u))) {
            ++res;
        }
        return (uint16_t) (sign | res);
    }
    uint32_t exp = ((absx >> 23) - 112u) << 10;
    uint32_t mant = (absx >> 13) & 0x03FFu;
    const uint32_t rem = absx & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0;
            exp += 0x0400u;
        }
    }
    return (uint16_t) (sign | exp | mant);
}

static inline size_t ai65nl_slab_bytes(int64_t K) {
    return (K > 0 && K % AI65NL_SPAN == 0)
        ? (size_t) (K / AI65NL_SPAN) * AI65NL_UNIT_BYTES
        : 0u;
}

static inline void ai65nl_rotate_n(float * x, int n) {
    const float s = ai4_rot_norm(n);
    for (int i = 0; i < n; ++i) {
        if (ai4_sign_neg(i)) {
            x[i] = -x[i];
        }
    }
    ai4_fwht_n(x, n);
    for (int i = 0; i < n; ++i) {
        x[i] *= s;
    }
}

static inline void ai65nl_rotate_row(const float * src, float * dst, int64_t K) {
    const int rb = ai4u_rot_size(K);
    if (dst != src) {
        memcpy(dst, src, (size_t) K * sizeof(float));
    }
    for (int64_t b = 0; b < K; b += rb) {
        ai65nl_rotate_n(dst + b, rb);
    }
}

static inline void ai65nl_unrotate_row(float * x, int64_t K) {
    const int rb = ai4u_rot_size(K);
    for (int64_t b = 0; b < K; b += rb) {
        ai4_unrotate_n(x + b, rb);
    }
}

static inline int ai65nl_nearest_mag45(float ax) {
    const int idx = (int) (ax * 2.0f);
    if (idx >= 255) {
        return 44;
    }
    if (idx <= 0) {
        return 0;
    }
    return (int) ai65nl_nearest_lut256[idx];
}

static inline uint32_t ai65nl_encode_pair(uint32_t s0, uint32_t m0, uint32_t s1, uint32_t m1) {
    return ((s1 & 1u) << 12) | ((s0 & 1u) << 11) | (m1 * 45u + m0);
}

static inline uint32_t ai65nl_encode_pair_u11(uint32_t s0, uint32_t s1, uint32_t u11) {
    return ((s1 & 1u) << 12) | ((s0 & 1u) << 11) | (u11 & 0x7FFu);
}

static inline void ai65nl_decode_pair_i(uint32_t code, int * v0, int * v1) {
    const uint32_t u11 = code & 0x7FFu;
    int a0, a1;
    if (u11 < 2025u) {
        const uint32_t m1 = u11 / 45u;
        const uint32_t m0 = u11 - m1 * 45u;
        a0 = (int) ai65nl_mag45[m0];
        a1 = (int) ai65nl_mag45[m1];
    } else if (u11 < 2036u) {
        a0 = AI65NL_BONUS_HI;
        a1 = (int) ai65nl_bonus11[u11 - 2025u];
    } else if (u11 < 2047u) {
        a0 = (int) ai65nl_bonus11[u11 - 2036u];
        a1 = AI65NL_BONUS_HI;
    } else {
        a0 = AI65NL_BONUS_HI;
        a1 = AI65NL_BONUS_HI;
    }
    *v0 = (code & 0x800u)  ? -a0 : a0;
    *v1 = (code & 0x1000u) ? -a1 : a1;
}

static inline int ai65nl_nearest_bonus11(float ax) {
    int best = 0;
    float best_d = fabsf(ax - (float) ai65nl_bonus11[0]);
    for (int j = 1; j < 11; ++j) {
        const float d = fabsf(ax - (float) ai65nl_bonus11[j]);
        if (d < best_d) {
            best_d = d;
            best = j;
        }
    }
    return best;
}

static inline uint32_t ai65nl_quant_pair_u11(float a0, float a1, float inv_d, int * q0_out, int * q1_out) {
    const float x0 = a0 * inv_d;
    const float x1 = a1 * inv_d;
    const int m0 = ai65nl_nearest_mag45(x0);
    const int m1 = ai65nl_nearest_mag45(x1);
    int q0 = (int) ai65nl_mag45[m0];
    int q1 = (int) ai65nl_mag45[m1];
    uint32_t u11 = (uint32_t) (m1 * 45 + m0);

    // Fast path: >99.5% of pairs stay within core [1..121] (midpoint(121, 127) = 124.0).
    if (x0 >= 124.0f || x1 >= 124.0f) {
        float best_e = (x0 - (float) q0) * (x0 - (float) q0) + (x1 - (float) q1) * (x1 - (float) q1);
        if (x0 >= 124.0f) {
            const int j = ai65nl_nearest_bonus11(x1);
            const int c1 = (int) ai65nl_bonus11[j];
            const float e0 = x0 - (float) AI65NL_BONUS_HI;
            const float e1 = x1 - (float) c1;
            const float e = e0 * e0 + e1 * e1;
            if (e < best_e) {
                best_e = e;
                q0 = AI65NL_BONUS_HI;
                q1 = c1;
                u11 = 2025u + (uint32_t) j;
            }
        }
        if (x1 >= 124.0f) {
            const int j = ai65nl_nearest_bonus11(x0);
            const int c0 = (int) ai65nl_bonus11[j];
            const float e0 = x0 - (float) c0;
            const float e1 = x1 - (float) AI65NL_BONUS_HI;
            const float e = e0 * e0 + e1 * e1;
            if (e < best_e) {
                best_e = e;
                q0 = c0;
                q1 = AI65NL_BONUS_HI;
                u11 = 2036u + (uint32_t) j;
            }
        }
        if (x0 >= 124.0f && x1 >= 124.0f) {
            const float e0 = x0 - (float) AI65NL_BONUS_HI;
            const float e1 = x1 - (float) AI65NL_BONUS_HI;
            const float e = e0 * e0 + e1 * e1;
            if (e < best_e) {
                q0 = AI65NL_BONUS_HI;
                q1 = AI65NL_BONUS_HI;
                u11 = 2047u;
            }
        }
    }
    *q0_out = q0;
    *q1_out = q1;
    return u11;
}

static inline uint32_t ai65nl_pack_ds(uint16_t d_top, int m0, int m1, int m2, int m3) {
    return (uint32_t) d_top
        | (((uint32_t) (m0 - 1) & 0xFu) << 16)
        | (((uint32_t) (m1 - 1) & 0xFu) << 20)
        | (((uint32_t) (m2 - 1) & 0xFu) << 24)
        | (((uint32_t) (m3 - 1) & 0xFu) << 28);
}

static inline float ai65nl_unpack_d_top(uint32_t ds) {
    return ai4_fp16_to_fp32((uint16_t) (ds & 0xFFFFu));
}

static inline int ai65nl_unpack_m(uint32_t ds, int j) {
    return (int) (((ds >> (16 + 4 * j)) & 0xFu) + 1u);
}

static inline double ai65nl_eval_sub32_d(
        const float * abs32, float d, double * out_num, double * out_den) {
    if (!(d > 0.0f)) {
        double err = 0.0;
        for (int k = 0; k < 32; ++k) {
            err += (double) abs32[k] * (double) abs32[k];
        }
        if (out_num) *out_num = 0.0;
        if (out_den) *out_den = 0.0;
        return err;
    }
    const float inv_d = 1.0f / d;
    double err = 0.0, num = 0.0, den = 0.0;
    for (int p = 0; p < 16; ++p) {
        const float a0 = abs32[2 * p];
        const float a1 = abs32[2 * p + 1];
        int q0 = 1, q1 = 1;
        (void) ai65nl_quant_pair_u11(a0, a1, inv_d, &q0, &q1);
        const double e0 = (double) a0 - (double) q0 * (double) d;
        const double e1 = (double) a1 - (double) q1 * (double) d;
        err += e0 * e0 + e1 * e1;
        num += (double) a0 * (double) q0 + (double) a1 * (double) q1;
        den += (double) (q0 * q0 + q1 * q1);
    }
    if (out_num) *out_num = num;
    if (out_den) *out_den = den;
    return err;
}

static inline double ai65nl_eval_block128_s32(
        const float * abs_rot,
        const float d_star[4],
        float d_top,
        int out_m[4],
        double * out_ls_d_top) {
    double total_err = 0.0;
    double top_num = 0.0, top_den = 0.0;
    const float inv_top = (d_top > 0.0f) ? (16.0f / d_top) : 0.0f;

    for (int j = 0; j < 4; ++j) {
        const float * abs32 = abs_rot + j * 32;
        int m_hat = (int) lroundf(d_star[j] * inv_top);
        if (m_hat < 1)  m_hat = 1;
        if (m_hat > 16) m_hat = 16;

        int m_lo = (m_hat > 2)  ? (m_hat - 2) : 1;
        int m_hi = (m_hat < 15) ? (m_hat + 2) : 16;
        double best_j_err = 1e300;
        double best_j_num = 0.0, best_j_den = 0.0;
        int best_mj = m_hat;

        for (int mj = m_lo; mj <= m_hi; ++mj) {
            const float dj = d_top * ((float) mj * 0.0625f);
            double nj = 0.0, dj_den = 0.0;
            const double ej = ai65nl_eval_sub32_d(abs32, dj, &nj, &dj_den);
            if (ej < best_j_err) {
                best_j_err = ej;
                best_j_num = nj;
                best_j_den = dj_den;
                best_mj    = mj;
            }
        }
        out_m[j]   = best_mj;
        total_err += best_j_err;
        top_num   += (double) best_mj * best_j_num;
        top_den   += (double) (best_mj * best_mj) * best_j_den;
    }

    if (out_ls_d_top) {
        *out_ls_d_top = (top_den > 0.0) ? (16.0 * top_num / top_den) : 0.0;
    }
    return total_err;
}

static inline uint32_t ai65nl_quantize_block128(
        const float * s_rot, uint32_t * words_h0_r, uint32_t * words_h1_r, int row_stride) {
    float abs_rot[128];
    float d_star[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float d_max = 0.0f;

    // Step 1: find continuous MSE-optimal scale d_star[j] for each 32-weight sub-block.
    for (int j = 0; j < 4; ++j) {
        double sum2 = 0.0;
        float amax = 0.0f;
        const float * sr = s_rot + j * 32;
        float * ar = abs_rot + j * 32;
        for (int k = 0; k < 32; ++k) {
            const float a = fabsf(sr[k]);
            ar[k] = a;
            sum2 += (double) a * (double) a;
            if (a > amax) {
                amax = a;
            }
        }
        if (sum2 > 0.0) {
            const float rms = (float) sqrt(sum2 * (1.0 / 32.0));
            const float s_init = rms / AI65NL_SIGMA_LM90;
            const float s_max  = amax / (float) AI65NL_BONUS_HI;
            const float lo = (s_init * 0.72f < s_max * 0.85f) ? (s_init * 0.72f) : (s_max * 0.85f);
            const float hi = (s_init * 1.32f > s_max * 1.05f) ? (s_init * 1.32f) : (s_max * 1.05f);
            double best_err = 1e300;
            float best_dj = s_max;

            for (int step = 0; step < 7; ++step) {
                float d = lo + (hi - lo) * ((float) step / 6.0f);
                for (int it = 0; it < 2; ++it) {
                    if (!(d > 0.0f)) {
                        break;
                    }
                    double num = 0.0, den = 0.0;
                    const double err = ai65nl_eval_sub32_d(ar, d, &num, &den);
                    if (err < best_err) {
                        best_err = err;
                        best_dj  = d;
                    }
                    if (!(den > 0.0)) {
                        break;
                    }
                    const float d2 = (float) (num / den);
                    if (fabsf(d2 - d) <= 1e-4f * d) {
                        break;
                    }
                    d = d2;
                }
            }
            d_star[j] = best_dj;
            if (best_dj > d_max) {
                d_max = best_dj;
            }
        }
    }

    uint16_t best_dh = 0;
    float best_df = 0.0f;
    int best_m[4] = { 16, 16, 16, 16 };

    // Step 2: jointly optimize FP16 D_top (~ d_max, NEVER d_max/16 -> avoids FP16 subnormals!)
    // and four 4-bit integer sub-scales m[j] in {1..16}.
    if (d_max > 0.0f) {
        static const float alphas[11] = {
            0.85f, 0.90f, 0.94f, 0.975f, 1.00f, 1.025f, 1.055f, 1.085f, 1.125f, 1.17f, 1.24f
        };
        double best_err = 1e300;
        uint16_t cand_top[2] = { 0, 0 };
        double   cand_err[2] = { 1e300, 1e300 };

        for (int ai = 0; ai < 11; ++ai) {
            const uint16_t dh = ai65nl_fp32_to_fp16(d_max * alphas[ai]);
            const float df = ai4_fp16_to_fp32(dh);
            if (!(df > 0.0f)) {
                continue;
            }
            int mj[4];
            double ls_d = 0.0;
            const double err = ai65nl_eval_block128_s32(abs_rot, d_star, df, mj, &ls_d);
            if (err < best_err) {
                best_err = err;
                best_dh  = dh;
                best_df  = df;
                for (int j = 0; j < 4; ++j) best_m[j] = mj[j];
            }
            const uint16_t dh_ls = (ls_d > 0.0) ? ai65nl_fp32_to_fp16((float) ls_d) : dh;
            if (err < cand_err[0]) {
                cand_err[1] = cand_err[0];
                cand_top[1] = cand_top[0];
                cand_err[0] = err;
                cand_top[0] = dh_ls;
            } else if (err < cand_err[1] && dh_ls != cand_top[0]) {
                cand_err[1] = err;
                cand_top[1] = dh_ls;
            }
        }

        // Refine top-2 closed-form LS candidates
        for (int ci = 0; ci < 2; ++ci) {
            uint16_t dh = cand_top[ci];
            for (int it = 0; it < 2 && dh > 0; ++it) {
                const float df = ai4_fp16_to_fp32(dh);
                if (!(df > 0.0f)) {
                    break;
                }
                int mj[4];
                double ls_d = 0.0;
                const double err = ai65nl_eval_block128_s32(abs_rot, d_star, df, mj, &ls_d);
                if (err < best_err) {
                    best_err = err;
                    best_dh  = dh;
                    best_df  = df;
                    for (int j = 0; j < 4; ++j) best_m[j] = mj[j];
                }
                const uint16_t dh2 = (ls_d > 0.0) ? ai65nl_fp32_to_fp16((float) ls_d) : dh;
                if (dh2 == dh) {
                    break;
                }
                dh = dh2;
            }
        }

        // Exact FP16 local ULP polish (+/-2) around best_dh
        const int center = (int) best_dh;
        for (int delta = -2; delta <= 2; ++delta) {
            if (delta == 0) {
                continue;
            }
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) {
                continue;
            }
            const uint16_t dh = (uint16_t) ci;
            const float df = ai4_fp16_to_fp32(dh);
            if (!(df > 0.0f)) {
                continue;
            }
            int mj[4];
            const double err = ai65nl_eval_block128_s32(abs_rot, d_star, df, mj, NULL);
            if (err < best_err) {
                best_err = err;
                best_dh  = dh;
                best_df  = df;
                for (int j = 0; j < 4; ++j) best_m[j] = mj[j];
            }
        }
    }

    float inv_dj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (best_df > 0.0f) {
        for (int j = 0; j < 4; ++j) {
            const float dj = best_df * ((float) best_m[j] * 0.0625f);
            inv_dj[j] = (dj > 0.0f) ? (1.0f / dj) : 0.0f;
        }
    }

    for (int h = 0; h < 2; ++h) {
        uint32_t * hw = (h == 0) ? words_h0_r : words_h1_r;
        for (int wi = 0; wi < AI65NL_WORDS_PER_HALF; ++wi) {
            hw[wi * row_stride] = 0u;
        }
        const float * sh_ptr = s_rot + h * 64;
        for (int p = 0; p < 32; ++p) {
            const int j = h * 2 + (p >> 4);
            const float v0 = sh_ptr[2 * p];
            const float v1 = sh_ptr[2 * p + 1];
            const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u;
            const uint32_t s1 = (v1 < 0.0f) ? 1u : 0u;
            uint32_t u11 = 0u;
            if (inv_dj[j] > 0.0f) {
                int q0 = 1, q1 = 1;
                u11 = ai65nl_quant_pair_u11(fabsf(v0), fabsf(v1), inv_dj[j], &q0, &q1);
            }
            const uint32_t code = ai65nl_encode_pair_u11(s0, s1, u11);
            const int bpos = p * 13;
            const int wi   = bpos >> 5;
            const int sh   = bpos & 31;
            hw[wi * row_stride] |= (code << sh);
            if (sh + 13 > 32) {
                hw[(wi + 1) * row_stride] |= (code >> (32 - sh));
            }
        }
    }
    return ai65nl_pack_ds(best_dh, best_m[0], best_m[1], best_m[2], best_m[3]);
}

static inline bool ai65nl_quantize_slab(const float * src, int64_t K, void * dst) {
    if (!src || !dst || K <= 0 || K % AI65NL_SPAN != 0) {
        return false;
    }
    float stack_buf[8192];
    float * row_rot = (K <= 8192) ? stack_buf : (float *) malloc((size_t) K * sizeof(float));
    if (!row_rot) {
        return false;
    }
    const int64_t nk = K / AI65NL_SPAN;
    uint8_t * dst_b = (uint8_t *) dst;

    for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
        ai65nl_rotate_row(src + (int64_t) r * K, row_rot, K);
        for (int64_t u = 0; u < nk; ++u) {
            uint8_t * unit = dst_b + u * AI65NL_UNIT_BYTES;
            uint32_t * ds = (uint32_t *) unit;
            uint32_t * words = (uint32_t *) (unit + AI65NL_HEADER_BYTES);
            ds[r] = ai65nl_quantize_block128(
                row_rot + u * AI65NL_SPAN,
                words + r,
                words + AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r,
                AI65NL_SLAB_ROWS);
        }
    }

    if (row_rot != stack_buf) {
        free(row_rot);
    }
    return true;
}

static inline void ai65nl_dequantize_slab_rotated(const uint8_t * src, float * dst, int64_t K) {
    const int64_t nk = K / AI65NL_SPAN;
    for (int64_t u = 0; u < nk; ++u) {
        const uint8_t * unit = src + u * AI65NL_UNIT_BYTES;
        const uint32_t * ds = (const uint32_t *) unit;
        const uint32_t * words = (const uint32_t *) (unit + AI65NL_HEADER_BYTES);
        for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
            const uint32_t dsr = ds[r];
            const float d_top = ai65nl_unpack_d_top(dsr);
            float dj[4];
            for (int j = 0; j < 4; ++j) {
                dj[j] = d_top * ((float) ai65nl_unpack_m(dsr, j) * 0.0625f);
            }
            float * row = dst + (int64_t) r * K + u * AI65NL_SPAN;
            for (int h = 0; h < 2; ++h) {
                const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
                float * dst_h = row + h * 64;
                for (int p = 0; p < 32; ++p) {
                    const float dr = dj[h * 2 + (p >> 4)];
                    const int bpos = p * 13;
                    const int wi   = bpos >> 5;
                    const int sh   = bpos & 31;
                    uint32_t code = hw[wi * AI65NL_SLAB_ROWS] >> sh;
                    if (sh + 13 > 32) {
                        code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
                    }
                    code &= 0x1FFFu;
                    int q0 = 0, q1 = 0;
                    ai65nl_decode_pair_i(code, &q0, &q1);
                    dst_h[2 * p]     = dr * (float) q0;
                    dst_h[2 * p + 1] = dr * (float) q1;
                }
            }
        }
    }
}

static inline void ai65nl_dequantize_slab(const uint8_t * src, float * dst, int64_t K) {
    ai65nl_dequantize_slab_rotated(src, dst, K);
    const int rb = ai4u_rot_size(K);
    for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
        for (int64_t b = 0; b < K; b += rb) {
            ai4_unrotate_n(dst + (int64_t) r * K + b, rb);
        }
    }
}

static inline float ai65nl_vec_dot_row_rot(const uint8_t * slab, int r, const float * x_rot, int64_t K) {
    const int64_t nk = K / AI65NL_SPAN;
    float acc = 0.0f;
    for (int64_t u = 0; u < nk; ++u) {
        const uint8_t * unit = slab + u * AI65NL_UNIT_BYTES;
        const uint32_t * ds = (const uint32_t *) unit;
        const uint32_t * words = (const uint32_t *) (unit + AI65NL_HEADER_BYTES);
        const uint32_t dsr = ds[r];
        const float d_top = ai65nl_unpack_d_top(dsr);
        for (int h = 0; h < 2; ++h) {
            const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
            const float * xh = x_rot + u * AI65NL_SPAN + h * 64;
            float sub_acc[2] = { 0.0f, 0.0f };
            for (int p = 0; p < 32; ++p) {
                const int bpos = p * 13;
                const int wi   = bpos >> 5;
                const int sh   = bpos & 31;
                uint32_t code = hw[wi * AI65NL_SLAB_ROWS] >> sh;
                if (sh + 13 > 32) {
                    code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
                }
                code &= 0x1FFFu;
                int q0 = 0, q1 = 0;
                ai65nl_decode_pair_i(code, &q0, &q1);
                sub_acc[p >> 4] += (float) q0 * xh[2 * p] + (float) q1 * xh[2 * p + 1];
            }
            const float m0 = (float) ai65nl_unpack_m(dsr, h * 2 + 0);
            const float m1 = (float) ai65nl_unpack_m(dsr, h * 2 + 1);
            acc += (d_top * 0.0625f) * (m0 * sub_acc[0] + m1 * sub_acc[1]);
        }
    }
    return acc;
}

static inline bool ai65nl_vec_dot_slab(const void * slab, int64_t K, const float * x_orig, float * y16) {
    if (!slab || !x_orig || !y16 || K <= 0 || K % AI65NL_SPAN != 0) {
        return false;
    }
    float stack_buf[8192];
    float * x_rot = (K <= 8192) ? stack_buf : (float *) malloc((size_t) K * sizeof(float));
    if (!x_rot) {
        return false;
    }
    ai65nl_rotate_row(x_orig, x_rot, K);
    const uint8_t * sb = (const uint8_t *) slab;
    for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
        y16[r] = ai65nl_vec_dot_row_rot(sb, r, x_rot, K);
    }
    if (x_rot != stack_buf) {
        free(x_rot);
    }
    return true;
}

#ifdef __cplusplus
}
#endif
