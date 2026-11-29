// AI6.5NL (Base-45 Sign-Magnitude Paired Non-Linear INT8, SPAN=128, 6.625 bpw) host codec & format spec.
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
//   - 16-row x 128-K slab unit = 1,696 bytes (106 x 16B = 106 bytes/row equiv = 6.625 bpw),
//     mirrored across even/odd unit index u so words are 64B-aligned relative to slab start (16B-aligned globally)
//     and d_even+d_odd share one 64B line:
//       * even u: bytes    0..1663: uint32_t words[2][13][16], bytes 1664..1695: half d[16]
//       * odd  u: bytes    0..  31: half d[16],                bytes   32..1695: uint32_t words[2][13][16]
//     Each half-chunk (64 weights = 32 pairs) packs 32 x 13-bit codes into 13 x uint32_t (416 bits, 0 wasted):
//       code = (s1 << 12) | (s0 << 11) | u11, u11 in [0..2047], s0/s1 in {0, 1}.
//       Decoded value: w'[r][k] = (s ? -1.0f : +1.0f) * d[r] * mag_u11.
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
#define AI65NL_UNIT_BYTES     1696
#define AI65NL_ROW_BYTES      106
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

static inline double ai65nl_eval_block128_d(
        const float * abs_rot, float d, double * out_num, double * out_den) {
    const float inv_d = 1.0f / d;
    double err = 0.0, num = 0.0, den = 0.0;
    for (int p = 0; p < 64; ++p) {
        const float a0 = abs_rot[2 * p];
        const float a1 = abs_rot[2 * p + 1];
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

static inline uint16_t ai65nl_quantize_block128(const float * s_rot, uint32_t * words_h0_r, uint32_t * words_h1_r, int row_stride) {
    float abs_rot[128];
    double sum2 = 0.0;
    float amax = 0.0f;
    for (int k = 0; k < 128; ++k) {
        const float a = fabsf(s_rot[k]);
        abs_rot[k] = a;
        sum2 += (double) a * (double) a;
        if (a > amax) {
            amax = a;
        }
    }
    uint16_t best_dh = 0;
    float best_df = 0.0f;

    if (sum2 > 0.0) {
        const float rms = (float) sqrt(sum2 * (1.0 / 128.0));
        const float s_init = rms / AI65NL_SIGMA_LM90;
        const float s_max  = amax / (float) AI65NL_BONUS_HI;
        const float lo = (s_init * 0.72f < s_max * 0.85f) ? (s_init * 0.72f) : (s_max * 0.85f);
        const float hi = (s_init * 1.32f > s_max * 1.05f) ? (s_init * 1.32f) : (s_max * 1.05f);
        double best_err = 1e300;

        for (int step = 0; step < 21; ++step) {
            uint16_t dh = ai65nl_fp32_to_fp16(lo + (hi - lo) * ((float) step / 20.0f));
            for (int it = 0; it < 2; ++it) {
                const float d = ai4_fp16_to_fp32(dh);
                if (!(d > 0.0f)) {
                    break;
                }
                double num = 0.0, den = 0.0;
                const double err = ai65nl_eval_block128_d(abs_rot, d, &num, &den);
                if (err < best_err) {
                    best_err = err;
                    best_dh = dh;
                    best_df = d;
                }
                if (!(den > 0.0)) {
                    break;
                }
                const uint16_t dh2 = ai65nl_fp32_to_fp16((float) (num / den));
                if (dh2 == dh) {
                    break;
                }
                dh = dh2;
            }
        }

        // Exact FP16 local ULP polish (+/-4) around best_dh
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) {
                continue;
            }
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) {
                continue;
            }
            const uint16_t dh = (uint16_t) ci;
            const float d = ai4_fp16_to_fp32(dh);
            if (!(d > 0.0f)) {
                continue;
            }
            const double err = ai65nl_eval_block128_d(abs_rot, d, NULL, NULL);
            if (err < best_err) {
                best_err = err;
                best_dh = dh;
                best_df = d;
            }
        }
    }

    const float inv_d = (best_df > 0.0f) ? (1.0f / best_df) : 0.0f;
    for (int h = 0; h < 2; ++h) {
        uint32_t * hw = (h == 0) ? words_h0_r : words_h1_r;
        for (int wi = 0; wi < AI65NL_WORDS_PER_HALF; ++wi) {
            hw[wi * row_stride] = 0u;
        }
        const float * sh_ptr = s_rot + h * 64;
        for (int p = 0; p < 32; ++p) {
            const float v0 = sh_ptr[2 * p];
            const float v1 = sh_ptr[2 * p + 1];
            const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u;
            const uint32_t s1 = (v1 < 0.0f) ? 1u : 0u;
            uint32_t u11 = 0u;
            if (best_df > 0.0f) {
                int q0 = 1, q1 = 1;
                u11 = ai65nl_quant_pair_u11(fabsf(v0), fabsf(v1), inv_d, &q0, &q1);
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
    return best_dh;
}

// Mirrored 64-byte-aligned unit layout (1,696 B/unit = 6.625 bpw, pair = 3,392 B = 53 x 64 B):
//   even u: [words (1,664 B = 26 x 64 B) | half d[16] (32 B)]  -> words at 0 mod 64
//   odd  u: [half d[16] (32 B) | words (1,664 B = 26 x 64 B)]  -> words at 0 mod 64; d_even+d_odd share 1 64B line!
static inline size_t ai65nl_unit_d_off(int64_t u) {
    return (u & 1) ? 0u : 1664u;
}

static inline size_t ai65nl_unit_words_off(int64_t u) {
    return (u & 1) ? 32u : 0u;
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
            uint16_t * dh = (uint16_t *) (unit + ai65nl_unit_d_off(u));
            uint32_t * words = (uint32_t *) (unit + ai65nl_unit_words_off(u));
            dh[r] = ai65nl_quantize_block128(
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
        const uint16_t * dh = (const uint16_t *) (unit + ai65nl_unit_d_off(u));
        const uint32_t * words = (const uint32_t *) (unit + ai65nl_unit_words_off(u));
        for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
            const float dr = ai4_fp16_to_fp32(dh[r]);
            float * row = dst + (int64_t) r * K + u * AI65NL_SPAN;
            for (int h = 0; h < 2; ++h) {
                const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
                float * dst_h = row + h * 64;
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
        const uint16_t * dh = (const uint16_t *) (unit + ai65nl_unit_d_off(u));
        const uint32_t * words = (const uint32_t *) (unit + ai65nl_unit_words_off(u));
        const float dr = ai4_fp16_to_fp32(dh[r]);
        for (int h = 0; h < 2; ++h) {
            const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
            const float * xh = x_rot + u * AI65NL_SPAN + h * 64;
            float chunk_acc = 0.0f;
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
                chunk_acc += (float) q0 * xh[2 * p] + (float) q1 * xh[2 * p + 1];
            }
            acc += dr * chunk_acc;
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
