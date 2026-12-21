#pragma once

// AI8H (s32i4): Hadamard-Rotated 8-Bit Integer with 4-bit /32 Integer Micro-Scales (SPAN = 128, 16-row units, 8.250 bpw)
// Unit geometry (16 rows x 128 cols = 2,112 bytes = 132 x 16 B = 33 x 64 B, 64-byte aligned):
//   [0..63]    uint32_t ds[16]    : interleaved per-row header for rows 0..15:
//                                     bits [15: 0] = IEEE FP16 d_top (~amax/127, NEVER divided by 16)
//                                     bits [19:16] = v0 = m0 - 1 (k =  0.. 31, m0 in {1..16})
//                                     bits [23:20] = v1 = m1 - 1 (k = 32.. 63, m1 in {1..16})
//                                     bits [27:24] = v2 = m2 - 1 (k = 64.. 95, m2 in {1..16})
//                                     bits [31:28] = v3 = m3 - 1 (k = 96..127, m3 in {1..16})
//   [64..2111] int8_t q[8][16][16]: q[k16][r][k_in], rotated weights in [-127, 127] (-128 banned)
// Effective rotated weight: w_rot[r][k] = d_top[r] * (m[k >> 5] / 16.0f) * q[k >> 4][r][k & 15]
// Offline rotation: per-row chunks of rb = ai4u_rot_size(K) (256 if K % 256 == 0 else 128)
// using ggml-ai4.h sign flip + normalized FWHT.

#include "ggml-ai4.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define AI8H_SPAN        128
#define AI8H_SUB_SPAN     32
#define AI8H_SLAB_ROWS    16
#define AI8H_SCALE_BYTES  64
#define AI8H_Q_BYTES    2048
#define AI8H_UNIT_BYTES 2112

static inline size_t ai8h_slab_nbytes(int64_t K) {
    if (K <= 0 || (K % AI8H_SPAN) != 0) {
        return 0;
    }
    return (size_t) (K / AI8H_SPAN) * (size_t) AI8H_UNIT_BYTES;
}

static inline size_t ai8h_q_offset(int k16, int r, int k_in) {
    return (size_t) AI8H_SCALE_BYTES + (((size_t) k16 * 16u + (size_t) r) * 16u + (size_t) k_in);
}

static inline uint16_t ai8h_ds_d_bits(uint32_t ds) {
    return (uint16_t) (ds & 0xFFFFu);
}

static inline int ai8h_ds_sub_m(uint32_t ds, int j) {
    return (int) ((ds >> (16 + 4 * j)) & 0xFu) + 1;
}

static inline uint32_t ai8h_pack_ds(uint16_t d_top_h, const int m[4]) {
    return (uint32_t) d_top_h |
           ((uint32_t) ((m[0] - 1) & 0xF) << 16) |
           ((uint32_t) ((m[1] - 1) & 0xF) << 20) |
           ((uint32_t) ((m[2] - 1) & 0xF) << 24) |
           ((uint32_t) ((m[3] - 1) & 0xF) << 28);
}

// IEEE-754 binary32 -> binary16 round-to-nearest-even (pure host C, no hardware intrinsics required).
static inline uint16_t ai8h_fp32_to_fp16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0) {
            return (uint16_t) (sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t) (sign | 0x7C00u);
    }
    const int32_t unbiased = (int32_t) exp - 127;
    if (unbiased > 15) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (unbiased >= -14) {
        const uint32_t h_exp  = (uint32_t) (unbiased + 15);
        const uint32_t h_mant = mant >> 13;
        const uint32_t rem    = mant & 0x1FFFu;
        uint16_t res = (uint16_t) (sign | (h_exp << 10) | h_mant);
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
            res = (uint16_t) (res + 1u);
        }
        return res;
    }
    if (unbiased >= -25) {
        const uint32_t full  = 0x800000u | mant;
        const int      shift = -unbiased - 1; // 13..24
        const uint32_t h_mant = full >> shift;
        const uint32_t mask   = (1u << shift) - 1u;
        const uint32_t half_b = 1u << (shift - 1);
        const uint32_t rem    = full & mask;
        uint16_t res = (uint16_t) (sign | h_mant);
        if (rem > half_b || (rem == half_b && (h_mant & 1u))) {
            res = (uint16_t) (res + 1u);
        }
        return res;
    }
    return (uint16_t) sign;
}

static inline int8_t ai8h_round_clamp_i8(float v) {
    long q = lrintf(v);
    if (q >  127L) q =  127L;
    if (q < -127L) q = -127L;
    return (int8_t) q;
}

// Find SSE-optimal continuous scale d_opt for one 32-element rotated sub-block (full clip sweep + optional H-diag weighting).
static inline float ai8h_opt_sub32_scale_w(const float * wj, const float * wtj, float amax_j) {
    if (!(amax_j > 0.0f) || !isfinite(amax_j)) {
        return 0.0f;
    }
    static const float sub_clips[6] = { 1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f };
    double best_sse = 1e300;
    float  best_d   = amax_j / 127.0f;
    for (int c = 0; c < 6; ++c) {
        float d = (amax_j * sub_clips[c]) / 127.0f;
        if (!(d > 0.0f)) {
            continue;
        }
        const float inv0 = 1.0f / d;
        double sum_wq = 0.0;
        double sum_qq = 0.0;
        for (int i = 0; i < AI8H_SUB_SPAN; ++i) {
            const double wi = wtj ? (double) wtj[i] : 1.0;
            const int8_t q = ai8h_round_clamp_i8(wj[i] * inv0);
            const double dq = (double) q;
            sum_wq += wi * (double) wj[i] * dq;
            sum_qq += wi * dq * dq;
        }
        if (sum_qq > 0.0 && sum_wq > 0.0) {
            d = (float) (sum_wq / sum_qq);
        }
        const float inv1 = 1.0f / d;
        double sse = 0.0;
        for (int i = 0; i < AI8H_SUB_SPAN; ++i) {
            const double wi = wtj ? (double) wtj[i] : 1.0;
            const int8_t q = ai8h_round_clamp_i8(wj[i] * inv1);
            const double diff = (double) wj[i] - (double) d * (double) q;
            sse += wi * diff * diff;
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_d   = d;
        }
    }
    return best_d;
}

static inline float ai8h_opt_sub32_scale(const float * wj, float amax_j) {
    return ai8h_opt_sub32_scale_w(wj, NULL, amax_j);
}

// Evaluate one FP16 d_top candidate across the 4 x 32-weight sub-blocks, picking the SSE-optimal
// integer sub-scale m_j in {1..16} across [m0-1, m0, m0+1] around round(16*d_opt[j]/df),
// with optional per-column weights wt[128]. out_q may be NULL if only scales are needed.
static inline double ai8h_eval_dtop_s32i4_w(
        const float * w_rot,
        const float * wt,
        const float d_opt[4],
        uint16_t dh,
        int out_m[4],
        int8_t * out_q) {
    const float df = ai4_fp16_to_fp32(dh);
    if ((dh & 0x7FFFu) == 0u || (dh & 0x7FFFu) >= 0x7C00u || !(df > 0.0f)) {
        return 1e300;
    }

    double total_sse = 0.0;
    for (int j = 0; j < 4; ++j) {
        const float * wj  = w_rot + j * AI8H_SUB_SPAN;
        const float * wtj = wt ? (wt + j * AI8H_SUB_SPAN) : NULL;
        int8_t *      qj  = out_q ? (out_q + j * AI8H_SUB_SPAN) : NULL;
        if (!(d_opt[j] > 0.0f)) {
            out_m[j] = 1;
            if (qj) memset(qj, 0, AI8H_SUB_SPAN);
            continue;
        }
        int m0 = (int) lrintf((16.0f * d_opt[j]) / df);
        if (m0 < 1)  m0 = 1;
        if (m0 > 16) m0 = 16;
        const int m_lo = (m0 > 1)  ? (m0 - 1) : 1;
        const int m_hi = (m0 < 16) ? (m0 + 1) : 16;

        int best_m = m0;
        double best_sub_sse = 1e300;
        int8_t best_sub_q[AI8H_SUB_SPAN] = { 0 };

        for (int m = m_lo; m <= m_hi; ++m) {
            const float d_sub = df * ((float) m * 0.0625f);
            if (!(d_sub > 0.0f)) {
                continue;
            }
            const float inv_sub = 1.0f / d_sub;
            int8_t cand_q[AI8H_SUB_SPAN];
            double sse = 0.0;
            for (int i = 0; i < AI8H_SUB_SPAN; ++i) {
                const double wi = wtj ? (double) wtj[i] : 1.0;
                const int8_t q = ai8h_round_clamp_i8(wj[i] * inv_sub);
                cand_q[i] = q;
                const double diff = (double) wj[i] - (double) d_sub * (double) q;
                sse += wi * diff * diff;
            }
            if (sse < best_sub_sse) {
                best_sub_sse = sse;
                best_m = m;
                if (qj) memcpy(best_sub_q, cand_q, sizeof(best_sub_q));
            }
        }
        out_m[j] = best_m;
        if (qj) memcpy(qj, best_sub_q, AI8H_SUB_SPAN);
        total_sse += best_sub_sse;
    }
    return total_sse;
}

static inline double ai8h_eval_dtop_s32i4(
        const float * w_rot,
        const float d_opt[4],
        uint16_t dh,
        int out_m[4],
        int8_t out_q[AI8H_SPAN]) {
    return ai8h_eval_dtop_s32i4_w(w_rot, NULL, d_opt, dh, out_m, out_q);
}

// Select (d_top, m[0..3]) for one rotated 128-element group with optional per-column weights wt[128].
// out_q may be NULL if caller will run sequential scalar LDLQ afterward; if non-NULL, receives RTN codes.
static inline void ai8h_select_group128_scales_w(
        const float * w_rot,
        const float * wt,
        uint16_t * out_dh,
        int out_m[4],
        int8_t * out_q) {
    float amax_sub[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float amax = 0.0f;
    for (int j = 0; j < 4; ++j) {
        float sa = 0.0f;
        const float * wj = w_rot + j * AI8H_SUB_SPAN;
        for (int i = 0; i < AI8H_SUB_SPAN; ++i) {
            const float a = fabsf(wj[i]);
            if (a > sa) {
                sa = a;
            }
        }
        amax_sub[j] = sa;
        if (sa > amax) {
            amax = sa;
        }
    }
    if (!(amax > 0.0f) || !isfinite(amax)) {
        *out_dh = 0u;
        out_m[0] = out_m[1] = out_m[2] = out_m[3] = 16;
        if (out_q) memset(out_q, 0, AI8H_SPAN);
        return;
    }

    float d_opt[4];
    float d_max = 0.0f;
    for (int j = 0; j < 4; ++j) {
        d_opt[j] = ai8h_opt_sub32_scale_w(w_rot + j * AI8H_SUB_SPAN, wt ? (wt + j * AI8H_SUB_SPAN) : NULL, amax_sub[j]);
        if (d_opt[j] > d_max) {
            d_max = d_opt[j];
        }
    }
    if (!(d_max > 0.0f)) {
        d_max = amax / 127.0f;
        for (int j = 0; j < 4; ++j) {
            d_opt[j] = amax_sub[j] / 127.0f;
        }
    }

    // Evaluate integer anchors M in {16, 15, 14, 13, 12} (d_top = d_max * 16 / M >= d_max, FP16-subnormal-safe!)
    // with 1 exact weighted least-squares refinement of d_top per anchor.
    uint16_t best_dh = 0u;
    int      best_m[4] = { 16, 16, 16, 16 };
    double   best_sse = 1e300;
    int8_t   best_q[AI8H_SPAN] = { 0 };

    for (int k = 0; k < 5; ++k) {
        const float dt = d_max * (16.0f / (float) (16 - k));
        const uint16_t dh0 = ai8h_fp32_to_fp16(dt);
        int cand_m[4] = { 16, 16, 16, 16 };
        int8_t cand_q[AI8H_SPAN] = { 0 };
        const double sse0 = ai8h_eval_dtop_s32i4_w(w_rot, wt, d_opt, dh0, cand_m, cand_q);
        if (sse0 < best_sse) {
            best_sse = sse0;
            best_dh  = dh0;
            memcpy(best_m, cand_m, sizeof(best_m));
            if (out_q) memcpy(best_q, cand_q, sizeof(best_q));
        }

        // One exact weighted least-squares refinement of d_top holding (m_j, q) fixed
        if (sse0 < 1e299) {
            double sum_wq = 0.0;
            double sum_qq = 0.0;
            for (int j = 0; j < 4; ++j) {
                const double sm = (double) cand_m[j] * 0.0625;
                const float * wj  = w_rot + j * AI8H_SUB_SPAN;
                const float * wtj = wt ? (wt + j * AI8H_SUB_SPAN) : NULL;
                const int8_t * qj = cand_q + j * AI8H_SUB_SPAN;
                for (int i = 0; i < AI8H_SUB_SPAN; ++i) {
                    const double wi  = wtj ? (double) wtj[i] : 1.0;
                    const double eff = sm * (double) qj[i];
                    sum_wq += wi * (double) wj[i] * eff;
                    sum_qq += wi * eff * eff;
                }
            }
            if (sum_qq > 0.0 && sum_wq > 0.0) {
                const uint16_t dh1 = ai8h_fp32_to_fp16((float) (sum_wq / sum_qq));
                if (dh1 != dh0) {
                    int ref_m[4] = { 16, 16, 16, 16 };
                    int8_t ref_q[AI8H_SPAN] = { 0 };
                    const double sse1 = ai8h_eval_dtop_s32i4_w(w_rot, wt, d_opt, dh1, ref_m, out_q ? ref_q : NULL);
                    if (sse1 < best_sse) {
                        best_sse = sse1;
                        best_dh  = dh1;
                        memcpy(best_m, ref_m, sizeof(best_m));
                        if (out_q) memcpy(best_q, ref_q, sizeof(best_q));
                    }
                }
            }
        }
    }

    if (best_dh == 0u) {
        const uint16_t dh = ai8h_fp32_to_fp16(amax / 127.0f);
        const double sse = ai8h_eval_dtop_s32i4_w(w_rot, wt, d_opt, dh, best_m, out_q ? best_q : NULL);
        if (!(sse < 1e299)) {
            *out_dh = 0u;
            out_m[0] = out_m[1] = out_m[2] = out_m[3] = 16;
            if (out_q) memset(out_q, 0, AI8H_SPAN);
            return;
        }
        best_dh = dh;
    }

    *out_dh = best_dh;
    memcpy(out_m, best_m, sizeof(best_m));
    if (out_q) memcpy(out_q, best_q, AI8H_SPAN);
}

// Quantize one rotated 128-element group into packed uint32_t ds (FP16 d_top + 4x4b sub-scales) and 128 int8 weights.
static inline void ai8h_quantize_group128(const float * w_rot, uint32_t * out_ds, int8_t out_q[AI8H_SPAN]) {
    uint16_t best_dh = 0u;
    int      best_m[4] = { 16, 16, 16, 16 };
    ai8h_select_group128_scales_w(w_rot, NULL, &best_dh, best_m, out_q);
    if (best_dh == 0u) {
        *out_ds = 0u;
        return;
    }
    *out_ds = ai8h_pack_ds(best_dh, best_m);
}

static inline void ai8h_rotate_block(const float * src, int rb, float * dst_rot) {
    const float norm = ai4_rot_norm(rb);
    for (int j = 0; j < rb; ++j) {
        dst_rot[j] = ai4_sign_neg(j) ? -src[j] : src[j];
    }
    ai4_fwht_n(dst_rot, rb);
    for (int j = 0; j < rb; ++j) {
        dst_rot[j] *= norm;
    }
}

// Quantize one 16-row slab [16, K] row-major original-basis FP32 -> dst_slab ((K/128) * 2112 bytes).
static inline bool ai8h_quantize_slab_f32(const float * src, int64_t K, void * dst_slab) {
    if (!src || !dst_slab || K <= 0 || (K % AI8H_SPAN) != 0) {
        return false;
    }
    const int rb       = ai4u_rot_size(K); // 256 if K % 256 == 0, else 128
    const int64_t nu   = K / AI8H_SPAN;
    const int ups      = rb / AI8H_SPAN;   // 2 or 1
    uint8_t * dst_u8   = (uint8_t *) dst_slab;

    memset(dst_u8, 0, (size_t) nu * (size_t) AI8H_UNIT_BYTES);

    float rot_buf[256];
    for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
        const float * row_src = src + (size_t) r * (size_t) K;
        for (int64_t b0 = 0; b0 < K; b0 += rb) {
            ai8h_rotate_block(row_src + b0, rb, rot_buf);
            const int64_t u_base = b0 / AI8H_SPAN;
            for (int su = 0; su < ups; ++su) {
                const int64_t u = u_base + su;
                uint8_t * unit  = dst_u8 + (size_t) u * (size_t) AI8H_UNIT_BYTES;
                uint32_t * ds   = (uint32_t *) unit;
                int8_t q128[AI8H_SPAN];
                ai8h_quantize_group128(rot_buf + (size_t) su * AI8H_SPAN, &ds[r], q128);
                for (int k16 = 0; k16 < 8; ++k16) {
                    memcpy(unit + ai8h_q_offset(k16, r, 0), q128 + k16 * 16, 16);
                }
            }
        }
    }
    return true;
}

// Dequantize one 16-row slab into [16, K] row-major rotated-basis FP32.
static inline bool ai8h_dequantize_slab_rotated(const void * src_slab, int64_t K, float * dst_rot) {
    if (!src_slab || !dst_rot || K <= 0 || (K % AI8H_SPAN) != 0) {
        return false;
    }
    const int64_t nu   = K / AI8H_SPAN;
    const uint8_t * u8 = (const uint8_t *) src_slab;

    for (int64_t u = 0; u < nu; ++u) {
        const uint8_t * unit  = u8 + (size_t) u * (size_t) AI8H_UNIT_BYTES;
        const uint32_t * ds   = (const uint32_t *) unit;
        const int64_t k_base  = u * AI8H_SPAN;
        for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
            const float d_top = ai4_fp16_to_fp32(ai8h_ds_d_bits(ds[r]));
            float * out_r     = dst_rot + (size_t) r * (size_t) K + (size_t) k_base;
            if (d_top == 0.0f) {
                memset(out_r, 0, (size_t) AI8H_SPAN * sizeof(float));
                continue;
            }
            for (int k16 = 0; k16 < 8; ++k16) {
                const float d_sub = d_top * ((float) ai8h_ds_sub_m(ds[r], k16 >> 1) * 0.0625f);
                const int8_t * qp = (const int8_t *) (unit + ai8h_q_offset(k16, r, 0));
                float * op        = out_r + (size_t) k16 * 16u;
                for (int k_in = 0; k_in < 16; ++k_in) {
                    op[k_in] = d_sub * (float) qp[k_in];
                }
            }
        }
    }
    return true;
}

// Dequantize one 16-row slab into [16, K] row-major ORIGINAL-basis FP32 (inverse WHT applied).
static inline bool ai8h_dequantize_slab_f32(const void * src_slab, int64_t K, float * dst_orig) {
    if (!ai8h_dequantize_slab_rotated(src_slab, K, dst_orig)) {
        return false;
    }
    const int rb = ai4u_rot_size(K);
    const int ups = rb / AI8H_SPAN;
    const uint8_t * u8 = (const uint8_t *) src_slab;
    for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
        float * row_p = dst_orig + (size_t) r * (size_t) K;
        for (int64_t b0 = 0; b0 < K; b0 += rb) {
            const int64_t u_base = b0 / AI8H_SPAN;
            bool nonzero = false;
            for (int su = 0; su < ups; ++su) {
                const uint32_t * ds = (const uint32_t *) (u8 + (size_t) (u_base + su) * (size_t) AI8H_UNIT_BYTES);
                if ((ds[r] & 0x7FFFu) != 0u) {
                    nonzero = true;
                    break;
                }
            }
            if (nonzero) {
                ai4_unrotate_n(row_p + b0, rb);
            }
        }
    }
    return true;
}

// Direct dot product of one 16-row AI8H slab against rotated activation vector x_rot[K].
// Computes sum_u d_top[r] * sum_{j=0..3} (m_j/16) * sum_{k=32j..32j+31} q * x_rot into y16[0..15].
static inline bool ai8h_vec_dot_slab_rot(int64_t K, const void * src_slab, const float * x_rot, float * y16) {
    if (!src_slab || !x_rot || !y16 || K <= 0 || (K % AI8H_SPAN) != 0) {
        return false;
    }
    const int64_t nu   = K / AI8H_SPAN;
    const uint8_t * u8 = (const uint8_t *) src_slab;
    float acc[AI8H_SLAB_ROWS];
    for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int64_t u = 0; u < nu; ++u) {
        const uint8_t * unit = u8 + (size_t) u * (size_t) AI8H_UNIT_BYTES;
        const uint32_t * ds  = (const uint32_t *) unit;
        const float * xu     = x_rot + (size_t) u * AI8H_SPAN;
        for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
            const float d_top = ai4_fp16_to_fp32(ai8h_ds_d_bits(ds[r]));
            if (d_top == 0.0f) {
                continue;
            }
            for (int j = 0; j < 4; ++j) {
                const float d_sub = d_top * ((float) ai8h_ds_sub_m(ds[r], j) * 0.0625f);
                float sacc = 0.0f;
                for (int sub = 0; sub < 2; ++sub) {
                    const int k16 = j * 2 + sub;
                    const int8_t * qp = (const int8_t *) (unit + ai8h_q_offset(k16, r, 0));
                    const float * xk  = xu + (size_t) k16 * 16u;
                    for (int k_in = 0; k_in < 16; ++k_in) {
                        sacc += (float) qp[k_in] * xk[k_in];
                    }
                }
                acc[r] += d_sub * sacc;
            }
        }
    }

    for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
        y16[r] = acc[r];
    }
    return true;
}

static inline bool ai8h_rotate_vec_f32(int64_t K, const float * x, float * x_rot) {
    if (!x || !x_rot || K <= 0 || (K % AI8H_SPAN) != 0) {
        return false;
    }
    const int rb = ai4u_rot_size(K);
    for (int64_t b0 = 0; b0 < K; b0 += rb) {
        ai8h_rotate_block(x + b0, rb, x_rot + b0);
    }
    return true;
}

// Dot one 16-row AI8H slab against original-basis x[K], using caller scratch x_rot_scratch[K].
static inline bool ai8h_vec_dot_slab_f32(int64_t K, const void * src_slab, const float * x, float * x_rot_scratch, float * y16) {
    if (!ai8h_rotate_vec_f32(K, x, x_rot_scratch)) {
        return false;
    }
    return ai8h_vec_dot_slab_rot(K, src_slab, x_rot_scratch, y16);
}

static inline bool ai8h_validate_data(const void * data, size_t nbytes) {
    if ((nbytes % AI8H_UNIT_BYTES) != 0) {
        return false;
    }
    const size_t n_units = nbytes / AI8H_UNIT_BYTES;
    const uint8_t * u8   = (const uint8_t *) data;
    for (size_t u = 0; u < n_units; ++u) {
        const uint8_t * unit = u8 + u * AI8H_UNIT_BYTES;
        const uint32_t * ds  = (const uint32_t *) unit;
        for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
            if ((ds[r] & 0x7FFFu) >= 0x7C00u) {
                return false;
            }
        }
        const int8_t * q = (const int8_t *) (unit + AI8H_SCALE_BYTES);
        for (int i = 0; i < AI8H_Q_BYTES; ++i) {
            if (q[i] == -128) {
                return false;
            }
        }
    }
    return true;
}
