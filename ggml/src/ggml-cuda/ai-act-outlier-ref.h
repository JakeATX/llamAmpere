#pragma once

// Pure C++17 clean-room reference for online 6-sigma INT8 activation outlier splitting
// (H256 / H128 rotated S128 activations + sparse FP32 sidecar epilogue for AI65NL).
//
// Mathematical bound (Chebyshev / Markov inequality):
//   For any real 128-vector v with rms = sqrt((1/128) sum_i v_i^2) > 0, the number of
//   elements satisfying |v_i| > sigma * rms is strictly bounded by floor(128 / sigma^2).
//   At sigma = 6.0, count <= 3 < 4 always.
//   For user-supplied sigma < 5.7, iterative tightening (thr *= 1.05f, up to 16 steps;
//   3.5 * 1.05^16 = 7.64 > 6.0) guarantees count <= AI_ACT_OUTLIER_MAX_PER_128 (4)
//   with zero dropped marked outliers.

#include "../ggml-ai4.h"
#include "../ggml-ai65nl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static constexpr int   AI_ACT_OUTLIER_MAX_PER_128 = 4;
static constexpr float AI_ACT_OUTLIER_MIN_RMS     = 1e-12f;

struct ai_act_outlier_entry {
    uint32_t k_col;
    float    val;
};

static inline void ai_act_fwht_inplace_cpu(float * v, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

// Rotate one token row x[0..K-1] into the AI65NL rotated basis (H256 if K%256==0 else H128).
static inline void ai_act_rotate_row_cpu(const float * x, float * x_rot, int K) {
    const int rb = ((K & 255) == 0) ? 256 : 128;
    const float nrm = (rb == 256) ? 0.0625f : 0.08838834764831845f;
    for (int b = 0; b < K; b += rb) {
        for (int i = 0; i < rb; ++i) {
            const uint32_t sw = ai4_sign_bits[i >> 5];
            const bool neg = ((sw >> (i & 31)) & 1u) != 0;
            x_rot[b + i] = x[b + i] * (neg ? -nrm : nrm);
        }
        ai_act_fwht_inplace_cpu(x_rot + b, rb);
    }
}

// Quantize one rotated token row x_rot[0..K-1] into per-128 clean INT8 (q_lin[K], s[K/128])
// plus sparse FP32 outlier sidecar entries for elements exceeding sigma * rms.
// If enable_split == false, runs standard per-128 absmax/127 quantization with 0 sidecar entries.
static inline void ai_act_s128_split_row_cpu(
        const float * x_rot,
        int K,
        float sigma,
        bool enable_split,
        int8_t * q_lin,
        float  * s_out,
        std::vector<ai_act_outlier_entry> & outliers) {
    outliers.clear();
    const int nk = K >> 7;
    const float clamped_sigma = std::max(3.5f, std::min(20.0f, sigma));

    for (int u = 0; u < nk; ++u) {
        const float * grp = x_rot + u * 128;
        float clean[128];
        float sum_sq = 0.0f;
        for (int i = 0; i < 128; ++i) {
            clean[i] = grp[i];
            sum_sq += grp[i] * grp[i];
        }
        if (enable_split) {
            const float rms = std::sqrt(sum_sq * (1.0f / 128.0f));
            if (rms > AI_ACT_OUTLIER_MIN_RMS) {
                float thr = clamped_sigma * rms;
                int cnt = 0;
                for (int i = 0; i < 128; ++i) {
                    if (std::fabs(clean[i]) > thr) {
                        cnt++;
                    }
                }
                if (cnt > 0) {
                    // Chebyshev-safe tightening guarantees cnt <= 4 in at most 16 steps
                    // (3.5 * 1.05^16 = 7.64 > 6.0) without dropping any element above the final threshold.
                    for (int iter = 0; iter < 16 && cnt > AI_ACT_OUTLIER_MAX_PER_128; ++iter) {
                        thr *= 1.05f;
                        cnt = 0;
                        for (int i = 0; i < 128; ++i) {
                            if (std::fabs(clean[i]) > thr) {
                                cnt++;
                            }
                        }
                    }
                    if (cnt > 0 && cnt <= AI_ACT_OUTLIER_MAX_PER_128) {
                        for (int i = 0; i < 128; ++i) {
                            if (std::fabs(clean[i]) > thr) {
                                outliers.push_back({ static_cast<uint32_t>(u * 128 + i), clean[i] });
                                clean[i] = 0.0f;
                            }
                        }
                    }
                }
            }
        }
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            amax = std::max(amax, std::fabs(clean[i]));
        }
        s_out[u] = amax * (1.0f / 127.0f);
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int i = 0; i < 128; ++i) {
            int qi = static_cast<int>(std::nearbyintf(clean[i] * inv_s));
            qi = std::max(-127, std::min(127, qi));
            q_lin[u * 128 + i] = static_cast<int8_t>(qi);
        }
    }
}

// Decode a single AI65NL weight at (row m, rotated column k_col) directly from the packed slab.
static inline float ai_act_ai65nl_decode_single_cpu(const uint8_t * W, int M, int K, int m, uint32_t k_col) {
    (void) M;
    const int64_t nk   = K >> 7;
    const int64_t slab = m >> 4;
    const int     r    = m & 15;
    const int64_t u    = static_cast<int64_t>(k_col >> 7);
    const int     lk   = static_cast<int>(k_col & 127u);
    const int     h    = lk >> 6;
    const int     p    = (lk & 63) >> 1;
    const int     sec  = lk & 1;

    const uint8_t * unit = W + slab * nk * AI65NL_UNIT_BYTES + u * AI65NL_UNIT_BYTES;
    const uint16_t * dh  = reinterpret_cast<const uint16_t *>(unit + ai65nl_unit_d_off(u));
    const uint32_t * hw  = reinterpret_cast<const uint32_t *>(unit + ai65nl_unit_words_off(u))
                           + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
    const float dr = ai4_fp16_to_fp32(dh[r]);

    const int bpos = p * 13;
    const int wi   = bpos >> 5;
    const int sh   = bpos & 31;
    uint32_t code  = hw[wi * AI65NL_SLAB_ROWS] >> sh;
    if (sh + 13 > 32) {
        code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
    }
    code &= 0x1FFFu;
    int q0 = 0, q1 = 0;
    ai65nl_decode_pair_i(code, &q0, &q1);
    return dr * static_cast<float>(sec ? q1 : q0);
}

// Accumulate sparse FP32 outlier correction Y[m] += sum_{(k_col, val)} W'[m, k_col] * val.
static inline void ai_act_ai65nl_sparse_epilogue_row_cpu(
        const uint8_t * W, int M, int K,
        const std::vector<ai_act_outlier_entry> & outliers,
        float * Y) {
    if (outliers.empty()) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
        for (const auto & e : outliers) {
            acc = std::fmaf(ai_act_ai65nl_decode_single_cpu(W, M, K, m, e.k_col), e.val, acc);
        }
        Y[m] += acc;
    }
}
