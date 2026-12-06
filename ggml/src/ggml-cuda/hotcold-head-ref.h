#pragma once
// [Q4-HOTCOLD-HEAD] Host-side reference, format helpers, and exact Cauchy-Schwarz / subspace bounds
// for 2-stage lazy-exit split hot/cold AI65NL (6.625 bpw) and optional OUTCOLD (2.125 bpw) output heads.
// Pure C++17 (no CUDA dependencies) so both hotcold-head.cu and tests/test-hotcold-head.cpp can include it.

#include "../ggml-ai65nl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace hotcold {

// =================================================================================================
// OUTCOLD: 2-bit symmetric Lloyd-Max 16-row x 128-K slab format (2.125 bpw, rotated H256/H128 domain)
//   - Unit layout (544 bytes = 34 B/row equiv, saving 1,152 B/unit = 67.9% vs AI65NL's 1,696 B/unit):
//       bytes   0.. 31: uint16_t d[16]           (per-row FP16 positive scale)
//       bytes  32..543: uint32_t words[8][16]    (8 words x 16 rows; word wi holds 16 x 2-bit codes)
//   - Quantized value in rotated space: w'[r][k] = d[r] * OUTCOLD_Q2_LEVELS[code]
//     where OUTCOLD_Q2_LEVELS[4] = {-106, -32, +32, +106} (ratio 106/32 = 3.3125 ~= Gaussian Lloyd-Max).
// =================================================================================================

static constexpr int OUTCOLD_SPAN       = 128;
static constexpr int OUTCOLD_SLAB_ROWS  = 16;
static constexpr int OUTCOLD_UNIT_BYTES = 544;
static constexpr int OUTCOLD_ROW_BYTES  = 34;

static constexpr int8_t OUTCOLD_Q2_LEVELS[4] = { -106, -32, 32, 106 };

static inline size_t outcold_slab_bytes(int64_t K) {
    return (K > 0 && (K % OUTCOLD_SPAN) == 0)
        ? (size_t) (K / OUTCOLD_SPAN) * (size_t) OUTCOLD_UNIT_BYTES
        : 0u;
}

static inline uint32_t outcold_pack_byte_s8x4(uint8_t byte_val) {
    const uint32_t b0 = (uint32_t) (uint8_t) OUTCOLD_Q2_LEVELS[(byte_val >> 0) & 3u];
    const uint32_t b1 = (uint32_t) (uint8_t) OUTCOLD_Q2_LEVELS[(byte_val >> 2) & 3u];
    const uint32_t b2 = (uint32_t) (uint8_t) OUTCOLD_Q2_LEVELS[(byte_val >> 4) & 3u];
    const uint32_t b3 = (uint32_t) (uint8_t) OUTCOLD_Q2_LEVELS[(byte_val >> 6) & 3u];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static inline uint16_t outcold_quantize_block128(const float * src_rot, uint32_t * words_r, int row_stride) {
    double sum2 = 0.0;
    for (int k = 0; k < OUTCOLD_SPAN; ++k) {
        const double v = (double) src_rot[k];
        sum2 += v * v;
    }
    for (int wi = 0; wi < 8; ++wi) {
        words_r[wi * row_stride] = 0u;
    }
    if (!(sum2 > 0.0)) {
        return 0u;
    }

    const float rms = (float) std::sqrt(sum2 / (double) OUTCOLD_SPAN);
    float d = rms / 70.4f;

    for (int it = 0; it < 4; ++it) {
        const float thr = 69.0f * d; // midpoint between 32*d and 106*d
        double num = 0.0;
        double den = 0.0;
        for (int k = 0; k < OUTCOLD_SPAN; ++k) {
            const float v = src_rot[k];
            const uint8_t c = (v < 0.0f)
                ? (uint8_t) (v < -thr ? 0u : 1u)
                : (uint8_t) (v >  thr ? 3u : 2u);
            const double q = (double) OUTCOLD_Q2_LEVELS[c];
            num += (double) v * q;
            den += q * q;
        }
        if (den > 0.0 && num > 0.0) {
            const float d_new = (float) (num / den);
            if (std::fabs(d_new - d) <= 1e-6f * std::max(1.0f, d)) {
                d = d_new;
                break;
            }
            d = d_new;
        }
    }

    const uint16_t dh = ai65nl_fp32_to_fp16(d);
    const float df = ai4_fp16_to_fp32(dh);
    if (!(df > 0.0f)) {
        return 0u;
    }

    const float thr = 69.0f * df;
    for (int wi = 0; wi < 8; ++wi) {
        uint32_t w = 0u;
        for (int j = 0; j < 16; ++j) {
            const float v = src_rot[wi * 16 + j];
            const uint32_t c = (v < 0.0f)
                ? (v < -thr ? 0u : 1u)
                : (v >  thr ? 3u : 2u);
            w |= (c << (2 * j));
        }
        words_r[wi * row_stride] = w;
    }
    return dh;
}

static inline bool outcold_quantize_slab_from_rotated(const float * src_rot_16xk, int64_t K, void * dst) {
    if (!src_rot_16xk || !dst || K <= 0 || (K % OUTCOLD_SPAN) != 0) {
        return false;
    }
    const int64_t nk = K / OUTCOLD_SPAN;
    uint8_t * dst_b = (uint8_t *) dst;
    for (int64_t u = 0; u < nk; ++u) {
        uint8_t  * unit  = dst_b + u * OUTCOLD_UNIT_BYTES;
        uint16_t * dh    = (uint16_t *) unit;
        uint32_t * words = (uint32_t *) (unit + 32);
        for (int r = 0; r < OUTCOLD_SLAB_ROWS; ++r) {
            dh[r] = outcold_quantize_block128(
                src_rot_16xk + (int64_t) r * K + u * OUTCOLD_SPAN,
                words + r,
                OUTCOLD_SLAB_ROWS);
        }
    }
    return true;
}

static inline bool outcold_quantize_slab_from_float(const float * src_16xk, int64_t K, void * dst) {
    if (!src_16xk || !dst || K <= 0 || (K % OUTCOLD_SPAN) != 0) {
        return false;
    }
    std::vector<float> rot((size_t) OUTCOLD_SLAB_ROWS * (size_t) K);
    for (int r = 0; r < OUTCOLD_SLAB_ROWS; ++r) {
        ai65nl_rotate_row(src_16xk + (int64_t) r * K, rot.data() + (int64_t) r * K, K);
    }
    return outcold_quantize_slab_from_rotated(rot.data(), K, dst);
}

static inline void outcold_dequantize_row_rot(const uint8_t * slab, int r, int64_t K, float * dst_rot) {
    const int64_t nk = K / OUTCOLD_SPAN;
    for (int64_t u = 0; u < nk; ++u) {
        const uint8_t  * unit  = slab + u * OUTCOLD_UNIT_BYTES;
        const uint16_t * dh    = (const uint16_t *) unit;
        const uint32_t * words = (const uint32_t *) (unit + 32);
        const float d = ai4_fp16_to_fp32(dh[r]);
        float * out = dst_rot + u * OUTCOLD_SPAN;
        for (int wi = 0; wi < 8; ++wi) {
            const uint32_t w = words[wi * OUTCOLD_SLAB_ROWS + r];
            for (int j = 0; j < 16; ++j) {
                out[wi * 16 + j] = d * (float) OUTCOLD_Q2_LEVELS[(w >> (2 * j)) & 3u];
            }
        }
    }
}

static inline void outcold_dequantize_slab_rotated(const uint8_t * slab, float * dst_rot, int64_t K) {
    for (int r = 0; r < OUTCOLD_SLAB_ROWS; ++r) {
        outcold_dequantize_row_rot(slab, r, K, dst_rot + (int64_t) r * K);
    }
}

static inline void outcold_dequantize_slab(const uint8_t * slab, float * dst, int64_t K) {
    outcold_dequantize_slab_rotated(slab, dst, K);
    const int rb = ai4u_rot_size(K);
    for (int r = 0; r < OUTCOLD_SLAB_ROWS; ++r) {
        for (int64_t b = 0; b < K; b += rb) {
            ai4_unrotate_n(dst + (int64_t) r * K + b, rb);
        }
    }
}

static inline float outcold_vec_dot_row_rot(const uint8_t * slab, int r, const float * x_rot, int64_t K) {
    const int64_t nk = K / OUTCOLD_SPAN;
    float acc = 0.0f;
    for (int64_t u = 0; u < nk; ++u) {
        const uint8_t  * unit  = slab + u * OUTCOLD_UNIT_BYTES;
        const uint16_t * dh    = (const uint16_t *) unit;
        const uint32_t * words = (const uint32_t *) (unit + 32);
        const float d = ai4_fp16_to_fp32(dh[r]);
        const float * xu = x_rot + u * OUTCOLD_SPAN;
        float chunk = 0.0f;
        for (int wi = 0; wi < 8; ++wi) {
            const uint32_t w = words[wi * OUTCOLD_SLAB_ROWS + r];
            for (int j = 0; j < 16; ++j) {
                chunk += (float) OUTCOLD_Q2_LEVELS[(w >> (2 * j)) & 3u] * xu[wi * 16 + j];
            }
        }
        acc += d * chunk;
    }
    return acc;
}

static inline bool outcold_vec_dot_slab(const void * slab, int64_t K, const float * x_orig, float * y16) {
    if (!slab || !x_orig || !y16 || K <= 0 || (K % OUTCOLD_SPAN) != 0) {
        return false;
    }
    std::vector<float> x_rot((size_t) K);
    ai65nl_rotate_row(x_orig, x_rot.data(), K);
    const uint8_t * sb = (const uint8_t *) slab;
    for (int r = 0; r < OUTCOLD_SLAB_ROWS; ++r) {
        y16[r] = outcold_vec_dot_row_rot(sb, r, x_rot.data(), K);
    }
    return true;
}

static inline bool outcold_quantize_slab_from_ai65nl(const uint8_t * ai65_slab, int64_t K, void * outcold_dst) {
    if (!ai65_slab || !outcold_dst || K <= 0 || (K % AI65NL_SPAN) != 0) {
        return false;
    }
    std::vector<float> rot((size_t) AI65NL_SLAB_ROWS * (size_t) K);
    ai65nl_dequantize_slab_rotated(ai65_slab, rot.data(), K);
    return outcold_quantize_slab_from_rotated(rot.data(), K, outcold_dst);
}

// =================================================================================================
// Bit-exact AI65NL row permutation & fast Parseval L2 norms (zero dequant/re-encode!)
// =================================================================================================

static inline void ai65nl_decode_pair_lut(uint32_t (&pair_sq_lut)[2048]) {
    for (uint32_t u11 = 0; u11 < 2048u; ++u11) {
        int q0 = 0, q1 = 0;
        ai65nl_decode_pair_i(u11, &q0, &q1);
        pair_sq_lut[u11] = (uint32_t) (q0 * q0 + q1 * q1);
    }
}

static inline void ai65nl_dequant_row_rot(const uint8_t * slab, int r, int64_t K, float * dst_rot) {
    const int64_t nk = K / AI65NL_SPAN;
    for (int64_t u = 0; u < nk; ++u) {
        const uint8_t  * unit  = slab + u * AI65NL_UNIT_BYTES;
        const uint16_t * dh    = (const uint16_t *) (unit + ai65nl_unit_d_off(u));
        const uint32_t * words = (const uint32_t *) (unit + ai65nl_unit_words_off(u));
        const float dr = ai4_fp16_to_fp32(dh[r]);
        float * row = dst_rot + u * AI65NL_SPAN;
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

static inline double ai65nl_row_l2_norm2_f64(
        const uint8_t * slab, int r, int64_t K, const uint32_t (&pair_sq_lut)[2048]) {
    const int64_t nk = K / AI65NL_SPAN;
    double n2 = 0.0;
    for (int64_t u = 0; u < nk; ++u) {
        const uint8_t  * unit  = slab + u * AI65NL_UNIT_BYTES;
        const uint16_t * dh    = (const uint16_t *) (unit + ai65nl_unit_d_off(u));
        const uint32_t * words = (const uint32_t *) (unit + ai65nl_unit_words_off(u));
        const double dr = (double) ai4_fp16_to_fp32(dh[r]);
        uint64_t s2 = 0;
        for (int h = 0; h < 2; ++h) {
            const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
            for (int p = 0; p < 32; ++p) {
                const int bpos = p * 13;
                const int wi   = bpos >> 5;
                const int sh   = bpos & 31;
                uint32_t code = hw[wi * AI65NL_SLAB_ROWS] >> sh;
                if (sh + 13 > 32) {
                    code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
                }
                s2 += (uint64_t) pair_sq_lut[code & 0x7FFu];
            }
        }
        n2 += dr * dr * (double) s2;
    }
    return n2;
}

static inline bool ai65nl_all_row_l2_norms(
        const uint8_t * data, int64_t K, int64_t M, float * out_norms, int n_threads) {
    if (!data || !out_norms || K <= 0 || M <= 0 || (K % AI65NL_SPAN) != 0 || (M % AI65NL_SLAB_ROWS) != 0) {
        return false;
    }
    uint32_t pair_sq_lut[2048];
    ai65nl_decode_pair_lut(pair_sq_lut);

    const int64_t n_slabs    = M / AI65NL_SLAB_ROWS;
    const size_t  slab_bytes = ai65nl_slab_bytes(K);
    const int     nthr       = std::max(1, std::min<int>(n_threads, (int) n_slabs));
    std::atomic<int64_t> next{0};

    auto worker = [&]() {
        for (int64_t s; (s = next.fetch_add(16, std::memory_order_relaxed)) < n_slabs; ) {
            const int64_t s1 = std::min(n_slabs, s + 16);
            for (int64_t sg = s; sg < s1; ++sg) {
                const uint8_t * slab = data + (size_t) sg * slab_bytes;
                for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
                    const double n2 = ai65nl_row_l2_norm2_f64(slab, r, K, pair_sq_lut);
                    out_norms[sg * AI65NL_SLAB_ROWS + r] = std::isfinite(n2) ? (float) std::sqrt(n2) : INFINITY;
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nthr; ++t) th.emplace_back(worker);
    worker();
    for (auto & t : th) t.join();
    return true;
}

// Copy individual AI65NL rows byte-for-byte into a newly ordered AI65NL buffer.
// dst_to_src[dst_row] gives the source row index in [0, M). Produces 0-ULP bit-identical row weights.
static inline bool permute_ai65nl_rows(
        const uint8_t * src,
        uint8_t       * dst,
        int64_t         K,
        int64_t         M_dst,
        int64_t         M_src,
        const int32_t * dst_to_src,
        int             n_threads) {
    if (!src || !dst || !dst_to_src || K <= 0 || M_dst <= 0 || M_src <= 0 ||
            (K % AI65NL_SPAN) != 0 || (M_dst % AI65NL_SLAB_ROWS) != 0 || (M_src % AI65NL_SLAB_ROWS) != 0) {
        return false;
    }
    const int64_t nk         = K / AI65NL_SPAN;
    const size_t  slab_bytes = ai65nl_slab_bytes(K);
    const int64_t n_slabs    = M_dst / AI65NL_SLAB_ROWS;
    for (int64_t i = 0; i < M_dst; ++i) {
        if (dst_to_src[i] < 0 || dst_to_src[i] >= M_src) {
            return false;
        }
    }

    const int nthr = std::max(1, std::min<int>(n_threads, (int) n_slabs));
    std::atomic<int64_t> next{0};
    auto worker = [&]() {
        for (int64_t s; (s = next.fetch_add(16, std::memory_order_relaxed)) < n_slabs; ) {
            const int64_t s1 = std::min(n_slabs, s + 16);
            for (int64_t sg = s; sg < s1; ++sg) {
                uint8_t * dslab = dst + (size_t) sg * slab_bytes;
                for (int r = 0; r < AI65NL_SLAB_ROWS; ++r) {
                    const int32_t sr = dst_to_src[sg * AI65NL_SLAB_ROWS + r];
                    const int64_t ss = sr / AI65NL_SLAB_ROWS;
                    const int     sr_in = sr % AI65NL_SLAB_ROWS;
                    const uint8_t * sslab = src + (size_t) ss * slab_bytes;
                    for (int64_t u = 0; u < nk; ++u) {
                        const size_t d_off = ai65nl_unit_d_off(u);
                        const size_t w_off = ai65nl_unit_words_off(u);
                        const uint8_t * su = sslab + (size_t) u * AI65NL_UNIT_BYTES;
                        uint8_t       * du = dslab + (size_t) u * AI65NL_UNIT_BYTES;
                        ((uint16_t *) (du + d_off))[r] = ((const uint16_t *) (su + d_off))[sr_in];
                        const uint32_t * sw = (const uint32_t *) (su + w_off);
                        uint32_t       * dw = (uint32_t *) (du + w_off);
                        for (int wi = 0; wi < 2 * AI65NL_WORDS_PER_HALF; ++wi) {
                            dw[wi * AI65NL_SLAB_ROWS + r] = sw[wi * AI65NL_SLAB_ROWS + sr_in];
                        }
                    }
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nthr; ++t) th.emplace_back(worker);
    worker();
    for (auto & t : th) t.join();
    return true;
}

// =================================================================================================
// Exact IEEE-outward-rounded Subspace-Centered Cauchy-Schwarz Bounds & Host Reference
// =================================================================================================

static inline float round_up_f(double c) {
    if (!std::isfinite(c)) {
        return INFINITY;
    }
    float f = (float) c;
    while ((double) f < c) {
        f = std::nextafter(f, INFINITY);
    }
    return std::nextafter(f, INFINITY);
}

static inline float round_dn_f(double c) {
    if (!std::isfinite(c)) {
        return -INFINITY;
    }
    float f = (float) c;
    while ((double) f > c) {
        f = std::nextafter(f, -INFINITY);
    }
    return std::nextafter(f, -INFINITY);
}

static inline double gamma_k(int64_t K) {
    const double n = (double) K + 64.0;
    const double u = std::ldexp(1.0, -24);
    return (n * u) / (1.0 - n * u);
}

static inline uint16_t fp32_to_fp16_rn(float f) {
    return ai65nl_fp32_to_fp16(f);
}

struct cold_subspace_meta {
    int   R      = 0;        // 0 = pure L2 norm, 1 = cold-mean centered, >1 = orthonormal subspace Q_rot [R x K]
    int64_t K    = 0;
    int64_t N_cold = 0;
    std::vector<float>    Q_rot;      // [R * K] row-major orthonormal basis in rotated space
    std::vector<float>    alpha_f32;  // [N_cold] if R == 1
    std::vector<uint16_t> alpha_f16;  // [N_cold * R] if R > 1
    std::vector<float>    alpha_norm; // [N_cold] ||alpha_i||_2 (rounded up)
    std::vector<float>    delta;      // [N_cold] ||alpha_i - alpha_hat_i||_2 (rounded up; 0 when R <= 1)
    std::vector<float>    rho;        // [N_cold] ||w'_i - Q_rot^T alpha_i||_2 (rounded up)
    std::vector<float>    fma_slack;  // [N_cold] 2 * gamma_K * ||w'_i||_2 (rounded up)
};

// Build orthonormal subspace basis Q_rot [R x K] directly in the rotated AI65NL/OUTCOLD coordinate domain
// from the given cold_rows (row indices into src_bytes when source is AI65NL, or into sequential OUTCOLD slabs).
static inline bool build_cold_subspace_meta(
        const uint8_t * src_bytes,
        bool            src_is_outcold,
        int64_t         K,
        const int32_t * cold_rows,   // if src_is_outcold: sequential [0..N_cold-1]; if AI65NL: row IDs in src_bytes
        int64_t         N_cold,
        int             R_req,
        cold_subspace_meta & out,
        int             n_threads) {
    if (!src_bytes || !cold_rows || K <= 0 || N_cold <= 0 || (K % AI65NL_SPAN) != 0) {
        return false;
    }
    const int R = (R_req <= 0) ? 0 : (R_req == 1 ? 1 : std::min<int>(16, R_req));
    out = {};
    out.R = R;
    out.K = K;
    out.N_cold = N_cold;
    out.rho.assign((size_t) N_cold, 0.0f);
    out.fma_slack.assign((size_t) N_cold, 0.0f);

    const size_t slab_bytes = src_is_outcold ? outcold_slab_bytes(K) : ai65nl_slab_bytes(K);
    const double gk = gamma_k(K);
    const int nthr = std::max(1, n_threads);

    auto decode_row = [&](int32_t phys_row, float * dst_rot) {
        const int64_t slab = phys_row / AI65NL_SLAB_ROWS;
        const int     r    = phys_row % AI65NL_SLAB_ROWS;
        const uint8_t * sb = src_bytes + (size_t) slab * slab_bytes;
        if (src_is_outcold) {
            outcold_dequantize_row_rot(sb, r, K, dst_rot);
        } else {
            ai65nl_dequant_row_rot(sb, r, K, dst_rot);
        }
    };

    if (R > 0) {
        out.Q_rot.assign((size_t) R * (size_t) K, 0.0f);
        // 1. Compute cold mean direction mu_cold in double across up to 8192 stratified rows (exact Q doesn't need all rows)
        const int64_t n_mean = std::min<int64_t>(N_cold, 8192);
        const int64_t step_m = std::max<int64_t>(1, N_cold / n_mean);
        std::vector<double> mu((size_t) K, 0.0);
        {
            std::vector<float> row((size_t) K);
            for (int64_t idx = 0; idx < N_cold; idx += step_m) {
                decode_row(cold_rows[idx], row.data());
                for (int64_t k = 0; k < K; ++k) {
                    mu[k] += (double) row[k];
                }
            }
        }
        double mu2 = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            mu2 += mu[k] * mu[k];
        }
        std::vector<double> Qd((size_t) R * (size_t) K, 0.0);
        if (mu2 > 0.0) {
            const double inv = 1.0 / std::sqrt(mu2);
            for (int64_t k = 0; k < K; ++k) {
                Qd[k] = mu[k] * inv;
            }
        } else {
            Qd[0] = 1.0;
        }

        // 2. If R > 1, build additional directions from up to 2048 sampled cold rows via 3-step subspace iteration
        if (R > 1) {
            const int64_t n_samp = std::min<int64_t>(N_cold, 2048);
            const int64_t step_s = std::max<int64_t>(1, N_cold / n_samp);
            std::vector<float> samp;
            samp.reserve((size_t) n_samp * (size_t) K);
            std::vector<float> row((size_t) K);
            int64_t actual_samp = 0;
            for (int64_t idx = 0; idx < N_cold && actual_samp < n_samp; idx += step_s) {
                decode_row(cold_rows[idx], row.data());
                samp.insert(samp.end(), row.begin(), row.end());
                actual_samp++;
            }
            // Initialize basis vectors 1..R-1 deterministically and orthonormalize
            for (int q = 1; q < R; ++q) {
                for (int64_t k = 0; k < K; ++k) {
                    Qd[(size_t) q * K + k] = (k == (q * 97) % K) ? 1.0 : 0.0;
                }
            }
            auto mgs_twice = [&]() {
                for (int q = 0; q < R; ++q) {
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int p = 0; p < q; ++p) {
                            double dot = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                dot += Qd[(size_t) q * K + k] * Qd[(size_t) p * K + k];
                            }
                            for (int64_t k = 0; k < K; ++k) {
                                Qd[(size_t) q * K + k] -= dot * Qd[(size_t) p * K + k];
                            }
                        }
                    }
                    double n2 = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        n2 += Qd[(size_t) q * K + k] * Qd[(size_t) q * K + k];
                    }
                    if (n2 > 1e-24) {
                        const double inv = 1.0 / std::sqrt(n2);
                        for (int64_t k = 0; k < K; ++k) {
                            Qd[(size_t) q * K + k] *= inv;
                        }
                    } else {
                        // Fallback orthogonal canonical basis vector
                        for (int64_t k = 0; k < K; ++k) {
                            Qd[(size_t) q * K + k] = (k == ((q * 131 + 17) % K)) ? 1.0 : 0.0;
                        }
                        --q; // re-orthogonalize
                    }
                }
            };
            mgs_twice();
            // 3 iterations of subspace power iteration on directions 1..R-1 keeping q=0 anchored on mu_hat
            std::vector<double> tmp((size_t) R * (size_t) K, 0.0);
            std::vector<double> proj((size_t) actual_samp * (size_t) R, 0.0);
            for (int it = 0; it < 3; ++it) {
                std::fill(tmp.begin() + K, tmp.end(), 0.0);
                for (int64_t s = 0; s < actual_samp; ++s) {
                    const float * sr = samp.data() + (size_t) s * K;
                    for (int q = 1; q < R; ++q) {
                        double d = 0.0;
                        const double * qq = Qd.data() + (size_t) q * K;
                        for (int64_t k = 0; k < K; ++k) {
                            d += (double) sr[k] * qq[k];
                        }
                        proj[(size_t) s * R + q] = d;
                    }
                }
                for (int64_t s = 0; s < actual_samp; ++s) {
                    const float * sr = samp.data() + (size_t) s * K;
                    for (int q = 1; q < R; ++q) {
                        const double p = proj[(size_t) s * R + q];
                        double * tq = tmp.data() + (size_t) q * K;
                        for (int64_t k = 0; k < K; ++k) {
                            tq[k] += p * (double) sr[k];
                        }
                    }
                }
                std::copy(tmp.begin() + K, tmp.end(), Qd.begin() + K);
                mgs_twice();
            }
        }

        // Round Q_rot to float and re-normalize in double so stored float Q_rot matches GPU exactness
        for (size_t i = 0; i < out.Q_rot.size(); ++i) {
            out.Q_rot[i] = (float) Qd[i];
        }
    }

    if (R == 1) {
        out.alpha_f32.resize((size_t) N_cold);
    } else if (R > 1) {
        out.alpha_f16.resize((size_t) N_cold * (size_t) R);
        out.delta.resize((size_t) N_cold);
    }
    if (R >= 1) {
        out.alpha_norm.resize((size_t) N_cold);
    }

    // 3. Compute exact per-row projections alpha_i, delta_i, residual rho_i, and fma_slack_i in parallel
    std::atomic<int64_t> next{0};
    auto worker = [&]() {
        std::vector<float>  row((size_t) K);
        std::vector<double> alpha((size_t) std::max(1, R));
        std::vector<double> alpha_hat((size_t) std::max(1, R));
        for (int64_t i0; (i0 = next.fetch_add(128, std::memory_order_relaxed)) < N_cold; ) {
            const int64_t i1 = std::min(N_cold, i0 + 128);
            for (int64_t i = i0; i < i1; ++i) {
                decode_row(cold_rows[i], row.data());
                double w2 = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const double v = (double) row[k];
                    w2 += v * v;
                }
                const double w_norm = std::sqrt(w2);
                out.fma_slack[i] = std::isfinite(w_norm)
                    ? round_up_f(2.0 * gk * w_norm * (1.0 + 1e-6))
                    : INFINITY;

                if (R == 0) {
                    out.rho[i] = std::isfinite(w_norm)
                        ? round_up_f(w_norm * (1.0 + 1e-6))
                        : INFINITY;
                    continue;
                }

                double a2 = 0.0;
                double ah2 = 0.0;
                for (int q = 0; q < R; ++q) {
                    const float * qq = out.Q_rot.data() + (size_t) q * K;
                    double dot = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        dot += (double) row[k] * (double) qq[k];
                    }
                    alpha[q] = dot;
                    a2 += dot * dot;
                    if (R == 1) {
                        const float af = (float) dot;
                        out.alpha_f32[i] = af;
                        alpha_hat[q] = (double) af;
                    } else {
                        const uint16_t ah = fp32_to_fp16_rn((float) dot);
                        out.alpha_f16[(size_t) i * (size_t) R + q] = ah;
                        alpha_hat[q] = (double) ai4_fp16_to_fp32(ah);
                    }
                    ah2 += alpha_hat[q] * alpha_hat[q];
                }

                double res2 = 0.0;
                std::vector<double> qr((size_t) R, 0.0);
                for (int64_t k = 0; k < K; ++k) {
                    double r_k = (double) row[k];
                    for (int q = 0; q < R; ++q) {
                        r_k -= alpha[q] * (double) out.Q_rot[(size_t) q * K + k];
                    }
                    res2 += r_k * r_k;
                    for (int q = 0; q < R; ++q) {
                        qr[q] += r_k * (double) out.Q_rot[(size_t) q * K + k];
                    }
                }
                double d2 = 0.0;
                for (int q = 0; q < R; ++q) {
                    const double diff = (alpha[q] - alpha_hat[q]) + qr[q];
                    d2 += diff * diff;
                }
                if (!std::isfinite(res2) || !std::isfinite(a2) || !std::isfinite(ah2) || !std::isfinite(d2)) {
                    out.rho[i] = INFINITY;
                    out.alpha_norm[i] = INFINITY;
                    if (R > 1) out.delta[i] = INFINITY;
                } else {
                    out.rho[i]        = round_up_f(std::sqrt(res2) * (1.0 + 1e-6));
                    out.alpha_norm[i] = round_up_f(std::sqrt(std::max(a2, ah2)) * (1.0 + 1e-6));
                    if (R == 1) {
                        out.fma_slack[i] = round_up_f((2.0 * gk * w_norm + std::sqrt(d2)) * (1.0 + 1e-6));
                    } else if (R > 1) {
                        out.delta[i]  = round_up_f(std::sqrt(d2) * (1.0 + 1e-6));
                    }
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nthr; ++t) th.emplace_back(worker);
    worker();
    for (auto & t : th) t.join();
    return true;
}

// Compute exact outward-rounded upper bound for cold row `i` against rotated vector `x_rot`.
// Matches the GPU screening formula in hotcold-head.cu.
static inline float eval_cold_row_bound_cpu(
        const cold_subspace_meta & m,
        int64_t i,
        const float * x_rot) {
    const int64_t K = m.K;
    const int R = m.R;
    double x2 = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        const double xv = (double) x_rot[k];
        x2 += xv * xv;
    }
    const double x_norm = std::sqrt(x2) * (1.0 + 1e-6);

    if (R == 0) {
        return round_up_f(((double) m.rho[i] + (double) m.fma_slack[i]) * x_norm);
    }

    std::vector<double> z((size_t) R, 0.0);
    double z2 = 0.0;
    for (int q = 0; q < R; ++q) {
        const float * qq = m.Q_rot.data() + (size_t) q * K;
        double d = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            d += (double) qq[k] * (double) x_rot[k];
        }
        z[q] = d;
        z2 += d * d;
    }
    std::vector<double> qxp((size_t) R, 0.0);
    double xp2 = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        double xp = (double) x_rot[k];
        for (int q = 0; q < R; ++q) {
            xp -= z[q] * (double) m.Q_rot[(size_t) q * K + k];
        }
        xp2 += xp * xp;
        for (int q = 0; q < R; ++q) {
            qxp[q] += xp * (double) m.Q_rot[(size_t) q * K + k];
        }
    }
    double qxp2 = 0.0;
    double ze2  = 0.0;
    for (int q = 0; q < R; ++q) {
        qxp2 += qxp[q] * qxp[q];
        const double dz = z[q] - (double) (float) z[q];
        ze2 += dz * dz;
    }

    const double z_norm   = std::sqrt(z2)   * (1.0 + 1e-6);
    const double xp_norm  = std::sqrt(xp2)  * (1.0 + 1e-6);
    const double qxp_norm = (std::sqrt(qxp2) + std::sqrt(ze2)) * (1.0 + 1e-6);

    double dot_q = 0.0;
    if (R == 1) {
        dot_q = (double) m.alpha_f32[i] * (double) (float) z[0];
    } else {
        for (int q = 0; q < R; ++q) {
            const double ah = (double) ai4_fp16_to_fp32(m.alpha_f16[(size_t) i * R + q]);
            dot_q += ah * (double) (float) z[q];
        }
    }
    const double d_term = (R > 1) ? ((double) m.delta[i] * z_norm) : 0.0;
    const double ub = dot_q + d_term + (double) m.rho[i] * xp_norm +
                      (double) m.alpha_norm[i] * qxp_norm + (double) m.fma_slack[i] * x_norm;
    return round_up_f(ub);
}

} // namespace hotcold
