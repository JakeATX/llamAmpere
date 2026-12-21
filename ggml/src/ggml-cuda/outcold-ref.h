#pragma once

// [OUTCOLD] Host reference for the usage-ranked hot/cold AI8H output head (GGML_CUDA_OUTCOLD=1, default off).
//
// Runtime only: the GGUF is unchanged. At load the AI8H head rows are permuted into [hot | cold] (lossless byte shuffle, AI8H
// rows are separable inside a 16-row unit), the cold rows get a cheap extra copy (OC4 = 4-bit, OC2 = 2-bit, per-32 fp16 scale,
// in the same rotated basis as AI8H), and the permuted original stays on the card as the exact source.
// Per head product (T columns):
//   1. hot rows: the normal AI8H kernel on the hot row prefix (exact).
//   2. threshold tau[t]: sampler top-k (budget > 0): a lower bound of the k-th largest hot logit (k-th largest of block maxima);
//      otherwise lse(hot) - L: every token that could carry p >= e^-L.
//   3. cold rows: approximate logits from the cheap copy (f16 tensor cores); a cold row whose approx + margin reaches tau[t]
//      becomes a candidate. margin = z * eden_r * |x_t| + 2^-11 * |w_r| * |x_t| (statistical quantization part + hard bound
//      for the f16 activation rounding).
//   4. candidates are rescored exactly from the original AI8H rows (fp32). A column with more than cmax candidates rescoring
//      ALL its cold rows exactly.
// This header holds the packed layout, the encoder, and a CPU reference of every stage; tests/test-outcold.cpp checks it on
// tiny synthetic heads and the CUDA kernels in outcold-ai8h.cu mirror it (GGML_CUDA_OUTCOLD_VERIFY=1 checks them on the card).

#include "../ggml-ai8h-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

#define OC_TILE_ROWS 16
#define OC_GROUP     32
#define OC_KMAX      64   // largest sampler top-k served by the block-max bound (larger k -> mass rule)

// ---- packed layout ---------------------------------------------------------------------------------------------------
// One 16-row tile, one 32-column group = [weights: 32 lanes x (BITS == 4 ? 8 : 4) bytes][scales: 8 x half2 (row i, row i+8)].
// Lane L (g8 = L >> 2, tig = L & 3) owns the 16 values of its m16n8k16 A fragments for the two 16-k halves of the group.
// A register r (0..7): w = r >> 2 (16-k half), q = r & 3; half h (0 low, 1 high):
//   row = g8 + 8 * (q & 1),  k = 16 * w + 2 * tig + 8 * (q >> 1) + h
// 4-bit: word w (uint32) holds nibble position (q + 4 h) at bits 4 * (q + 4 h); value = n - 8 in [-8, 7].
// 2-bit: one uint32 holds crumb position (r + 8 h) at bits 2 * (r + 8 h); value = 2 c - 3 in {-3, -1, 1, 3}.
// Decoded weight = fp16(value * scale) (scale is fp16), the exact product the f16 tensor-core kernel uses.

static inline int oc_wbytes(int bits) { return bits == 4 ? 256 : 128; }
static inline int oc_group_bytes(int bits) { return oc_wbytes(bits) + 32; }
static inline size_t oc_tile_bytes(int bits, int64_t K) { return (size_t) (K / OC_GROUP) * (size_t) oc_group_bytes(bits); }

static inline void oc_lane_pos(int lane, int r, int h, int & row, int & k) {
    const int g8 = lane >> 2, tig = lane & 3, w = r >> 2, q = r & 3;
    row = g8 + 8 * (q & 1);
    k   = 16 * w + 2 * tig + 8 * (q >> 1) + h;
}

static inline float oc_h2f(uint16_t h) { return ai4_fp16_to_fp32(h); }
static inline uint16_t oc_f2h(float f) { return ai8h_fp32_to_fp16(f); }

// value of level index u (4-bit: nibble 0..15, 2-bit: crumb 0..3)
static inline int oc_level(int bits, int u) { return bits == 4 ? u - 8 : 2 * u - 3; }

// Encode one 32-value group for one row: best fp16 scale over a small grid, levels into u[32]. Returns the fp16 scale bits.
static inline uint16_t oc_encode_group(int bits, const float * w, uint8_t * u) {
    float amax = 0.0f;
    for (int i = 0; i < OC_GROUP; ++i) amax = std::max(amax, std::fabs(w[i]));
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        for (int i = 0; i < OC_GROUP; ++i) u[i] = (uint8_t) (bits == 4 ? 8 : 1); // value 0 (4-bit) / -1 x 0 scale (2-bit)
        return 0;
    }
    // 4-bit levels -8..7 (amax / c), 2-bit levels {-3,-1,1,3} (amax / c)
    static const float c4[5] = { 6.5f, 7.0f, 7.5f, 8.0f, 8.5f };
    static const float c2[7] = { 2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f };
    const float * cs = bits == 4 ? c4 : c2;
    const int     nc = bits == 4 ? 5 : 7;
    double   best_sse = std::numeric_limits<double>::infinity();
    uint16_t best_h   = 0;
    uint8_t  tmp[OC_GROUP];
    for (int c = 0; c < nc; ++c) {
        const uint16_t sh = oc_f2h(amax / cs[c]);
        const float    s  = oc_h2f(sh);
        if (!(s > 0.0f) || !std::isfinite(s)) continue;
        double sse = 0.0;
        for (int i = 0; i < OC_GROUP; ++i) {
            int q;
            if (bits == 4) {
                q = (int) std::lrint(w[i] / s) + 8;
                q = std::min(15, std::max(0, q));
            } else {
                q = (int) std::floor(w[i] / (2.0f * s)) + 2;
                q = std::min(3, std::max(0, q));
            }
            tmp[i] = (uint8_t) q;
            const float d = w[i] - oc_h2f(oc_f2h((float) oc_level(bits, q) * s));
            sse += (double) d * d;
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_h   = sh;
            memcpy(u, tmp, sizeof(tmp));
        }
    }
    if (!std::isfinite(best_sse)) {
        for (int i = 0; i < OC_GROUP; ++i) u[i] = (uint8_t) (bits == 4 ? 8 : 1);
        return 0;
    }
    return best_h;
}

// Encode one 16-row tile from rotated fp32 rows w_rot[16][K]. Writes oc_tile_bytes(bits, K) bytes to dst and per-row
// err[r] = { eden, wnorm }: eden = sqrt(max over rotation chunks of (chunk error energy / chunk size)), wnorm = |w_hat|_2.
static inline void oc_encode_tile(int bits, const float * w_rot, int64_t K, uint8_t * dst, float (*err)[2]) {
    const int     rb = ai4u_rot_size(K);
    const int64_t ng = K / OC_GROUP;
    const int     GB = oc_group_bytes(bits);
    std::vector<double> chunk_e((size_t) OC_TILE_ROWS * (size_t) (K / rb), 0.0);
    double wn2[OC_TILE_ROWS] = { 0 };
    uint8_t  u[OC_TILE_ROWS][OC_GROUP];
    uint16_t sh[OC_TILE_ROWS];
    for (int64_t g = 0; g < ng; ++g) {
        for (int r = 0; r < OC_TILE_ROWS; ++r) {
            const float * wg = w_rot + (size_t) r * (size_t) K + (size_t) g * OC_GROUP;
            sh[r] = oc_encode_group(bits, wg, u[r]);
            const float s = oc_h2f(sh[r]);
            for (int i = 0; i < OC_GROUP; ++i) {
                const float wh = oc_h2f(oc_f2h((float) oc_level(bits, u[r][i]) * s));
                const double d = (double) wg[i] - (double) wh;
                chunk_e[(size_t) r * (size_t) (K / rb) + (size_t) ((g * OC_GROUP + i) / rb)] += d * d;
                wn2[r] += (double) wh * wh;
            }
        }
        uint8_t * gp = dst + (size_t) g * (size_t) GB;
        memset(gp, 0, (size_t) GB);
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t words[2] = { 0, 0 };
            for (int rr = 0; rr < 8; ++rr) {
                for (int h = 0; h < 2; ++h) {
                    int row, k;
                    oc_lane_pos(lane, rr, h, row, k);
                    const uint32_t v = u[row][k];
                    if (bits == 4) {
                        const int w = rr >> 2, q = rr & 3;
                        words[w] |= (v & 0xFu) << (4 * (q + 4 * h));
                    } else {
                        words[0] |= (v & 0x3u) << (2 * (rr + 8 * h));
                    }
                }
            }
            if (bits == 4) {
                memcpy(gp + (size_t) lane * 8, words, 8);
            } else {
                memcpy(gp + (size_t) lane * 4, words, 4);
            }
        }
        uint16_t * sp = (uint16_t *) (gp + oc_wbytes(bits));
        for (int i = 0; i < 8; ++i) {
            sp[2 * i + 0] = sh[i];
            sp[2 * i + 1] = sh[i + 8];
        }
    }
    for (int r = 0; r < OC_TILE_ROWS; ++r) {
        double emax = 0.0;
        for (int c = 0; c < K / rb; ++c) emax = std::max(emax, chunk_e[(size_t) r * (size_t) (K / rb) + (size_t) c]);
        err[r][0] = (float) std::sqrt(emax / (double) rb);
        err[r][1] = (float) std::sqrt(wn2[r]);
    }
}

// Decode one tile back to fp32 w_hat[16][K] (the values the GPU kernel multiplies).
static inline void oc_decode_tile(int bits, const uint8_t * src, int64_t K, float * w_hat) {
    const int64_t ng = K / OC_GROUP;
    const int     GB = oc_group_bytes(bits);
    for (int64_t g = 0; g < ng; ++g) {
        const uint8_t  * gp = src + (size_t) g * (size_t) GB;
        const uint16_t * sp = (const uint16_t *) (gp + oc_wbytes(bits));
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t words[2] = { 0, 0 };
            if (bits == 4) memcpy(words, gp + (size_t) lane * 8, 8);
            else           memcpy(words, gp + (size_t) lane * 4, 4);
            for (int rr = 0; rr < 8; ++rr) {
                for (int h = 0; h < 2; ++h) {
                    int row, k;
                    oc_lane_pos(lane, rr, h, row, k);
                    int v;
                    if (bits == 4) {
                        const int w = rr >> 2, q = rr & 3;
                        v = (int) ((words[w] >> (4 * (q + 4 * h))) & 0xFu);
                    } else {
                        v = (int) ((words[0] >> (2 * (rr + 8 * h))) & 0x3u);
                    }
                    const float s = oc_h2f(sp[2 * (row & 7) + (row >> 3)]);
                    w_hat[(size_t) row * (size_t) K + (size_t) g * OC_GROUP + (size_t) k] =
                        oc_h2f(oc_f2h((float) oc_level(bits, v) * s));
                }
            }
        }
    }
}

// ---- AI8H row helpers ------------------------------------------------------------------------------------------------
// Physical AI8H layout: slab s (rows 16 s .. 16 s + 15) at s * ai8h_slab_nbytes(K); unit u at + u * 2112; row r's header
// ds[r] (4 bytes) and q[k16][r][0..15].

// dst row i takes src row perm[i]; both [M, K] AI8H with M % 16 == 0.
static inline void oc_ai8h_copy_row(const uint8_t * src, int64_t src_row, uint8_t * dst, int64_t dst_row, int64_t K) {
    const size_t  sb = ai8h_slab_nbytes(K);
    const int64_t nu = K / AI8H_SPAN;
    const uint8_t * s = src + (size_t) (src_row / 16) * sb;
    uint8_t       * d = dst + (size_t) (dst_row / 16) * sb;
    const int sr = (int) (src_row % 16), dr = (int) (dst_row % 16);
    for (int64_t u = 0; u < nu; ++u) {
        const uint8_t * su = s + (size_t) u * AI8H_UNIT_BYTES;
        uint8_t       * du = d + (size_t) u * AI8H_UNIT_BYTES;
        memcpy(du + 4 * dr, su + 4 * sr, 4);
        for (int k16 = 0; k16 < 8; ++k16) {
            memcpy(du + ai8h_q_offset(k16, dr, 0), su + ai8h_q_offset(k16, sr, 0), 16);
        }
    }
}

// Exact logit of one AI8H row against the rotated activation (fp32, the order the GPU rescoring uses per unit pair).
static inline float oc_ai8h_row_dot(const uint8_t * base, int64_t row, int64_t K, const float * x_rot) {
    const size_t  sb = ai8h_slab_nbytes(K);
    const int64_t nu = K / AI8H_SPAN;
    const uint8_t * s = base + (size_t) (row / 16) * sb;
    const int r = (int) (row % 16);
    double acc = 0.0;
    for (int64_t u = 0; u < nu; ++u) {
        const uint8_t * unit = s + (size_t) u * AI8H_UNIT_BYTES;
        uint32_t ds;
        memcpy(&ds, unit + 4 * r, 4);
        const float d_top = ai4_fp16_to_fp32(ai8h_ds_d_bits(ds));
        for (int k16 = 0; k16 < 8; ++k16) {
            const float d_sub = d_top * ((float) ai8h_ds_sub_m(ds, k16 >> 1) * 0.0625f);
            const int8_t * q  = (const int8_t *) (unit + ai8h_q_offset(k16, r, 0));
            const float  * xk = x_rot + (size_t) u * AI8H_SPAN + (size_t) k16 * 16;
            float sacc = 0.0f;
            for (int i = 0; i < 16; ++i) sacc += (float) q[i] * xk[i];
            acc += (double) (d_sub * sacc);
        }
    }
    return (float) acc;
}

// ---- thresholds ------------------------------------------------------------------------------------------------------
static inline int oc_block_size(int64_t n_hot) {
    int b = 64;
    while ((n_hot + b - 1) / b > 1024) b *= 2;
    return b;
}

// k-th largest of the per-block maxima of y[0..n): a lower bound of the k-th largest of y (the top k block maxima are k
// distinct elements of y). -inf when there are fewer than k blocks.
static inline float oc_kth_lower_bound(const float * y, int64_t n, int k) {
    const int b = oc_block_size(n);
    std::vector<float> mx;
    for (int64_t i = 0; i < n; i += b) {
        float m = -std::numeric_limits<float>::infinity();
        for (int64_t j = i; j < std::min<int64_t>(n, i + b); ++j) m = std::max(m, y[j]);
        mx.push_back(m);
    }
    if (k <= 0 || (int64_t) mx.size() < k) return -std::numeric_limits<float>::infinity();
    std::nth_element(mx.begin(), mx.begin() + (k - 1), mx.end(), std::greater<float>());
    return mx[(size_t) (k - 1)];
}

static inline float oc_lse(const float * y, int64_t n) {
    float m = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n; ++i) m = std::max(m, y[i]);
    if (!std::isfinite(m)) return m;
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += std::exp((double) (y[i] - m));
    return m + (float) std::log(s);
}

// tau for one column. budget: the graph's sampler budget (op_params[4]): > 0 = only the top-k logits are read.
static inline float oc_tau(const float * y_hot, int64_t n_hot, int32_t budget, float L) {
    if (budget > 0 && budget <= OC_KMAX) {
        return oc_kth_lower_bound(y_hot, n_hot, budget);
    }
    return oc_lse(y_hot, n_hot) - L;
}

static inline float oc_margin(float z, float eden, float wnorm, float xnorm) {
    return z * eden * xnorm + 0.00048828125f * wnorm * xnorm; // 2^-11: f16 rounding of the activation, hard bound
}

static inline float oc_l2(const float * x, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
    return (float) std::sqrt(s);
}
