// AI65NL, AI8H and S4G64 slabs for the SIMD MUL_MAT / MUL_MAT_ID path (ai4-avx2.cpp). A slab is 16 rows x K. Each unit
// (128 K, S4G64: 64 K) is decoded once into a column-major block B[k][16 rows] of f32 and then served to every token of
// the batch: out[t][0..15] += d[0..15] * sum_k B[k][0..15] x_t[k], x_t already rotated into the weights' basis.
// Integer levels and row scales are those of the reference dequantizers; only the float summation order differs.
#pragma once

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define AI_INT_AVX2 1

#include "../ggml-ai4.h"
#include "../ggml-ai65nl.h"
#include "../ggml-ai8h-impl.h"
#include "../ggml-s4g64-impl.h"

#include <cstring>
#include <immintrin.h>

namespace ai_int {

// one unit: NT tokens, U = k columns per step (independent FMA chains: 2*NT*U)
template <int NT, int U>
static inline void unit_dot(const float * B, int span, const float * const * x, int64_t koff, const __m256 * d,
                            __m256 (*acc)[2]) {
    __m256 s[NT][U][2];
    for (int t = 0; t < NT; ++t) {
        for (int u = 0; u < U; ++u) { s[t][u][0] = s[t][u][1] = _mm256_setzero_ps(); }
    }
    for (int k = 0; k < span; k += U) {
        for (int u = 0; u < U; ++u) {
            const __m256 b0 = _mm256_load_ps(B + (k + u)*16), b1 = _mm256_load_ps(B + (k + u)*16 + 8);
            for (int t = 0; t < NT; ++t) {
                const __m256 v = _mm256_broadcast_ss(x[t] + koff + k + u);
                s[t][u][0] = _mm256_fmadd_ps(b0, v, s[t][u][0]);
                s[t][u][1] = _mm256_fmadd_ps(b1, v, s[t][u][1]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        for (int h = 0; h < 2; ++h) {
            __m256 sum = s[t][0][h];
            for (int u = 1; u < U; ++u) { sum = _mm256_add_ps(sum, s[t][u][h]); }
            acc[t][h] = _mm256_fmadd_ps(d[h], sum, acc[t][h]);
        }
    }
}

static inline void unit_dot_all(const float * B, int span, int nt, const float * const * x, int64_t koff, const __m256 * d,
                                __m256 (*acc)[2]) {
    int t = 0;
    for (; t + 4 <= nt; t += 4) { unit_dot<4, 1>(B, span, x + t, koff, d, acc + t); }
    switch (nt - t) {
        case 3: unit_dot<3, 1>(B, span, x + t, koff, d, acc + t); break;
        case 2: unit_dot<2, 2>(B, span, x + t, koff, d, acc + t); break;
        case 1: unit_dot<1, 4>(B, span, x + t, koff, d, acc + t); break;
        default: break;
    }
}

static inline void row_scales(const uint16_t * dh, __m256 * d) {
    alignas(32) float f[16];
    for (int r = 0; r < 16; ++r) { f[r] = ai4_fp16_to_fp32(dh[r]); }
    d[0] = _mm256_load_ps(f);
    d[1] = _mm256_load_ps(f + 8);
}

// ---- AI65NL: 13-bit pair codes, word w of rows 0..15 is contiguous, so one shift serves 8 rows ----
// The two magnitudes are computed: u = 45*m1 + m0 by a reciprocal multiply (exact for u < 2048), then the 45-entry
// magnitude list (ai65nl_mag45) through three byte shuffles. The rare escape codes (u >= 2025, one magnitude from
// the bonus list) are patched per 8 codes.
static constexpr int NL_DIV45 = 1457;   // ceil(2^16 / 45)

static inline __m256i nl_mag_bytes(const __m256i * tab, __m256i idx) {
    const __m256i sat = _mm256_set1_epi8(0x70), step = _mm256_set1_epi8(16);
    const __m256i i1 = _mm256_sub_epi8(idx, step), i2 = _mm256_sub_epi8(i1, step);
    // adds_epu8 pushes out-of-range indices (including wrapped negatives) to >= 0x80, which shuffles to 0
    return _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(tab[0], _mm256_adds_epu8(idx, sat)),
                                           _mm256_shuffle_epi8(tab[1], _mm256_adds_epu8(i1, sat))),
                           _mm256_shuffle_epi8(tab[2], _mm256_adds_epu8(i2, sat)));
}

static inline void decode_ai65nl(const uint8_t * unit, int64_t u, float * B) {
    uint8_t list[48] = {};
    memcpy(list, ai65nl_mag45, sizeof(ai65nl_mag45));
    __m256i tab[3];
    for (int i = 0; i < 3; ++i) { tab[i] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (list + 16*i))); }
    const uint32_t * words = (const uint32_t *) (unit + ai65nl_unit_words_off(u));
    const __m256i m13 = _mm256_set1_epi32(0x1FFF), m11 = _mm256_set1_epi32(0x7FF), bytes02 = _mm256_set1_epi32(0x00ff00ff);
    const __m256i bit0 = _mm256_set1_epi32(1), bit16 = _mm256_set1_epi32(0x10000);
    for (int h = 0; h < 2; ++h) {
        const uint32_t * hw = words + h*AI65NL_WORDS_PER_HALF*16;
        for (int p = 0; p < 32; ++p) {
            const int wi = (p*13) >> 5, sh = (p*13) & 31;
            float * o = B + (h*64 + 2*p)*16;
            for (int g = 0; g < 2; ++g) {
                __m256i c = _mm256_srl_epi32(_mm256_loadu_si256((const __m256i *) (hw + wi*16 + g*8)), _mm_cvtsi32_si128(sh));
                if (sh + 13 > 32) {
                    c = _mm256_or_si256(c, _mm256_sll_epi32(_mm256_loadu_si256((const __m256i *) (hw + (wi + 1)*16 + g*8)),
                                                            _mm_cvtsi32_si128(32 - sh)));
                }
                c = _mm256_and_si256(c, m13);
                const __m256i code = _mm256_and_si256(c, m11);
                const __m256i m1 = _mm256_mulhi_epu16(code, _mm256_set1_epi32(NL_DIV45));
                const __m256i m0 = _mm256_sub_epi16(code, _mm256_mullo_epi16(m1, _mm256_set1_epi32(45)));
                __m256i mag = _mm256_and_si256(nl_mag_bytes(tab, _mm256_or_si256(m0, _mm256_slli_epi32(m1, 16))), bytes02);
                const __m256i esc = _mm256_cmpgt_epi32(code, _mm256_set1_epi32(2024));
                if (!_mm256_testz_si256(esc, esc)) {
                    alignas(32) uint32_t cv[8], mv[8];
                    _mm256_store_si256((__m256i *) cv, code);
                    _mm256_store_si256((__m256i *) mv, mag);
                    for (int l = 0; l < 8; ++l) {
                        if (cv[l] >= 2025) {
                            int a, b;
                            ai65nl_decode_pair_i(cv[l], &a, &b);
                            mv[l] = (uint32_t) a | ((uint32_t) b << 16);
                        }
                    }
                    mag = _mm256_load_si256((const __m256i *) mv);
                }
                const __m256i neg = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(c, 11), bit0),
                                                    _mm256_and_si256(_mm256_slli_epi32(c, 4), bit16));
                const __m256i mask = _mm256_sub_epi16(_mm256_setzero_si256(), neg);
                const __m256i v = _mm256_sub_epi16(_mm256_xor_si256(mag, mask), mask);
                _mm256_store_ps(o + g*8, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(v, 16), 16)));
                _mm256_store_ps(o + 16 + g*8, _mm256_cvtepi32_ps(_mm256_srai_epi32(v, 16)));
            }
        }
    }
}

// ---- AI8H: q[k16][r][k_in] int8, per row and 32 K a sub-scale m/16 ----
static inline void transpose16x16_u8(__m128i * r) {
    __m128i a[16];
    for (int pass = 0; pass < 4; ++pass) {
        const __m128i * in = (pass & 1) ? a : r;
        __m128i * out = (pass & 1) ? r : a;
        for (int i = 0; i < 8; ++i) {
            out[2*i]     = _mm_unpacklo_epi8(in[i], in[i + 8]);
            out[2*i + 1] = _mm_unpackhi_epi8(in[i], in[i + 8]);
        }
    }
}

static inline void decode_ai8h(const uint8_t * unit, float * B) {
    const uint32_t * ds = (const uint32_t *) unit;
    const __m256i lds0 = _mm256_loadu_si256((const __m256i *) ds), lds1 = _mm256_loadu_si256((const __m256i *) (ds + 8));
    const __m256i m15 = _mm256_set1_epi32(15), one = _mm256_set1_epi32(1);
    const __m256 inv16 = _mm256_set1_ps(0.0625f);
    __m256 m[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int k16 = 0; k16 < 8; ++k16) {
        if ((k16 & 1) == 0) {
            const __m128i sh = _mm_cvtsi32_si128(16 + 4*(k16 >> 1));
            m[0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(_mm256_srl_epi32(lds0, sh), m15), one)), inv16);
            m[1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(_mm256_srl_epi32(lds1, sh), m15), one)), inv16);
        }
        __m128i c[16];
        for (int r = 0; r < 16; ++r) {
            c[r] = _mm_loadu_si128((const __m128i *) (unit + AI8H_SCALE_BYTES + (k16*16 + r)*16));
        }
        transpose16x16_u8(c);
        for (int k = 0; k < 16; ++k) {
            float * o = B + (k16*16 + k)*16;
            _mm256_store_ps(o, _mm256_mul_ps(m[0], _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c[k]))));
            _mm256_store_ps(o + 8, _mm256_mul_ps(m[1], _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c[k], 8)))));
        }
    }
}

// ---- S4G64: plane 2h + r/8, lane 4(r%8) + g holds row r's 8 nibbles for stored columns kp = 32h + 8g + nib ----
static inline void decode_s4g64(const uint8_t * unit, float * B) {
    const uint32_t * q = (const uint32_t *) (unit + S4G64_SCALE_BYTES);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int h = 0; h < 2; ++h) {
        for (int half = 0; half < 2; ++half) {
            const uint32_t * p = q + (2*h + half)*32;
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) p), y1 = _mm256_loadu_si256((const __m256i *) (p + 8));
            const __m256i y2 = _mm256_loadu_si256((const __m256i *) (p + 16)), y3 = _mm256_loadu_si256((const __m256i *) (p + 24));
            const __m256i a0 = _mm256_unpacklo_epi32(y0, y1), a1 = _mm256_unpackhi_epi32(y0, y1);
            const __m256i b0 = _mm256_unpacklo_epi32(y2, y3), b1 = _mm256_unpackhi_epi32(y2, y3);
            const __m256i w[4] = {
                _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(a0, b0), order),
                _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a0, b0), order),
                _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(a1, b1), order),
                _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a1, b1), order),
            };
            for (int g = 0; g < 4; ++g) {
                for (int nib = 0; nib < 8; ++nib) {
                    const __m256i v = _mm256_srai_epi32(_mm256_sll_epi32(w[g], _mm_cvtsi32_si128(28 - 4*nib)), 28);
                    _mm256_store_ps(B + s4g64_pi_inv(32*h + 8*g + nib)*16 + 8*half, _mm256_cvtepi32_ps(v));
                }
            }
        }
    }
}

static inline bool covers(enum ggml_type type) {
    return type == GGML_TYPE_AI65NL || type == GGML_TYPE_AI8H || type == GGML_TYPE_S4G64;
}

static inline int span(enum ggml_type type) {
    return type == GGML_TYPE_S4G64 ? S4G64_SPAN : AI65NL_SPAN;   // AI8H_SPAN == AI65NL_SPAN
}

static inline size_t unit_bytes(enum ggml_type type) {
    return type == GGML_TYPE_AI65NL ? AI65NL_UNIT_BYTES : type == GGML_TYPE_AI8H ? AI8H_UNIT_BYTES : S4G64_UNIT_BYTES;
}

// slab (16 rows x K) against nt <= 8 rotated rows: o[t][0..15]
static inline void slab(enum ggml_type type, const uint8_t * w, int64_t K, int nt, const float * const * xs, float * const * os) {
    const int sp = span(type);
    const size_t ub = unit_bytes(type);
    alignas(32) float B[128*16];
    __m256 acc[8][2];
    for (int t = 0; t < nt; ++t) { acc[t][0] = acc[t][1] = _mm256_setzero_ps(); }
    for (int64_t u = 0; u < K/sp; ++u) {
        const uint8_t * unit = w + (size_t) u*ub;
        __m256 d[2];
        if (type == GGML_TYPE_AI65NL) {
            decode_ai65nl(unit, u, B);
            row_scales((const uint16_t *) (unit + ai65nl_unit_d_off(u)), d);
        } else if (type == GGML_TYPE_AI8H) {
            decode_ai8h(unit, B);
            uint16_t dh[16];
            for (int r = 0; r < 16; ++r) { dh[r] = ai8h_ds_d_bits(((const uint32_t *) unit)[r]); }
            row_scales(dh, d);
        } else {
            decode_s4g64(unit, B);
            row_scales((const uint16_t *) unit, d);
        }
        unit_dot_all(B, sp, nt, xs, u*sp, d, acc);
    }
    for (int t = 0; t < nt; ++t) {
        _mm256_storeu_ps(os[t], acc[t][0]);
        _mm256_storeu_ps(os[t] + 8, acc[t][1]);
    }
}

} // namespace ai_int

#else
#define AI_INT_AVX2 0
#endif
