#include "llama-moe-og-cpu-split.h"

#include "llama-impl.h"
#include "llama-moe-og-cpu-aif25.h"
#include "ggml-aif25v3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#include <time.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#define CS_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define CS_RESTRICT __restrict__
#else
#define CS_RESTRICT
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define CS_HAS_AVX2_FMA 1
#else
#define CS_HAS_AVX2_FMA 0
#endif

static inline void cs_prefetch_t0(const void * p) {
#if defined(_MSC_VER) && (defined(__x86_64__) || defined(_M_X64))
    _mm_prefetch((const char *) p, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

namespace {

using clk = std::chrono::steady_clock;

static inline int env_int(const char * name, int def, int lo, int hi) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::max(lo, std::min(hi, std::atoi(v)));
}

static inline float env_float(const char * name, float def, float lo, float hi) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::max(lo, std::min(hi, (float) std::atof(v)));
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -1;
            do {
                e++;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            u = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static inline uint16_t fp32_to_fp16(float f) {
    auto to_bits = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; };
    auto from_bits = [](uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; };
    float base = (std::fabs(f) * 0x1.0p+112f) * 0x1.0p-110f;
    const uint32_t w = to_bits(f), shl1_w = w + w, sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) { bias = 0x71000000u; }
    base = from_bits((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = to_bits(base);
    const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return (uint16_t) ((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

// =================================================================================================
// MXFP4 + Q8_0 host kernels (bit-exact match to ggml_vec_dot_mxfp4_q8_0, multi-token grouped)
// =================================================================================================

struct alignas(1) cs_block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(cs_block_mxfp4) == 17, "MXFP4 block size");

struct alignas(2) cs_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(cs_block_q8_0) == 34, "Q8_0 block size");

// Precomputed 0.5 * 2^(e - 127) matching ggml_e8m0_to_fp32_half
static const float * e8m0_half_table() {
    static float lut[256];
    static const bool init = [] {
        for (int x = 0; x < 256; ++x) {
            uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
            std::memcpy(&lut[x], &bits, sizeof(float));
        }
        return true;
    }();
    (void) init;
    return lut;
}

static const int8_t k_fp4_vals[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Quantize n (multiple of 32) floats into Q8_0 blocks (also stores float d_f32[] for zero-cost scale loads & zero-block skipping).
static void quantize_q8_0_fast(const float * CS_RESTRICT x, cs_block_q8_0 * CS_RESTRICT y, float * CS_RESTRICT y_df, int64_t n) {
    const int64_t nb = n / 32;
#if CS_HAS_AVX2_FMA
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_inv127 = _mm256_set1_ps(1.0f / 127.0f);
    (void) v_inv127;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        const __m256 v0 = _mm256_loadu_ps(xb +  0);
        const __m256 v1 = _mm256_loadu_ps(xb +  8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        __m256 vm = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, absm), _mm256_and_ps(v1, absm)),
            _mm256_max_ps(_mm256_and_ps(v2, absm), _mm256_and_ps(v3, absm)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        if (amax == 0.0f) {
            y[ib].d = 0;
            y_df[ib] = 0.0f;
            std::memset(y[ib].qs, 0, 32);
            continue;
        }
        const float d  = amax / 127.0f;
        const float id = 127.0f / amax;
        const uint16_t dh = fp32_to_fp16(d);
        y[ib].d = dh;
        y_df[ib] = fp16_to_fp32(dh);
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        // Pack i0,i1 -> 16 int16 (permute lanes to preserve linear order), i2,i3 -> 16 int16, then 32 int8
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i *) y[ib].qs, b03);
    }
#else
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(xb[j])); }
        if (amax == 0.0f) {
            y[ib].d = 0;
            y_df[ib] = 0.0f;
            std::memset(y[ib].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        const uint16_t dh = fp32_to_fp16(d);
        y[ib].d = dh;
        y_df[ib] = fp16_to_fp32(dh);
        for (int j = 0; j < 32; ++j) {
            int v = (int) std::lrintf(xb[j] * id);
            y[ib].qs[j] = (int8_t) std::max(-127, std::min(127, v));
        }
    }
#endif
}

#if CS_HAS_AVX2_FMA
static inline float hsum_f32_8(__m256 x) {
    __m128 res = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Grouped MXFP4 x Q8_0 dot product for NT tokens sharing weight row `vx` (decodes weights ONCE across all NT tokens!).
template <int NT, bool SKIP_ZERO>
static inline void mxfp4_row_dot_nt_avx2(
        int nb,
        const cs_block_mxfp4 * CS_RESTRICT x,
        const cs_block_q8_0 * const (&y)[NT],
        const float * const (&y_df)[NT],
        const float * CS_RESTRICT e8m0_lut,
        float (&out)[NT]) {
    const __m128i v_lut = _mm_loadu_si128((const __m128i *) k_fp4_vals);
    const __m128i v_m4  = _mm_set1_epi8(0x0f);
    const __m256i v_one = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); }

    for (int ib = 0; ib < nb; ++ib) {
        if constexpr (SKIP_ZERO) {
            bool any_nz = false;
            for (int t = 0; t < NT; ++t) {
                if (y_df[t][ib] != 0.0f) { any_nz = true; break; }
            }
            if (!any_nz) { continue; }
        }
        const __m128i q4bits = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(q4bits, v_m4));
        const __m128i hi = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(q4bits, 4), v_m4));
        const __m256i q4b = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
        const __m256i aq4 = _mm256_sign_epi8(q4b, q4b);
        const float we = e8m0_lut[x[ib].e];
        for (int t = 0; t < NT; ++t) {
            const float sc = we * y_df[t][ib];
            const __m256i q8b = _mm256_loadu_si256((const __m256i *) y[t][ib].qs);
            const __m256i sy  = _mm256_sign_epi8(q8b, q4b);
            const __m256i p16 = _mm256_maddubs_epi16(aq4, sy);
            const __m256i p32 = _mm256_madd_epi16(p16, v_one);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        out[t] = hsum_f32_8(acc[t]);
    }
}
#endif

static void mxfp4_rows_dot_batch(
        const char * CS_RESTRICT w_base, size_t row_bytes,
        int64_t r0, int64_t r1, int64_t K, int nt,
        const cs_block_q8_0 * const * y, const float * const * y_df,
        float * const * o, bool skip_zero) {
    const int nb = (int) (K / 32);
    const float * e8m0 = e8m0_half_table();
#if CS_HAS_AVX2_FMA
    auto dispatch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        const cs_block_q8_0 * yp[NT];
        const float * dfp[NT];
        for (int t = 0; t < NT; ++t) { yp[t] = y[t]; dfp[t] = y_df[t]; }
        for (int64_t r = r0; r < r1; ++r) {
            const auto * xr = (const cs_block_mxfp4 *) (w_base + (size_t) r * row_bytes);
            if (r + 2 < r1) {
                cs_prefetch_t0(w_base + (size_t) (r + 2) * row_bytes);
            }
            float res[NT];
            if (skip_zero) {
                mxfp4_row_dot_nt_avx2<NT, true>(nb, xr, yp, dfp, e8m0, res);
            } else {
                mxfp4_row_dot_nt_avx2<NT, false>(nb, xr, yp, dfp, e8m0, res);
            }
            for (int t = 0; t < NT; ++t) { o[t][r - r0] = res[t]; }
        }
    };
    switch (nt) {
        case 1: dispatch(std::integral_constant<int, 1>{}); return;
        case 2: dispatch(std::integral_constant<int, 2>{}); return;
        case 3: dispatch(std::integral_constant<int, 3>{}); return;
        case 4: dispatch(std::integral_constant<int, 4>{}); return;
        default: break;
    }
#endif
    (void) skip_zero;
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const cs_block_mxfp4 *) (w_base + (size_t) r * row_bytes);
        for (int t = 0; t < nt; ++t) {
            float sum = 0.0f;
            for (int ib = 0; ib < nb; ++ib) {
                const float sc = e8m0[xr[ib].e] * y_df[t][ib];
                if (sc == 0.0f) { continue; }
                int32_t isum = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = xr[ib].qs[j];
                    isum += (int32_t) k_fp4_vals[b & 0x0f] * (int32_t) y[t][ib].qs[j] +
                            (int32_t) k_fp4_vals[b >> 4]   * (int32_t) y[t][ib].qs[j + 16];
                }
                sum += sc * (float) isum;
            }
            o[t][r - r0] = sum;
        }
    }
}

// =================================================================================================
// AIF25_V3 AVX2 VPMADDUBSW host kernels (bit-exact match to ggml-cpu/aif25v3-avx2.cpp & GPU kernel)
// =================================================================================================

#if CS_HAS_AVX2_FMA
static const uint32_t k_aif25_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static inline __m256 aif25_fwht8_avx2(__m256 v) {
    __m256 s = _mm256_permute_ps(v, 0xB1);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
    s = _mm256_permute_ps(v, 0x4E);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
    s = _mm256_permute2f128_ps(v, v, 1);
    return _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
}

static const float * aif25_sign_table() {
    static float sg[256];
    static const bool init = [] {
        for (int i = 0; i < 256; ++i) {
            sg[i] = ((k_aif25_sign_bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
        }
        return true;
    }();
    (void) init;
    return sg;
}

// Rotate + Q8_1 quantize + pack ONE span (256 or 128 floats) into AVX2 VPMADDUBSW order.
static void aif25_rotate_pack_span_q8_1_avx2(
        const float * CS_RESTRICT x_sp, int span,
        int8_t * CS_RESTRICT xq_sp, float * CS_RESTRICT xd_sp, float * CS_RESTRICT xs_sp) {
    alignas(32) float rot[256];
    const float * sg = aif25_sign_table();
    const float norm = (span == 256) ? 0.0625f : 0.08838834764831845f;
    for (int i = 0; i < span; i += 8) {
        _mm256_store_ps(rot + i, aif25_fwht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(x_sp + i), _mm256_loadu_ps(sg + i))));
    }
    for (int h = 8; h < span; h <<= 1) {
        for (int i = 0; i < span; i += 2 * h) {
            for (int j = i; j < i + h; j += 8) {
                const __m256 a = _mm256_load_ps(rot + j);
                const __m256 b = _mm256_load_ps(rot + j + h);
                _mm256_store_ps(rot + j,     _mm256_add_ps(a, b));
                _mm256_store_ps(rot + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 vnorm = _mm256_set1_ps(norm);
    const __m256 absm  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const int sc_n = span / 128;
    for (int ch = 0; ch < sc_n; ++ch) {
        float * rch = rot + ch * 128;
        __m256 vm = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_load_ps(rch + i), vnorm);
            _mm256_store_ps(rch + i, v);
            vm = _mm256_max_ps(vm, _mm256_and_ps(v, absm));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        const float dx = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t * dst_ch = xq_sp + ch * 128;
        if (amax == 0.0f) {
            xd_sp[ch] = 0.0f;
            xs_sp[ch] = 0.0f;
            std::memset(dst_ch, 0, 128);
            continue;
        }
        alignas(32) int8_t q_lin[128];
        const __m256 vid = _mm256_set1_ps(id);
        __m256i vsum = _mm256_setzero_si256();
        for (int i = 0; i < 128; i += 32) {
            const __m256i i0 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i +  0), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            const __m256i i1 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i +  8), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            const __m256i i2 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i + 16), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            const __m256i i3 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i + 24), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            const __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_store_si256((__m256i *) (q_lin + i), b03);
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
        s4 = _mm_hadd_epi32(s4, s4);
        s4 = _mm_hadd_epi32(s4, s4);
        const int32_t sum_q = _mm_cvtsi128_si32(s4);
        xd_sp[ch] = dx;
        xs_sp[ch] = (float) sum_q * dx;
        for (int t = 0; t < 4; ++t) {
            for (int sl = 0; sl < 4; ++sl) {
                const int kg = kg_ord[sl];
                const int base_o = t * 32 + sl * 8;
                const int c0 = kg * 32 + t * 4;
                const int c1 = kg * 32 + 16 + t * 4;
                std::memcpy(dst_ch + base_o + 0, q_lin + c0, 4);
                std::memcpy(dst_ch + base_o + 4, q_lin + c1, 4);
            }
        }
    }
}

static inline void aif25_extract_t(int t, const uint32_t rp[10], uint32_t f[4]) {
    const int w_base  = (t * 5) >> 1;
    const uint32_t wa = rp[w_base];
    const uint32_t wb = rp[w_base + 1];
    const uint32_t wc = rp[w_base + 2];
    const uint32_t wd = rp[(w_base + 3 == 10) ? 0 : (w_base + 3)];
    if ((t & 1) == 0) {
        f[0] = wa;
        f[1] = (wa >> 20) | (wb << 12);
        f[2] = (wb >>  8) | (wc << 24);
        f[3] = (wb >> 28) | (wc <<  4);
    } else {
        f[0] = (wa >> 16) | (wb << 16);
        f[1] = (wb >>  4) | (wc << 28);
        f[2] = (wb >> 24) | (wc <<  8);
        f[3] = (wc >> 12) | (wd << 20);
    }
}

static inline void aif25_decode_ih3_128_avx2(const uint32_t rp[10], __m256i w_out[4]) {
    const __m256i v_mul    = _mm256_set1_epi32((int) AIF25_V3_IH3_MUL);
    const __m256i v_sh     = _mm256_setr_epi32(0, 5, 10, 15, 0, 5, 10, 15);
    const __m256i v_0xffff = _mm256_set1_epi32(0xFFFF);
    const __m256i v_0f     = _mm256_set1_epi8(0x0F);

    const __m256i shuf_32_lo = _mm256_setr_epi8(
         3,  2,  7,  6, 11, 10, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1,
         3,  2,  7,  6, 11, 10, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_32_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,  3,  2,  7,  6, 11, 10, 15, 14,
        -1, -1, -1, -1, -1, -1, -1, -1,  3,  2,  7,  6, 11, 10, 15, 14);
    const __m256i shuf_b1_ev_lo = _mm256_setr_epi8(
         1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1,
         1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_b1_od_lo = _mm256_setr_epi8(
        -1,  1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        -1,  1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_b1_ev_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13, -1);
    const __m256i shuf_b1_od_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13,
        -1, -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13);

    for (int t = 0; t < 4; ++t) {
        uint32_t f[4];
        aif25_extract_t(t, rp, f);
        const __m256i vf01 = _mm256_setr_epi32((int) f[0], (int) f[0], (int) f[0], (int) f[0], (int) f[1], (int) f[1], (int) f[1], (int) f[1]);
        const __m256i vf23 = _mm256_setr_epi32((int) f[2], (int) f[2], (int) f[2], (int) f[2], (int) f[3], (int) f[3], (int) f[3], (int) f[3]);
        const __m256i s01 = _mm256_and_si256(_mm256_srlv_epi32(vf01, v_sh), v_0xffff);
        const __m256i s23 = _mm256_and_si256(_mm256_srlv_epi32(vf23, v_sh), v_0xffff);
        const __m256i p01 = _mm256_mullo_epi32(s01, v_mul);
        const __m256i p23 = _mm256_mullo_epi32(s23, v_mul);
        const __m256i lo01 = _mm256_and_si256(p01, v_0f);
        const __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(p01, 4), v_0f);
        const __m256i nb01 = _mm256_add_epi8(lo01, hi01);
        const __m256i lo23 = _mm256_and_si256(p23, v_0f);
        const __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(p23, 4), v_0f);
        const __m256i nb23 = _mm256_add_epi8(lo23, hi23);
        const __m256i w32 = _mm256_or_si256(_mm256_shuffle_epi8(nb01, shuf_32_lo), _mm256_shuffle_epi8(nb23, shuf_32_hi));
        const __m256i g01 = _mm256_or_si256(_mm256_shuffle_epi8(lo01, shuf_b1_ev_lo), _mm256_shuffle_epi8(hi01, shuf_b1_od_lo));
        const __m256i g23 = _mm256_or_si256(_mm256_shuffle_epi8(lo23, shuf_b1_ev_hi), _mm256_shuffle_epi8(hi23, shuf_b1_od_hi));
        w_out[t] = _mm256_add_epi8(w32, _mm256_or_si256(g01, g23));
    }
}

static inline int32_t aif25_dot_ih3_128_predecoded_avx2(const __m256i w[4], const int8_t * CS_RESTRICT x128) {
    const __m256i v_ones = _mm256_set1_epi16(1);
    const __m256i p0 = _mm256_maddubs_epi16(w[0], _mm256_loadu_si256((const __m256i *) (x128 +  0)));
    const __m256i p1 = _mm256_maddubs_epi16(w[1], _mm256_loadu_si256((const __m256i *) (x128 + 32)));
    const __m256i p2 = _mm256_maddubs_epi16(w[2], _mm256_loadu_si256((const __m256i *) (x128 + 64)));
    const __m256i p3 = _mm256_maddubs_epi16(w[3], _mm256_loadu_si256((const __m256i *) (x128 + 96)));
    const __m256i s01 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), v_ones);
    const __m256i s23 = _mm256_madd_epi16(_mm256_add_epi16(p2, p3), v_ones);
    const __m256i acc = _mm256_add_epi32(s01, s23);
    __m128i vl = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    vl = _mm_hadd_epi32(vl, vl);
    vl = _mm_hadd_epi32(vl, vl);
    return _mm_cvtsi128_si32(vl);
}

// Sequential-read slab dot product (streams chunk bytes linearly row 0..15, bit-exact to aif25v3-avx2.cpp).
template <int NT, bool SKIP_ZERO>
static void aif25_slab_dot_nt_avx2(
        int span, const uint8_t * CS_RESTRICT slab, int64_t K,
        const int8_t * const (&xq)[NT], const float * const (&xd)[NT], const float * const (&xs)[NT],
        float * const (&os)[NT]) {
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    float acc[NT][AIF25_V3_SLAB_ROWS];
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) { acc[t][r] = 0.0f; }
    }
    for (int64_t sp = 0; sp < n_span; ++sp) {
        if constexpr (SKIP_ZERO) {
            bool span_nz = false;
            for (int ch = 0; ch < sc_n && !span_nz; ++ch) {
                const int64_t ch_idx = sp * sc_n + ch;
                for (int t = 0; t < NT; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { span_nz = true; break; }
                }
            }
            if (!span_nz) { continue; }
        }
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        if (sp + 2 < n_span) {
            const uint8_t * pf = slab + (size_t) (sp + 2) * blk_b;
            for (size_t off = 0; off < blk_b; off += 64) { cs_prefetch_t0(pf + off); }
        }
        float d_row[AIF25_V3_SLAB_ROWS];
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf;
            std::memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            d_row[r] = fp16_to_fp32(hf);
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ch_idx = sp * sc_n + ch;
            if constexpr (SKIP_ZERO) {
                bool ch_nz = false;
                for (int t = 0; t < NT; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { ch_nz = true; break; }
                }
                if (!ch_nz) { continue; }
            }
            const uint8_t * ch_base = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                const float d = d_row[r];
                if (d == 0.0f) { continue; }
                uint32_t rp[10];
                std::memcpy(rp, ch_base + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES, sizeof(rp));
                __m256i wv[4];
                aif25_decode_ih3_128_avx2(rp, wv);
                for (int t = 0; t < NT; ++t) {
                    const int32_t dp = aif25_dot_ih3_128_predecoded_avx2(wv, xq[t] + (size_t) ch_idx * 128u);
                    acc[t][r] = std::fmaf(d, std::fmaf(xs[t][ch_idx], -AIF25_V3_IH3_BIAS, (float) dp * xd[t][ch_idx]), acc[t][r]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) { os[t][r] = acc[t][r]; }
    }
}
#endif

static void aif25_rotate_pack_x_q8_1_fast(
        ggml_type type, const float * x, int64_t K,
        int8_t * xq, float * xd, float * xs) {
#if CS_HAS_AVX2_FMA
    const int span = ggml_aif25_v3_span(type);
    const int sc_n = span / AIF25_V3_CHUNK_K;
    for (int64_t sp = 0; sp < K / span; ++sp) {
        aif25_rotate_pack_span_q8_1_avx2(x + sp * span, span, xq + sp * span, xd + sp * sc_n, xs + sp * sc_n);
    }
#else
    ggml_aif25_v3_rotate_pack_x_q8_1(type, x, K, xq, xd, xs);
#endif
}

static inline void aif25_extract_t_scalar(int t, const uint32_t rp[10], uint32_t f[4]) {
    const int w_base  = (t * 5) >> 1;
    const uint32_t wa = rp[w_base];
    const uint32_t wb = rp[w_base + 1];
    const uint32_t wc = rp[w_base + 2];
    const uint32_t wd = rp[(w_base + 3 == 10) ? 0 : (w_base + 3)];
    if ((t & 1) == 0) {
        f[0] = wa;
        f[1] = (wa >> 20) | (wb << 12);
        f[2] = (wb >>  8) | (wc << 24);
        f[3] = (wb >> 28) | (wc <<  4);
    } else {
        f[0] = (wa >> 16) | (wb << 16);
        f[1] = (wb >>  4) | (wc << 28);
        f[2] = (wb >> 24) | (wc <<  8);
        f[3] = (wc >> 12) | (wd << 20);
    }
}

static inline int32_t aif25_dot_128_q8_scalar_inline(const uint32_t rp[10], const int8_t x128_packed[128]) {
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    int32_t sum = 0;
    for (int t = 0; t < 4; ++t) {
        uint32_t f[4];
        aif25_extract_t_scalar(t, rp, f);
        for (int sl = 0; sl < 4; ++sl) {
            const uint32_t fw = f[kg_ord[sl]];
            const int8_t * xp = x128_packed + t * 32 + sl * 8;
            for (int j = 0; j < 4; ++j) {
                uint8_t u0, u1;
                ggml_aif25_v3_decode_state_u8((fw >> (5 * j)) & 0xFFFFu, &u0, &u1);
                sum += (int32_t) u0 * (int32_t) xp[2 * j + 0] +
                       (int32_t) u1 * (int32_t) xp[2 * j + 1];
            }
        }
    }
    return sum;
}

static void aif25_vec_dot_slab_q8_scalar_inline(
        ggml_type type, const uint8_t * slab, int64_t K,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16) {
    const int span       = ggml_aif25_v3_span(type);
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
        float acc = 0.0f;
        for (int64_t sp = 0; sp < n_span; ++sp) {
            const uint8_t * blk = slab + (size_t) sp * blk_b;
            uint16_t hf;
            std::memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            const float d = fp16_to_fp32(hf);
            if (d == 0.0f) {
                continue;
            }
            for (int ch = 0; ch < sc_n; ++ch) {
                uint32_t rp[10];
                std::memcpy(rp,
                            blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES,
                            sizeof(rp));
                const int64_t ch_idx = sp * sc_n + ch;
                const int32_t dp = aif25_dot_128_q8_scalar_inline(rp, x_q8_packed + (size_t) ch_idx * 128u);
                acc = std::fmaf(d, std::fmaf(x_s[ch_idx], -AIF25_V3_IH3_BIAS, (float) dp * x_d[ch_idx]), acc);
            }
        }
        y16[r] = acc;
    }
}

static void aif25_slab_dot_batch(
        ggml_type type, const uint8_t * slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * os, bool skip_zero,
        llama_moe_og_cs_isa isa = LLAMA_MOE_OG_CS_ISA_REF) {
#if CS_HAS_AVX2_FMA
    const int span = ggml_aif25_v3_span(type);
    if (isa != LLAMA_MOE_OG_CS_ISA_REF && nt >= 1 && nt <= 4) {
        llama_moe_og_cs_aif25_dot(isa, span, slab, K, nt, xq, xd, xs, os, skip_zero);
        return;
    }
    auto dispatch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        const int8_t * xqp[NT];
        const float * xdp[NT], * xsp[NT];
        float * osp[NT];
        for (int t = 0; t < NT; ++t) { xqp[t] = xq[t]; xdp[t] = xd[t]; xsp[t] = xs[t]; osp[t] = os[t]; }
        if (skip_zero) {
            aif25_slab_dot_nt_avx2<NT, true>(span, slab, K, xqp, xdp, xsp, osp);
        } else {
            aif25_slab_dot_nt_avx2<NT, false>(span, slab, K, xqp, xdp, xsp, osp);
        }
    };
    switch (nt) {
        case 1: dispatch(std::integral_constant<int, 1>{}); return;
        case 2: dispatch(std::integral_constant<int, 2>{}); return;
        case 3: dispatch(std::integral_constant<int, 3>{}); return;
        case 4: dispatch(std::integral_constant<int, 4>{}); return;
        default: break;
    }
#endif
    (void) skip_zero;
    (void) isa;
    for (int t = 0; t < nt; ++t) {
        aif25_vec_dot_slab_q8_scalar_inline(type, slab, K, xq[t], xd[t], xs[t], os[t]);
    }
}

// Fast bit-exact Nano ReLU^2 activation with tanh clamp: relu(limit * tanh(z / limit))^2
static inline float m5_relu_clamp_sqr(float z, float limit, float inv_limit) {
    if (z <= 0.0f) { return 0.0f; }
    const float v = (limit > 0.0f) ? (std::tanh(z * inv_limit) * limit) : z;
    return v * v;
}

// Linux physical core leader discovery (copied from moe-cpu-split.cpp philosophy: pin highest cores first)
static std::vector<int> discover_pool_cpus(bool smt) {
    std::vector<int> avail;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool have_aff = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;
    const int hw_n = (int) std::thread::hardware_concurrency();
    const int scan_n = have_aff ? CPU_SETSIZE : std::min(hw_n, CPU_SETSIZE);
    std::set<std::pair<int, int>> seen;
    std::vector<int> leaders;
    std::vector<int> allowed_list;
    bool topo_ok = true;
    for (int c = 0; c < scan_n; ++c) {
        if (have_aff && !CPU_ISSET(c, &allowed)) {
            continue;
        }
        allowed_list.push_back(c);
        if (!topo_ok) {
            continue;
        }
        int core = -1, pkg = 0;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        if (FILE * f = std::fopen((base + "core_id").c_str(), "r")) { if (std::fscanf(f, "%d", &core) != 1) { core = -1; } std::fclose(f); }
        if (FILE * f = std::fopen((base + "physical_package_id").c_str(), "r")) { if (std::fscanf(f, "%d", &pkg) != 1) { pkg = 0; } std::fclose(f); }
        if (core < 0) {
            topo_ok = false;
            leaders.clear();
            continue;
        }
        if (seen.insert({pkg, core}).second) { leaders.push_back(c); }
    }
    if (leaders.empty() && !allowed_list.empty()) {
        leaders = allowed_list;
    }
    // Skip core 0 (OS/card thread) and core 1 when >= 4 cores (ONEGRAPH doorbell worker); pick highest cores first.
    const size_t skip_n = leaders.size() >= 4 ? 2 : (leaders.size() >= 3 ? 1 : 0);
    for (size_t i = leaders.size(); i-- > skip_n;) {
        avail.push_back(leaders[i]);
    }
    if (smt && !avail.empty()) {
        const size_t n_lead = avail.size();
        for (size_t i = 0; i < n_lead; ++i) {
            const std::string fn = "/sys/devices/system/cpu/cpu" + std::to_string(avail[i]) + "/topology/thread_siblings_list";
            FILE * f = std::fopen(fn.c_str(), "r");
            if (!f) { continue; }
            char buf[128] = {};
            if (!std::fgets(buf, sizeof(buf), f)) { buf[0] = 0; }
            std::fclose(f);
            for (char * c = buf; *c;) {
                if (*c < '0' || *c > '9') { ++c; continue; }
                const int lo = (int) std::strtol(c, &c, 10);
                int hi = lo;
                if (*c == '-') { ++c; hi = (int) std::strtol(c, &c, 10); }
                for (int v = lo; v <= hi; ++v) {
                    if (v != avail[i] && (!have_aff || (v >= 0 && v < CPU_SETSIZE && CPU_ISSET(v, &allowed))) &&
                            std::find(avail.begin(), avail.end(), v) == avail.end()) {
                        avail.push_back(v);
                    }
                }
            }
        }
    }
#else
    (void) smt;
#endif
    return avail;
}

static void pin_this_thread(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) { return; }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) cpu;
#endif
}

struct layer_desc {
    bool        ok         = false;
    bool        is_aif25   = false;
    ggml_type   type       = GGML_TYPE_COUNT;
    int64_t     K1         = 0;   // latent dim (768)
    int64_t     F          = 0;   // ff dim (4096)
    int64_t     n_expert   = 0;
    size_t      up_rb      = 0;
    size_t      dn_rb      = 0;
    size_t      up_eb      = 0;
    size_t      dn_eb      = 0;
    size_t      exp_bytes  = 0;   // total PCIe copy bytes for 1 expert (up + down)
    const char * up_base   = nullptr;
    const char * dn_base   = nullptr;
    float       relu_clamp = 16.0f;
};

static constexpr size_t Q_CAP = 32; // SPSC queue capacity (power of 2)

} // namespace

struct llama_moe_og_cpu_pool::impl {
    std::vector<layer_desc> layers;
    bool running = false;
    std::atomic<bool> stop{false};

    int threads      = 6;
    int spin_us      = 50000;
    int max_exp      = 4;
    int max_route    = 16;
    int max_r_per_e  = 2;
    int min_misses_v = 2;
    int buckets_mode = 0; // 0 = all, 1 = cold (AIF25_V3) only, 2 = hot (MXFP4) only
    bool adapt_on    = true;
    bool first_on    = false;
    bool admit2_on   = true;
    bool expjob_on   = false;
    bool skip_zero   = true;
    llama_moe_og_cs_isa aif25_isa = LLAMA_MOE_OG_CS_ISA_REF;
    float overlap_us = 150.0f;
    float floor_us   = 150.0f;
    float gbps       = 20.0f;

    // Probed / adapted CPU cost in us per expert (for 1 route) and marginal per extra route
    // index 0 = MXFP4, index 1 = AIF25_V3
    std::atomic<float> cpu_base_us[2]  = { 110.0f, 110.0f };
    std::atomic<float> cpu_route_us[2] = {  25.0f,  25.0f };
    float fixed_us = 6.0f;

    // Per-layer 2-hit shadow filter for ADMIT2=1: last per-layer tick each (layer, expert) missed on CPU
    std::vector<uint32_t> seen_stamp;
    std::vector<uint32_t> layer_tick;
    uint32_t              admit2_win = 32;

    // SPSC ring queue (ONEGRAPH worker -> pool leader)
    llama_moe_og_cs_job          q[Q_CAP];
    alignas(64) std::atomic<uint64_t> q_head{0};
    alignas(64) std::atomic<uint64_t> q_tail{0};

    // Active job state shared across pool workers
    llama_moe_og_cs_job cur_job;
    const layer_desc *  cur_layer = nullptr;
    int                 n_tok_uniq = 0;
    int                 tok_list[GGML_MOE_OG_CS_MAX_TOKENS] = {};
    int                 tok_slot[GGML_MOE_OG_CS_MAX_TOKENS] = {}; // token id -> index in tok_list

    // Pre-allocated aligned scratch buffers (sized for K1 <= 1024, F <= 8192, max routes <= 80)
    static constexpr int64_t MAX_F = 8192;
    // Quantized input rows (per unique token)
    std::vector<cs_block_q8_0> xq_mxfp4;   // [8][MAX_K1/32]
    std::vector<float>         xd_mxfp4;   // [8][MAX_K1/32]
    std::vector<int8_t>        xq_aif25;   // [8][MAX_K1]
    std::vector<float>         xd_aif25;   // [8][MAX_K1/128]
    std::vector<float>         xs_aif25;   // [8][MAX_K1/128]
    // Quantized hidden rows (per route in job)
    std::vector<cs_block_q8_0> hq_mxfp4;   // [80][MAX_F/32]
    std::vector<float>         hd_mxfp4;   // [80][MAX_F/32]
    std::vector<int8_t>        hq_aif25;   // [80][MAX_F]
    std::vector<float>         hd_aif25;   // [80][MAX_F/128]
    std::vector<float>         hs_aif25;   // [80][MAX_F/128]

    // Worker pool synchronization
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int>      next_up{0};
    alignas(64) std::atomic<int>      next_dn{0};
    alignas(64) std::atomic<uint64_t> fin_up{0};
    alignas(64) std::atomic<uint64_t> fin_dn{0};
    alignas(64) std::atomic<int>      sleepers{0};
    std::mutex                        sleep_mu;
    std::condition_variable           sleep_cv;
    std::vector<std::thread>          workers;

    // Telemetry
    std::atomic<uint64_t> st_jobs{0};
    std::atomic<uint64_t> st_exp_mxfp4{0};
    std::atomic<uint64_t> st_exp_aif25{0};
    std::atomic<uint64_t> st_routes{0};
    std::atomic<uint64_t> st_busy_ns{0};
    std::atomic<uint64_t> st_busy_ns_mxfp4{0};
    std::atomic<uint64_t> st_busy_ns_aif25{0};
    std::atomic<uint64_t> st_jobs_mxfp4{0};
    std::atomic<uint64_t> st_jobs_aif25{0};

    void alloc_scratch() {
        const size_t k_blk = GGML_MOE_OG_CS_MAX_EMBD / 32;
        const size_t k_ch  = GGML_MOE_OG_CS_MAX_EMBD / 128;
        const size_t f_blk = MAX_F / 32;
        const size_t f_ch  = MAX_F / 128;
        xq_mxfp4.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_blk, {});
        xd_mxfp4.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_blk, 0.0f);
        xq_aif25.assign(GGML_MOE_OG_CS_MAX_TOKENS * GGML_MOE_OG_CS_MAX_EMBD, 0);
        xd_aif25.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_ch, 0.0f);
        xs_aif25.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_ch, 0.0f);
        hq_mxfp4.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_blk, {});
        hd_mxfp4.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_blk, 0.0f);
        hq_aif25.assign(GGML_MOE_OG_CS_MAX_ROUTES * MAX_F, 0);
        hd_aif25.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_ch, 0.0f);
        hs_aif25.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_ch, 0.0f);
    }

    // Phase 1 item: compute up + fused relu_clamp^2 + fused hidden quantize for one tile of one expert!
    // For MXFP4: tile = 64 rows (2 Q8_0 blocks). For AIF25_V3: tile = span (256 or 128 rows = 16 or 8 slabs).
    void run_up_item(int item) {
        const layer_desc & L = *cur_layer;
        const int tile_rows = L.is_aif25 ? ggml_aif25_v3_span(L.type) : 64;
        const int blocks    = (int) (L.F / tile_rows);
        const int ei        = item / blocks;
        const int bi        = item % blocks;
        const int64_t r0    = (int64_t) bi * tile_rows;
        const int64_t r1    = r0 + tile_rows;
        const int e         = cur_job.expert[ei];
        const int q_begin   = cur_job.first[ei];
        const int q_end     = cur_job.first[ei + 1];
        const float limit     = L.relu_clamp;
        const float inv_limit = limit > 0.0f ? (1.0f / limit) : 0.0f;

        if (!L.is_aif25) {
            const char * w_exp = L.up_base + (size_t) e * L.up_eb;
            const size_t k_blk = GGML_MOE_OG_CS_MAX_EMBD / 32;
            const size_t f_blk = MAX_F / 32;
            for (int q0 = q_begin; q0 < q_end; q0 += 4) {
                const int nt = std::min(4, q_end - q0);
                const cs_block_q8_0 * yp[4];
                const float * dfp[4];
                float hbuf[4][64];
                float * op[4];
                for (int t = 0; t < nt; ++t) {
                    const int tok = cur_job.tok_of[q0 + t];
                    const int ti  = (tok >= 0 && tok < GGML_MOE_OG_CS_MAX_TOKENS) ? tok_slot[tok] : -1;
                    if (ti < 0) {
                        return;
                    }
                    yp[t]  = xq_mxfp4.data() + (size_t) ti * k_blk;
                    dfp[t] = xd_mxfp4.data() + (size_t) ti * k_blk;
                    op[t]  = hbuf[t];
                }
                mxfp4_rows_dot_batch(w_exp, L.up_rb, r0, r1, L.K1, nt, yp, dfp, op, false);
                for (int t = 0; t < nt; ++t) {
                    for (int j = 0; j < 64; ++j) {
                        hbuf[t][j] = m5_relu_clamp_sqr(hbuf[t][j], limit, inv_limit);
                    }
                    const int route = q0 + t;
                    quantize_q8_0_fast(
                        hbuf[t],
                        hq_mxfp4.data() + (size_t) route * f_blk + (size_t) (r0 / 32),
                        hd_mxfp4.data() + (size_t) route * f_blk + (size_t) (r0 / 32),
                        64);
                }
            }
        } else {
            const uint8_t * w_exp = (const uint8_t *) (L.up_base + (size_t) e * L.up_eb);
            const size_t slab_b = ggml_aif25_v3_slab_nbytes(L.type, L.K1);
            const size_t k_ch   = GGML_MOE_OG_CS_MAX_EMBD / 128;
            const size_t f_ch   = MAX_F / 128;
            const int sc_n      = tile_rows / 128;
            for (int q0 = q_begin; q0 < q_end; q0 += 4) {
                const int nt = std::min(4, q_end - q0);
                const int8_t * xqp[4];
                const float * xdp[4], * xsp[4];
                float hbuf[4][256];
                for (int t = 0; t < nt; ++t) {
                    const int tok = cur_job.tok_of[q0 + t];
                    const int ti  = (tok >= 0 && tok < GGML_MOE_OG_CS_MAX_TOKENS) ? tok_slot[tok] : -1;
                    if (ti < 0) {
                        return;
                    }
                    xqp[t] = xq_aif25.data() + (size_t) ti * GGML_MOE_OG_CS_MAX_EMBD;
                    xdp[t] = xd_aif25.data() + (size_t) ti * k_ch;
                    xsp[t] = xs_aif25.data() + (size_t) ti * k_ch;
                }
                for (int64_t r = r0; r < r1; r += AIF25_V3_SLAB_ROWS) {
                    float * op[4];
                    for (int t = 0; t < nt; ++t) { op[t] = hbuf[t] + (r - r0); }
                    aif25_slab_dot_batch(L.type, w_exp + (size_t) (r / AIF25_V3_SLAB_ROWS) * slab_b, L.K1, nt, xqp, xdp, xsp, op, false, aif25_isa);
                }
                for (int t = 0; t < nt; ++t) {
                    for (int j = 0; j < tile_rows; ++j) {
                        hbuf[t][j] = m5_relu_clamp_sqr(hbuf[t][j], limit, inv_limit);
                    }
                    const int route = q0 + t;
                    aif25_rotate_pack_x_q8_1_fast(
                        L.type, hbuf[t], tile_rows,
                        hq_aif25.data() + (size_t) route * MAX_F + r0,
                        hd_aif25.data() + (size_t) route * f_ch  + (size_t) bi * sc_n,
                        hs_aif25.data() + (size_t) route * f_ch  + (size_t) bi * sc_n);
                }
            }
        }
    }

    // Phase 2 item: compute down projection for 16 output rows (1 slab) of one expert, writing directly to cs_slot->out!
    void run_dn_item(int item) {
        const layer_desc & L = *cur_layer;
        constexpr int tile_rows = 16;
        const int blocks    = (int) (L.K1 / tile_rows);
        const int ei        = item / blocks;
        const int bi        = item % blocks;
        const int64_t r0    = (int64_t) bi * tile_rows;
        const int64_t r1    = r0 + tile_rows;
        const int e         = cur_job.expert[ei];
        const int q_begin   = cur_job.first[ei];
        const int q_end     = cur_job.first[ei + 1];
        float * out_base    = cur_job.slot->out;

        if (!L.is_aif25) {
            const char * w_exp = L.dn_base + (size_t) e * L.dn_eb;
            const size_t f_blk = MAX_F / 32;
            for (int q0 = q_begin; q0 < q_end; q0 += 4) {
                const int nt = std::min(4, q_end - q0);
                const cs_block_q8_0 * yp[4];
                const float * dfp[4];
                float * op[4];
                for (int t = 0; t < nt; ++t) {
                    const int route = q0 + t;
                    yp[t]  = hq_mxfp4.data() + (size_t) route * f_blk;
                    dfp[t] = hd_mxfp4.data() + (size_t) route * f_blk;
                    op[t]  = out_base + (size_t) route * (size_t) L.K1 + r0;
                }
                mxfp4_rows_dot_batch(w_exp, L.dn_rb, r0, r1, L.F, nt, yp, dfp, op, skip_zero);
            }
        } else {
            const uint8_t * w_exp = (const uint8_t *) (L.dn_base + (size_t) e * L.dn_eb);
            const size_t slab_b = ggml_aif25_v3_slab_nbytes(L.type, L.F);
            const size_t f_ch   = MAX_F / 128;
            for (int q0 = q_begin; q0 < q_end; q0 += 4) {
                const int nt = std::min(4, q_end - q0);
                const int8_t * xqp[4];
                const float * xdp[4], * xsp[4];
                float * op[4];
                for (int t = 0; t < nt; ++t) {
                    const int route = q0 + t;
                    xqp[t] = hq_aif25.data() + (size_t) route * MAX_F;
                    xdp[t] = hd_aif25.data() + (size_t) route * f_ch;
                    xsp[t] = hs_aif25.data() + (size_t) route * f_ch;
                    op[t]  = out_base + (size_t) route * (size_t) L.K1 + r0;
                }
                aif25_slab_dot_batch(L.type, w_exp + (size_t) bi * slab_b, L.F, nt, xqp, xdp, xsp, op, skip_zero, aif25_isa);
            }
        }
    }

    void run_job_worker(uint64_t g, int worker, bool lead) {
        (void) g;
        (void) worker;
        const layer_desc & L = *cur_layer;
        const int up_tile = L.is_aif25 ? ggml_aif25_v3_span(L.type) : 64;
        const int n_up    = cur_job.n_exp * (int) (L.F / up_tile);
        const int n_dn    = cur_job.n_exp * (int) (L.K1 / 16);
        const uint64_t target = (uint64_t) threads;

        if (expjob_on && cur_job.n_exp >= 2) {
            // Whole-expert assignment when >= 2 experts (zero internal barriers!).
            const int bu = (int) (L.F / up_tile);
            const int bd = (int) (L.K1 / 16);
            for (int ei = next_up.fetch_add(1, std::memory_order_relaxed); ei < cur_job.n_exp;
                     ei = next_up.fetch_add(1, std::memory_order_relaxed)) {
                for (int b = 0; b < bu; ++b) { run_up_item(ei * bu + b); }
                for (int b = 0; b < bd; ++b) { run_dn_item(ei * bd + b); }
            }
            fin_dn.fetch_add(1, std::memory_order_acq_rel);
            if (lead) {
                while (fin_dn.load(std::memory_order_acquire) < target) { cpu_relax(); }
            }
            return;
        }

        // Phase 1: up + fused activation + fused hidden quant
        const int chunk_up = std::max(1, std::min(4, n_up / (3 * threads)));
        for (int b0 = next_up.fetch_add(chunk_up, std::memory_order_relaxed); b0 < n_up;
                 b0 = next_up.fetch_add(chunk_up, std::memory_order_relaxed)) {
            const int b1 = std::min(b0 + chunk_up, n_up);
            for (int it = b0; it < b1; ++it) { run_up_item(it); }
        }
        fin_up.fetch_add(1, std::memory_order_acq_rel);
        while (fin_up.load(std::memory_order_acquire) < target) { cpu_relax(); }

        // Phase 2: down projection directly into mapped cs_slot->out
        const int chunk_dn = std::max(1, std::min(2, n_dn / (3 * threads)));
        for (int b0 = next_dn.fetch_add(chunk_dn, std::memory_order_relaxed); b0 < n_dn;
                 b0 = next_dn.fetch_add(chunk_dn, std::memory_order_relaxed)) {
            const int b1 = std::min(b0 + chunk_dn, n_dn);
            for (int it = b0; it < b1; ++it) { run_dn_item(it); }
        }
        fin_dn.fetch_add(1, std::memory_order_acq_rel);
        if (lead) {
            while (fin_dn.load(std::memory_order_acquire) < target) { cpu_relax(); }
        }
    }

    void worker_loop(int idx, int cpu) {
        pin_this_thread(cpu);
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const auto spin_until = clk::now() + std::chrono::microseconds(spin_us);
            uint64_t g = seen;
            int polls = 0;
            while (!stop.load(std::memory_order_relaxed) && (g = gen.load(std::memory_order_acquire)) == seen) {
                cpu_relax();
                if (++polls == 1024) {
                    polls = 0;
                    if (clk::now() > spin_until) {
                        std::unique_lock<std::mutex> lk(sleep_mu);
                        sleepers.fetch_add(1, std::memory_order_seq_cst);
                        sleep_cv.wait(lk, [&] { return stop.load(std::memory_order_seq_cst) || gen.load(std::memory_order_seq_cst) != seen; });
                        sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    }
                }
            }
            if (stop.load(std::memory_order_relaxed)) { break; }
            seen = g;
            run_job_worker(g, idx, false);
        }
    }

    void leader_loop(int cpu) {
        pin_this_thread(cpu);
#if defined(__linux__)
        (void) prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
#endif
        uint64_t cur_gen = 0;
        auto spin_until = clk::now() + std::chrono::microseconds(spin_us);
        while (!stop.load(std::memory_order_relaxed)) {
            const uint64_t tail = q_tail.load(std::memory_order_relaxed);
            if (q_head.load(std::memory_order_acquire) == tail) {
                if (clk::now() < spin_until) {
                    for (int i = 0; i < 64; ++i) { cpu_relax(); }
                } else {
                    std::unique_lock<std::mutex> lk(sleep_mu);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    sleep_cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
                        return stop.load(std::memory_order_seq_cst) || q_head.load(std::memory_order_seq_cst) != tail;
                    });
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                }
                continue;
            }
            const auto t0 = clk::now();
            cur_job = q[tail & (Q_CAP - 1)];
            cur_layer = (cur_job.layer >= 0 && cur_job.layer < (int) layers.size() && layers[cur_job.layer].ok)
                ? &layers[cur_job.layer] : nullptr;

            bool job_ok = cur_layer != nullptr && cur_job.slot != nullptr &&
                cur_job.n_exp > 0 && cur_job.n_exp <= GGML_MOE_OG_CS_MAX_EXPERTS &&
                cur_job.n_route > 0 && cur_job.n_route <= GGML_MOE_OG_CS_MAX_ROUTES &&
                cur_job.slot->n_tokens > 0 && cur_job.slot->n_tokens <= GGML_MOE_OG_CS_MAX_TOKENS &&
                cur_job.slot->n_embd == (int32_t) cur_layer->K1 &&
                cur_job.first[0] == 0 && cur_job.first[cur_job.n_exp] == cur_job.n_route;
            if (job_ok) {
                for (int ei = 0; ei < cur_job.n_exp; ++ei) {
                    if (cur_job.expert[ei] < 0 || cur_job.expert[ei] >= cur_layer->n_expert ||
                            cur_job.first[ei] < 0 || cur_job.first[ei + 1] < cur_job.first[ei] ||
                            cur_job.first[ei + 1] > cur_job.n_route) {
                        job_ok = false;
                        break;
                    }
                }
            }
            if (job_ok) {
                for (int r = 0; r < cur_job.n_route; ++r) {
                    if (cur_job.tok_of[r] < 0 || cur_job.tok_of[r] >= cur_job.slot->n_tokens) {
                        job_ok = false;
                        break;
                    }
                }
            }

            if (job_ok) {
                const layer_desc & L = *cur_layer;
                // Deduplicate & quantize unique input tokens (K1 = 768 -> ~0.5-1 us total!)
                n_tok_uniq = 0;
                for (int t = 0; t < GGML_MOE_OG_CS_MAX_TOKENS; ++t) { tok_slot[t] = -1; }
                for (int r = 0; r < cur_job.n_route; ++r) {
                    const int tok = cur_job.tok_of[r];
                    if (tok_slot[tok] < 0) {
                        tok_slot[tok] = n_tok_uniq;
                        tok_list[n_tok_uniq++] = tok;
                    }
                }
                const size_t k_blk = GGML_MOE_OG_CS_MAX_EMBD / 32;
                const size_t k_ch  = GGML_MOE_OG_CS_MAX_EMBD / 128;
                for (int i = 0; i < n_tok_uniq; ++i) {
                    const float * x_row = cur_job.slot->x + (size_t) tok_list[i] * (size_t) L.K1;
                    if (!L.is_aif25) {
                        quantize_q8_0_fast(x_row, xq_mxfp4.data() + (size_t) i * k_blk, xd_mxfp4.data() + (size_t) i * k_blk, L.K1);
                    } else {
                        aif25_rotate_pack_x_q8_1_fast(L.type, x_row, L.K1,
                            xq_aif25.data() + (size_t) i * GGML_MOE_OG_CS_MAX_EMBD,
                            xd_aif25.data() + (size_t) i * k_ch,
                            xs_aif25.data() + (size_t) i * k_ch);
                    }
                }

                // Dispatch parallel Phase 1 + Phase 2 across all pool threads
                ++cur_gen;
                next_up.store(0, std::memory_order_relaxed);
                next_dn.store(0, std::memory_order_relaxed);
                fin_up.store(0, std::memory_order_relaxed);
                fin_dn.store(0, std::memory_order_relaxed);
                gen.store(cur_gen, std::memory_order_seq_cst);
                if (sleepers.load(std::memory_order_seq_cst) > 0) {
                    std::lock_guard<std::mutex> lk(sleep_mu);
                    sleep_cv.notify_all();
                }
                run_job_worker(cur_gen, 0, true);

                const uint64_t busy = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count();
                cur_job.slot->busy_ns = busy;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ggml_moe_og_store_rel(&cur_job.slot->done, cur_job.seq);

                // Update telemetry + online ADAPT EMA
                const int tidx = L.is_aif25 ? 1 : 0;
                st_jobs.fetch_add(1, std::memory_order_relaxed);
                st_routes.fetch_add((uint64_t) cur_job.n_route, std::memory_order_relaxed);
                st_busy_ns.fetch_add(busy, std::memory_order_relaxed);
                if (L.is_aif25) {
                    st_exp_aif25.fetch_add((uint64_t) cur_job.n_exp, std::memory_order_relaxed);
                    st_busy_ns_aif25.fetch_add(busy, std::memory_order_relaxed);
                    st_jobs_aif25.fetch_add(1, std::memory_order_relaxed);
                } else {
                    st_exp_mxfp4.fetch_add((uint64_t) cur_job.n_exp, std::memory_order_relaxed);
                    st_busy_ns_mxfp4.fetch_add(busy, std::memory_order_relaxed);
                    st_jobs_mxfp4.fetch_add(1, std::memory_order_relaxed);
                }
                if (adapt_on && cur_job.n_exp > 0) {
                    const float busy_us = (float) busy * 1e-3f;
                    const float per_exp = std::max(10.0f, std::min(1000.0f, (busy_us - fixed_us) / (float) cur_job.n_exp));
                    const float prev = cpu_base_us[tidx].load(std::memory_order_relaxed);
                    cpu_base_us[tidx].store(prev + (per_exp - prev) * 0.0625f, std::memory_order_relaxed);
                }
            } else if (cur_job.slot != nullptr) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ggml_moe_og_store_rel(&cur_job.slot->done, cur_job.seq);
            }

            q_tail.store(tail + 1, std::memory_order_release);
            spin_until = clk::now() + std::chrono::microseconds(spin_us);
        }
    }

    double probe_layer_us(int32_t cache_il, int n_exp, int nt_per_exp) {
        const layer_desc & L = layers[cache_il];
        if (!L.ok || L.n_expert < 8) { return -1.0; }
        std::unique_ptr<ggml_moe_og_cs_slot> tmp(new ggml_moe_og_cs_slot());
        std::memset(tmp.get(), 0, sizeof(ggml_moe_og_cs_slot));
        tmp->n_tokens = nt_per_exp;
        tmp->n_embd   = (int32_t) L.K1;
        for (int t = 0; t < nt_per_exp; ++t) {
            for (int64_t c = 0; c < L.K1; ++c) {
                tmp->x[(size_t) t * (size_t) L.K1 + c] = 0.05f * (float) (((t * 131 + c * 7919) % 101) - 50);
            }
        }
        const int n_pool = std::min<int>((int) L.n_expert, 64);
        double best_us = 1e30;
        for (int rep = 0; rep < 24; ++rep) {
            llama_moe_og_cs_job job;
            job.seq      = (uint64_t) (rep + 1);
            job.layer    = cache_il;
            job.n_exp    = n_exp;
            job.n_route  = n_exp * nt_per_exp;
            job.n_tokens = nt_per_exp;
            job.slot     = tmp.get();
            for (int i = 0; i < n_exp; ++i) {
                job.expert[i] = (rep * n_exp + i) % n_pool;
                job.first[i]  = i * nt_per_exp;
                for (int t = 0; t < nt_per_exp; ++t) {
                    job.tok_of[i * nt_per_exp + t] = t;
                }
            }
            job.first[n_exp] = job.n_route;
            tmp->done = 0;
            const auto t0 = clk::now();
            const uint64_t h = q_head.load(std::memory_order_relaxed);
            q[h & (Q_CAP - 1)] = job;
            q_head.store(h + 1, std::memory_order_seq_cst);
            if (sleepers.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(sleep_mu);
                sleep_cv.notify_all();
            }
            while (ggml_moe_og_load_acq(&tmp->done) < job.seq) { cpu_relax(); }
            const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
            if (rep >= 10) { best_us = std::min(best_us, us); }
        }
        return best_us;
    }
};

bool llama_moe_og_cpu_pool::enabled() {
    const char * v = std::getenv("GGML_MOE_CPU_SPLIT");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

std::vector<int> llama_moe_og_cpu_pool::discover_pool_cpus_for_test(bool smt) {
    return discover_pool_cpus(smt);
}

int llama_moe_og_cpu_pool::default_pool_threads(size_t n_cpus) {
    const int raw_def = n_cpus > 0 ? (int) n_cpus : std::max(1, (int) std::thread::hardware_concurrency() / 2 - 1);
    return std::max(1, std::min(raw_def, 8));
}

llama_moe_og_cpu_pool::llama_moe_og_cpu_pool() : pimpl(new impl()) {}

llama_moe_og_cpu_pool::~llama_moe_og_cpu_pool() {
    if (pimpl && pimpl->running) {
        drain();
        pimpl->stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(pimpl->sleep_mu);
            pimpl->sleep_cv.notify_all();
        }
        for (auto & th : pimpl->workers) {
            if (th.joinable()) { th.join(); }
        }
        pimpl->running = false;
    }
}

bool llama_moe_og_cpu_pool::register_layer(int32_t cache_il, const ggml_tensor * up, const ggml_tensor * down, float relu_clamp) {
    if (cache_il < 0 || cache_il >= GGML_MOE_OG_PF_MAX_LAYERS || !up || !down || !up->data || !down->data) {
        return false;
    }
    if (up->type != down->type) {
        return false;
    }
    const bool is_mxfp4 = up->type == GGML_TYPE_MXFP4;
    const bool is_aif25 = ggml_is_aif25_v3(up->type);
    if (!is_mxfp4 && !is_aif25) {
        return false;
    }
    const int64_t K1 = up->ne[0];
    const int64_t F  = up->ne[1];
    const int64_t E  = up->ne[2];
    if (K1 <= 0 || K1 > GGML_MOE_OG_CS_MAX_EMBD || F <= 0 || F > impl::MAX_F || E <= 0 ||
            up->ne[3] != 1 || down->ne[3] != 1 ||
            down->ne[0] != F || down->ne[1] != K1 || down->ne[2] != E) {
        return false;
    }
    if (is_mxfp4) {
        if (K1 % 32 != 0 || F % 64 != 0 || K1 % 16 != 0) {
            return false;
        }
        const size_t up_min_rb = ggml_row_size(up->type, K1);
        const size_t dn_min_rb = ggml_row_size(down->type, F);
        if (up->nb[0] != ggml_type_size(up->type) || down->nb[0] != ggml_type_size(down->type) ||
                up->nb[1] < up_min_rb || down->nb[1] < dn_min_rb ||
                up->nb[2] < up->nb[1] * (size_t) F || down->nb[2] < down->nb[1] * (size_t) K1) {
            return false;
        }
    }
    if (is_aif25) {
        const int span = ggml_aif25_v3_span(up->type);
        if (span == 0 || K1 % span != 0 || F % span != 0 || K1 % AIF25_V3_SLAB_ROWS != 0 || F % AIF25_V3_SLAB_ROWS != 0) {
            return false;
        }
        const size_t up_slab = ggml_aif25_v3_slab_nbytes(up->type, K1);
        const size_t dn_slab = ggml_aif25_v3_slab_nbytes(down->type, F);
        if (!ggml_is_contiguous(up) || !ggml_is_contiguous(down) ||
                up->nb[2] < (size_t) (F / AIF25_V3_SLAB_ROWS) * up_slab ||
                down->nb[2] < (size_t) (K1 / AIF25_V3_SLAB_ROWS) * dn_slab) {
            return false;
        }
    }
    if ((int32_t) pimpl->layers.size() <= cache_il) {
        pimpl->layers.resize((size_t) cache_il + 1);
    }
    layer_desc & L = pimpl->layers[cache_il];
    L.ok         = true;
    L.is_aif25   = is_aif25;
    L.type       = up->type;
    L.K1         = K1;
    L.F          = F;
    L.n_expert   = E;
    L.up_rb      = up->nb[1];
    L.dn_rb      = down->nb[1];
    L.up_eb      = up->nb[2];
    L.dn_eb      = down->nb[2];
    L.exp_bytes  = up->nb[1] * (size_t) F + down->nb[1] * (size_t) K1;
    L.up_base    = (const char *) up->data;
    L.dn_base    = (const char *) down->data;
    L.relu_clamp = relu_clamp;
    return true;
}

bool llama_moe_og_cpu_pool::start_and_probe(bool early_demand) {
    if (pimpl->running) {
        return true;
    }
#if !CS_HAS_AVX2_FMA
    if (env_int("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", 0, 0, 1) == 0) {
        LLAMA_LOG_INFO("llama_moe_og_cpu_split: off (built without AVX2+FMA; set GGML_MOE_CPU_SPLIT_ALLOW_SCALAR=1 to force scalar)\n");
        return false;
    }
#endif
    int n_mxfp4 = 0, n_aif25 = 0;
    int first_mxfp4 = -1, first_aif25 = -1;
    for (int i = 0; i < (int) pimpl->layers.size(); ++i) {
        if (!pimpl->layers[i].ok) { continue; }
        if (pimpl->layers[i].is_aif25) {
            ++n_aif25;
            if (first_aif25 < 0) { first_aif25 = i; }
        } else {
            ++n_mxfp4;
            if (first_mxfp4 < 0) { first_mxfp4 = i; }
        }
    }
    if (n_mxfp4 == 0 && n_aif25 == 0) {
        return false;
    }

    const bool smt = env_int("GGML_MOE_CPU_SPLIT_SMT", 0, 0, 1) != 0;
    std::vector<int> cpus = discover_pool_cpus(smt);
    const int max_cpus    = !cpus.empty() ? (int) cpus.size() : std::max(1, (int) std::thread::hardware_concurrency());
    const int def_threads = llama_moe_og_cpu_pool::default_pool_threads(cpus.size());
    pimpl->threads        = std::min(max_cpus, env_int("GGML_MOE_CPU_SPLIT_THREADS", def_threads, 1, 64));
    pimpl->spin_us      = env_int("GGML_MOE_CPU_SPLIT_SPIN_US", 50000, 0, 60000000);
    pimpl->max_exp      = env_int("GGML_MOE_CPU_SPLIT_MAX_EXPERTS", 4, 1, GGML_MOE_OG_CS_MAX_EXPERTS);
    pimpl->max_route    = env_int("GGML_MOE_CPU_SPLIT_MAX_ROUTES", 16, 1, GGML_MOE_OG_CS_MAX_ROUTES);
    pimpl->max_r_per_e  = env_int("GGML_MOE_CPU_SPLIT_MAX_R", 2, 1, GGML_MOE_OG_CS_MAX_TOKENS);
    pimpl->min_misses_v = env_int("GGML_MOE_CPU_SPLIT_MIN_MISSES", early_demand ? 2 : 1, 1, GGML_MOE_OG_CS_MAX_ROUTES);
    // Opt-in: drop the fixed per-layer caps and let plan_split's cost model (probed + adapted CPU us per
    // expert against the PCIe time) decide how many experts to take. Explicit MAX_* settings still win.
    if (env_int("GGML_MOE_CPU_SPLIT_AUTO", 0, 0, 1) != 0) {
        pimpl->max_exp     = env_int("GGML_MOE_CPU_SPLIT_MAX_EXPERTS", GGML_MOE_OG_CS_MAX_EXPERTS, 1, GGML_MOE_OG_CS_MAX_EXPERTS);
        pimpl->max_route   = env_int("GGML_MOE_CPU_SPLIT_MAX_ROUTES", GGML_MOE_OG_CS_MAX_ROUTES, 1, GGML_MOE_OG_CS_MAX_ROUTES);
        pimpl->max_r_per_e = env_int("GGML_MOE_CPU_SPLIT_MAX_R", GGML_MOE_OG_CS_MAX_TOKENS, 1, GGML_MOE_OG_CS_MAX_TOKENS);
        LLAMA_LOG_WARN("llama_moe_og_cpu_split: auto caps engaged (GGML_MOE_CPU_SPLIT_AUTO=1)\n");
    }
    pimpl->adapt_on     = env_int("GGML_MOE_CPU_SPLIT_ADAPT", 1, 0, 1) != 0;
    pimpl->first_on     = env_int("GGML_MOE_CPU_SPLIT_FIRST", early_demand ? 0 : 1, 0, 1) != 0;
    pimpl->admit2_on    = env_int("GGML_MOE_CPU_SPLIT_ADMIT2", 1, 0, 1) != 0;
    pimpl->admit2_win   = (uint32_t) env_int("GGML_MOE_CPU_SPLIT_ADMIT2_WIN", 32, 1, 100000);
    pimpl->expjob_on    = env_int("GGML_MOE_CPU_SPLIT_EXPJOB", 0, 0, 1) != 0;
    pimpl->skip_zero    = env_int("GGML_MOE_CPU_SPLIT_SKIP_ZERO", 1, 0, 1) != 0;
    pimpl->aif25_isa      = llama_moe_og_cs_aif25_pick();
    const bool two_bucket_nano = n_mxfp4 > 0 && n_aif25 > 0;
    pimpl->buckets_mode = two_bucket_nano ? 1 : 0; // 2-bucket Nano defaults to cold (AIF25_V3) bucket to avoid DDR4/PCIe contention
    if (const char * bm = std::getenv("GGML_MOE_CPU_SPLIT_BUCKETS"); bm && *bm) {
        if (std::strcmp(bm, "cold") == 0 || std::strcmp(bm, "aif25") == 0) { pimpl->buckets_mode = 1; }
        else if (std::strcmp(bm, "hot") == 0 || std::strcmp(bm, "mxfp4") == 0) { pimpl->buckets_mode = 2; }
        else { pimpl->buckets_mode = 0; }
    }
    const float def_floor = early_demand ? (pimpl->buckets_mode == 1 ? 100.0f : 160.0f) : 0.0f;
    pimpl->overlap_us   = env_float("GGML_MOE_CPU_SPLIT_OVERLAP_US", early_demand ? 160.0f : 0.0f, 0.0f, 5000.0f);
    pimpl->floor_us     = env_float("GGML_MOE_CPU_SPLIT_FLOOR_US", def_floor, 0.0f, 5000.0f);
    pimpl->gbps         = env_float("GGML_MOE_CPU_SPLIT_GBPS", 20.0f, 1.0f, 200.0f);

    pimpl->seen_stamp.assign(pimpl->layers.size() * 512u, 0u);
    pimpl->layer_tick.assign(pimpl->layers.size(), 1u);
    pimpl->alloc_scratch();
    pimpl->running = true;

    auto cpu_of = [&](int i) {
        return cpus.empty() ? -1 : cpus[(size_t) i % cpus.size()];
    };
    pimpl->workers.emplace_back(&impl::leader_loop, pimpl.get(), cpu_of(0));
    for (int i = 1; i < pimpl->threads; ++i) {
        pimpl->workers.emplace_back(&impl::worker_loop, pimpl.get(), i, cpu_of(i));
    }

    std::string cpu_str;
    for (int i = 0; i < pimpl->threads; ++i) {
        cpu_str += (i ? "," : "") + std::to_string(cpu_of(i));
    }

    // Calibrate actual host compute cost per expert on real weights
    double mxfp4_1 = -1.0, mxfp4_2 = -1.0, aif25_1 = -1.0, aif25_2 = -1.0;
    if (first_mxfp4 >= 0) {
        mxfp4_1 = pimpl->probe_layer_us(first_mxfp4, 1, 1);
        mxfp4_2 = pimpl->probe_layer_us(first_mxfp4, 1, 2);
        if (mxfp4_1 > 0.0) {
            pimpl->cpu_base_us[0].store((float) mxfp4_1, std::memory_order_relaxed);
            pimpl->cpu_route_us[0].store((float) std::max(5.0, mxfp4_2 - mxfp4_1), std::memory_order_relaxed);
        }
    }
    if (first_aif25 >= 0) {
        aif25_1 = pimpl->probe_layer_us(first_aif25, 1, 1);
        aif25_2 = pimpl->probe_layer_us(first_aif25, 1, 2);
        if (aif25_1 > 0.0) {
            pimpl->cpu_base_us[1].store((float) aif25_1, std::memory_order_relaxed);
            pimpl->cpu_route_us[1].store((float) std::max(5.0, aif25_2 - aif25_1), std::memory_order_relaxed);
        }
    }
    // Optional env override for per-expert cost
    if (const char * r = std::getenv("GGML_MOE_CPU_SPLIT_ROUTE_US"); r && *r) {
        const float v = std::max(1.0f, (float) std::atof(r));
        pimpl->cpu_base_us[0].store(v, std::memory_order_relaxed);
        pimpl->cpu_base_us[1].store(v, std::memory_order_relaxed);
    }

    // Clear probe stats so production stats start clean
    pimpl->st_jobs = 0; pimpl->st_exp_mxfp4 = 0; pimpl->st_exp_aif25 = 0;
    pimpl->st_routes = 0; pimpl->st_busy_ns = 0;
    pimpl->st_busy_ns_mxfp4 = 0; pimpl->st_busy_ns_aif25 = 0;
    pimpl->st_jobs_mxfp4 = 0; pimpl->st_jobs_aif25 = 0;

    static const char * bnames[3] = { "all", "cold-only(aif25)", "hot-only(mxfp4)" };
    LLAMA_LOG_WARN("llama_moe_og_cpu_split: ENGAGED (GGML_MOE_CPU_SPLIT=1): %d threads (cpus %s), layers=%d mxfp4 + %d aif25, "
            "buckets=%s, min_misses=%d max_exp=%d max_r=%d floor=%.0f us overlap=%.0f us gbps=%.1f first=%d adapt=%d admit2=%d(win=%u) expjob=%d\n",
            pimpl->threads, cpu_str.c_str(), n_mxfp4, n_aif25, bnames[pimpl->buckets_mode],
            pimpl->min_misses_v, pimpl->max_exp, pimpl->max_r_per_e, pimpl->floor_us, pimpl->overlap_us, pimpl->gbps,
            (int) pimpl->first_on, (int) pimpl->adapt_on, (int) pimpl->admit2_on, pimpl->admit2_win, (int) pimpl->expjob_on);
    if (n_aif25 > 0) {
        LLAMA_LOG_WARN("llama_moe_og_cpu_split: aif25 kernel: %s (GGML_MOE_CPU_SPLIT_AIF25_ISA=ref|auto|avx2|avx512, default ref)\n",
                llama_moe_og_cs_aif25_isa_name(pimpl->aif25_isa));
    }
    LLAMA_LOG_WARN("llama_moe_og_cpu_split: probe: mxfp4 1-tok=%.1f us 2-tok=%.1f us (%.1f GB/s) | aif25 1-tok=%.1f us 2-tok=%.1f us (%.1f GB/s)\n",
            mxfp4_1, mxfp4_2, (first_mxfp4 >= 0 && mxfp4_1 > 0.0) ? (double) pimpl->layers[first_mxfp4].exp_bytes / (mxfp4_1 * 1e3) : 0.0,
            aif25_1, aif25_2, (first_aif25 >= 0 && aif25_1 > 0.0) ? (double) pimpl->layers[first_aif25].exp_bytes / (aif25_1 * 1e3) : 0.0);
    return true;
}

bool llama_moe_og_cpu_pool::is_running() const {
    return pimpl && pimpl->running;
}

bool llama_moe_og_cpu_pool::layer_ok(int32_t cache_il) const {
    if (!pimpl || !pimpl->running || cache_il < 0 || cache_il >= (int32_t) pimpl->layers.size()) {
        return false;
    }
    const layer_desc & L = pimpl->layers[cache_il];
    if (!L.ok) { return false; }
    if (pimpl->buckets_mode == 1 && !L.is_aif25) { return false; }
    if (pimpl->buckets_mode == 2 &&  L.is_aif25) { return false; }
    return true;
}

int llama_moe_og_cpu_pool::num_threads() const {
    return pimpl ? pimpl->threads : 0;
}

int llama_moe_og_cpu_pool::min_misses() const {
    return pimpl ? pimpl->min_misses_v : 1;
}

void llama_moe_og_cpu_pool::plan_split(
        int32_t cache_il,
        const std::vector<llama_moe_og_cs_plan_item> & misses,
        std::vector<int32_t> & cpu_experts) {
    cpu_experts.clear();
    if (!layer_ok(cache_il) || misses.empty()) {
        return;
    }
    const layer_desc & L = pimpl->layers[cache_il];
    const int tidx = L.is_aif25 ? 1 : 0;
    const float base_us  = pimpl->cpu_base_us[tidx].load(std::memory_order_relaxed);
    const float extra_us = pimpl->cpu_route_us[tidx].load(std::memory_order_relaxed);
    const float pcie_us  = (float) L.exp_bytes / (pimpl->gbps * 1000.0f);

    // Filter eligible candidates (respecting max_r_per_e and per-layer 2-hit admission filter)
    std::vector<llama_moe_og_cs_plan_item> cand;
    cand.reserve(misses.size());
    const uint32_t tick = ++pimpl->layer_tick[(size_t) cache_il];
    for (const auto & m : misses) {
        if (m.count <= 0 || m.count > pimpl->max_r_per_e) {
            continue;
        }
        if (pimpl->admit2_on && m.expert >= 0 && m.expert < 512) {
            const size_t key = (size_t) cache_il * 512u + (size_t) m.expert;
            const uint32_t prev = pimpl->seen_stamp[key];
            if (prev != 0 && (tick - prev) <= pimpl->admit2_win) {
                // Repeat miss within window: let GPU admit it to VRAM instead of re-computing on CPU
                pimpl->seen_stamp[key] = 0;
                continue;
            }
        }
        cand.push_back(m);
    }
    if (cand.empty()) {
        return;
    }
    // Fewest routes first (cheapest on CPU, worst PCIe bytes-per-route on GPU)
    std::sort(cand.begin(), cand.end(), [](const llama_moe_og_cs_plan_item & a, const llama_moe_og_cs_plan_item & b) {
        return a.count != b.count ? a.count < b.count : a.expert < b.expert;
    });

    // Total GPU PCIe time if GPU uploads all misses
    float gpu_us = (float) misses.size() * pcie_us;
    float cur_cost = std::max(pimpl->floor_us, gpu_us);
    float cpu_us = pimpl->fixed_us;
    int taken_exp = 0;
    int taken_routes = 0;

    for (const auto & c : cand) {
        if (taken_exp >= pimpl->max_exp || taken_routes + c.count > pimpl->max_route) {
            break;
        }
        const float add_cpu = base_us + (float) std::max(0, c.count - 1) * extra_us;
        const float next_cpu = cpu_us + add_cpu;
        const float next_gpu = std::max(0.0f, gpu_us - pcie_us);
        // Because ONEGRAPH early demand starts CPU before attention, CPU time up to `overlap_us` is hidden behind GPU attention/hits!
        const float eff_cpu = std::max(0.0f, next_cpu - pimpl->overlap_us);
        const float next_cost = std::max(eff_cpu, std::max(pimpl->floor_us, next_gpu));
        if (pimpl->first_on ? (next_cost <= cur_cost) : (next_cost < cur_cost)) {
            cpu_experts.push_back(c.expert);
            cpu_us = next_cpu;
            gpu_us = next_gpu;
            cur_cost = next_cost;
            taken_exp++;
            taken_routes += c.count;
            if (pimpl->admit2_on && c.expert >= 0 && c.expert < 512) {
                pimpl->seen_stamp[(size_t) cache_il * 512u + (size_t) c.expert] = tick;
            }
        } else {
            break;
        }
    }
}

void llama_moe_og_cpu_pool::submit(const llama_moe_og_cs_job & job) {
    // Wait only if the 32-entry ring is completely full (never happens in steady state: max ~2 jobs in flight)
    uint64_t h = pimpl->q_head.load(std::memory_order_relaxed);
    while (h - pimpl->q_tail.load(std::memory_order_acquire) >= Q_CAP) {
        cpu_relax();
    }
    pimpl->q[h & (Q_CAP - 1)] = job;
    pimpl->q_head.store(h + 1, std::memory_order_seq_cst);
    if (pimpl->sleepers.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(pimpl->sleep_mu);
        pimpl->sleep_cv.notify_all();
    }
}

void llama_moe_og_cpu_pool::drain() {
    if (!pimpl || !pimpl->running) { return; }
    const uint64_t target = pimpl->q_head.load(std::memory_order_acquire);
    while (pimpl->q_tail.load(std::memory_order_acquire) < target) {
        cpu_relax();
    }
}

void llama_moe_og_cpu_pool::log_summary(const ggml_moe_og_cs_ring * cs_ring) const {
    if (!pimpl || !pimpl->running) { return; }
    const uint64_t jobs   = pimpl->st_jobs.load();
    const uint64_t em     = pimpl->st_exp_mxfp4.load();
    const uint64_t ea     = pimpl->st_exp_aif25.load();
    const uint64_t routes = pimpl->st_routes.load();
    const uint64_t bns    = pimpl->st_busy_ns.load();
    const uint64_t jm     = pimpl->st_jobs_mxfp4.load();
    const uint64_t ja     = pimpl->st_jobs_aif25.load();
    const double   m_us   = jm ? (double) pimpl->st_busy_ns_mxfp4.load() / ((double) jm * 1e3) : 0.0;
    const double   a_us   = ja ? (double) pimpl->st_busy_ns_aif25.load() / ((double) ja * 1e3) : 0.0;
    const uint64_t gjoins = cs_ring ? ggml_moe_og_load_acq(&cs_ring->gpu_joins) : 0;
    const uint64_t gwait  = cs_ring ? ggml_moe_og_load_acq(&cs_ring->gpu_wait_ns) : 0;
    const uint64_t gto    = cs_ring ? ggml_moe_og_load_acq(&cs_ring->gpu_timeouts) : 0;
    LLAMA_LOG_WARN("llama_moe_og_cpu_split: summary: jobs=%llu cpu_experts=%llu (mxfp4=%llu aif25=%llu) cpu_routes=%llu "
            "mean_busy=%.1f us/job (mxfp4=%.1f aif25=%.1f) | gpu_joins=%llu mean_gpu_wait=%.1f us/join timeouts=%llu "
            "| adapted_us=(mxfp4=%.1f aif25=%.1f)\n",
            (unsigned long long) jobs, (unsigned long long) (em + ea), (unsigned long long) em, (unsigned long long) ea,
            (unsigned long long) routes, jobs ? (double) bns / ((double) jobs * 1e3) : 0.0, m_us, a_us,
            (unsigned long long) gjoins, gjoins ? (double) gwait / ((double) gjoins * 1e3) : 0.0,
            (unsigned long long) gto,
            (double) pimpl->cpu_base_us[0].load(), (double) pimpl->cpu_base_us[1].load());
}
