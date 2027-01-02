// Zero-gather, zero-table AVX2 VPMADDUBSW and scalar CPU backend for GGML_TYPE_AIF35_V3 / GGML_TYPE_AIF35_V3_128.
// Kill switch: GGML_CPU_AIF35_V3_AVX2=0 forces exact FP32 rotated-basis scalar reference (default 1 when AVX2 enabled).

#include "aif35v3-avx2.h"
#include "numa-tp.h"
#include "ggml-aif35v3.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline bool aif35v3_cpu_avx2_enabled(void) {
#if defined(__AVX2__)
    const char * e = std::getenv("GGML_CPU_AIF35_V3_AVX2");
    if (!e || !*e) {
        return true;
    }
    return std::atoi(e) != 0;
#else
    return false;
#endif
}

static inline size_t aif35v3_align64(size_t n) {
    return (n + 63u) & ~(size_t) 63u;
}

static inline float aif35v3_cpu_f16_to_f32(uint16_t h) {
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

static inline uint32_t aif35v3_cpu_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

// Extract the 8 2-pair (23-bit) windows f[0..7] for group t in [0..3] from the 448-bit (14 x u32) circular stream.
// f[2*kg + h] holds pairs (2*h, 2*h + 1) at shifts 0 and 7.
static inline void aif35v3_cpu_extract_t(int t, const uint32_t rp[14], uint32_t f[8]) {
    const uint32_t sh0 = (t & 1) ? 16u : 0u;
    const int w_base   = (t * 7) >> 1; // 0, 3, 7, 10
    const uint32_t wa  = rp[w_base];
    const uint32_t wb  = rp[w_base + 1];
    const uint32_t wc  = rp[w_base + 2];
    const uint32_t wd  = rp[w_base + 3];
    const uint32_t we  = rp[(w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4)];
    const uint32_t u0  = aif35v3_cpu_funnel_r(wa, wb, sh0);
    const uint32_t u1  = aif35v3_cpu_funnel_r(wb, wc, sh0);
    const uint32_t u2  = aif35v3_cpu_funnel_r(wc, wd, sh0);
    const uint32_t u3  = aif35v3_cpu_funnel_r(wd, we, sh0);
    f[0] = u0;
    f[1] = aif35v3_cpu_funnel_r(u0, u1, 14u);
    f[2] = aif35v3_cpu_funnel_r(u0, u1, 28u);
    f[3] = aif35v3_cpu_funnel_r(u1, u2, 10u);
    f[4] = aif35v3_cpu_funnel_r(u1, u2, 24u);
    f[5] = aif35v3_cpu_funnel_r(u2, u3,  6u);
    f[6] = aif35v3_cpu_funnel_r(u2, u3, 20u);
    f[7] = u3 >> 2u;
}

static inline float aif35v3_fma_bias(float xs, float dp_f, float xd) {
    return std::fmaf(xs, -AIF35_V3_IH4_BIAS, dp_f * xd);
}

static inline int32_t aif35v3_dot_128_q8_scalar_impl(const uint32_t rp[14], const int8_t x128_packed[128]) {
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    int32_t sum = 0;
    for (int t = 0; t < 4; ++t) {
        uint32_t f[8];
        aif35v3_cpu_extract_t(t, rp, f);
        for (int sl = 0; sl < 4; ++sl) {
            const int kg = kg_ord[sl];
            const int8_t * xp = x128_packed + t * 32 + sl * 8;
            for (int h = 0; h < 2; ++h) {
                const uint32_t fw = f[2 * kg + h];
                for (int q = 0; q < 2; ++q) {
                    const int j = 2 * h + q;
                    uint8_t u0, u1;
                    ggml_aif35_v3_decode_state_u8((fw >> (7 * q)) & 0xFFFFu, &u0, &u1);
                    sum += (int32_t) u0 * (int32_t) xp[2 * j + 0] +
                           (int32_t) u1 * (int32_t) xp[2 * j + 1];
                }
            }
        }
    }
    return sum;
}

#if defined(__AVX2__)

static inline __m256i avx2_ih4_nibble_sum(__m256i p, __m256i v_0f) {
    const __m256i lo = _mm256_and_si256(p, v_0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), v_0f);
    const __m256i nb = _mm256_add_epi8(lo, hi);
    // Byte 2 of each 32-bit dword becomes (nibble4 + nibble5) + (nibble6 + nibble7) in [0..60].
    return _mm256_add_epi8(nb, _mm256_srli_epi32(nb, 8));
}

static inline void avx2_decode_ih4_128(const uint32_t rp[14], __m256i w_out[4]) {
    const __m256i v_mul_a  = _mm256_set1_epi32((int) AIF35_V3_IH4_MUL_A);
    const __m256i v_mul_b  = _mm256_set1_epi32((int) AIF35_V3_IH4_MUL_B);
    const __m256i v_sh     = _mm256_setr_epi32(0, 7, 0, 7, 0, 7, 0, 7);
    const __m256i v_0xffff = _mm256_set1_epi32(0xFFFF);
    const __m256i v_0f     = _mm256_set1_epi8(0x0F);

    const __m256i shuf_ev_lo = _mm256_setr_epi8(
         2, -1,  6, -1, 10, -1, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1,
         2, -1,  6, -1, 10, -1, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_od_lo = _mm256_setr_epi8(
        -1,  2, -1,  6, -1, 10, -1, 14, -1, -1, -1, -1, -1, -1, -1, -1,
        -1,  2, -1,  6, -1, 10, -1, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_ev_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,  2, -1,  6, -1, 10, -1, 14, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,  2, -1,  6, -1, 10, -1, 14, -1);
    const __m256i shuf_od_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1,  2, -1,  6, -1, 10, -1, 14,
        -1, -1, -1, -1, -1, -1, -1, -1, -1,  2, -1,  6, -1, 10, -1, 14);

    for (int t = 0; t < 4; ++t) {
        uint32_t f[8];
        aif35v3_cpu_extract_t(t, rp, f);

        const __m256i vf01 = _mm256_setr_epi32(
            (int) f[0], (int) f[0], (int) f[1], (int) f[1],
            (int) f[2], (int) f[2], (int) f[3], (int) f[3]);
        const __m256i vf23 = _mm256_setr_epi32(
            (int) f[4], (int) f[4], (int) f[5], (int) f[5],
            (int) f[6], (int) f[6], (int) f[7], (int) f[7]);

        const __m256i s01 = _mm256_and_si256(_mm256_srlv_epi32(vf01, v_sh), v_0xffff);
        const __m256i s23 = _mm256_and_si256(_mm256_srlv_epi32(vf23, v_sh), v_0xffff);

        const __m256i sa01 = avx2_ih4_nibble_sum(_mm256_mullo_epi32(s01, v_mul_a), v_0f);
        const __m256i sb01 = avx2_ih4_nibble_sum(_mm256_mullo_epi32(s01, v_mul_b), v_0f);
        const __m256i sa23 = avx2_ih4_nibble_sum(_mm256_mullo_epi32(s23, v_mul_a), v_0f);
        const __m256i sb23 = avx2_ih4_nibble_sum(_mm256_mullo_epi32(s23, v_mul_b), v_0f);

        const __m256i w_lo = _mm256_or_si256(
            _mm256_shuffle_epi8(sa01, shuf_ev_lo),
            _mm256_shuffle_epi8(sb01, shuf_od_lo));
        const __m256i w_hi = _mm256_or_si256(
            _mm256_shuffle_epi8(sa23, shuf_ev_hi),
            _mm256_shuffle_epi8(sb23, shuf_od_hi));

        // Exact unsigned bytes in [0..60], order: lane0=[kg=0, kg=2], lane1=[kg=1, kg=3].
        w_out[t] = _mm256_or_si256(w_lo, w_hi);
    }
}

static inline int32_t avx2_dot_ih4_128_predecoded(const __m256i w[4], const int8_t * GGML_RESTRICT x128_packed) {
    // Each u8 in [0..60], s8 in [-127..127] -> pair sum in [-15240..15240]; sum of 2 pair sums in [-30480..30480] (no s16 saturation).
    const __m256i v_ones = _mm256_set1_epi16(1);
    const __m256i p0 = _mm256_maddubs_epi16(w[0], _mm256_loadu_si256((const __m256i *) (x128_packed +  0)));
    const __m256i p1 = _mm256_maddubs_epi16(w[1], _mm256_loadu_si256((const __m256i *) (x128_packed + 32)));
    const __m256i p2 = _mm256_maddubs_epi16(w[2], _mm256_loadu_si256((const __m256i *) (x128_packed + 64)));
    const __m256i p3 = _mm256_maddubs_epi16(w[3], _mm256_loadu_si256((const __m256i *) (x128_packed + 96)));
    const __m256i s01 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), v_ones);
    const __m256i s23 = _mm256_madd_epi16(_mm256_add_epi16(p2, p3), v_ones);
    const __m256i acc = _mm256_add_epi32(s01, s23);
    __m128i vl = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    vl = _mm_hadd_epi32(vl, vl);
    vl = _mm_hadd_epi32(vl, vl);
    return _mm_cvtsi128_si32(vl);
}

static void avx2_slab_dot_q8_batch(
        enum ggml_type type,
        const uint8_t * GGML_RESTRICT slab,
        int64_t K,
        int nt,
        const int8_t * const * xq_ptrs,
        const float  * const * xd_ptrs,
        const float  * const * xs_ptrs,
        float * const * os_ptrs) {
    const int span       = ggml_aif35_v3_span(type);
    const int sc_n       = span / AIF35_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;

    float acc[8][AIF35_V3_SLAB_ROWS];
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < AIF35_V3_SLAB_ROWS; ++r) {
            acc[t][r] = 0.0f;
        }
    }

    for (int64_t sp = 0; sp < n_span; ++sp) {
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        for (int r = 0; r < AIF35_V3_SLAB_ROWS; ++r) {
            uint16_t hf;
            std::memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            const float d = aif35v3_cpu_f16_to_f32(hf);
            if (d == 0.0f) {
                continue;
            }
            for (int ch = 0; ch < sc_n; ++ch) {
                uint32_t rp[14];
                std::memcpy(rp,
                            blk + AIF35_V3_SCALE_BYTES + (size_t) ch * AIF35_V3_CHUNK_BYTES + (size_t) r * AIF35_V3_ROW_CHUNK_BYTES,
                            sizeof(rp));
                __m256i wv[4];
                avx2_decode_ih4_128(rp, wv);
                const int64_t ch_idx = sp * sc_n + ch;
                for (int t = 0; t < nt; ++t) {
                    const int32_t dp = avx2_dot_ih4_128_predecoded(wv, xq_ptrs[t] + (size_t) ch_idx * 128u);
                    acc[t][r] = std::fmaf(d, aif35v3_fma_bias(xs_ptrs[t][ch_idx], (float) dp, xd_ptrs[t][ch_idx]), acc[t][r]);
                }
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < AIF35_V3_SLAB_ROWS; ++r) {
            os_ptrs[t][r] = acc[t][r];
        }
    }
}

#endif // __AVX2__

extern "C" {

int32_t ggml_aif35_v3_dot_128_q8_scalar(const uint32_t rp[14], const int8_t x128_packed[128]) {
    return aif35v3_dot_128_q8_scalar_impl(rp, x128_packed);
}

int32_t ggml_aif35_v3_dot_128_q8_avx2(const uint32_t rp[14], const int8_t x128_packed[128]) {
#if defined(__AVX2__)
    __m256i wv[4];
    avx2_decode_ih4_128(rp, wv);
    return avx2_dot_ih4_128_predecoded(wv, x128_packed);
#else
    return aif35v3_dot_128_q8_scalar_impl(rp, x128_packed);
#endif
}

bool ggml_aif35_v3_vec_dot_slab_q8_scalar(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16) {
    const int span      = ggml_aif35_v3_span(type);
    const size_t slab_b = ggml_aif35_v3_slab_nbytes(type, K);
    if (span == 0 || slab_b == 0 || !data || !x_q8_packed || !x_d || !x_s || !y16 || g < 0) {
        return false;
    }
    const int sc_n       = span / AIF35_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const uint8_t * slab = (const uint8_t *) data + (size_t) g * slab_b;

    for (int r = 0; r < AIF35_V3_SLAB_ROWS; ++r) {
        float acc = 0.0f;
        for (int64_t sp = 0; sp < n_span; ++sp) {
            const uint8_t * blk = slab + (size_t) sp * blk_b;
            uint16_t hf;
            std::memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            const float d = aif35v3_cpu_f16_to_f32(hf);
            if (d == 0.0f) {
                continue;
            }
            for (int ch = 0; ch < sc_n; ++ch) {
                uint32_t rp[14];
                std::memcpy(rp,
                            blk + AIF35_V3_SCALE_BYTES + (size_t) ch * AIF35_V3_CHUNK_BYTES + (size_t) r * AIF35_V3_ROW_CHUNK_BYTES,
                            sizeof(rp));
                const int64_t ch_idx = sp * sc_n + ch;
                const int32_t dp = aif35v3_dot_128_q8_scalar_impl(rp, x_q8_packed + (size_t) ch_idx * 128u);
                acc = std::fmaf(d, aif35v3_fma_bias(x_s[ch_idx], (float) dp, x_d[ch_idx]), acc);
            }
        }
        y16[r] = acc;
    }
    return true;
}

bool ggml_aif35_v3_vec_dot_slab_q8_avx2(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16) {
#if !defined(__AVX2__)
    return ggml_aif35_v3_vec_dot_slab_q8_scalar(type, data, K, g, x_q8_packed, x_d, x_s, y16);
#else
    const int span      = ggml_aif35_v3_span(type);
    const size_t slab_b = ggml_aif35_v3_slab_nbytes(type, K);
    if (span == 0 || slab_b == 0 || !data || !x_q8_packed || !x_d || !x_s || !y16 || g < 0) {
        return false;
    }
    const uint8_t * slab = (const uint8_t *) data + (size_t) g * slab_b;
    const int8_t * xqs[1] = { x_q8_packed };
    const float  * xds[1] = { x_d };
    const float  * xss[1] = { x_s };
    float        * os[1]  = { y16 };
    avx2_slab_dot_q8_batch(type, slab, K, 1, xqs, xds, xss, os);
    return true;
#endif
}

bool ggml_aif35_v3_vec_dot_slab_f32_scalar(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const float * x_rot_packed, float * y16) {
    const int span      = ggml_aif35_v3_span(type);
    const size_t slab_b = ggml_aif35_v3_slab_nbytes(type, K);
    if (span == 0 || slab_b == 0 || !data || !x_rot_packed || !y16 || g < 0) {
        return false;
    }
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const int sc_n       = span / AIF35_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const uint8_t * slab = (const uint8_t *) data + (size_t) g * slab_b;

    for (int r = 0; r < AIF35_V3_SLAB_ROWS; ++r) {
        double acc = 0.0;
        for (int64_t sp = 0; sp < n_span; ++sp) {
            const uint8_t * blk = slab + (size_t) sp * blk_b;
            uint16_t hf;
            std::memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            const float d = aif35v3_cpu_f16_to_f32(hf);
            if (d == 0.0f) {
                continue;
            }
            for (int ch = 0; ch < sc_n; ++ch) {
                uint32_t rp[14];
                std::memcpy(rp,
                            blk + AIF35_V3_SCALE_BYTES + (size_t) ch * AIF35_V3_CHUNK_BYTES + (size_t) r * AIF35_V3_ROW_CHUNK_BYTES,
                            sizeof(rp));
                const float * xp = x_rot_packed + (size_t) (sp * sc_n + ch) * 128u;
                double ch_sum = 0.0;
                for (int t = 0; t < 4; ++t) {
                    uint32_t f[8];
                    aif35v3_cpu_extract_t(t, rp, f);
                    for (int sl = 0; sl < 4; ++sl) {
                        const int kg = kg_ord[sl];
                        const float * xbase = xp + t * 32 + sl * 8;
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t fw = f[2 * kg + h];
                            for (int q = 0; q < 2; ++q) {
                                const int j = 2 * h + q;
                                uint8_t u0, u1;
                                ggml_aif35_v3_decode_state_u8((fw >> (7 * q)) & 0xFFFFu, &u0, &u1);
                                ch_sum += ((double) u0 - (double) AIF35_V3_IH4_BIAS) * (double) xbase[2 * j + 0] +
                                          ((double) u1 - (double) AIF35_V3_IH4_BIAS) * (double) xbase[2 * j + 1];
                            }
                        }
                    }
                }
                acc += (double) d * ch_sum;
            }
        }
        y16[r] = (float) acc;
    }
    return true;
}

// =================================================================================================
// GGML CPU Backend MUL_MAT and MUL_MAT_ID Execution
// =================================================================================================

size_t ggml_cpu_aif35v3_work_size(const struct ggml_tensor * dst, int nth) {
    (void) nth;
    const struct ggml_tensor * src1 = dst->src[1];
    const size_t K   = (size_t) src1->ne[0];
    const size_t nch = K / AIF35_V3_CHUNK_K;
    const size_t nx  = (size_t) ggml_nrows(src1);
    const size_t f32_bytes = aif35v3_align64(nx * K * sizeof(float));
    const size_t q8_bytes  = aif35v3_align64(nx * K * sizeof(int8_t)) +
                             aif35v3_align64(nx * nch * sizeof(float)) +
                             aif35v3_align64(nx * nch * sizeof(float));
    return (f32_bytes > q8_bytes) ? f32_bytes : q8_bytes;
}

static float * aif35v3_prep_all_f32(const struct ggml_compute_params * params, const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t K = src1->ne[0];
    const int64_t n = ggml_nrows(src1);
    GGML_ASSERT(params->wsize >= aif35v3_align64((size_t) n * (size_t) K * sizeof(float)));
    float * rot = (float *) params->wdata;
    for (int64_t i = params->ith; i < n; i += params->nth) {
        const int64_t i1 = i % src1->ne[1];
        const int64_t i2 = (i / src1->ne[1]) % src1->ne[2];
        const int64_t i3 = i / (src1->ne[1] * src1->ne[2]);
        const float * x  = (const float *) ((const char *) src1->data + i1 * src1->nb[1] + i2 * src1->nb[2] + i3 * src1->nb[3]);
        const bool ok    = ggml_aif35_v3_rotate_pack_x_f32(src0->type, x, K, rot + (size_t) i * (size_t) K);
        GGML_ASSERT(ok);
    }
    ggml_barrier(params->threadpool);
    return rot;
}

#if defined(__AVX2__)
static void aif35v3_prep_all_q8(
        const struct ggml_compute_params * params,
        const struct ggml_tensor * dst,
        int8_t ** out_xq,
        float  ** out_xd,
        float  ** out_xs) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t K   = src1->ne[0];
    const int64_t nch = K / AIF35_V3_CHUNK_K;
    const int64_t n   = ggml_nrows(src1);

    const size_t xq_bytes = aif35v3_align64((size_t) n * (size_t) K * sizeof(int8_t));
    const size_t xd_bytes = aif35v3_align64((size_t) n * (size_t) nch * sizeof(float));
    const size_t xs_bytes = aif35v3_align64((size_t) n * (size_t) nch * sizeof(float));
    GGML_ASSERT(params->wsize >= xq_bytes + xd_bytes + xs_bytes);

    uint8_t * base = (uint8_t *) params->wdata;
    int8_t * xq_all = (int8_t *) base;
    float  * xd_all = (float  *) (base + xq_bytes);
    float  * xs_all = (float  *) (base + xq_bytes + xd_bytes);

    for (int64_t i = params->ith; i < n; i += params->nth) {
        const int64_t i1 = i % src1->ne[1];
        const int64_t i2 = (i / src1->ne[1]) % src1->ne[2];
        const int64_t i3 = i / (src1->ne[1] * src1->ne[2]);
        const float * x  = (const float *) ((const char *) src1->data + i1 * src1->nb[1] + i2 * src1->nb[2] + i3 * src1->nb[3]);
        const bool ok    = ggml_aif35_v3_rotate_pack_x_q8_1(
            src0->type, x, K,
            xq_all + (size_t) i * (size_t) K,
            xd_all + (size_t) i * (size_t) nch,
            xs_all + (size_t) i * (size_t) nch);
        GGML_ASSERT(ok);
    }
    ggml_barrier(params->threadpool);

    *out_xq = xq_all;
    *out_xd = xd_all;
    *out_xs = xs_all;
}
#endif

void ggml_cpu_aif35v3_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int span = ggml_aif35_v3_span(src0->type);
    GGML_ASSERT(span != 0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(nb10 == sizeof(float) && nb0 == sizeof(float));
    GGML_ASSERT(ne00 % span == 0 && ne01 % AIF35_V3_SLAB_ROWS == 0 && ne00 == ne10 && ne01 == ne0);
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

    const bool use_avx2 = !params->use_ref && aif35v3_cpu_avx2_enabled();
    const int64_t K   = ne00;
    const int64_t nch = K / AIF35_V3_CHUNK_K;
    const int64_t ng  = ne01 / AIF35_V3_SLAB_ROWS;
    const int64_t r2  = ne12 / ne02;
    const int64_t r3  = ne13 / ne03;
    const size_t  sb  = ggml_aif35_v3_slab_nbytes(src0->type, K);

#if defined(__AVX2__)
    if (use_avx2) {
        int8_t * xq_all = nullptr;
        float  * xd_all = nullptr;
        float  * xs_all = nullptr;
        aif35v3_prep_all_q8(params, dst, &xq_all, &xd_all, &xs_all);

        ggml_numa_tp_slab_part parts[GGML_NUMA_MAX_NODES];
        const int n_parts = ggml_numa_tp_slab_parts(params, src0, ng, parts);
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            const int64_t i03 = i13 / r3;
            for (int64_t i02 = 0; i02 < ne02; ++i02) {
                const int64_t n_slice   = r2 * ne11;
                for (int ip = 0; ip < n_parts; ++ip) {
                    const ggml_numa_tp_slab_part & p = parts[ip];
                    const uint8_t * w_slice = (const uint8_t *) p.data + i02 * p.nb2 + i03 * p.nb3;
                    for (int64_t g = p.begin; g < p.end; g += p.step) {
                        const uint8_t * slab = w_slice + (size_t) (g - p.origin) * sb;
                        for (int64_t j0 = 0; j0 < n_slice; j0 += 8) {
                            const int nt = (int) ((n_slice - j0 < 8) ? (n_slice - j0) : 8);
                            const int8_t * xqs[8];
                            const float  * xds[8];
                            const float  * xss[8];
                            float        * os[8];
                            for (int t = 0; t < nt; ++t) {
                                const int64_t j   = j0 + t;
                                const int64_t i11 = j % ne11;
                                const int64_t i12 = i02 * r2 + (j / ne11);
                                const int64_t xi  = i11 + (i12 + i13 * ne12) * ne11;
                                xqs[t] = xq_all + (size_t) xi * (size_t) K;
                                xds[t] = xd_all + (size_t) xi * (size_t) nch;
                                xss[t] = xs_all + (size_t) xi * (size_t) nch;
                                os[t]  = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3) + g * AIF35_V3_SLAB_ROWS;
                            }
                            avx2_slab_dot_q8_batch(src0->type, slab, K, nt, xqs, xds, xss, os);
                        }
                    }
                }
            }
        }
        return;
    }
#endif

    (void) use_avx2;
    (void) nch;
    (void) sb;
    const float * rot = aif35v3_prep_all_f32(params, dst);
    const int64_t total_jobs = ng * ne11 * ne12 * ne13;
    auto compute = [&](const ggml_numa_tp_slab_part & p, int64_t g, int64_t col) {
        int64_t tmp = col;
        const int64_t i11 = tmp % ne11; tmp /= ne11;
        const int64_t i12 = tmp % ne12; tmp /= ne12;
        const int64_t i13 = tmp;

        const int64_t i02 = i12 / r2;
        const int64_t i03 = i13 / r3;
        const void * w_slice = p.data + i02 * p.nb2 + i03 * p.nb3;
        const int64_t x_idx  = i11 + (i12 + i13 * ne12) * ne11;
        float * y_out = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3) + g * AIF35_V3_SLAB_ROWS;
        const bool ok = ggml_aif35_v3_vec_dot_slab_f32_scalar(
            src0->type, w_slice, K, g - p.origin, rot + (size_t) x_idx * (size_t) K, y_out);
        GGML_ASSERT(ok);
    };
    if (params->use_ref || !ggml_numa_tp_lookup(src0)) {
        const ggml_numa_tp_slab_part all = { (const char *) src0->data, src0->nb[2], src0->nb[3], 0, 0, ng, 1 };
        for (int64_t job = params->ith; job < total_jobs; job += params->nth) {
            compute(all, job % ng, job / ng);
        }
        return;
    }
    ggml_numa_tp_slab_part parts[GGML_NUMA_MAX_NODES];
    const int n_parts = ggml_numa_tp_slab_parts(params, src0, ng, parts);
    for (int ip = 0; ip < n_parts; ++ip) {
        for (int64_t g = parts[ip].begin; g < parts[ip].end; g += parts[ip].step) {
            for (int64_t col = 0; col < total_jobs / ng; ++col) {
                compute(parts[ip], g, col);
            }
        }
    }
}

void ggml_cpu_aif35v3_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];

    const int span = ggml_aif35_v3_span(src0->type);
    GGML_ASSERT(span != 0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1);
    GGML_ASSERT(src0->ne[0] % span == 0 && src0->ne[1] % AIF35_V3_SLAB_ROWS == 0);

    const bool use_avx2 = !params->use_ref && aif35v3_cpu_avx2_enabled();
    const int64_t K     = src0->ne[0];
    const int64_t nch   = K / AIF35_V3_CHUNK_K;
    const int64_t ng    = src0->ne[1] / AIF35_V3_SLAB_ROWS;
    const int64_t n_exp = src0->ne[2];
    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    const int64_t ne11  = src1->ne[1];
    const size_t  sb    = ggml_aif35_v3_slab_nbytes(src0->type, K);

    auto id_of = [&](int64_t s, int64_t t) -> int32_t {
        return *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + t * ids->nb[1]);
    };

#if defined(__AVX2__)
    if (use_avx2) {
        // Zero skipped/out-of-range expert outputs (native id < 0 skip support)
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_ids; ++s) {
                const int32_t e = id_of(s, t);
                if (e >= 0 && e < n_exp) {
                    continue;
                }
                float * d = (float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]);
                for (int64_t g = params->ith; g < ng; g += params->nth) {
                    std::memset(d + g * AIF35_V3_SLAB_ROWS, 0, AIF35_V3_SLAB_ROWS * sizeof(float));
                }
            }
        }

        int8_t * xq_all = nullptr;
        float  * xd_all = nullptr;
        float  * xs_all = nullptr;
        aif35v3_prep_all_q8(params, dst, &xq_all, &xd_all, &xs_all);

        ggml_numa_tp_slab_part parts[GGML_NUMA_MAX_NODES];
        const int n_parts = ggml_numa_tp_slab_parts(params, src0, ng, parts);
        for (int64_t e = 0; e < n_exp; ++e) {
            bool used = false;
            for (int64_t t = 0; t < n_tok && !used; ++t) {
                for (int64_t s = 0; s < n_ids && !used; ++s) {
                    used = (id_of(s, t) == e);
                }
            }
            if (!used) {
                continue;
            }
            for (int ip = 0; ip < n_parts; ++ip) {
                const ggml_numa_tp_slab_part & p = parts[ip];
                const uint8_t * we = (const uint8_t *) p.data + (size_t) e * p.nb2;
                for (int64_t g = p.begin; g < p.end; g += p.step) {
                    const uint8_t * slab = we + (size_t) (g - p.origin) * sb;
                    const int8_t * xqs[8];
                    const float  * xds[8];
                    const float  * xss[8];
                    float        * os[8];
                    int nt = 0;
                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int64_t s = 0; s < n_ids; ++s) {
                            if (id_of(s, t) != e) {
                                continue;
                            }
                            const int64_t xidx = (s % ne11) + t * ne11;
                            xqs[nt] = xq_all + (size_t) xidx * (size_t) K;
                            xds[nt] = xd_all + (size_t) xidx * (size_t) nch;
                            xss[nt] = xs_all + (size_t) xidx * (size_t) nch;
                            os[nt]  = (float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]) + g * AIF35_V3_SLAB_ROWS;
                            if (++nt == 8) {
                                avx2_slab_dot_q8_batch(src0->type, slab, K, nt, xqs, xds, xss, os);
                                nt = 0;
                            }
                        }
                    }
                    if (nt > 0) {
                        avx2_slab_dot_q8_batch(src0->type, slab, K, nt, xqs, xds, xss, os);
                    }
                }
            }
        }
        return;
    }
#endif

    (void) use_avx2;
    (void) nch;
    (void) sb;
    const float * rot = aif35v3_prep_all_f32(params, dst);
    const int64_t total_jobs = ng * n_ids * n_tok;
    auto compute = [&](const ggml_numa_tp_slab_part & p, int64_t g, int64_t col) {
        int64_t tmp = col;
        const int64_t s = tmp % n_ids; tmp /= n_ids;
        const int64_t t = tmp;

        const int32_t e = id_of(s, t);
        float * y_out = (float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]) + g * AIF35_V3_SLAB_ROWS;
        if (e < 0 || e >= n_exp) {
            std::memset(y_out, 0, AIF35_V3_SLAB_ROWS * sizeof(float));
            return;
        }
        const void * we    = p.data + (size_t) e * p.nb2;
        const int64_t xidx = (s % ne11) + t * ne11;
        const bool ok = ggml_aif35_v3_vec_dot_slab_f32_scalar(
            src0->type, we, K, g - p.origin, rot + (size_t) xidx * (size_t) K, y_out);
        GGML_ASSERT(ok);
    };
    if (params->use_ref || !ggml_numa_tp_lookup(src0)) {
        const ggml_numa_tp_slab_part all = { (const char *) src0->data, src0->nb[2], src0->nb[3], 0, 0, ng, 1 };
        for (int64_t job = params->ith; job < total_jobs; job += params->nth) {
            compute(all, job % ng, job / ng);
        }
        return;
    }
    ggml_numa_tp_slab_part parts[GGML_NUMA_MAX_NODES];
    const int n_parts = ggml_numa_tp_slab_parts(params, src0, ng, parts);
    for (int ip = 0; ip < n_parts; ++ip) {
        for (int64_t g = parts[ip].begin; g < parts[ip].end; g += parts[ip].step) {
            for (int64_t col = 0; col < total_jobs / ng; ++col) {
                compute(parts[ip], g, col);
            }
        }
    }
}

} // extern "C"
