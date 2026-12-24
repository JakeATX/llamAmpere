// IQ1_S / IQ1_M weight rows against 1..8 Q8_K activation rows (opt-in GGML_CPU_IQ1_MT=1), for the CPU backend's
// MUL_MAT_ID and the host expert pool; also the dispatcher for the other multi-token row kernel (mxfp4-mt.cpp).
// The grid indices of a 128-weight half block are built with one 16-bit multiply, shift and mask (no bit deposit), each
// 32-weight slice is expanded once, and the integer sums and float steps are those of ggml_vec_dot_iq1_{s,m}_q8_K,
// so every output is bit-identical to it.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP   // the IQ1 grid; both before the first include of ggml-common.h
#include "../ggml-common.h"
#include "ggml-cpu-impl.h"
#include "quants.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define IQ1_MT 1
#include <immintrin.h>
#else
#define IQ1_MT 0
#endif

#if IQ1_MT
namespace {

inline float hsum(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

// grid entries of 4 consecutive groups of 8 weights
inline __m256i grid4(const uint16_t * ix) {
    return _mm256_set_epi64x((long long) iq1s_grid[ix[3]], (long long) iq1s_grid[ix[2]],
                             (long long) iq1s_grid[ix[1]], (long long) iq1s_grid[ix[0]]);
}

struct slice {
    __m256i mag;    // |grid|
    __m256i sgn;    // grid with its sign (sign source)
};
inline slice make_slice(__m256i g) { return { _mm256_sign_epi8(g, g), g }; }

inline __m256i dot(const slice & s, __m256i act) {
    return _mm256_maddubs_epi16(s.mag, _mm256_sign_epi8(act, s.sgn));
}

// IQ1_S: rows r..r+R of weights against T tokens
template <int R, int T>
void tile_s(const char * w, size_t row_bytes, int nb, const block_q8_K * const * y, float * const * o, int64_t r0) {
    __m256 acc[R][T];
    float acc1[R][T];
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { acc[r][t] = _mm256_setzero_ps(); acc1[r][t] = 0.0f; }
    }
    // weight l of a slice takes index bits 3l..3l+2 of qh into bits 8..10
    const __m256i shift = _mm256_set1_epi64x(0x0001000800400200LL), high = _mm256_set1_epi16(0x700);
    const __m256i spread = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
                                            4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    for (int i = 0; i < nb; ++i) {
        __m256i isum[R][T];
        int extra[R][T];
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < T; ++t) { isum[r][t] = _mm256_setzero_si256(); extra[r][t] = 0; }
        }
        for (int half = 0; half < 2; ++half) {
            alignas(32) uint16_t ix[R][16];
            for (int r = 0; r < R; ++r) {
                const block_iq1_s & x = ((const block_iq1_s *) (w + (size_t) r*row_bytes))[i];
                const __m256i h = _mm256_shuffle_epi8(
                    _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *) (x.qh + 4*half))), spread);
                const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (x.qs + 16*half)));
                _mm256_store_si256((__m256i *) ix[r], _mm256_or_si256(lo,
                    _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(h, shift), 1), high)));
            }
            for (int c = 0; c < 4; ++c) {
                const int ib = 4*half + c;
                __m256i act[T];
                int bs[T];
                for (int t = 0; t < T; ++t) {
                    act[t] = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 32*ib));
                    bs[t] = y[t][i].bsums[2*ib] + y[t][i].bsums[2*ib + 1];
                }
                for (int r = 0; r < R; ++r) {
                    const block_iq1_s & x = ((const block_iq1_s *) (w + (size_t) r*row_bytes))[i];
                    const slice s = make_slice(grid4(ix[r] + 4*c));
                    const int ls = 2*((x.qh[ib] >> 12) & 7) + 1;
                    const int signed_ls = x.qh[ib] & 0x8000 ? -ls : ls;
                    const __m256i mul = _mm256_set1_epi16((short) ls);
                    for (int t = 0; t < T; ++t) {
                        isum[r][t] = _mm256_add_epi32(isum[r][t], _mm256_madd_epi16(dot(s, act[t]), mul));
                        extra[r][t] += bs[t]*signed_ls;
                    }
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            const float wd = ggml_fp16_to_fp32(((const block_iq1_s *) (w + (size_t) r*row_bytes))[i].d);
            for (int t = 0; t < T; ++t) {
                const float d = y[t][i].d * wd;
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum[r][t]), acc[r][t]);
                acc1[r][t] = std::fma(d, (float) extra[r][t], acc1[r][t]);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { o[t][r0 + r] = hsum(acc[r][t]) + IQ1S_DELTA * acc1[r][t]; }
    }
}

// IQ1_M: per 16 weights a 3-bit scale, per 8 weights a delta sign
template <int R, int T>
void tile_m(const char * w, size_t row_bytes, int nb, const block_q8_K * const * y, float * const * o, int64_t r0) {
    __m256 acc1[R][T], acc2[R][T];
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { acc1[r][t] = acc2[r][t] = _mm256_setzero_ps(); }
    }
    const __m256i one8 = _mm256_set1_epi8(1), seven = _mm256_set1_epi16(7), one16 = _mm256_set1_epi16(1);
    const __m256i scale_shift = _mm256_set_epi64x(9, 3, 6, 0);
    // per index: its qh byte, the low nibble (x256) or the high nibble (x16) into bits 8..10
    const __m256i shift = _mm256_set1_epi32(0x00100100), high = _mm256_set1_epi16(0x700);
    const __m256i spread = _mm256_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1,
                                            4, -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7, -1);
    // byte 8l..8l+7 of the delta vector takes qh byte l/2; bit 3 (even l) or bit 7 (odd l) is its sign
    const __m256i dpick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m256i dsel = _mm256_setr_epi64x(0x0808080808080808LL, (long long) 0x8080808080808080ULL,
                                            0x0808080808080808LL, (long long) 0x8080808080808080ULL);
    for (int i = 0; i < nb; ++i) {
        __m256i sum1[R][T], sum2[R][T], scales[R];
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < T; ++t) { sum1[r][t] = sum2[r][t] = _mm256_setzero_si256(); }
            const block_iq1_m & x = ((const block_iq1_m *) (w + (size_t) r*row_bytes))[i];
            uint64_t raw;
            memcpy(&raw, x.scales, 8);
            const __m256i v = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) raw), scale_shift);
            scales[r] = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(v, seven), 1), one16);
        }
        for (int half = 0; half < 2; ++half) {
            alignas(32) uint16_t ix[R][16];
            for (int r = 0; r < R; ++r) {
                const block_iq1_m & x = ((const block_iq1_m *) (w + (size_t) r*row_bytes))[i];
                const __m256i h = _mm256_shuffle_epi8(
                    _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *) (x.qh + 8*half))), spread);
                const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (x.qs + 16*half)));
                _mm256_store_si256((__m256i *) ix[r],
                    _mm256_or_si256(lo, _mm256_and_si256(_mm256_mullo_epi16(h, shift), high)));
            }
            for (int c = 0; c < 4; ++c) {
                const int ib = 4*half + c;
                // 16-bit element of the scale vector for this slice (same element in both 128-bit lanes)
                const __m256i pick = _mm256_set1_epi16((short) (0x0100 + 0x0202*(ib/2 + 4*(ib & 1))));
                __m256i act[T];
                for (int t = 0; t < T; ++t) { act[t] = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 32*ib)); }
                for (int r = 0; r < R; ++r) {
                    const block_iq1_m & x = ((const block_iq1_m *) (w + (size_t) r*row_bytes))[i];
                    const slice s = make_slice(grid4(ix[r] + 4*c));
                    uint16_t two;
                    memcpy(&two, x.qh + 2*ib, 2);
                    const __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi16((short) two), dpick);
                    const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, dsel), dsel);
                    const __m256i delta = _mm256_or_si256(neg, one8);
                    const __m256i mul = _mm256_shuffle_epi8(scales[r], pick);
                    for (int t = 0; t < T; ++t) {
                        const __m256i extra = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(act[t], delta));
                        sum1[r][t] = _mm256_add_epi32(sum1[r][t], _mm256_madd_epi16(dot(s, act[t]), mul));
                        sum2[r][t] = _mm256_add_epi32(sum2[r][t], _mm256_madd_epi16(extra, mul));
                    }
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            const block_iq1_m & x = ((const block_iq1_m *) (w + (size_t) r*row_bytes))[i];
            uint16_t sc[4];
            memcpy(sc, x.scales, 8);
            const uint16_t half_d = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            const float wd = ggml_fp16_to_fp32(half_d);
            for (int t = 0; t < T; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * wd);
                acc1[r][t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum1[r][t]), acc1[r][t]);
                acc2[r][t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum2[r][t]), acc2[r][t]);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { o[t][r0 + r] = hsum(acc1[r][t]) + IQ1M_DELTA * hsum(acc2[r][t]); }
    }
}

template <bool M, int T>
void rows(const char * w, size_t row_bytes, int64_t n_rows, int nb, const block_q8_K * const * y, float * const * o) {
    constexpr int R = T <= 2 ? 2 : 1;
    int64_t r = 0;
    for (; r + R <= n_rows; r += R) {
        if constexpr (M) { tile_m<R, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, o, r); }
        else             { tile_s<R, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, o, r); }
    }
    for (; r < n_rows; ++r) {
        if constexpr (M) { tile_m<1, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, o, r); }
        else             { tile_s<1, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, o, r); }
    }
}

template <bool M>
void by_tokens(const char * w, size_t row_bytes, int64_t n_rows, int nb, int nt, const block_q8_K * const * y,
               float * const * o) {
    switch (nt) {
        case 2: rows<M, 2>(w, row_bytes, n_rows, nb, y, o); break;
        case 3: rows<M, 3>(w, row_bytes, n_rows, nb, y, o); break;
        case 4: rows<M, 4>(w, row_bytes, n_rows, nb, y, o); break;
        case 5: rows<M, 5>(w, row_bytes, n_rows, nb, y, o); break;
        case 6: rows<M, 6>(w, row_bytes, n_rows, nb, y, o); break;
        case 7: rows<M, 7>(w, row_bytes, n_rows, nb, y, o); break;
        default: rows<M, 8>(w, row_bytes, n_rows, nb, y, o); break;
    }
}

} // namespace
#endif

static bool iq1_mt_on() {
    const char * e = getenv("GGML_CPU_IQ1_MT");   // read per call so one process can A/B both paths
    if (!IQ1_MT || !e || strcmp(e, "1") != 0) {
        return false;
    }
    static const bool logged = [] {
        GGML_LOG_INFO("ggml-cpu: IQ1_S / IQ1_M multi-token row kernels engaged (GGML_CPU_IQ1_MT)\n");
        return true;
    }();
    (void) logged;
    return true;
}

bool ggml_cpu_mt_on(enum ggml_type type) {
    if (type == GGML_TYPE_MXFP4) {
        return ggml_cpu_mxfp4_mt_on();
    }
    return (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) && iq1_mt_on();
}

bool ggml_cpu_mt_rows(enum ggml_type type, const void * w, size_t row_bytes, int64_t n_rows, int n, int nt,
                      const void * const * vy, float * const * o) {
    if (type == GGML_TYPE_MXFP4) {
        return ggml_cpu_mxfp4_rows(w, row_bytes, n_rows, n, nt, vy, o);
    }
#if IQ1_MT
    if (nt < 1 || nt > 8 || (type != GGML_TYPE_IQ1_S && type != GGML_TYPE_IQ1_M)) {
        return false;
    }
    if (nt == 1) {   // one token: ggml's own kernel was faster on Zen 5 (fast bit deposit)
        for (int64_t r = 0; r < n_rows; ++r) {
            const char * wr = (const char *) w + (size_t) r*row_bytes;
            if (type == GGML_TYPE_IQ1_M) {
                ggml_vec_dot_iq1_m_q8_K(n, &o[0][r], 0, wr, 0, vy[0], 0, 1);
            } else {
                ggml_vec_dot_iq1_s_q8_K(n, &o[0][r], 0, wr, 0, vy[0], 0, 1);
            }
        }
        return true;
    }
    const block_q8_K * y[8];
    for (int t = 0; t < nt; ++t) { y[t] = (const block_q8_K *) vy[t]; }
    if (type == GGML_TYPE_IQ1_M) {
        by_tokens<true>((const char *) w, row_bytes, n_rows, n/QK_K, nt, y, o);
    } else {
        by_tokens<false>((const char *) w, row_bytes, n_rows, n/QK_K, nt, y, o);
    }
    return true;
#else
    (void) w; (void) row_bytes; (void) n_rows; (void) n; (void) nt; (void) vy; (void) o;
    return false;
#endif
}
