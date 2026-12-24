// IQ1_S / IQ1_M weight rows against 1..8 Q8_K activation rows (opt-in GGML_CPU_IQ1_MT=1), for the CPU backend's
// MUL_MAT_ID and the host expert pool; also the dispatcher for the other multi-token row kernel (mxfp4-mt.cpp).
// Grid indices come from a 16-bit multiply, shift and mask (no bit deposit); per token a slice costs one byte sign, one
// byte multiply-add and one 16-bit add, and the activation sums of the delta terms are prepared per token and reused by
// every row. The integer sums per float step and the float steps are those of ggml_vec_dot_iq1_{s,m}_q8_K, so every
// output is bit-identical to it (GCC / Clang / MSVC contract the two scalar IQ1_S steps as they do in ggml's kernel).
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP   // the IQ1 grid; both before the first include of ggml-common.h
#include "../ggml-common.h"
#include "ggml-cpu-impl.h"
#include "quants.h"
#include "../ggml-cuda/moe-iq-rows.h"   // the host pool's grouped IQ2_XXS rows, header only

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <cpuid.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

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

// grid entries of 4 consecutive groups of 8 weights; every grid value is -1, 0 or +1, so the entry is used directly as
// the sign (or zero) applied to the activation bytes, with the block scale as the unsigned operand of the multiply-add
inline __m256i grid4(const uint16_t * ix) {
    return _mm256_set_epi64x((long long) iq1s_grid[ix[3]], (long long) iq1s_grid[ix[2]],
                             (long long) iq1s_grid[ix[1]], (long long) iq1s_grid[ix[0]]);
}

inline int hsum32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
    return _mm_cvtsi128_si32(s);
}

// IQ1_S: rows r0..r0+R of weights against T tokens. A pair of weights adds at most 2*15*128 per slice and a block has
// 8 slices (30720), so the integer sums stay in 16 bits until the end of the 256-weight block.
template <int R, int T>
void tile_s(const char * w, size_t row_bytes, int nb, const block_q8_K * const * y, float * const * o, int64_t r0) {
    __m256 acc[R][T];
    float accum1[R][T];
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { acc[r][t] = _mm256_setzero_ps(); accum1[r][t] = 0.0f; }
    }
    // weight group l of a slice takes index bits 3l..3l+2 of qh into bits 8..10
    const __m256i shift = _mm256_set1_epi64x(0x0001000800400200LL), high = _mm256_set1_epi16(0x700);
    const __m256i spread = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
                                            4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i) {
        __m256i sum16[R][T];
        __m256i dsum[R];   // per pair of activation sums: the slice's signed scale
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < T; ++t) { sum16[r][t] = _mm256_setzero_si256(); }
            const block_iq1_s & x = ((const block_iq1_s *) (w + (size_t) r*row_bytes))[i];
            const __m128i qh = _mm_loadu_si128((const __m128i *) x.qh);
            const __m128i ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), _mm_set1_epi16(14)), _mm_set1_epi16(1));
            const __m128i sls = _mm_sign_epi16(ls, _mm_or_si128(qh, _mm_set1_epi16(1)));   // bit 15 = negative
            dsum[r] = _mm256_setr_m128i(_mm_unpacklo_epi16(sls, sls), _mm_unpackhi_epi16(sls, sls));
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
                for (int t = 0; t < T; ++t) { act[t] = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 32*ib)); }
                for (int r = 0; r < R; ++r) {
                    const block_iq1_s & x = ((const block_iq1_s *) (w + (size_t) r*row_bytes))[i];
                    const __m256i g = grid4(ix[r] + 4*c);
                    const __m256i ls = _mm256_set1_epi8((char) (2*((x.qh[ib] >> 12) & 7) + 1));
                    for (int t = 0; t < T; ++t) {
                        sum16[r][t] = _mm256_add_epi16(sum16[r][t], _mm256_maddubs_epi16(ls, _mm256_sign_epi8(act[t], g)));
                    }
                }
            }
        }
        __m256i bsums[T];
        for (int t = 0; t < T; ++t) { bsums[t] = _mm256_loadu_si256((const __m256i *) y[t][i].bsums); }
        for (int r = 0; r < R; ++r) {
            const float wd = ggml_fp16_to_fp32(((const block_iq1_s *) (w + (size_t) r*row_bytes))[i].d);
            for (int t = 0; t < T; ++t) {
                const float d = y[t][i].d * wd;
                const int sumi1 = hsum32(_mm256_madd_epi16(bsums[t], dsum[r]));
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_madd_epi16(sum16[r][t], ones16)),
                                            acc[r][t]);
                accum1[r][t] += d * sumi1;   // same source form as ggml's kernel, so it contracts (or not) alike
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { o[t][r0 + r] = hsum(acc[r][t]) + IQ1S_DELTA * accum1[r][t]; }
    }
}

// IQ1_M activation preparation, once per token and block and reused by every row: for slice pair k (slices 2k, 2k+1) the
// sums of 4 activations, slice 2k in the low and 2k+1 in the high 16 bits of each lane, plain [0] and of the negated
// bytes [1] (kept apart so a -128 byte behaves as in the byte-wise kernel)
constexpr int PREP = 4*2*8;   // int32 per token and block

void prepare_m(const block_q8_K * y, int nb, int32_t * out) {
    const __m256i one8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1), low = _mm256_set1_epi32(0xffff);
    const __m256i minus = _mm256_set1_epi8(-1);
    for (int i = 0; i < nb; ++i) {
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i *) (y[i].qs + 64*k));
            const __m256i b = _mm256_loadu_si256((const __m256i *) (y[i].qs + 64*k + 32));
            for (int neg = 0; neg < 2; ++neg) {
                const __m256i sa = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, neg ? _mm256_sign_epi8(a, minus) : a), ones16);
                const __m256i sb = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, neg ? _mm256_sign_epi8(b, minus) : b), ones16);
                _mm256_storeu_si256((__m256i *) (out + i*PREP + (2*k + neg)*8),
                                    _mm256_or_si256(_mm256_and_si256(sa, low), _mm256_slli_epi32(sb, 16)));
            }
        }
    }
}

// IQ1_M: per 16 weights a 3-bit scale, per 8 weights a delta sign. Main term in 16 bits per block (bound as IQ1_S),
// delta term from the prepared sums, two slices per multiply-add.
template <int R, int T>
void tile_m(const char * w, size_t row_bytes, int nb, const block_q8_K * const * y, const int32_t * const * prep,
            float * const * o, int64_t r0) {
    __m256 acc1[R][T], acc2[R][T];
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { acc1[r][t] = acc2[r][t] = _mm256_setzero_ps(); }
    }
    const __m256i seven = _mm256_set1_epi16(7), ones16 = _mm256_set1_epi16(1);
    const __m256i scale_shift = _mm256_set_epi64x(9, 3, 6, 0);
    // per index: its qh byte, the low nibble (x256) or the high nibble (x16) into bits 8..10
    const __m256i shift = _mm256_set1_epi32(0x00100100), high = _mm256_set1_epi16(0x700);
    const __m256i spread = _mm256_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1,
                                            4, -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7, -1);
    // lane j of a pair: low half = slice 2k, high half = slice 2k+1; byte j/4 of the slice's two qh bytes, bit 3 for
    // groups j/2 even and bit 7 for odd
    const __m256i dpick = _mm256_setr_epi8(0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2,
                                           1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3);
    const __m256i dsel = _mm256_setr_epi32(0x08080808, 0x08080808, (int) 0x80808080u, (int) 0x80808080u,
                                           0x08080808, 0x08080808, (int) 0x80808080u, (int) 0x80808080u);
    for (int i = 0; i < nb; ++i) {
        __m256i sum16[R][T], sum2[R][T], scales[R];
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < T; ++t) { sum16[r][t] = sum2[r][t] = _mm256_setzero_si256(); }
            const block_iq1_m & x = ((const block_iq1_m *) (w + (size_t) r*row_bytes))[i];
            uint64_t raw;
            memcpy(&raw, x.scales, 8);
            const __m256i v = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) raw), scale_shift);
            scales[r] = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(v, seven), 1), ones16);
        }
        for (int k = 0; k < 4; ++k) {
            alignas(32) uint16_t ix[R][16];
            __m256i act[2][T];
            for (int t = 0; t < T; ++t) {
                act[0][t] = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 64*k));
                act[1][t] = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 64*k + 32));
            }
            for (int r = 0; r < R; ++r) {
                const block_iq1_m & x = ((const block_iq1_m *) (w + (size_t) r*row_bytes))[i];
                const __m256i h = _mm256_shuffle_epi8(
                    _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *) (x.qh + 4*k))), spread);
                // 4 qh bytes are used here (8 nibbles for the 2 x 4 groups of the pair)
                const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (x.qs + 8*k)));
                _mm256_store_si256((__m256i *) ix[r],
                    _mm256_or_si256(lo, _mm256_and_si256(_mm256_mullo_epi16(h, shift), high)));
                for (int c = 0; c < 2; ++c) {
                    const __m256i g = grid4(ix[r] + 4*c);
                    // scale element k + 4c of each 128-bit lane (lower / upper 16 weights of the slice)
                    const __m256i sc = _mm256_shuffle_epi8(scales[r], _mm256_set1_epi8((char) (2*(k + 4*c))));
                    for (int t = 0; t < T; ++t) {
                        sum16[r][t] = _mm256_add_epi16(sum16[r][t], _mm256_maddubs_epi16(sc, _mm256_sign_epi8(act[c][t], g)));
                    }
                }
                int32_t signs;
                memcpy(&signs, x.qh + 4*k, 4);
                const __m256i neg = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(signs), dpick), dsel), dsel);
                const __m256i mul = _mm256_shuffle_epi8(scales[r],
                    _mm256_set1_epi32((int) (((0x0100u + 0x0202u*(unsigned) (k + 4)) << 16) | (0x0100u + 0x0202u*(unsigned) k))));
                for (int t = 0; t < T; ++t) {
                    const int32_t * p = prep[t] + i*PREP + 2*k*8;
                    const __m256i sums = _mm256_blendv_epi8(_mm256_loadu_si256((const __m256i *) p),
                                                            _mm256_loadu_si256((const __m256i *) (p + 8)), neg);
                    sum2[r][t] = _mm256_add_epi32(sum2[r][t], _mm256_madd_epi16(sums, mul));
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
                acc1[r][t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(sum16[r][t], ones16)), acc1[r][t]);
                acc2[r][t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum2[r][t]), acc2[r][t]);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { o[t][r0 + r] = hsum(acc1[r][t]) + IQ1M_DELTA * hsum(acc2[r][t]); }
    }
}

// rows [a, b) against T <= 4 tokens, one row per tile (two interleaved rows were slower with experts in DRAM, Zen 5)
template <bool M, int T>
void rows(const char * w, size_t row_bytes, int64_t a, int64_t b, int nb, const block_q8_K * const * y,
          const int32_t * const * prep, float * const * o) {
    for (int64_t r = a; r < b; ++r) {
        if constexpr (M) { tile_m<1, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, prep, o, r); }
        else             { tile_s<1, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, o, r); }
    }
}

// more than 4 tokens go in groups of 4 over row tiles small enough to stay in L2
template <bool M>
void by_tokens(const char * w, size_t row_bytes, int64_t n_rows, int nb, int nt, const block_q8_K * const * y,
               const int32_t * const * prep, float * const * o) {
    for (int64_t a = 0; a < n_rows; a += 64) {
        const int64_t b = a + 64 < n_rows ? a + 64 : n_rows;
        for (int t = 0; t < nt; t += 4) {
            switch (nt - t < 4 ? nt - t : 4) {
                case 1:  rows<M, 1>(w, row_bytes, a, b, nb, y + t, prep + t, o + t); break;
                case 2:  rows<M, 2>(w, row_bytes, a, b, nb, y + t, prep + t, o + t); break;
                case 3:  rows<M, 3>(w, row_bytes, a, b, nb, y + t, prep + t, o + t); break;
                default: rows<M, 4>(w, row_bytes, a, b, nb, y + t, prep + t, o + t); break;
            }
        }
    }
}

} // namespace
#endif

// One token: on Zen 5 ggml's one-row kernel was 1.2-1.3x faster than the kernel here (cold weights), so it is kept
// except on AMD before Zen 3, where the bit deposit it uses is microcoded and very slow (not measured here).
static bool slow_bit_deposit() {
#if defined(_MSC_VER) && defined(_M_X64)
    int r[4];
    __cpuid(r, 0);
    const bool amd = r[1] == 0x68747541;   // "Auth"
    __cpuid(r, 1);
#elif defined(__x86_64__)
    unsigned r[4];
    __cpuid(0, r[0], r[1], r[2], r[3]);
    const bool amd = r[1] == 0x68747541;   // "Auth"
    __cpuid(1, r[0], r[1], r[2], r[3]);
#else
    const bool amd = false;
    const int r[4] = { 0, 0, 0, 0 };
#endif
    const unsigned fam = (((unsigned) r[0] >> 8) & 15) + (((unsigned) r[0] >> 20) & 255);
    return amd && fam < 0x19;
}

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

// IQ2_XXS on the CPU backend (opt-in GGML_CPU_IQ2_MT=1): the pool's row kernel, bit-identical to ggml's one-row dot
static bool iq2_mt_on() {
#if defined(MOE_IQ_ROWS)
    const char * e = getenv("GGML_CPU_IQ2_MT");   // read per call so one process can A/B both paths
    if (!e || strcmp(e, "1") != 0) {
        return false;
    }
    static const bool logged = [] {
        GGML_LOG_INFO("ggml-cpu: IQ2_XXS multi-token row kernel engaged (GGML_CPU_IQ2_MT)\n");
        return true;
    }();
    (void) logged;
    return true;
#else
    return false;
#endif
}

bool ggml_cpu_mt_on(enum ggml_type type) {
    if (type == GGML_TYPE_IQ2_XXS) {
        return iq2_mt_on();
    }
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
#if defined(MOE_IQ_ROWS)
    if (type == GGML_TYPE_IQ2_XXS) {
        if (nt < 1 || nt > 8) {
            return false;
        }
        if (nt == 1) {   // nothing to share
            for (int64_t r = 0; r < n_rows; ++r) {
                ggml_vec_dot_iq2_xxs_q8_K(n, &o[0][r], 0, (const char *) w + (size_t) r*row_bytes, 0, vy[0], 0, 1);
            }
            return true;
        }
        // groups of 4 (8 tokens exceed the registers), over row tiles that stay in L2
        for (int64_t a = 0; a < n_rows; a += 64) {
            const int64_t b = a + 64 < n_rows ? a + 64 : n_rows;
            for (int t = 0; t < nt; t += 4) {
                const int m = nt - t < 4 ? nt - t : 4;
                float * out[4];
                for (int j = 0; j < m; ++j) { out[j] = o[t + j] + a; }
                moe_iq::get(type, m)((const char *) w, row_bytes, a, b, n/QK_K, (const block_q8_K * const *) vy + t, out, 0);
            }
        }
        return true;
    }
#endif
#if IQ1_MT
    if (nt < 1 || nt > 8 || (type != GGML_TYPE_IQ1_S && type != GGML_TYPE_IQ1_M)) {
        return false;
    }
    static const bool own_one_token = slow_bit_deposit();
    if (nt == 1 && !own_one_token) {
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
    const int nb = n/QK_K;
    const int32_t * prep[8] = {};
    if (type == GGML_TYPE_IQ1_M) {
        static thread_local std::vector<int32_t> buf;
        buf.resize((size_t) nt*nb*PREP);
        for (int t = 0; t < nt; ++t) {
            prepare_m(y[t], nb, buf.data() + (size_t) t*nb*PREP);
            prep[t] = buf.data() + (size_t) t*nb*PREP;
        }
        by_tokens<true>((const char *) w, row_bytes, n_rows, nb, nt, y, prep, o);
    } else {
        by_tokens<false>((const char *) w, row_bytes, n_rows, nb, nt, y, prep, o);
    }
    return true;
#else
    (void) w; (void) row_bytes; (void) n_rows; (void) n; (void) nt; (void) vy; (void) o;
    return false;
#endif
}
