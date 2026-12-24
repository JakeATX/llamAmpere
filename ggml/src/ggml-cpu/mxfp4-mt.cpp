// MXFP4 weight rows against several Q8_0 activation rows (opt-in GGML_CPU_MXFP4_MT=1), for the CPU backend's MUL_MAT_ID
// and the host expert pool. Each 32-weight block is expanded to int8 once and serves up to four tokens (one or two:
// two rows also share each activation load; more tokens go in groups of four); a single token keeps the one-row kernel. Block scales and the even / odd accumulator order are those
// of ggml_vec_dot_mxfp4_q8_0, so every output is bit-identical to it.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP   // the kvalues_fp4 table; both before the first include of ggml-common.h
#include "../ggml-common.h"
#include "ggml-cpu-impl.h"
#include "quants.h"
#include "../ggml-impl.h"

#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define MXFP4_MT 1
#include <immintrin.h>
#else
#define MXFP4_MT 0
#endif

#if MXFP4_MT
namespace {

constexpr int PF_BYTES = 512;     // software prefetch distance along a weight row
constexpr int MAX_BLOCKS = 512;   // 16384 activations; longer rows take the one-row kernel

inline float hsum(__m256 x) {   // same order as the one-row kernel's
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

// R weight rows (from w) x T tokens: o[t][r0 + r]
template <int R, int T>
void tile(const char * w, size_t row_bytes, int nb, const block_q8_0 * const * y, const float (*dy)[MAX_BLOCKS],
          float * const * o, int64_t r0) {
    const __m128i values = _mm_loadu_si128((const __m128i *) kvalues_fp4);
    const __m128i low = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[2][R][T];
    for (int h = 0; h < 2; ++h) {
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < T; ++t) { acc[h][r][t] = _mm256_setzero_ps(); }
        }
    }
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        for (int h = 0; h < 2; ++h) {
            __m256i act[T];
            for (int t = 0; t < T; ++t) { act[t] = _mm256_loadu_si256((const __m256i *) y[t][ib + h].qs); }
            for (int r = 0; r < R; ++r) {
                const block_mxfp4 & x = ((const block_mxfp4 *) (w + (size_t) r*row_bytes))[ib + h];
                if (h == 0) { _mm_prefetch((const char *) &x + PF_BYTES, _MM_HINT_T0); }
                const __m128i bits = _mm_loadu_si128((const __m128i *) x.qs);
                const __m256i q = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), low)),
                                                   _mm_shuffle_epi8(values, _mm_and_si128(bits, low)));
                const __m256i mag = _mm256_sign_epi8(q, q);
                const __m256 ex = _mm256_set1_ps(GGML_E8M0_TO_FP32_HALF(x.e));
                for (int t = 0; t < T; ++t) {
                    const __m256i p16 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(act[t], q));
                    const __m256 scale = _mm256_mul_ps(ex, _mm256_broadcast_ss(&dy[t][ib + h]));
                    acc[h][r][t] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones)), acc[h][r][t]);
                }
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        const block_mxfp4 * x = (const block_mxfp4 *) (w + (size_t) r*row_bytes);
        for (int t = 0; t < T; ++t) {
            float sumf = hsum(_mm256_add_ps(acc[0][r][t], acc[1][r][t]));
            if (ib < nb) {   // odd block count: the one-row kernel's scalar tail, in its source form
                int sumi1 = 0, sumi2 = 0;
                for (int j = 0; j < QK_MXFP4/2; ++j) {
                    sumi1 += y[t][ib].qs[j] * kvalues_fp4[x[ib].qs[j] & 0xf];
                    sumi2 += y[t][ib].qs[j + QK_MXFP4/2] * kvalues_fp4[x[ib].qs[j] >> 4];
                }
                const float d = dy[t][ib]*GGML_E8M0_TO_FP32_HALF(x[ib].e);
                sumf += d * (sumi1 + sumi2);
            }
            o[t][r0 + r] = sumf;
        }
    }
}

// rows [a, b) against T <= 4 tokens. Each (row, token) has two float accumulators, so two rows per tile only up to two
template <int T>
void rows(const char * w, size_t row_bytes, int64_t a, int64_t b, int nb, const block_q8_0 * const * y,
          const float (*dy)[MAX_BLOCKS], float * const * o) {
    constexpr int R = T <= 2 ? 2 : 1;
    int64_t r = a;
    for (; r + R <= b; r += R) { tile<R, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, dy, o, r); }
    for (; r < b; ++r) { tile<1, T>(w + (size_t) r*row_bytes, row_bytes, nb, y, dy, o, r); }
}

} // namespace
#endif

bool ggml_cpu_mxfp4_mt_on(void) {
    const char * e = getenv("GGML_CPU_MXFP4_MT");   // read per call so one process can A/B both paths
    if (!MXFP4_MT || !e || strcmp(e, "1") != 0) {
        return false;
    }
    static const bool logged = [] {
        GGML_LOG_INFO("ggml-cpu: MXFP4 multi-token row kernel engaged (GGML_CPU_MXFP4_MT)\n");
        return true;
    }();
    (void) logged;
    return true;
}

bool ggml_cpu_mxfp4_rows(const void * vw, size_t row_bytes, int64_t n_rows, int n, int nt, const void * const * vy,
                         float * const * o) {
#if MXFP4_MT
    const int nb = n / QK_MXFP4;
    if (nt < 1 || nt > 8 || nb > MAX_BLOCKS) {
        return false;
    }
    const char * w = (const char *) vw;
    if (nt == 1) {   // nothing to share: the one-row kernel is as fast or faster
        for (int64_t r = 0; r < n_rows; ++r) {
            ggml_vec_dot_mxfp4_q8_0(n, &o[0][r], 0, w + (size_t) r*row_bytes, 0, vy[0], 0, 1);
        }
        return true;
    }
    const block_q8_0 * y[8];
    float dy[8][MAX_BLOCKS];
    for (int t = 0; t < nt; ++t) {
        y[t] = (const block_q8_0 *) vy[t];
        for (int ib = 0; ib < nb; ++ib) { dy[t][ib] = ggml_fp16_to_fp32(y[t][ib].d); }
    }
    // more than 4 tokens go in groups of 4 over row tiles small enough to stay in L2
    for (int64_t a = 0; a < n_rows; a += 64) {
        const int64_t b = a + 64 < n_rows ? a + 64 : n_rows;
        for (int t = 0; t < nt; t += 4) {
            switch (nt - t < 4 ? nt - t : 4) {
                case 1:  rows<1>(w, row_bytes, a, b, nb, y + t, dy + t, o + t); break;
                case 2:  rows<2>(w, row_bytes, a, b, nb, y + t, dy + t, o + t); break;
                case 3:  rows<3>(w, row_bytes, a, b, nb, y + t, dy + t, o + t); break;
                default: rows<4>(w, row_bytes, a, b, nb, y + t, dy + t, o + t); break;
            }
        }
    }
    return true;
#else
    (void) vw; (void) row_bytes; (void) n_rows; (void) n; (void) nt; (void) vy; (void) o;
    return false;
#endif
}
