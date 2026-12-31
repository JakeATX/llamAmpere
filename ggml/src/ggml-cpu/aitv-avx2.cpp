// MUL_MAT / MUL_MAT_ID with AIT4V / AIT5V weights in host memory. The reference path decodes a 16-row slab to f32 one
// weight at a time, rotates it back to the original basis and takes f32 dot products. Here each activation row is rotated
// once into the weights' basis, 32 weights are decoded per vector step, and every weight row is decoded once and serves
// all activation rows of the op. Threads take slabs from a shared counter.
#include "aitv-avx2.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include "../ggml-ai4.h"
#include "ggml-ait5v.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define AITV_AVX2 1
#include <immintrin.h>
#else
#define AITV_AVX2 0
#endif

bool ggml_cpu_aitv_avx2_use(const ggml_tensor * dst) {
#if AITV_AVX2
    // read per op (not cached) so a process can A/B both paths
    const char * env = getenv("GGML_CPU_AITV_AVX2");
    if (env && strcmp(env, "0") == 0) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (!w || !x || !ggml_is_aitv(w->type) || dst->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w->ne[0];
    if (K <= 0 || K % AIT5V_BLOCK_K != 0 || w->ne[1] % AIT5V_SLAB_ROWS != 0 || x->ne[0] != K || w->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || dst->ne[0] != w->ne[1]) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT) {
        return w->ne[2] == 1;
    }
    const ggml_tensor * ids = dst->src[2];
    return dst->op == GGML_OP_MUL_MAT_ID && ids && ids->type == GGML_TYPE_I32 && x->ne[3] == 1 &&
           x->ne[2] == ids->ne[1] && (x->ne[1] == 1 || x->ne[1] == ids->ne[0]);
#else
    GGML_UNUSED(dst);
    return false;
#endif
}

// the reference path's per-thread [16][K] scratch (kept, so a short plan still falls back cleanly; its first K floats hold
// one decoded weight row here), then the rotated activations, one K row per src1 row
size_t ggml_cpu_aitv_avx2_work_size(const ggml_tensor * dst, int nth) {
    const int64_t K = dst->src[0]->ne[0];
    return ((size_t) nth*16 + (size_t) ggml_nrows(dst->src[1]))*(size_t) K*sizeof(float);
}

#if AITV_AVX2

namespace {

constexpr int AITV_GATHER = 32; // activation rows handed to one slab pass

// one block of one row (512 weights in the rotated basis) to f32
template <int F_BITS>
inline void aitv_row_block(const uint8_t * coarse, const uint32_t * fine, float d, float * out) {
    // the circular 128-byte symbol stream with its last 3 bytes in front, so 16-byte loads need no wrap
    uint8_t ring[3 + 128 + 13] = { 0 };
    memcpy(ring, coarse + 125, 3);
    memcpy(ring + 3, coarse, 128);

    // state(s) = sym[s-3] << 24 | sym[s-2] << 16 | sym[s-1] << 8 | sym[s], 8 steps from one load
    const __m256i shuf = _mm256_setr_epi8(
            3, 2, 1, 0,  4, 3, 2, 1,  5, 4, 3, 2,  6, 5, 4, 3,
            7, 6, 5, 4,  8, 7, 6, 5,  9, 8, 7, 6, 10, 9, 8, 7);
    const __m256i k0   = _mm256_setr_epi32((int) AIT5V_K0_0, (int) AIT5V_K0_1, (int) AIT5V_K0_2, (int) AIT5V_K0_3,
                                           (int) AIT5V_K0_0, (int) AIT5V_K0_1, (int) AIT5V_K0_2, (int) AIT5V_K0_3);
    const __m256i k1   = _mm256_setr_epi32((int) AIT5V_K1_0, (int) AIT5V_K1_1, (int) AIT5V_K1_2, (int) AIT5V_K1_3,
                                           (int) AIT5V_K1_0, (int) AIT5V_K1_1, (int) AIT5V_K1_2, (int) AIT5V_K1_3);
    const __m256i nib  = _mm256_set1_epi8(0x0F);
    const __m256i m03  = _mm256_set1_epi32(0x03030303);
    const __m256i m01  = _mm256_set1_epi32(0x01010101);
    const __m256i sh2  = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i sh1  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256  cen  = _mm256_set1_ps(F_BITS == 3 ? AIT5V_CENTRE : AIT4V_CENTRE);
    const __m256  dv   = _mm256_set1_ps(d);

    // sum of the two nibbles of every byte
    auto nibsum = [&](__m256i v) {
        return _mm256_add_epi8(_mm256_and_si256(v, nib), _mm256_and_si256(_mm256_srli_epi16(v, 4), nib));
    };

    for (int g = 0; g < AIT5V_GROUPS_PER_BLOCK; ++g) {
        const __m256i sym = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (ring + 8*g)));
        const __m256i st  = _mm256_shuffle_epi8(sym, shuf);
        const __m256i c   = _mm256_add_epi8(nibsum(_mm256_mullo_epi32(st, k0)), nibsum(_mm256_mullo_epi32(st, k1)));

        const uint32_t * fw = fine + (size_t) g*F_BITS;
        const __m256i lo_w = _mm256_setr_m128i(_mm_set1_epi32((int) fw[0]), _mm_set1_epi32((int) fw[1]));
        const __m256i lo2  = _mm256_and_si256(_mm256_srlv_epi32(lo_w, sh2), m03);
        __m256i f;
        if (F_BITS == 3) {
            const __m256i hi1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) fw[2]), sh1), m01);
            f = _mm256_or_si256(_mm256_slli_epi32(lo2, 3), _mm256_slli_epi32(hi1, 5));
        } else {
            f = _mm256_slli_epi32(lo2, 4);
        }
        // q = 3 c + delta f, no carry between bytes
        const __m256i q = _mm256_add_epi8(_mm256_add_epi8(c, _mm256_add_epi8(c, c)), f);

        const __m128i qlo = _mm256_castsi256_si128(q);
        const __m128i qhi = _mm256_extracti128_si256(q, 1);
        const __m128i part[4] = { qlo, _mm_srli_si128(qlo, 8), qhi, _mm_srli_si128(qhi, 8) };
        for (int i = 0; i < 4; ++i) {
            const __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(part[i]));
            _mm256_storeu_ps(out + 32*g + 8*i, _mm256_mul_ps(dv, _mm256_sub_ps(v, cen)));
        }
    }
}

inline float aitv_hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// NT dot products of the weight row w with NT activation rows, K % 32 == 0
template <int NT>
inline void aitv_dot(int64_t K, const float * w, const float * const * xs, float * const * os, int r) {
    constexpr int NV = NT == 1 ? 4 : NT == 2 ? 3 : 2; // vectors per row and iteration
    __m256 acc[NT][NV];
    for (int t = 0; t < NT; ++t) {
        for (int v = 0; v < NV; ++v) {
            acc[t][v] = _mm256_setzero_ps();
        }
    }
    int64_t k = 0;
    for (; k + 8*NV <= K; k += 8*NV) {
        for (int v = 0; v < NV; ++v) {
            const __m256 wv = _mm256_loadu_ps(w + k + 8*v);
            for (int t = 0; t < NT; ++t) {
                acc[t][v] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t] + k + 8*v), acc[t][v]);
            }
        }
    }
    for (; k < K; k += 8) {
        const __m256 wv = _mm256_loadu_ps(w + k);
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t] + k), acc[t][0]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        for (int v = 1; v < NV; ++v) {
            acc[t][0] = _mm256_add_ps(acc[t][0], acc[t][v]);
        }
        os[t][r] = aitv_hsum(acc[t][0]);
    }
}

// rows [16 g, 16 g + 16) of the expert at w against nt rotated activation rows: os[t][0..15]
template <int F_BITS>
void aitv_slab(const uint8_t * w, int64_t K, int64_t g, int nt, const float * const * xs, float * const * os, float * row) {
    constexpr size_t fine_row_bytes = 4*(F_BITS == 3 ? AIT5V_FINE_ROW_WORDS : AIT4V_FINE_ROW_WORDS);
    constexpr size_t block_bytes    = F_BITS == 3 ? AIT5V_BLOCK_BYTES : AIT4V_BLOCK_BYTES;
    const int64_t n_blk = K/AIT5V_BLOCK_K;
    const uint8_t * slab = w + (size_t) g*(size_t) n_blk*block_bytes;
    for (int r = 0; r < AIT5V_SLAB_ROWS; ++r) {
        for (int64_t b = 0; b < n_blk; ++b) {
            const uint8_t * blk = slab + (size_t) b*block_bytes;
            uint16_t h;
            memcpy(&h, blk + 2*r, sizeof(h));
            const uint8_t * coarse = blk + AIT5V_SCALE_BYTES + (size_t) r*AIT5V_COARSE_ROW_WORDS*4;
            const uint32_t * fine = (const uint32_t *) (blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES + (size_t) r*fine_row_bytes);
            aitv_row_block<F_BITS>(coarse, fine, GGML_FP16_TO_FP32(h), row + b*AIT5V_BLOCK_K);
        }
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            aitv_dot<4>(K, row, xs + t, os + t, r);
        }
        switch (nt - t) {
            case 3: aitv_dot<3>(K, row, xs + t, os + t, r); break;
            case 2: aitv_dot<2>(K, row, xs + t, os + t, r); break;
            case 1: aitv_dot<1>(K, row, xs + t, os + t, r); break;
            default: break;
        }
    }
}

void aitv_slab(ggml_type type, const uint8_t * w, int64_t K, int64_t g, int nt,
               const float * const * xs, float * const * os, float * row) {
    if (type == GGML_TYPE_AIT5V_U2_512) {
        aitv_slab<3>(w, K, g, nt, xs, os, row);
    } else {
        aitv_slab<2>(w, K, g, nt, xs, os, row);
    }
}

// every src1 row rotated into the weights' basis (H256 and the sign vector per 256 columns); also zeroes the slab counter
const float * aitv_rotate_all(const ggml_compute_params * params, const ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[1];
    const int64_t K = x->ne[0];
    float * rot = (float *) params->wdata + (size_t) params->nth*16*K;
    const int64_t n = ggml_nrows(x);
    if (params->ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, 0);
    }
    for (int64_t i = params->ith; i < n; i += params->nth) {
        const int64_t i1 = i % x->ne[1], i2 = (i / x->ne[1]) % x->ne[2], i3 = i / (x->ne[1]*x->ne[2]);
        const float * src = (const float *) ((const char *) x->data + i1*x->nb[1] + i2*x->nb[2] + i3*x->nb[3]);
        float * out = rot + i*K;
        for (int64_t b = 0; b < K; b += AI4_HB) {
            for (int j = 0; j < AI4_HB; ++j) {
                out[b + j] = src[b + j]*(ai4_sign_neg(j) ? -1.0f/16.0f : 1.0f/16.0f);
            }
            ai4_fwht256(out + b);
        }
    }
    ggml_barrier(params->threadpool);
    return rot;
}

void aitv_log_once(const ggml_tensor * dst) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("ggml-cpu: AITV AVX2 products engaged (op=%s type=%s, GGML_CPU_AITV_AVX2=0 turns it off)\n",
                      ggml_op_name(dst->op), ggml_type_name(dst->src[0]->type));
    }
}

bool aitv_ready(const ggml_compute_params * params, const ggml_tensor * dst) {
    // all threads see the same flag, tensors and wsize, so they all take the same path
    return !params->use_ref && ggml_cpu_aitv_avx2_use(dst) && params->wsize >= ggml_cpu_aitv_avx2_work_size(dst, params->nth);
}

} // namespace

#endif // AITV_AVX2

bool ggml_cpu_aitv_avx2_mul_mat(const ggml_compute_params * params, ggml_tensor * dst) {
#if AITV_AVX2
    if (!aitv_ready(params, dst)) {
        return false;
    }
    if (params->ith == 0) {
        aitv_log_once(dst);
    }
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const int64_t K = w->ne[0], ng = w->ne[1]/AIT5V_SLAB_ROWS, n = ggml_nrows(x);
    const float * rot = aitv_rotate_all(params, dst);
    float * row = (float *) params->wdata + (size_t) params->ith*16*K;
    for (int64_t g = ggml_threadpool_chunk_add(params->threadpool, 1); g < ng;
                 g = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        for (int64_t i0 = 0; i0 < n; i0 += AITV_GATHER) {
            const int nt = (int) (n - i0 < AITV_GATHER ? n - i0 : AITV_GATHER);
            const float * xs[AITV_GATHER];
            float * os[AITV_GATHER];
            for (int t = 0; t < nt; ++t) {
                const int64_t i = i0 + t;
                const int64_t i1 = i % x->ne[1], i2 = (i / x->ne[1]) % x->ne[2], i3 = i / (x->ne[1]*x->ne[2]);
                xs[t] = rot + i*K;
                os[t] = (float *) ((char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3]) + g*AIT5V_SLAB_ROWS;
            }
            aitv_slab(w->type, (const uint8_t *) w->data, K, g, nt, xs, os, row);
        }
    }
    return true;
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
#endif
}

// src0 [K, M, n_expert], src1 [K, ne11 (1 or n_used), n_tokens], ids [n_used, n_tokens], dst [M, n_used, n_tokens], as the
// reference: pairs with an id outside [0, n_expert) get zero rows; experts no pair selects are never read
bool ggml_cpu_aitv_avx2_mul_mat_id(const ggml_compute_params * params, ggml_tensor * dst) {
#if AITV_AVX2
    if (!aitv_ready(params, dst)) {
        return false;
    }
    if (params->ith == 0) {
        aitv_log_once(dst);
    }
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int64_t K = w->ne[0], ng = w->ne[1]/AIT5V_SLAB_ROWS, n_exp = w->ne[2];
    const int64_t n_ids = ids->ne[0], n_tok = ids->ne[1];
    auto id_of = [&](int64_t s, int64_t t) {
        return *(const int32_t *) ((const char *) ids->data + s*ids->nb[0] + t*ids->nb[1]);
    };
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_ids; ++s) {
            const int32_t e = id_of(s, t);
            if (e >= 0 && e < n_exp) {
                continue;
            }
            float * d = (float *) ((char *) dst->data + s*dst->nb[1] + t*dst->nb[2]);
            for (int64_t g = params->ith; g < ng; g += params->nth) {
                memset(d + g*AIT5V_SLAB_ROWS, 0, AIT5V_SLAB_ROWS*sizeof(float));
            }
        }
    }
    const float * rot = aitv_rotate_all(params, dst);
    float * row = (float *) params->wdata + (size_t) params->ith*16*K;
    // tasks are (used expert, slab), numbered the same way in every thread
    int64_t next = ggml_threadpool_chunk_add(params->threadpool, 1);
    int64_t base = 0;
    for (int64_t e = 0; e < n_exp; ++e) {
        bool used = false;
        for (int64_t t = 0; t < n_tok && !used; ++t) {
            for (int64_t s = 0; s < n_ids && !used; ++s) {
                used = id_of(s, t) == e;
            }
        }
        if (!used) {
            continue;
        }
        const uint8_t * we = (const uint8_t *) w->data + e*w->nb[2];
        for (; next < base + ng; next = ggml_threadpool_chunk_add(params->threadpool, 1)) {
            const int64_t g = next - base;
            const float * xs[AITV_GATHER];
            float * os[AITV_GATHER];
            int nt = 0;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < n_ids; ++s) {
                    if (id_of(s, t) != e) {
                        continue;
                    }
                    xs[nt] = rot + ((x->ne[1] == 1 ? 0 : s) + t*x->ne[1])*K;
                    os[nt] = (float *) ((char *) dst->data + s*dst->nb[1] + t*dst->nb[2]) + g*AIT5V_SLAB_ROWS;
                    if (++nt == AITV_GATHER) {
                        aitv_slab(w->type, we, K, g, nt, xs, os, row);
                        nt = 0;
                    }
                }
            }
            if (nt > 0) {
                aitv_slab(w->type, we, K, g, nt, xs, os, row);
            }
        }
        base += ng;
    }
    return true;
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
#endif
}
