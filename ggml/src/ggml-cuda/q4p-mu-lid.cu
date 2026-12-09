#include "q4p-mu-lid.cuh"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool q4p_mu_lid_eq_ci(const char * a, const char * b) {
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char) *a) != tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

int ggml_cuda_q4p_mu_lid_fast_mode() {
    static const int mode = []() -> int {
        const char * e = getenv("GGML_CUDA_Q4P_MU_LID_FAST");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        if (q4p_mu_lid_eq_ci(e, "0") || q4p_mu_lid_eq_ci(e, "off") ||
            q4p_mu_lid_eq_ci(e, "false") || q4p_mu_lid_eq_ci(e, "no")) {
            return 0;
        }
        if (q4p_mu_lid_eq_ci(e, "2")) {
            return 2;
        }
        if (q4p_mu_lid_eq_ci(e, "1") || q4p_mu_lid_eq_ci(e, "on") ||
            q4p_mu_lid_eq_ci(e, "true") || q4p_mu_lid_eq_ci(e, "yes")) {
            return 1;
        }
        GGML_LOG_WARN("[Q4P_MU_LID_FAST] unrecognized GGML_CUDA_Q4P_MU_LID_FAST='%s'; staying off\n", e);
        return 0;
    }();
    return mode;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Coalesced streaming F16 multi-user lightning indexer (N_EMBD=128, N_HEAD=4, mrange I32 [lo, hi)).
// Each warp loads 8 K rows once into registers via 256-byte coalesced __ldcs transactions,
// then scores all live tokens in the CTA's T_TILE=16 slice (staged in Q_CHUNK=4 chunks to stay
// under 9 KB SMEM and keep 4 CTAs/SM occupancy). Uses the same warp reduce-scatter dot-product
// order as lightning_indexer_kernel_rows_f16_t4 (rounding-only difference vs sequential e=0..127).
static __global__ void __launch_bounds__(256, 4) q4p_mu_lightning_indexer_fast_f16_kernel(
        const float * __restrict__   Q,
        const char * __restrict__    K,
        const int32_t * __restrict__ K_rows,
        const float * __restrict__   W,
        const int32_t * __restrict__ M,
        float * __restrict__         dst,
        const int64_t                n_batch,
        const int64_t                n_kv,
        const size_t                 nb1,
        const size_t                 nbq1,
        const size_t                 nbq2,
        const size_t                 nbk2,
        const size_t                 nbw1,
        const size_t                 nbm1) {
    constexpr int N_EMBD  = 128;
    constexpr int N_HEAD  = 4;
    constexpr int KPW     = 8;
    constexpr int K_TILE  = KPW * 8; // 64 keys per block
    constexpr int T_TILE  = 16;
    constexpr int Q_CHUNK = 4;

    const int     lane           = threadIdx.x;
    const int     warp           = threadIdx.y;
    const int     tid            = warp * 32 + lane;
    const int64_t start_kv_block = (int64_t) blockIdx.x * K_TILE;
    const int64_t start_kv_warp  = start_kv_block + warp * KPW;
    const int64_t start_batch    = (int64_t) blockIdx.y * T_TILE;
    const int     t_count        = (int) min((int64_t) T_TILE, n_batch - start_batch);

    __shared__ int32_t s_lo[T_TILE];
    __shared__ int32_t s_hi[T_TILE];
    __shared__ int32_t s_live_t[T_TILE];
    __shared__ int32_t s_dead_t[T_TILE];
    __shared__ int32_t s_n_live;
    __shared__ int32_t s_n_dead;
    __shared__ int32_t s_rows[K_TILE];
    __shared__ float   w_s[T_TILE][N_HEAD];
    __shared__ float4  q_s[Q_CHUNK][N_HEAD][N_EMBD / 4]; // 8,192 B

    if (warp == 0) {
        bool live_t = false;
        bool dead_t = false;
        if (lane < t_count) {
            const int32_t * mr = (const int32_t *) ((const char *) M + (start_batch + lane) * nbm1);
            const int32_t   lo = mr[0];
            const int32_t   hi = mr[1];
            s_lo[lane] = lo;
            s_hi[lane] = hi;
            live_t = (lo < hi) && ((int64_t) hi > start_kv_block) && ((int64_t) lo < start_kv_block + K_TILE);
            dead_t = !live_t;
        }
        const uint32_t live_mask = __ballot_sync(0xffffffffu, live_t);
        const uint32_t dead_mask = __ballot_sync(0xffffffffu, dead_t);
        if (lane == 0) {
            int nl = 0;
            int nd = 0;
            for (int lt = 0; lt < t_count; ++lt) {
                if ((live_mask >> lt) & 1u) {
                    s_live_t[nl++] = lt;
                } else if ((dead_mask >> lt) & 1u) {
                    s_dead_t[nd++] = lt;
                }
            }
            s_n_live = nl;
            s_n_dead = nd;
        }
    }
    if (tid < t_count * N_HEAD) {
        const int lt = tid >> 2;
        const int h  = tid & 3;
        w_s[lt][h] = ((const float *) ((const char *) W + (start_batch + lt) * nbw1))[h];
    }
    if (K_rows != nullptr && tid < K_TILE) {
        const int64_t i_kv = start_kv_block + tid;
        s_rows[tid] = i_kv < n_kv ? __ldg(K_rows + i_kv) : -1;
    }
    __syncthreads();

    const int     tx     = tid & 63;
    const int     ty     = tid >> 6;
    const int64_t my_kv  = start_kv_block + tx;
    const int     n_dead = s_n_dead;
    if (my_kv < n_kv) {
        for (int di = ty; di < n_dead; di += 4) {
            const int64_t t = start_batch + s_dead_t[di];
            ((float *) ((char *) dst + t * nb1))[my_kv] = -INFINITY;
        }
    }

    const int n_live = s_n_live;
    if (n_live == 0) {
        return;
    }

    // Stage the first chunk of live Q rows alongside the coalesced streaming K loads.
    const int nc0 = min(Q_CHUNK, n_live);
    for (int i = tid; i < nc0 * N_HEAD * (N_EMBD / 4); i += 256) {
        const int     c  = i >> 7;
        const int     h  = (i >> 5) & 3;
        const int     e  = i & 31;
        const int64_t t  = start_batch + s_live_t[c];
        q_s[c][h][e] = *(const float4 *) ((const char *) Q + t * nbq2 + h * nbq1 + (size_t) e * sizeof(float4));
    }

    uint2 k_u2[KPW];
#pragma unroll
    for (int k = 0; k < KPW; ++k) {
        const int64_t i_kv = start_kv_warp + k;
        if (i_kv < n_kv) {
            const int64_t i_row = K_rows != nullptr ? (int64_t) s_rows[warp * KPW + k] : i_kv;
            if (i_row >= 0) {
                const uint2 * k_ptr = (const uint2 *) (K + i_row * nbk2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                k_u2[k] = __ldcs(k_ptr + lane);
#else
                k_u2[k] = k_ptr[lane];
#endif
            } else {
                k_u2[k] = make_uint2(0u, 0u);
            }
        } else {
            k_u2[k] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const bool    b4       = (lane & 16) != 0;
    const bool    b3       = (lane & 8)  != 0;
    const bool    b2       = (lane & 4)  != 0;
    const int64_t i_kv_out = start_kv_warp + (lane >> 2);
    const bool    is_owner = ((lane & 3) == 0) && (i_kv_out < n_kv);

    for (int li0 = 0; li0 < n_live; li0 += Q_CHUNK) {
        const int nc = min(Q_CHUNK, n_live - li0);
        if (li0 > 0) {
            __syncthreads();
            for (int i = tid; i < nc * N_HEAD * (N_EMBD / 4); i += 256) {
                const int     c = i >> 7;
                const int     h = (i >> 5) & 3;
                const int     e = i & 31;
                const int64_t t = start_batch + s_live_t[li0 + c];
                q_s[c][h][e] = *(const float4 *) ((const char *) Q + t * nbq2 + h * nbq1 + (size_t) e * sizeof(float4));
            }
            __syncthreads();
        }

        for (int c = 0; c < nc; ++c) {
            const int     lt = s_live_t[li0 + c];
            const int64_t t  = start_batch + lt;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
                const float4 q = q_s[c][h][lane];
                float v[KPW];
#pragma unroll
                for (int k = 0; k < KPW; ++k) {
                    half2 h0, h1;
                    memcpy(&h0, &k_u2[k].x, sizeof(h0));
                    memcpy(&h1, &k_u2[k].y, sizeof(h1));
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    float acc = 0.0f;
                    acc = fmaf(q.x, f0.x, acc);
                    acc = fmaf(q.y, f0.y, acc);
                    acc = fmaf(q.z, f1.x, acc);
                    acc = fmaf(q.w, f1.y, acc);
                    v[k] = acc;
                }
                float a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float recv = __shfl_xor_sync(0xffffffffu, b4 ? v[j] : v[j + 4], 16);
                    a[j] = (b4 ? v[j + 4] : v[j]) + recv;
                }
                float b[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float recv = __shfl_xor_sync(0xffffffffu, b3 ? a[j] : a[j + 2], 8);
                    b[j] = (b3 ? a[j + 2] : a[j]) + recv;
                }
                float d = (b2 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, b2 ? b[0] : b[1], 4);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                score += fmaxf(d, 0.0f) * w_s[lt][h];
            }
            if (is_owner) {
                const bool in_range = (i_kv_out >= (int64_t) s_lo[lt]) && (i_kv_out < (int64_t) s_hi[lt]);
                ((float *) ((char *) dst + t * nb1))[i_kv_out] = in_range ? (score + 0.0f) : -INFINITY;
            }
        }
    }
}

static __global__ void q4p_mu_lid_fast_check_kernel(
        const float * __restrict__ ref_out,
        const char * __restrict__  act_out,
        const int64_t              n_batch,
        const int64_t              n_kv,
        const size_t               act_nb1) {
    const int64_t total = n_batch * n_kv;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t kv = idx % n_kv;
    const int64_t t  = idx / n_kv;
    const float   a  = ref_out[idx];
    const float   b  = ((const float *) (act_out + t * act_nb1))[kv];
    const bool    bad_inf = (isinf(a) != isinf(b)) || (isinf(a) && (signbit(a) != signbit(b)));
    const bool    bad_nan = isnan(a) != isnan(b);
    const bool    bad_val = !isinf(a) && !isnan(a) && fabsf(a - b) > 1e-4f * (1.0f + fabsf(a));
    if (bad_inf || bad_nan || bad_val) {
        printf("Q4P_MU_LID_FAST check mismatch: t=%lld kv=%lld ref=%g(%08x) act=%g(%08x)\n",
            (long long) t, (long long) kv, a, __float_as_uint(a), b, __float_as_uint(b));
        __trap();
    }
}

bool ggml_cuda_q4p_mu_lid_fast_f16_launch(
        const float *   Q,
        const char *    K,
        const int32_t * K_rows,
        const float *   W,
        const int32_t * M,
        float *         dst,
        int64_t         n_batch,
        int64_t         n_kv,
        size_t          nb1,
        size_t          nbq1,
        size_t          nbq2,
        size_t          nbk2,
        size_t          nbw1,
        size_t          nbm1,
        cudaStream_t    stream) {
    if ((((uintptr_t) Q) & 15u) != 0 || (nbq1 & 15u) != 0 || (nbq2 & 15u) != 0 ||
        (((uintptr_t) K) & 7u) != 0 || (nbk2 & 7u) != 0 ||
        (((uintptr_t) dst) & 3u) != 0 || (nb1 & 3u) != 0 ||
        (((uintptr_t) W) & 3u) != 0 || (nbw1 & 3u) != 0 ||
        (((uintptr_t) M) & 3u) != 0 || (nbm1 & 3u) != 0) {
        return false;
    }
    const dim3 grid((unsigned) ((n_kv + 63) / 64), (unsigned) ((n_batch + 15) / 16), 1);
    const dim3 block(32, 8, 1);
    q4p_mu_lightning_indexer_fast_f16_kernel<<<grid, block, 0, stream>>>(
        Q, K, K_rows, W, M, dst, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_q4p_mu_lid_fast_check(
        const float * ref_out,
        const char *  act_out,
        int64_t       n_batch,
        int64_t       n_kv,
        size_t        act_nb1,
        cudaStream_t  stream) {
    const int64_t total = n_batch * n_kv;
    if (total <= 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    q4p_mu_lid_fast_check_kernel<<<blocks, 256, 0, stream>>>(ref_out, act_out, n_batch, n_kv, act_nb1);
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_q4p_mu_lid_fast_f16_launch(
        const float *, const char *, const int32_t *, const float *, const int32_t *,
        float *, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t) {
    return false;
}

void ggml_cuda_q4p_mu_lid_fast_check(
        const float *, const char *, int64_t, int64_t, size_t, cudaStream_t) {
}

#endif
