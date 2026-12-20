// Clean-room Ampere (sm_86) 64x64 cp.async split-FP16 Tensor-Core QSA block scorer
// and single-pass fused 11-bit histogram + in-SMEM radix-select Top-K.
// Kill switch: GGML_CUDA_QSA_PREFILL_TC=0 (default ON).
// Sub-knobs (for isolated benchmarking / diagnostics):
//   GGML_CUDA_QSA_PREFILL_TC=2      enables runtime bit-exact Top-K verification
//   GGML_CUDA_QSA_PREFILL_TC_LID=0  disables the 64x64 cp.async TC scorer only
//   GGML_CUDA_QSA_PREFILL_TC_TOPK=0 disables the fused 11-bit histogram Top-K only

#include "qsa-prefill-tc.cuh"
#include "top-k-ampere.cuh"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static bool qptc_env_is_off(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; e[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end != e && *end == '\0' && v == 0;
}

static int qptc_master_mode() {
    static const int mode = [] {
        const char * e = std::getenv("GGML_CUDA_QSA_PREFILL_TC");
        if (e == nullptr || e[0] == '\0') {
            return 1; // default ON
        }
        if (qptc_env_is_off(e)) {
            return 0;
        }
        return std::atoi(e) == 2 ? 2 : 1;
    }();
    return mode;
}

static bool qptc_lid_enabled() {
    static const bool on = [] {
        if (qptc_master_mode() == 0) {
            return false;
        }
        const char * e = std::getenv("GGML_CUDA_QSA_PREFILL_TC_LID");
        return !qptc_env_is_off(e);
    }();
    return on;
}

static bool qptc_topk_enabled() {
    static const bool on = [] {
        if (qptc_master_mode() == 0) {
            return false;
        }
        const char * e = std::getenv("GGML_CUDA_QSA_PREFILL_TC_TOPK");
        return !qptc_env_is_off(e);
    }();
    return on;
}

} // namespace

bool ggml_cuda_qsa_prefill_tc_enabled() {
    return qptc_master_mode() != 0;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_qsa_prefill_tc_indexer_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_qsa_prefill_tc_topk_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_qsa_prefill_tc_topk_try_ex(ggml_backend_cuda_context &, ggml_tensor *, bool) {
    return false;
}

#else // NVIDIA CUDA

namespace {

// =================================================================================================
// Part 1: 64x64 Double-Buffered cp.async Split-FP16 Tensor-Core QSA Block Scorer (n_embd=128, n_head=4)
// =================================================================================================

static __device__ __forceinline__ bool qptc_f16_overflow(const float v) {
    return !(fabsf(v) <= 65504.0f);
}

static __device__ __forceinline__ bool qptc_f16_overflow4(const float4 v) {
    return qptc_f16_overflow(v.x) || qptc_f16_overflow(v.y) ||
           qptc_f16_overflow(v.z) || qptc_f16_overflow(v.w);
}

static __device__ __forceinline__ float qptc_widen_f16(const float v) {
    return qptc_f16_overflow(v) ? v : __half2float(__float2half(v));
}

static __device__ __forceinline__ float qptc_mask_val(const half * m_row, const int64_t i_kv, const bool mrange) {
    if (mrange) {
        const int32_t * r = (const int32_t *) m_row;
        return (i_kv >= (int64_t) r[0] && i_kv < (int64_t) r[1]) ? 0.0f : -INFINITY;
    }
    return __half2float(m_row[i_kv]);
}

static __device__ __forceinline__ float qptc_add_mask(const float score, const float mask) {
    return mask == -INFINITY ? mask : score + mask;
}

static __device__ __forceinline__ void qptc_cp_async16(void * smem_ptr, const void * gmem_ptr, const bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (pred) {
        *(uint4 *) smem_ptr = *(const uint4 *) gmem_ptr;
    } else {
        *(uint4 *) smem_ptr = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

static __device__ __forceinline__ void qptc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void qptc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void qptc_mma_f16(
        float * c, const uint32_t * a, const uint32_t b0, const uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// Tile geometry:
//   T_TILE = 16 tokens -> M_TILE = 64 query rows (token-major, head-minor)
//   K_TILE = 64 keys
//   K_STEP = 16 elements along d = 128 (8 steps, 2-stage cp.async raw buffer -> 0 staging registers!)
//   4 warps (128 threads), 2x2 warp tiling -> each warp owns 32x32 (2x4 m16n8k16 tiles)
//   SMEM: ~25.5 KB/CTA -> 3 active CTAs/SM on sm_86, 0 register spills; split-FP16 Q (q_hi + q_lo, ~22-bit mantissa) with FP16-converted K.
template <bool K_IS_F16>
static __global__ void __launch_bounds__(128, 3) qsa_prefill_tc_indexer_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        const int64_t              n_batch,
        const int64_t              n_kv,
        const size_t               nb1,
        const size_t               nb3,
        const size_t               nbq1,
        const size_t               nbq2,
        const size_t               nbq3,
        const size_t               nbk2,
        const size_t               nbk3,
        const size_t               nbw1,
        const size_t               nbw3,
        const size_t               nbm1,
        const size_t               nbm3,
        const int64_t              nem3,
        const bool                 mrange) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int N_HEAD   = 4;
    constexpr int N_EMBD   = 128;
    constexpr int T_TILE   = 16;
    constexpr int M_TILE   = T_TILE * N_HEAD; // 64
    constexpr int K_TILE   = 64;
    constexpr int K_STEP   = 16;
    constexpr int HALF_LD  = K_STEP + 8;      // 24 halfs = 48 B -> zero bank conflicts for m16n8k16
    constexpr int GROUP_KV = 16;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int wr   = (warp & 1) * 32;
    const int wk   = (warp >> 1) * 32;

    const int     n_kv_tiles = (int) gridDim.x;
    const int     group_size = min(GROUP_KV, n_kv_tiles);
    const int64_t n_group    = (int64_t) group_size * (int64_t) gridDim.y;
    const int64_t lin        = (int64_t) blockIdx.x + (int64_t) blockIdx.y * (int64_t) gridDim.x;
    const int     group      = (int) (lin / n_group);
    const int64_t within     = lin % n_group;
    const int     g_kv       = min(group_size, n_kv_tiles - group * group_size);
    const int     kv_tile    = group * group_size + (int) (within % g_kv);
    const int     batch_tile = (int) (within / g_kv);

    const int64_t start_kv    = (int64_t) kv_tile * K_TILE;
    const int64_t start_batch = (int64_t) batch_tile * T_TILE;
    const int     stream      = (int) blockIdx.z;

    __shared__ __align__(16) float s_q_raw[2][M_TILE][K_STEP];
    __shared__ __align__(16) float s_k_raw[2][K_TILE][K_IS_F16 ? (K_STEP / 2) : K_STEP];
    __shared__ __align__(16) half  s_qhi[M_TILE][HALF_LD];
    __shared__ __align__(16) half  s_qlo[M_TILE][HALF_LD];
    __shared__ __align__(16) half  s_kh[K_TILE][HALF_LD];
    __shared__ float               s_w[T_TILE][N_HEAD];
    __shared__ int32_t             s_lo[T_TILE];
    __shared__ int32_t             s_hi[T_TILE];
    __shared__ int                 s_flags;

    const int t_count = (int) min((int64_t) T_TILE, n_batch - start_batch);

    bool all_full = false;
    if (mrange) {
        if (tid < T_TILE) {
            if (tid < t_count) {
                const int32_t * mr = (const int32_t *) ((const char *) M + (start_batch + tid) * nbm1 + (stream % nem3) * nbm3);
                s_lo[tid] = mr[0];
                s_hi[tid] = mr[1];
            } else {
                s_lo[tid] = 0;
                s_hi[tid] = 0;
            }
        }
        if (tid < T_TILE * N_HEAD) {
            const int lt = tid >> 2;
            const int h  = tid & 3;
            s_w[lt][h] = lt < t_count
                ? ((const float *) ((const char *) W + (start_batch + lt) * nbw1 + stream * nbw3))[h]
                : 0.0f;
        }
        __syncthreads();

        if (warp == 0) {
            const bool active = lane < t_count;
            const int64_t lo  = active ? (int64_t) s_lo[lane] : 0;
            const int64_t hi  = active ? (int64_t) s_hi[lane] : 0;
            const bool live_t = active && lo < hi && lo < start_kv + K_TILE && hi > start_kv;
            const bool full_t = !active || (lo <= start_kv && hi >= start_kv + K_TILE);
            const unsigned live_mask = __ballot_sync(0xffffffffu, live_t);
            const unsigned full_mask = __ballot_sync(0xffffffffu, full_t);
            if (lane == 0) {
                s_flags = (live_mask != 0u ? 1 : 0) | (full_mask == 0xffffffffu ? 2 : 0);
            }
        }
        __syncthreads();

        const int flags = s_flags;
        if ((flags & 1) == 0) {
            const int k_sub = tid & 15;
            const int t_sub = tid >> 4;
            const int64_t i_kv0 = start_kv + k_sub * 4;
            const float4 ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int pass = 0; pass < 2; ++pass) {
                const int lt = t_sub + pass * 8;
                if (lt >= t_count) {
                    continue;
                }
                float * dst_row = (float *) ((char *) dst + (start_batch + lt) * nb1 + stream * nb3);
                if (i_kv0 + 4 <= n_kv && ((((uintptr_t) (dst_row + i_kv0)) & 15u) == 0u)) {
                    *(float4 *) (dst_row + i_kv0) = ninf4;
                } else {
                    for (int j = 0; j < 4; ++j) {
                        if (i_kv0 + j < n_kv) {
                            dst_row[i_kv0 + j] = -INFINITY;
                        }
                    }
                }
            }
            return;
        }
        all_full = (flags & 2) != 0;
    } else {
        if (tid < T_TILE * N_HEAD) {
            const int lt = tid >> 2;
            const int h  = tid & 3;
            s_w[lt][h] = lt < t_count
                ? ((const float *) ((const char *) W + (start_batch + lt) * nbw1 + stream * nbw3))[h]
                : 0.0f;
        }
        __syncthreads();
    }

    auto issue_stage = [&](const int step) {
        const int st = step & 1;
        const int e0 = step * K_STEP;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = tid + 128 * it;
            const int r = i >> 2;
            const int e = (i & 3) << 2;
            const int lt = r >> 2;
            const int h  = r & 3;
            const bool ok = lt < t_count;
            const char * q_ptr = (const char *) Q + stream * nbq3 + (start_batch + (ok ? lt : 0)) * nbq2 +
                                 h * nbq1 + (size_t) (e0 + e) * sizeof(float);
            qptc_cp_async16(&s_q_raw[st][r][e], q_ptr, ok);
        }
        if constexpr (K_IS_F16) {
            const int r = tid >> 1;
            const int p = (tid & 1) * 4;
            const bool ok = (start_kv + r) < n_kv;
            const char * k_ptr = K + stream * nbk3 + (start_kv + (ok ? r : 0)) * nbk2 +
                                 (size_t) (e0 + (tid & 1) * 8) * sizeof(half);
            qptc_cp_async16(&s_k_raw[st][r][p], k_ptr, ok);
        } else {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i = tid + 128 * it;
                const int r = i >> 2;
                const int e = (i & 3) << 2;
                const bool ok = (start_kv + r) < n_kv;
                const char * k_ptr = K + stream * nbk3 + (start_kv + (ok ? r : 0)) * nbk2 +
                                     (size_t) (e0 + e) * sizeof(float);
                qptc_cp_async16(&s_k_raw[st][r][e], k_ptr, ok);
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[m][n][j] = 0.0f;
            }
        }
    }

    bool overflow = false;

    issue_stage(0);
    qptc_cp_async_commit();

#pragma unroll
    for (int step = 0; step < N_EMBD / K_STEP; ++step) {
        qptc_cp_async_wait<0>();
        __syncthreads();

        if (step + 1 < N_EMBD / K_STEP) {
            issue_stage(step + 1);
            qptc_cp_async_commit();
        }

        const int st = step & 1;

#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = tid + 128 * it;
            const int r = i >> 2;
            const int e = (i & 3) << 2;
            const float4 qv = *(const float4 *) &s_q_raw[st][r][e];
            overflow |= qptc_f16_overflow4(qv);
            const half2  h01 = __float22half2_rn(make_float2(qv.x, qv.y));
            const half2  h23 = __float22half2_rn(make_float2(qv.z, qv.w));
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            *(half2 *) &s_qhi[r][e + 0] = h01;
            *(half2 *) &s_qhi[r][e + 2] = h23;
            *(half2 *) &s_qlo[r][e + 0] = __float22half2_rn(make_float2(qv.x - f01.x, qv.y - f01.y));
            *(half2 *) &s_qlo[r][e + 2] = __float22half2_rn(make_float2(qv.z - f23.x, qv.w - f23.y));
        }

        if constexpr (K_IS_F16) {
            const int r = tid >> 1;
            const int e = (tid & 1) * 8;
            const uint4 raw_h = *(const uint4 *) &s_k_raw[st][r][(tid & 1) * 4];
            *(uint4 *) &s_kh[r][e] = raw_h;
            const half2 * hp = (const half2 *) &raw_h;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 fv = __half22float2(hp[u]);
                overflow |= qptc_f16_overflow(fv.x) || qptc_f16_overflow(fv.y);
            }
        } else {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i = tid + 128 * it;
                const int r = i >> 2;
                const int e = (i & 3) << 2;
                const float4 kv = *(const float4 *) &s_k_raw[st][r][e];
                overflow |= qptc_f16_overflow4(kv);
                *(half2 *) &s_kh[r][e + 0] = __float22half2_rn(make_float2(kv.x, kv.y));
                *(half2 *) &s_kh[r][e + 2] = __float22half2_rn(make_float2(kv.z, kv.w));
            }
        }

        __syncthreads();

        uint32_t ah[2][4], al[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int r0 = wr + 16 * m + g;
            ah[m][0] = *(const uint32_t *) &s_qhi[r0    ][2 * c];
            ah[m][1] = *(const uint32_t *) &s_qhi[r0 + 8][2 * c];
            ah[m][2] = *(const uint32_t *) &s_qhi[r0    ][2 * c + 8];
            ah[m][3] = *(const uint32_t *) &s_qhi[r0 + 8][2 * c + 8];
            al[m][0] = *(const uint32_t *) &s_qlo[r0    ][2 * c];
            al[m][1] = *(const uint32_t *) &s_qlo[r0 + 8][2 * c];
            al[m][2] = *(const uint32_t *) &s_qlo[r0    ][2 * c + 8];
            al[m][3] = *(const uint32_t *) &s_qlo[r0 + 8][2 * c + 8];
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t b0 = *(const uint32_t *) &s_kh[wk + 8 * n + g][2 * c];
            const uint32_t b1 = *(const uint32_t *) &s_kh[wk + 8 * n + g][2 * c + 8];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                qptc_mma_f16(acc[m][n], al[m], b0, b1);
                qptc_mma_f16(acc[m][n], ah[m], b0, b1);
            }
        }
    }

    if (__syncthreads_or(overflow)) {
        for (int i = tid; i < T_TILE * K_TILE; i += 128) {
            const int     lt      = i / K_TILE;
            const int64_t i_batch = start_batch + lt;
            const int64_t i_kv    = start_kv + (i % K_TILE);
            if (i_batch >= n_batch || i_kv >= n_kv) {
                continue;
            }
            float score = 0.0f;
            for (int h = 0; h < N_HEAD; ++h) {
                const float * q_row = (const float *) ((const char *) Q + stream * nbq3 + i_batch * nbq2 + h * nbq1);
                float dot = 0.0f;
                if constexpr (K_IS_F16) {
                    const half * k_row = (const half *) (K + stream * nbk3 + i_kv * nbk2);
                    for (int e = 0; e < N_EMBD; ++e) {
                        dot = fmaf(__half2float(k_row[e]), q_row[e], dot);
                    }
                } else {
                    const float * k_row = (const float *) (K + stream * nbk3 + i_kv * nbk2);
                    for (int e = 0; e < N_EMBD; ++e) {
                        dot = fmaf(qptc_widen_f16(k_row[e]), q_row[e], dot);
                    }
                }
                score += fmaxf(dot, 0.0f) * s_w[lt][h];
            }
            const half * m_base = (const half *) ((const char *) M + i_batch * nbm1 + (stream % nem3) * nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch * nb1 + stream * nb3);
            dst_base[i_kv] = qptc_add_mask(score, qptc_mask_val(m_base, i_kv, mrange));
        }
        return;
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int     row     = wr + 16 * m + g + 8 * half_row;
            const int     lt      = row >> 2;
            const int64_t i_batch = start_batch + lt;
            const float   w       = s_w[lt][row & 3];
            const int64_t lo_t    = mrange ? (int64_t) s_lo[lt] : 0;
            const int64_t hi_t    = mrange ? (int64_t) s_hi[lt] : 0;
            const half *  m_base  = (!mrange && g % 4 == 0 && i_batch < n_batch)
                ? (const half *) ((const char *) M + i_batch * nbm1 + (stream % nem3) * nbm3)
                : nullptr;
            float * dst_base = (g % 4 == 0 && i_batch < n_batch)
                ? (float *) ((char *) dst + i_batch * nb1 + stream * nb3)
                : nullptr;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float s[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(acc[m][n][2 * half_row + j], 0.0f) * w;
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    s[j] = v;
                }
                if (dst_base != nullptr) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int64_t i_kv = start_kv + wk + 8 * n + 2 * c + j;
                        if (i_kv < n_kv) {
                            if (mrange) {
                                const bool ok = all_full || (i_kv >= lo_t && i_kv < hi_t);
                                dst_base[i_kv] = ok ? (s[j] + 0.0f) : -INFINITY;
                            } else {
                                dst_base[i_kv] = qptc_add_mask(s[j], __half2float(m_base[i_kv]));
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, mrange);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Part 2: Single-Pass Fused 11-Bit Histogram + In-SMEM Radix-Select Top-K (Prefill)
// =================================================================================================

constexpr int QPTC_HIST_BINS = 2048;
constexpr int QPTC_EQ_CAP    = 2048;

static __device__ __forceinline__ void qptc_warp_scan3(
        int w_gt, int w_eq, int w_nan,
        int * s_warp, int * s_eq, int * s_nan, int * s_tot,
        int & tot_gt, int & tot_eq, int & tot_nan) {
    constexpr int W = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[warp] = w_gt;
        s_eq[warp]   = w_eq;
        s_nan[warp]  = w_nan;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane]   : 0;
        int n = lane < W ? s_nan[lane]  : 0;
        const int gv = g, ev = e, nv = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            const int yn = __shfl_up_sync(0xffffffffu, n, o);
            if (lane >= o) {
                g += yg;
                e += ye;
                n += yn;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
            s_nan[lane]  = n - nv;
        }
        if (lane == W - 1) {
            s_tot[0] = g;
            s_tot[1] = e;
            s_tot[2] = n;
        }
    }
    __syncthreads();
    tot_gt  = s_tot[0];
    tot_eq  = s_tot[1];
    tot_nan = s_tot[2];
}

static __device__ __forceinline__ int qptc_warp_reduce_sum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

static __device__ __forceinline__ void qptc_hist_add11(int32_t * s_hist, const uint32_t bin, const bool in) {
    const int lane = threadIdx.x & 31;
    const uint32_t key_bin = in ? bin : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const uint32_t peers = __match_any_sync(0xffffffffu, key_bin);
    if (in && lane == (__ffs((int) peers) - 1)) {
        atomicAdd(&s_hist[bin], __popc(peers));
    }
#else
    if (in) {
        atomicAdd(&s_hist[bin], 1);
    }
#endif
}

static __device__ __forceinline__ void qptc_bitonic_sort_smem(int32_t * s_out, const int k, const int n_sort) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int i = k + tid; i < n_sort; i += 256) {
        s_out[i] = INT_MAX;
    }
    __syncthreads();

    const int n_chunks = n_sort >> 5;
    for (int ch = warp; ch < n_chunks; ch += 8) {
        int32_t val = s_out[ch * 32 + lane];
        const bool chunk_asc = (ch & 1) == 0;
#pragma unroll
        for (int s = 2; s <= 32; s <<= 1) {
#pragma unroll
            for (int st = s >> 1; st > 0; st >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, val, st);
                const bool dir = (s < 32) ? ((lane & s) == 0) : chunk_asc;
                const bool is_hi = (lane & st) != 0;
                if ((val > other) == (dir != is_hi)) {
                    val = other;
                }
            }
        }
        s_out[ch * 32 + lane] = val;
    }
    __syncthreads();

    const int half_n = n_sort >> 1;
    for (int size = 64; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (stride < 32) {
                for (int ch = warp; ch < n_chunks; ch += 8) {
                    int32_t val = s_out[ch * 32 + lane];
                    const bool dir = (((ch * 32) & size) == 0);
#pragma unroll
                    for (int st = 16; st > 0; st >>= 1) {
                        const int32_t other = __shfl_xor_sync(0xffffffffu, val, st);
                        const bool is_hi = (lane & st) != 0;
                        if ((val > other) == (dir != is_hi)) {
                            val = other;
                        }
                    }
                    s_out[ch * 32 + lane] = val;
                }
                __syncthreads();
                break;
            }
            for (int p = tid; p < half_n; p += 256) {
                const int lo  = (p & ~(stride - 1)) << 1;
                const int i0  = lo + (p & (stride - 1));
                const int i1  = i0 + stride;
                const bool asc = ((i0 & size) == 0);
                const int32_t a = s_out[i0];
                const int32_t b = s_out[i1];
                if ((a > b) == asc) {
                    s_out[i0] = b;
                    s_out[i1] = a;
                }
            }
            __syncthreads();
        }
    }
}

template <bool HAS_MASK>
static __global__ void __launch_bounds__(256, 3) qsa_prefill_hist_topk_kernel(
        const float   * __restrict__ src,
        const int32_t * __restrict__ mask,
        int           * __restrict__ dst,
        const int                    ncols,
        const int                    k,
        const int                    m_ne1,
        const int                    m_ne3,
        const size_t                 nbm1,
        const size_t                 nbm3) {
    constexpr int      BLOCK    = 256;
    constexpr int      W        = BLOCK / 32;
    constexpr int      BINS     = QPTC_HIST_BINS;
    constexpr int      BPT      = BINS / BLOCK;
    constexpr uint32_t KEY_NINF = 0x007fffffu;

    __shared__ int32_t  s_hist[BINS];
    __shared__ int32_t  s_rad_hist[256];
    __shared__ uint32_t s_eq_key[QPTC_EQ_CAP];
    __shared__ int32_t  s_eq_col[QPTC_EQ_CAP];
    __shared__ int32_t  s_warp[W];
    __shared__ int32_t  s_eq[W];
    __shared__ int32_t  s_nan[W];
    __shared__ int32_t  s_tot[3];
    __shared__ int32_t  s_b_thresh;
    __shared__ int32_t  s_n_gt;
    __shared__ int32_t  s_rem_eq;
    __shared__ int32_t  s_count_eq;
    __shared__ int32_t  s_out_cnt;
    __shared__ int32_t  s_eq_cnt;
    __shared__ uint32_t s_digit;
    __shared__ int32_t  s_rank;
    __shared__ int32_t  s_done;

    const int      tid    = threadIdx.x;
    const int      lane   = tid & 31;
    const int      warp   = tid >> 5;
    const uint32_t lt     = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int      row_id = blockIdx.x;

    const float * row = src + (size_t) row_id * ncols;
    int         * out = dst + (size_t) row_id * k;

    int lo = 0;
    int hi = ncols;
    if constexpr (HAS_MASK) {
        const int r1 = row_id % m_ne1;
        const int r3 = (row_id / m_ne1) % m_ne3;
        const int32_t * mr = (const int32_t *) ((const char *) mask + (size_t) r1 * nbm1 + (size_t) r3 * nbm3);
        lo = max(0, min(ncols, (int) mr[0]));
        hi = max(lo, min(ncols, (int) mr[1]));
    }
    const int span = hi - lo;

    if (k == ncols || span == 0) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = i;
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < BPT; ++i) {
        s_hist[tid + i * BLOCK] = 0;
    }
    __syncthreads();

    const uintptr_t base_addr = (uintptr_t) (row + lo);
    const int mis = (int) ((base_addr >> 2) & 3u);
    const int head_n = (mis == 0) ? 0 : min(span, 4 - mis);
    const int vec_c0 = lo + head_n;
    const int vec_n4 = (hi - vec_c0) >> 2;
    const int vec_c1 = vec_c0 + (vec_n4 << 2);

    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
    int my_gt  = 0;
    int my_eq  = 0;
    int my_nan = 0;

    auto process_one = [&](const float fv, const bool in) {
        const uint32_t key = in ? topk_ampere_ord_key(fv) : 0u;
        if (in) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
            if constexpr (HAS_MASK) {
                my_gt  += (key > KEY_NINF);
                my_eq  += (key == KEY_NINF);
                my_nan += (key == 0u);
            }
        }
        qptc_hist_add11(s_hist, key >> 21, in);
    };

    if (head_n > 0) {
        const bool in = tid < head_n;
        process_one(in ? __ldg(row + lo + tid) : 0.0f, in);
    }
    const int n_vec_iters = (vec_n4 + BLOCK - 1) >> 8;
    for (int it = 0; it < n_vec_iters; ++it) {
        const int idx4 = it * BLOCK + tid;
        const bool in = idx4 < vec_n4;
        const float4 fv = in ? __ldg((const float4 *) (row + vec_c0 + (idx4 << 2))) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        process_one(fv.x, in);
        process_one(fv.y, in);
        process_one(fv.z, in);
        process_one(fv.w, in);
    }
    const int tail_n = hi - vec_c1;
    if (tail_n > 0) {
        const bool in = tid < tail_n;
        process_one(in ? __ldg(row + vec_c1 + tid) : 0.0f, in);
    }
    __syncthreads();

    if constexpr (HAS_MASK) {
        const int w_gt  = qptc_warp_reduce_sum(my_gt);
        const int w_eq  = qptc_warp_reduce_sum(my_eq);
        const int w_nan = qptc_warp_reduce_sum(my_nan);
        int tot_gt = 0, tot_eq = 0, tot_nan = 0;
        qptc_warp_scan3(w_gt, w_eq, w_nan, s_warp, s_eq, s_nan, s_tot, tot_gt, tot_eq, tot_nan);
        if (tot_gt < k) {
            const int need_ninf     = k - tot_gt;
            const int take_pre      = min(lo, need_ninf);
            const int rem1          = need_ninf - take_pre;
            const int take_mid_ninf = min(tot_eq, rem1);
            const int rem2          = rem1 - take_mid_ninf;
            const int take_suf      = min(ncols - hi, rem2);
            const int need_nan      = rem2 - take_suf;

            for (int i = tid; i < take_pre; i += BLOCK) {
                out[i] = i;
            }

            const int seg    = (((span + W - 1) / W) + 31) & ~31;
            const int sc0    = min(span, warp * seg);
            const int sc1    = min(span, sc0 + seg);
            int sg = 0, se = 0, sn = 0;
            for (int c = sc0 + lane; c - lane < sc1; c += 32) {
                const bool in = c < sc1;
                const uint32_t key = in ? topk_ampere_ord_key(__ldg(row + lo + c)) : 0u;
                sg += __popc(__ballot_sync(0xffffffffu, in && key > KEY_NINF));
                se += __popc(__ballot_sync(0xffffffffu, in && key == KEY_NINF));
                sn += __popc(__ballot_sync(0xffffffffu, in && key == 0u));
            }
            int d_gt = 0, d_eq = 0, d_nan = 0;
            qptc_warp_scan3(sg, se, sn, s_warp, s_eq, s_nan, s_tot, d_gt, d_eq, d_nan);
            int gt_off = s_warp[warp], eq_off = s_eq[warp], nan_off = s_nan[warp];
            for (int c = sc0 + lane; c - lane < sc1; c += 32) {
                const bool     in       = c < sc1;
                const uint32_t key      = in ? topk_ampere_ord_key(__ldg(row + lo + c)) : 0u;
                const bool     is_gt    = in && key > KEY_NINF;
                const bool     is_eq    = in && key == KEY_NINF;
                const bool     is_nan   = in && key == 0u;
                const unsigned bg       = __ballot_sync(0xffffffffu, is_gt);
                const unsigned be       = __ballot_sync(0xffffffffu, is_eq);
                const unsigned bn       = __ballot_sync(0xffffffffu, is_nan);
                const bool     keep_eq  = is_eq  && (eq_off  + __popc(be & lt) < take_mid_ninf);
                const bool     keep_nan = is_nan && (nan_off + __popc(bn & lt) < need_nan);
                const unsigned bs       = bg | __ballot_sync(0xffffffffu, keep_eq) | __ballot_sync(0xffffffffu, keep_nan);
                if (is_gt || keep_eq || keep_nan) {
                    const int pos = take_pre + gt_off + min(eq_off, take_mid_ninf) + min(nan_off, need_nan) + __popc(bs & lt);
                    out[pos] = lo + c;
                }
                gt_off  += __popc(bg);
                eq_off  += __popc(be);
                nan_off += __popc(bn);
            }
            const int suf_off = take_pre + tot_gt + take_mid_ninf + need_nan;
            for (int i = tid; i < take_suf; i += BLOCK) {
                out[suf_off + i] = hi + i;
            }
            return;
        }
    }

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = lo + i;
        }
        return;
    }

    int own = 0;
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        own += s_hist[BINS - 1 - BPT * tid - j];
    }
    int total = 0;
    int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        const int b = BINS - 1 - BPT * tid - j;
        const int h = s_hist[b];
        if (above < k && above + h >= k) {
            s_b_thresh = b;
            s_n_gt     = above;
            s_rem_eq   = k - above;
            s_count_eq = h;
        }
        above += h;
    }
    if (tid == 0) {
        s_out_cnt = 0;
        s_eq_cnt  = 0;
    }
    __syncthreads();

    const int  b_thresh    = s_b_thresh;
    const int  n_gt        = s_n_gt;
    const int  rem_eq      = s_rem_eq;
    const int  count_eq    = s_count_eq;
    const bool eq_fits     = (count_eq <= QPTC_EQ_CAP);
    const bool take_all_eq = (count_eq == rem_eq);
    const uint32_t key_min_eq = (uint32_t) b_thresh << 21;

    int32_t * s_out = s_hist;

    if (eq_fits) {
        auto emit_scalar = [&](const uint32_t key, const int col, const bool in) {
            const int  bin   = in ? (int) (key >> 21) : -1;
            const bool is_gt = in && (take_all_eq ? (bin >= b_thresh) : (bin > b_thresh));
            const bool is_eq = in && (!take_all_eq) && (bin == b_thresh);
            const uint32_t bg = __ballot_sync(0xffffffffu, is_gt);
            if (bg != 0u) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_out_cnt, __popc(bg));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    s_out[base + __popc(bg & lt)] = col;
                }
            }
            if (!take_all_eq) {
                const uint32_t be = __ballot_sync(0xffffffffu, is_eq);
                if (be != 0u) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_eq_cnt, __popc(be));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_eq) {
                        const int pos = base + __popc(be & lt);
                        s_eq_key[pos] = key;
                        s_eq_col[pos] = col;
                    }
                }
            }
        };

        if (head_n > 0) {
            const bool in = tid < head_n;
            const uint32_t key = in ? topk_ampere_ord_key(__ldg(row + lo + tid)) : 0u;
            emit_scalar(key, lo + tid, in);
        }
        for (int it = 0; it < n_vec_iters; ++it) {
            const int idx4 = it * BLOCK + tid;
            const bool in = idx4 < vec_n4;
            const int c0 = vec_c0 + (idx4 << 2);
            const float4 fv = in ? __ldg((const float4 *) (row + c0)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t k0 = in ? topk_ampere_ord_key(fv.x) : 0u;
            const uint32_t k1 = in ? topk_ampere_ord_key(fv.y) : 0u;
            const uint32_t k2 = in ? topk_ampere_ord_key(fv.z) : 0u;
            const uint32_t k3 = in ? topk_ampere_ord_key(fv.w) : 0u;
            const uint32_t kmax = max(max(k0, k1), max(k2, k3));
            if (__any_sync(0xffffffffu, in && kmax >= key_min_eq)) {
                emit_scalar(k0, c0 + 0, in && k0 >= key_min_eq);
                emit_scalar(k1, c0 + 1, in && k1 >= key_min_eq);
                emit_scalar(k2, c0 + 2, in && k2 >= key_min_eq);
                emit_scalar(k3, c0 + 3, in && k3 >= key_min_eq);
            }
        }
        if (tail_n > 0) {
            const bool in = tid < tail_n;
            const uint32_t key = in ? topk_ampere_ord_key(__ldg(row + vec_c1 + tid)) : 0u;
            emit_scalar(key, vec_c1 + tid, in);
        }
        __syncthreads();

        if (!take_all_eq) {
            const int n_eq_iters = (count_eq + BLOCK - 1) >> 8;
            uint32_t prefix = (uint32_t) b_thresh << 21;
            uint32_t pmask  = 0xffe00000u;
            int      rank   = rem_eq;
            int      done   = 0;

            constexpr int      pass_shifts[3] = { 13, 5, 0 };
            constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };

            for (int pass = 0; pass < 3; ++pass) {
                const int      shift = pass_shifts[pass];
                const uint32_t dmask = pass_masks[pass];
                s_rad_hist[tid] = 0;
                __syncthreads();

                for (int it = 0; it < n_eq_iters; ++it) {
                    const int i = it * BLOCK + tid;
                    const bool in = i < count_eq;
                    const uint32_t key = in ? s_eq_key[i] : 0u;
                    const bool valid = in && ((key & pmask) == prefix);
                    const uint32_t bin = valid ? ((key >> shift) & dmask) : 0xffffffffu;
                    qptc_hist_add11(s_rad_hist, bin, valid);
                }
                __syncthreads();

                const int b = 255 - tid;
                const int h = s_rad_hist[b];
                int tsum = 0;
                const int abv = topk_ampere_scan_excl<BLOCK>(h, s_warp, &tsum);
                if (abv < rank && abv + h >= rank) {
                    s_digit = (uint32_t) b;
                    s_rank  = rank - abv;
                    s_done  = (h == rank - abv) ? 1 : 0;
                }
                __syncthreads();
                prefix |= (s_digit << shift);
                pmask  |= (dmask << shift);
                rank    = s_rank;
                done    = s_done;
                __syncthreads();
                if (done) {
                    break;
                }
            }

            uint32_t col_prefix = 0u;
            uint32_t col_pmask  = 0u;
            if (!done) {
                int col_rank = rank;
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = 16 - 8 * pass;
                    s_rad_hist[tid] = 0;
                    __syncthreads();

                    for (int it = 0; it < n_eq_iters; ++it) {
                        const int i = it * BLOCK + tid;
                        const bool in = i < count_eq;
                        const uint32_t key = in ? s_eq_key[i] : 0u;
                        const uint32_t col = in ? (uint32_t) s_eq_col[i] : 0u;
                        const bool valid = in && ((key & pmask) == prefix) && ((col & col_pmask) == col_prefix);
                        const uint32_t bin = valid ? ((col >> shift) & 0xffu) : 0xffffffffu;
                        qptc_hist_add11(s_rad_hist, bin, valid);
                    }
                    __syncthreads();

                    const int h = s_rad_hist[tid];
                    int tsum = 0;
                    const int below = topk_ampere_scan_excl<BLOCK>(h, s_warp, &tsum);
                    if (below < col_rank && below + h >= col_rank) {
                        s_digit = (uint32_t) tid;
                        s_rank  = col_rank - below;
                        s_done  = (h == col_rank - below) ? 1 : 0;
                    }
                    __syncthreads();
                    col_prefix |= (s_digit << shift);
                    col_pmask  |= (0xffu << shift);
                    col_rank    = s_rank;
                    const int cdone = s_done;
                    __syncthreads();
                    if (cdone) {
                        break;
                    }
                }
            }

            for (int it = 0; it < n_eq_iters; ++it) {
                const int i = it * BLOCK + tid;
                const bool in = i < count_eq;
                const uint32_t key = in ? s_eq_key[i] : 0u;
                const int32_t  col = in ? s_eq_col[i] : -1;
                const uint32_t mk  = key & pmask;
                const bool take = in && (mk > prefix || (mk == prefix && (done || (((uint32_t) col & col_pmask) <= col_prefix))));
                const uint32_t bt = __ballot_sync(0xffffffffu, take);
                if (bt != 0u) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_out_cnt, __popc(bt));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take) {
                        s_out[base + __popc(bt & lt)] = col;
                    }
                }
            }
            __syncthreads();
        }

        const int n_sort = (k <= 128) ? 128 : ((k <= 256) ? 256 : ((k <= 512) ? 512 : ((k <= 1024) ? 1024 : 2048)));
        qptc_bitonic_sort_smem(s_out, k, n_sort);
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = s_out[i];
        }
        return;
    }

    uint32_t prefix = (uint32_t) b_thresh << 21;
    uint32_t pmask  = 0xffe00000u;
    int      rank   = rem_eq;
    constexpr int      pass_shifts[3] = { 13, 5, 0 };
    constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };

    const int n_fb_iters = (span + BLOCK - 1) >> 8;
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass_shifts[pass];
        const uint32_t dmask = pass_masks[pass];
        s_rad_hist[tid] = 0;
        __syncthreads();

        for (int it = 0; it < n_fb_iters; ++it) {
            const int c = lo + it * BLOCK + tid;
            const bool in = c < hi;
            const uint32_t key = in ? topk_ampere_ord_key(__ldg(row + c)) : 0u;
            const bool valid = in && ((key & pmask) == prefix);
            const uint32_t bin = valid ? ((key >> shift) & dmask) : 0xffffffffu;
            qptc_hist_add11(s_rad_hist, bin, valid);
        }
        __syncthreads();

        const int b = 255 - tid;
        const int h = s_rad_hist[b];
        int tsum = 0;
        const int abv = topk_ampere_scan_excl<BLOCK>(h, s_warp, &tsum);
        if (abv < rank && abv + h >= rank) {
            s_digit = (uint32_t) b;
            s_rank  = rank - abv;
            s_done  = (h == rank - abv) ? 1 : 0;
        }
        __syncthreads();
        prefix |= (s_digit << shift);
        pmask  |= (dmask << shift);
        rank    = s_rank;
        const int done = s_done;
        __syncthreads();
        if (done) {
            break;
        }
    }

    const int seg = (((span + W - 1) / W) + 31) & ~31;
    const int sc0 = min(span, warp * seg);
    const int sc1 = min(span, sc0 + seg);
    int c_gt = 0, c_eq = 0;
    for (int c = sc0 + lane; c - lane < sc1; c += 32) {
        const bool in = c < sc1;
        const uint32_t mk = in ? (topk_ampere_ord_key(__ldg(row + lo + c)) & pmask) : 0u;
        c_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
        c_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
    }
    int d_gt = 0, d_eq = 0, d_nan = 0;
    qptc_warp_scan3(c_gt, c_eq, 0, s_warp, s_eq, s_nan, s_tot, d_gt, d_eq, d_nan);
    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
    int gt_rem = c_gt;
    for (int c = sc0 + lane; c - lane < sc1 && (gt_rem > 0 || eq_off < rank); c += 32) {
        const bool     in      = c < sc1;
        const uint32_t mk      = in ? (topk_ampere_ord_key(__ldg(row + lo + c)) & pmask) : 0u;
        const bool     is_gt   = in && mk > prefix;
        const bool     is_eq   = in && mk == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = lo + c;
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
    (void) n_gt;
}

static __global__ void __launch_bounds__(256) qptc_topk_check_kernel(
        const int * __restrict__ ref_dst,
        const int * __restrict__ act_dst,
        const int                total,
        const int                k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total && ref_dst[i] != act_dst[i]) {
        printf("QSA_PREFILL_TC topk mismatch: row=%d idx=%d ref=%d act=%d\n", i / k, i % k, ref_dst[i], act_dst[i]);
        __trap();
    }
}

} // namespace

bool ggml_cuda_qsa_prefill_tc_indexer_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst) {
    if (!qptc_lid_enabled() || dst == nullptr) {
        return false;
    }
    const int device = ctx.device;
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }
    static const bool lid_override = [] {
        const char * wmma    = std::getenv("GGML_CUDA_LID_WMMA");
        const char * split16 = std::getenv("GGML_CUDA_LID_SPLIT16");
        const char * exact   = std::getenv("GGML_CUDA_LID_EXACT");
        // Allow Wave 2B TC QSA prefill when llama-moe-arena auto-sets GGML_CUDA_LID_EXACT=1;
        // only yield to diagnostic exact_mode==2 or explicit WMMA/SPLIT16 overrides.
        return (wmma != nullptr && wmma[0] == '1') ||
               (split16 != nullptr && std::atoi(split16) > 0) ||
               (exact != nullptr && std::atoi(exact) == 2);
    }();
    if (lid_override) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr ||
        q->data == nullptr || k->data == nullptr || w->data == nullptr || m->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) {
        return false;
    }
    const bool mrange = m->type == GGML_TYPE_I32;
    if (!mrange && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (mrange && m->ne[0] != 2) {
        return false;
    }

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];

    if (n_embd != 128 || n_head != 4 || n_batch < 8 || n_stream <= 0 || n_kv < 0) {
        return false;
    }
    if (n_kv == 0) {
        return true;
    }

    if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
            w->nb[0] != sizeof(float) || m->nb[0] != ggml_type_size(m->type) ||
            dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((((uintptr_t) q->data | q->nb[1] | q->nb[2] | q->nb[3]) & 15u) != 0u ||
        (((uintptr_t) k->data | k->nb[2] | k->nb[3]) & 15u) != 0u) {
        return false;
    }
    if (mrange && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 3u) != 0u)) {
        return false;
    }

    const int64_t n_kv_tiles    = (n_kv + 63) / 64;
    const int64_t n_batch_tiles = (n_batch + 15) / 16;
    if (n_kv_tiles <= 0 || n_kv_tiles > INT_MAX || n_batch_tiles <= 0 || n_batch_tiles > 65535 || n_stream > 65535) {
        return false;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[QSA-PREFILL-TC] 64x64 cp.async split-FP16 TC indexer engaged (n_batch=%lld, n_kv=%lld, k_type=%s, mrange=%d)\n",
            (long long) n_batch, (long long) n_kv, ggml_type_name(k->type), mrange ? 1 : 0);
    }

    const dim3 grid((unsigned) n_kv_tiles, (unsigned) n_batch_tiles, (unsigned) n_stream);
    if (k->type == GGML_TYPE_F16) {
        qsa_prefill_tc_indexer_kernel<true><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
            w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
    } else {
        qsa_prefill_tc_indexer_kernel<false><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) q->data, (const char *) k->data, (const float *) w->data, (const half *) m->data,
            (float *) dst->data, n_batch, n_kv, dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3],
            w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3], mrange);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_qsa_prefill_tc_topk_try_ex(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst,
        const bool                  allow_k2048) {
    if ((!allow_k2048 && !qptc_topk_enabled()) || dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const int device = ctx.device;
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }

    const ggml_tensor * src0  = dst->src[0];
    if (src0->data == nullptr || dst->data == nullptr) {
        return false;
    }
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int64_t       k     = dst->ne[0];

    const int64_t max_k     = allow_k2048 ? 2048 : 1024;
    const int64_t min_nrows = allow_k2048 ? 1 : 64;
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) ||
        ncols <= 4096 || ncols > (1 << 24) || k < 65 || k > max_k || k >= ncols ||
        nrows < min_nrows || nrows > 65535) {
        return false;
    }

    const ggml_tensor * range_mask = nullptr;
    if (src0->op == GGML_OP_LIGHTNING_INDEXER && src0->view_src == nullptr &&
        src0->ne[2] == 1 && src0->ne[1] * src0->ne[3] == nrows &&
        src0->src[3] != nullptr) {
        const ggml_tensor * m = src0->src[3];
        const bool m_immut = m->op == GGML_OP_NONE ||
            (m->op == GGML_OP_VIEW && m->view_src != nullptr && m->view_src->op == GGML_OP_NONE);
        const ggml_backend_buffer_t m_buf = m->buffer != nullptr ? m->buffer :
            (m->view_src != nullptr ? m->view_src->buffer : nullptr);
        const ggml_backend_buffer_type_t m_buft = m_buf != nullptr ? ggml_backend_buffer_get_type(m_buf) : nullptr;
        const bool m_local = m_buft != nullptr &&
            (m_buft == ggml_backend_cuda_buffer_type(device) ||
             m_buft == ggml_backend_cuda_host_buffer_type());
        if (m_immut && m_local && m->type == GGML_TYPE_I32 && m->data != nullptr &&
            m->ne[0] == 2 && m->ne[1] == src0->ne[1] && m->ne[2] == 1 &&
            (m->ne[3] == 1 || m->ne[3] == src0->ne[3]) &&
            m->nb[0] == sizeof(int32_t) && ((((uintptr_t) m->data | m->nb[1] | m->nb[3]) & 3u) == 0u)) {
            range_mask = m;
        }
    }

    cudaStream_t stream = ctx.stream();
    const float * src_d = (const float *) src0->data;
    int         * dst_d = (int *) dst->data;

    static std::atomic<bool> logged_pf{false};
    if (!logged_pf.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[QSA-PREFILL-TC] prefill fused 11-bit hist Top-K engaged (ncols=%lld, nrows=%lld, k=%lld, range_mask=%d)\n",
            (long long) ncols, (long long) nrows, (long long) k, range_mask != nullptr ? 1 : 0);
    }

    if (range_mask != nullptr) {
        qsa_prefill_hist_topk_kernel<true><<<(unsigned) nrows, 256, 0, stream>>>(
            src_d, (const int32_t *) range_mask->data, dst_d, (int) ncols, (int) k,
            (int) range_mask->ne[1], (int) range_mask->ne[3], range_mask->nb[1], range_mask->nb[3]);
    } else {
        qsa_prefill_hist_topk_kernel<false><<<(unsigned) nrows, 256, 0, stream>>>(
            src_d, nullptr, dst_d, (int) ncols, (int) k, 1, 1, 0, 0);
    }
    CUDA_CHECK(cudaGetLastError());

    if (qptc_master_mode() == 2) {
        ggml_cuda_pool_alloc<int> ref_dst(ctx.pool(), (size_t) nrows * (size_t) k);
        if (ggml_cuda_top_k_ampere_launch(src_d, ref_dst.get(), ncols, nrows, k, stream)) {
            const int total = (int) (nrows * k);
            qptc_topk_check_kernel<<<(total + 255) / 256, 256, 0, stream>>>(ref_dst.get(), dst_d, total, (int) k);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
}

bool ggml_cuda_qsa_prefill_tc_topk_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst) {
    return ggml_cuda_qsa_prefill_tc_topk_try_ex(ctx, dst, false);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
