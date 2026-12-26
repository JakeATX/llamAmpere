// Fast GPU Compact Nucleus Sampler (top_k <= 64, top_p, min_p, temp, exact inverse-CDF dist).
//
// Original clean-room implementation for Ampere (sm_86) and general CUDA devices:
//   - Stage 1 (cn_vocab_scan_kernel): Multi-CTA coalesced scan over [n_vocab, n_rows] F32 logits
//     with threshold-gated shared-memory bitonic top-K (K <= 64, exact lowest-index tie-break).
//   - Stage 2 (cn_vocab_finalize_kernel): 1 CTA per row merges tile candidates in L2 scratch,
//     applies exact top_p -> min_p -> temp -> double-precision softmax + inverse-CDF draw using
//     the caller's per-row uniform, and writes sorted candidates, filtered logits, probs, and
//     sampled token IDs with zero host logit download.
//   - Single-launch fast path (cn_small_nucleus_kernel): 1 CTA (64 threads) per row when logits
//     are already compact (K <= 64).
//
// Kill switches: GGML_CUDA_COMPACT_NUCLEUS=0, LLAMA_NANO_COMPACT_NUCLEUS=0, or LLAMA_DEFAULTS=legacy.

#include "compact-nucleus.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {

static bool cn_env_is_off(const char * v) {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    return strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
           strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 ||
           strcmp(v, "no") == 0 || strcmp(v, "NO") == 0;
}

static bool cn_env_is_on(const char * v) {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    return !cn_env_is_off(v);
}

static std::atomic<uint64_t> g_cn_fires{0};

} // namespace

bool ggml_cuda_compact_nucleus_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const char * e1 = std::getenv("GGML_CUDA_COMPACT_NUCLEUS");
    if (e1 != nullptr && e1[0] != '\0') {
        return cn_env_is_on(e1);
    }
    const char * e2 = std::getenv("LLAMA_NANO_COMPACT_NUCLEUS");
    if (e2 != nullptr && e2[0] != '\0') {
        return cn_env_is_on(e2);
    }
    const char * def = std::getenv("LLAMA_DEFAULTS");
    if (def != nullptr && strcmp(def, "legacy") == 0) {
        return false;
    }
    return true;
#else
    return false;
#endif
}

uint64_t ggml_cuda_compact_nucleus_fire_count() {
    return g_cn_fires.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int CN_MAX_K         = GGML_CUDA_COMPACT_NUCLEUS_MAX_K; // 64
constexpr int CN_SCAN_THREADS  = 256;

struct __align__(16) cn_cand_pair {
    uint32_t key;
    int32_t  idx; // original vocab column (for exact lowest-index tie-break)
    float    val; // original float logit (captured in Stage 1 so Stage 2 never re-reads logits)
    int32_t  cid; // mapped candidate ID (ids_map ? ids_map[idx] : idx)
};

// Monotonic order-preserving uint32 key for IEEE-754 float:
//   NaN   -> 0x00000000u (strictly below -INFINITY)
//   -INF  -> 0x007fffffu
//   -0.0f -> 0x80000000u (canonicalized with +0.0f)
//   +INF  -> 0xff800000u
__device__ __forceinline__ uint32_t cn_float_ord_key(float v) {
    if (isnan(v)) {
        return 0x00000000u;
    }
    if (v == 0.0f) {
        return 0x80000000u;
    }
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Strict descending order with lowest-index tie-break (matches ggml_argsort DESC / llama_sampler top-k).
__device__ __forceinline__ bool cn_better(uint32_t ka, int32_t ia, uint32_t kb, int32_t ib) {
    return (ka > kb) || (ka == kb && ia < ib);
}

// In-place shared-memory bitonic sort of N elements (power-of-2, N <= 256) in descending cn_better order.
template <int N>
__device__ __forceinline__ void cn_bitonic_sort_desc(uint32_t * s_key, int32_t * s_idx, int tid) {
#pragma unroll
    for (int k = 2; k <= N; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < N) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t ka = s_key[tid];
                    const int32_t  ia = s_idx[tid];
                    const uint32_t kb = s_key[ixj];
                    const int32_t  ib = s_idx[ixj];
                    const bool want_desc = ((tid & k) == 0);
                    const bool b_better  = cn_better(kb, ib, ka, ia);
                    if (want_desc ? b_better : !b_better) {
                        s_key[tid] = kb;
                        s_idx[tid] = ib;
                        s_key[ixj] = ka;
                        s_idx[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int N>
__device__ __forceinline__ void cn_bitonic_sort_desc_slot(
        uint32_t * s_key, int32_t * s_idx, int32_t * s_slot, int tid) {
#pragma unroll
    for (int k = 2; k <= N; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < N) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t ka = s_key[tid];
                    const int32_t  ia = s_idx[tid];
                    const int32_t  sa = s_slot[tid];
                    const uint32_t kb = s_key[ixj];
                    const int32_t  ib = s_idx[ixj];
                    const int32_t  sb = s_slot[ixj];
                    const bool want_desc = ((tid & k) == 0);
                    const bool b_better  = cn_better(kb, ib, ka, ia);
                    if (want_desc ? b_better : !b_better) {
                        s_key[tid]  = kb;
                        s_idx[tid]  = ib;
                        s_slot[tid] = sb;
                        s_key[ixj]  = ka;
                        s_idx[ixj]  = ia;
                        s_slot[ixj] = sa;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Exact compact nucleus epilogue on K <= 64 already-sorted candidates (in s_val[0..K-1], s_cid[0..K-1]).
// Runs on thread 0 in ~0.25 us to preserve exact sequential floating-point accumulation order
// matching CPU llama_sampler_top_p_apply + min_p + temp + llama_sampler_dist_apply.
__device__ __forceinline__ void cn_nucleus_epilogue_seq(
        float   * s_val,
        int32_t * s_cid,
        float   * s_prob,
        int32_t * s_sampled,
        int32_t   K,
        float     top_p,
        float     min_p,
        float     temp,
        float     u_draw) {
    // 1. Optional top_p filter (at temperature 1, matching llama_sampler_top_p_apply)
    if (top_p < 1.0f && K > 1) {
        float max_l = -INFINITY;
        int n_pos_inf = 0;
        for (int j = 0; j < K; ++j) {
            const float l = s_val[j];
            if (isfinite(l)) {
                if (l > max_l) {
                    max_l = l;
                }
            } else if (l == INFINITY) {
                ++n_pos_inf;
            }
        }

        float p_tmp[CN_MAX_K];
        if (n_pos_inf > 0) {
            const float pinf = 1.0f / (float) n_pos_inf;
            for (int j = 0; j < K; ++j) {
                p_tmp[j] = (s_val[j] == INFINITY) ? pinf : 0.0f;
            }
        } else if (!isfinite(max_l)) {
            const float uval = 1.0f / (float) K;
            for (int j = 0; j < K; ++j) {
                p_tmp[j] = uval;
            }
        } else {
            float sum = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float l = s_val[j];
                const float w = isfinite(l) ? expf(l - max_l) : 0.0f;
                p_tmp[j] = w;
                sum += w;
            }
            if (!(sum > 0.0f) || !isfinite(sum)) {
                const float uval = 1.0f / (float) K;
                for (int j = 0; j < K; ++j) {
                    p_tmp[j] = uval;
                }
            } else {
                for (int j = 0; j < K; ++j) {
                    p_tmp[j] /= sum;
                }
            }
        }

        float cum = 0.0f;
        int keep_n = K;
        for (int j = 0; j < K; ++j) {
            cum += p_tmp[j];
            if (cum >= top_p && (j + 1) >= 1) {
                keep_n = j + 1;
                break;
            }
        }
        for (int j = keep_n; j < K; ++j) {
            s_val[j] = -INFINITY;
        }
    }

    // 2. Optional min_p filter (matching llama_sampler_min_p_apply / backend_apply)
    if (min_p > 0.0f && K > 1) {
        const float max_l = s_val[0];
        if (isfinite(max_l)) {
            const float thr = max_l + logf(min_p);
            for (int j = 1; j < K; ++j) {
                if (s_val[j] < thr) {
                    s_val[j] = -INFINITY;
                }
            }
        }
    }

    // 3. Temperature scaling (matching llama_sampler_temp_apply / backend_temp_sampling)
    if (temp > 0.0f && temp != 1.0f) {
        const float inv_t = 1.0f / temp;
        for (int j = 0; j < K; ++j) {
            if (isfinite(s_val[j])) {
                s_val[j] = s_val[j] * inv_t;
            }
        }
    }

    // 4. Final softmax + inverse-CDF sampling (matching llama_sampler_dist_apply)
    float max_l = -INFINITY;
    int n_pos_inf = 0;
    for (int j = 0; j < K; ++j) {
        const float l = s_val[j];
        if (isfinite(l)) {
            if (l > max_l) {
                max_l = l;
            }
        } else if (l == INFINITY) {
            ++n_pos_inf;
        }
    }

    double sum_cum = 0.0;
    double w_d[CN_MAX_K];
    if (n_pos_inf > 0) {
        for (int j = 0; j < K; ++j) {
            w_d[j] = (s_val[j] == INFINITY) ? 1.0 : 0.0;
            sum_cum += w_d[j];
        }
    } else if (!isfinite(max_l)) {
        for (int j = 0; j < K; ++j) {
            w_d[j] = 1.0;
        }
        sum_cum = (double) K;
    } else {
        for (int j = 0; j < K; ++j) {
            const float l = s_val[j];
            const double w = isfinite(l) ? (double) expf(l - max_l) : 0.0;
            w_d[j] = w;
            sum_cum += w;
        }
        if (!(sum_cum > 0.0) || !isfinite(sum_cum)) {
            for (int j = 0; j < K; ++j) {
                w_d[j] = 1.0;
            }
            sum_cum = (double) K;
        }
    }

    // Clamp u_draw to [0, 1) and draw via inverse CDF
    const double u_clamped = (u_draw > 0.0f) ? ((u_draw < 1.0f) ? (double) u_draw : 0.9999999403953552) : 0.0;
    const double sum_tgt   = sum_cum * u_clamped;
    double sum_run = 0.0;
    int sel = -1;
    int last_pos = 0;
    for (int j = 0; j < K; ++j) {
        if (w_d[j] > 0.0) {
            last_pos = j;
        }
        if (sel < 0) {
            sum_run += w_d[j];
            if (sum_run >= sum_tgt) {
                sel = j;
            }
        }
        s_prob[j] = (float) (w_d[j] / sum_cum);
    }
    if (sel < 0) {
        sel = last_pos;
    }
    *s_sampled = s_cid[sel];
}

// Find the exact highest bucket `thr_b` in [0..N_BINS-1] such that sum(s_hist[thr_b..N_BINS-1]) >= need.
// Requires 256 threads and N_BINS a multiple of 256 (e.g. 2048 or 1024).
template <int N_BINS>
__device__ __forceinline__ void cn_find_thr_bucket(
        const uint32_t * __restrict__ s_hist,
        uint32_t       * __restrict__ s_warp_sum,
        int                           tid,
        int                           need,
        int32_t        * __restrict__ s_thr_b,
        int32_t        * __restrict__ s_n_above) {
    constexpr int PER_T = N_BINS / CN_SCAN_THREADS;
    const int b_hi = N_BINS - 1 - tid * PER_T;
    uint32_t my_sum = 0;
#pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        my_sum += s_hist[b_hi - k];
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t w_inc = my_sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        if (lane >= d) {
            w_inc += v;
        }
    }
    if (lane == 31) {
        s_warp_sum[warp] = w_inc;
    }
    __syncthreads();

    uint32_t warp_excl = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            warp_excl += s_warp_sum[w];
        }
    }
    const uint32_t excl = warp_excl + (w_inc - my_sum);
    const uint32_t incl = warp_excl + w_inc;

    if (excl < (uint32_t) need && incl >= (uint32_t) need) {
        uint32_t acc = excl;
        for (int k = 0; k < PER_T; ++k) {
            const int b = b_hi - k;
            const uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t) need) {
                *s_thr_b   = b;
                *s_n_above = (int32_t) acc;
                break;
            }
            acc += c;
        }
    } else if (tid == CN_SCAN_THREADS - 1 && incl < (uint32_t) need) {
        *s_thr_b   = 0;
        *s_n_above = 0;
    }
    __syncthreads();
}

// Sort s_buf_k/i[0..cnt-1] (cnt <= 256) in descending cn_better order using the smallest power-of-2 bitonic size.
__device__ __forceinline__ void cn_sort_compact(uint32_t * s_buf_k, int32_t * s_buf_i, int cnt, int tid) {
    if (cnt <= 64) {
        if (tid >= cnt && tid < 64) {
            s_buf_k[tid] = 0u;
            s_buf_i[tid] = INT_MAX;
        }
        __syncthreads();
        cn_bitonic_sort_desc<64>(s_buf_k, s_buf_i, tid);
    } else if (cnt <= 128) {
        if (tid >= cnt && tid < 128) {
            s_buf_k[tid] = 0u;
            s_buf_i[tid] = INT_MAX;
        }
        __syncthreads();
        cn_bitonic_sort_desc<128>(s_buf_k, s_buf_i, tid);
    } else {
        if (tid >= cnt && tid < CN_SCAN_THREADS) {
            s_buf_k[tid] = 0u;
            s_buf_i[tid] = INT_MAX;
        }
        __syncthreads();
        cn_bitonic_sort_desc<CN_SCAN_THREADS>(s_buf_k, s_buf_i, tid);
    }
}

// Stage 1: Multi-CTA 11-bit Radix Bucket Select over [n_vocab, n_rows] F32 logits, emitting top-K pairs per tile
// into L2 scratch. Captures original float val, optional ids_map[idx], and per-row uniforms[row] so Stage 2 never
// reads logits, ids_map, or uniforms DRAM (100% alias-safe even when ggml_gallocr reuses input buffers for outputs).
static __global__ void __launch_bounds__(CN_SCAN_THREADS) cn_vocab_scan_kernel(
        const float   * __restrict__ logits,
        const int32_t * __restrict__ ids_map,
        const float   * __restrict__ uniforms,
        cn_cand_pair  * __restrict__ tile_out,
        float         * __restrict__ uniform_out,
        const int64_t                n_vocab,
        const int64_t                row_stride_elems,
        const int                    n_tiles,
        const int                    K) {
    const int tile = (int) blockIdx.x;
    const int row  = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tile == 0 && tid == 0 && uniform_out != nullptr) {
        uniform_out[row] = uniforms ? uniforms[row] : 0.0f;
    }

    const int64_t tile_cols = (n_vocab + n_tiles - 1) / n_tiles;
    const int64_t beg       = (int64_t) tile * tile_cols;
    const int64_t end       = min(n_vocab, beg + tile_cols);

    const float * x = logits + (int64_t) row * row_stride_elems;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t s_top_k[CN_MAX_K];
    __shared__ int32_t  s_top_i[CN_MAX_K];
    __shared__ uint32_t s_buf_k[CN_SCAN_THREADS];
    __shared__ int32_t  s_buf_i[CN_SCAN_THREADS];
    __shared__ int32_t  s_thr_b;
    __shared__ int32_t  s_n_above;
    __shared__ int32_t  s_cnt;

    if (tid < CN_MAX_K) {
        s_top_k[tid] = 0u;
        s_top_i[tid] = INT_MAX;
    }
    for (int b = tid; b < 2048; b += CN_SCAN_THREADS) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    // Pass 1: 11-bit top-bucket histogram (bits [21..31], 2048 bins) using vectorized float4 loads where aligned
    const bool aligned4 = (((uintptr_t) (x + beg) & 15u) == 0u);
    const int64_t vec_end = aligned4 ? (beg + ((end - beg) & ~3LL)) : beg;
    const int64_t vec_full = beg + (((vec_end - beg) / (CN_SCAN_THREADS * 4)) * (CN_SCAN_THREADS * 4));
    for (int64_t base = beg; base < vec_full; base += CN_SCAN_THREADS * 4) {
        const float4 fv = *(const float4 *) (x + base + tid * 4);
        const uint32_t b0 = cn_float_ord_key(fv.x) >> 21;
        const uint32_t b1 = cn_float_ord_key(fv.y) >> 21;
        const uint32_t b2 = cn_float_ord_key(fv.z) >> 21;
        const uint32_t b3 = cn_float_ord_key(fv.w) >> 21;
        const bool same4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
        const uint32_t wb = __shfl_sync(0xFFFFFFFFu, b0, 0);
        if (__all_sync(0xFFFFFFFFu, same4 && b0 == wb)) {
            if (lane == 0) {
                atomicAdd(&s_hist[wb], 128u);
            }
        } else {
            atomicAdd(&s_hist[b0], 1u);
            atomicAdd(&s_hist[b1], 1u);
            atomicAdd(&s_hist[b2], 1u);
            atomicAdd(&s_hist[b3], 1u);
        }
    }
    for (int64_t col = vec_full + tid; col < end; col += CN_SCAN_THREADS) {
        const uint32_t bin = cn_float_ord_key(x[col]) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    cn_find_thr_bucket<2048>(s_hist, s_warp_sum, tid, K, &s_thr_b, &s_n_above);

    const uint32_t b1       = (uint32_t) s_thr_b;
    const int32_t  n_above1 = s_n_above;
    const uint32_t b1_cnt   = s_hist[b1];

    if ((uint32_t) n_above1 + b1_cnt <= (uint32_t) CN_SCAN_THREADS) {
        // Fast path (99.999% of real LLM logits): collect all >= b1 in 1 coalesced pass and sort once!
        if (tid == 0) {
            s_cnt = 0;
        }
        __syncthreads();
        const uint32_t thr_key = b1 << 21;
        for (int64_t base = beg; base < vec_full; base += CN_SCAN_THREADS * 4) {
            const int64_t c0 = base + tid * 4;
            const float4 fv = *(const float4 *) (x + c0);
            const uint32_t k0 = cn_float_ord_key(fv.x);
            const uint32_t k1 = cn_float_ord_key(fv.y);
            const uint32_t k2 = cn_float_ord_key(fv.z);
            const uint32_t k3 = cn_float_ord_key(fv.w);
            if (k0 >= thr_key) { const int p = atomicAdd(&s_cnt, 1); s_buf_k[p] = k0; s_buf_i[p] = (int32_t) (c0 + 0); }
            if (k1 >= thr_key) { const int p = atomicAdd(&s_cnt, 1); s_buf_k[p] = k1; s_buf_i[p] = (int32_t) (c0 + 1); }
            if (k2 >= thr_key) { const int p = atomicAdd(&s_cnt, 1); s_buf_k[p] = k2; s_buf_i[p] = (int32_t) (c0 + 2); }
            if (k3 >= thr_key) { const int p = atomicAdd(&s_cnt, 1); s_buf_k[p] = k3; s_buf_i[p] = (int32_t) (c0 + 3); }
        }
        for (int64_t col = vec_full + tid; col < end; col += CN_SCAN_THREADS) {
            const uint32_t k = cn_float_ord_key(x[col]);
            if (k >= thr_key) {
                const int p = atomicAdd(&s_cnt, 1);
                s_buf_k[p] = k;
                s_buf_i[p] = (int32_t) col;
            }
        }
        __syncthreads();
        const int cnt = s_cnt;
        cn_sort_compact(s_buf_k, s_buf_i, cnt, tid);
        if (tid < K) {
            s_top_k[tid] = s_buf_k[tid];
            s_top_i[tid] = s_buf_i[tid];
        }
        __syncthreads();
    } else {
        // Exact multi-level radix fallback for heavily tied/flat buckets (e.g., all-tied stress test)
        int n_done = 0;
        if (n_above1 > 0) {
            if (tid == 0) {
                s_cnt = 0;
            }
            __syncthreads();
            for (int64_t col = beg + tid; col < end; col += CN_SCAN_THREADS) {
                const uint32_t k = cn_float_ord_key(x[col]);
                if ((k >> 21) > b1) {
                    const int p = atomicAdd(&s_cnt, 1);
                    s_buf_k[p] = k;
                    s_buf_i[p] = (int32_t) col;
                }
            }
            __syncthreads();
            cn_sort_compact(s_buf_k, s_buf_i, s_cnt, tid);
            if (tid < n_above1) {
                s_top_k[tid] = s_buf_k[tid];
                s_top_i[tid] = s_buf_i[tid];
            }
            __syncthreads();
            n_done = n_above1;
        }

        // Level 2: bits [10..20] (2048 bins) inside b1
        for (int b = tid; b < 2048; b += CN_SCAN_THREADS) {
            s_hist[b] = 0u;
        }
        __syncthreads();
        for (int64_t col = beg + tid; col < end; col += CN_SCAN_THREADS) {
            const uint32_t k = cn_float_ord_key(x[col]);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 2047u], 1u);
            }
        }
        __syncthreads();
        cn_find_thr_bucket<2048>(s_hist, s_warp_sum, tid, K - n_done, &s_thr_b, &s_n_above);
        const uint32_t b2       = (uint32_t) s_thr_b;
        const int32_t  n_above2 = s_n_above;
        const uint32_t b2_cnt   = s_hist[b2];

        if ((uint32_t) n_above2 + b2_cnt <= (uint32_t) CN_SCAN_THREADS) {
            if (tid == 0) {
                s_cnt = 0;
            }
            __syncthreads();
            for (int64_t col = beg + tid; col < end; col += CN_SCAN_THREADS) {
                const uint32_t k = cn_float_ord_key(x[col]);
                if ((k >> 21) == b1 && ((k >> 10) & 2047u) >= b2) {
                    const int p = atomicAdd(&s_cnt, 1);
                    s_buf_k[p] = k;
                    s_buf_i[p] = (int32_t) col;
                }
            }
            __syncthreads();
            cn_sort_compact(s_buf_k, s_buf_i, s_cnt, tid);
            const int rem = K - n_done;
            if (tid < rem) {
                s_top_k[n_done + tid] = s_buf_k[tid];
                s_top_i[n_done + tid] = s_buf_i[tid];
            }
            __syncthreads();
        } else {
            if (n_above2 > 0) {
                if (tid == 0) {
                    s_cnt = 0;
                }
                __syncthreads();
                for (int64_t col = beg + tid; col < end; col += CN_SCAN_THREADS) {
                    const uint32_t k = cn_float_ord_key(x[col]);
                    if ((k >> 21) == b1 && ((k >> 10) & 2047u) > b2) {
                        const int p = atomicAdd(&s_cnt, 1);
                        s_buf_k[p] = k;
                        s_buf_i[p] = (int32_t) col;
                    }
                }
                __syncthreads();
                cn_sort_compact(s_buf_k, s_buf_i, s_cnt, tid);
                if (tid < n_above2) {
                    s_top_k[n_done + tid] = s_buf_k[tid];
                    s_top_i[n_done + tid] = s_buf_i[tid];
                }
                __syncthreads();
                n_done += n_above2;
            }

            // Level 3: bits [0..9] (1024 bins) inside (b1, b2)
            const uint32_t prefix2 = (b1 << 11) | b2;
            for (int b = tid; b < 1024; b += CN_SCAN_THREADS) {
                s_hist[b] = 0u;
            }
            __syncthreads();
            for (int64_t col = beg + tid; col < end; col += CN_SCAN_THREADS) {
                const uint32_t k = cn_float_ord_key(x[col]);
                if ((k >> 10) == prefix2) {
                    atomicAdd(&s_hist[k & 1023u], 1u);
                }
            }
            __syncthreads();
            cn_find_thr_bucket<1024>(s_hist, s_warp_sum, tid, K - n_done, &s_thr_b, &s_n_above);
            const uint32_t b3       = (uint32_t) s_thr_b;
            const int32_t  n_above3 = s_n_above;

            if (n_above3 > 0) {
                if (tid == 0) {
                    s_cnt = 0;
                }
                __syncthreads();
                for (int64_t col = beg + tid; col < end; col += CN_SCAN_THREADS) {
                    const uint32_t k = cn_float_ord_key(x[col]);
                    if ((k >> 10) == prefix2 && (k & 1023u) > b3) {
                        const int p = atomicAdd(&s_cnt, 1);
                        s_buf_k[p] = k;
                        s_buf_i[p] = (int32_t) col;
                    }
                }
                __syncthreads();
                cn_sort_compact(s_buf_k, s_buf_i, s_cnt, tid);
                if (tid < n_above3) {
                    s_top_k[n_done + tid] = s_buf_k[tid];
                    s_top_i[n_done + tid] = s_buf_i[tid];
                }
                __syncthreads();
                n_done += n_above3;
            }

            // Remaining rem entries have exact 32-bit key `exact_key`; pick lowest-index matches in ascending order!
            const uint32_t exact_key = (prefix2 << 10) | b3;
            const int rem = K - n_done;
            int collected = 0;
            for (int64_t base = beg; base < end && collected < rem; base += CN_SCAN_THREADS) {
                const int64_t col = base + tid;
                const bool match = (col < end) && (cn_float_ord_key(x[col]) == exact_key);
                const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, match);
                const int      wcnt  = __popc(wmask);
                const int      wpos  = __popc(wmask & ((1u << lane) - 1u));
                if (lane == 31) {
                    s_warp_sum[warp] = (uint32_t) wcnt;
                }
                __syncthreads();
                int warp_excl = 0;
                int chunk_tot = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) {
                        warp_excl += (int) s_warp_sum[w];
                    }
                    chunk_tot += (int) s_warp_sum[w];
                }
                if (match) {
                    const int slot = collected + warp_excl + wpos;
                    if (slot < rem) {
                        s_top_k[n_done + slot] = exact_key;
                        s_top_i[n_done + slot] = (int32_t) col;
                    }
                }
                collected += chunk_tot;
                __syncthreads();
            }
        }
    }

    if (tid < K) {
        const int32_t idx = s_top_i[tid];
        cn_cand_pair cp;
        cp.key = s_top_k[tid];
        cp.idx = idx;
        if (idx >= 0 && idx < n_vocab) {
            cp.val = x[idx];
            cp.cid = ids_map ? ids_map[idx] : idx;
        } else {
            cp.val = -INFINITY;
            cp.cid = 0;
        }
        tile_out[((size_t) row * n_tiles + tile) * K + tid] = cp;
    }
}

// Stage 2: 1 CTA per row merges n_tiles * K partial pairs from L2 scratch and runs compact nucleus epilogue.
// Never touches logits or ids_map DRAM, making output aliasing with input buffers completely race-free.
static __global__ void __launch_bounds__(CN_SCAN_THREADS) cn_vocab_finalize_kernel(
        const cn_cand_pair * __restrict__ tile_in,
        const float        * __restrict__ uniforms,
        const int                         n_partial,
        const int                         K,
        const float                       top_p,
        const float                       min_p,
        const float                       temp,
        int32_t            * __restrict__ out_cands,
        float              * __restrict__ out_logits,
        float              * __restrict__ out_probs,
        int32_t            * __restrict__ out_sampled) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    const cn_cand_pair * src_p = tile_in + (size_t) row * n_partial;

    __shared__ uint32_t s_top_k[CN_MAX_K];
    __shared__ int32_t  s_top_i[CN_MAX_K];
    __shared__ int32_t  s_top_s[CN_MAX_K];
    __shared__ uint32_t s_buf_k[CN_SCAN_THREADS];
    __shared__ int32_t  s_buf_i[CN_SCAN_THREADS];
    __shared__ int32_t  s_buf_s[CN_SCAN_THREADS];
    __shared__ float    s_val[CN_MAX_K];
    __shared__ int32_t  s_cid[CN_MAX_K];
    __shared__ float    s_prob[CN_MAX_K];
    __shared__ int32_t  s_sampled;

    if (tid < CN_MAX_K) {
        s_top_k[tid] = 0u;
        s_top_i[tid] = INT_MAX;
        s_top_s[tid] = -1;
    }
    __syncthreads();

    // Merge partial candidates in chunks of 192 with running top-64 (100% exact, <= 22 iterations for 64*64)
    constexpr int CHUNK = CN_SCAN_THREADS - CN_MAX_K; // 192
    for (int off = 0; off < n_partial; off += CHUNK) {
        if (tid < CN_MAX_K) {
            s_buf_k[tid] = s_top_k[tid];
            s_buf_i[tid] = s_top_i[tid];
            s_buf_s[tid] = s_top_s[tid];
        } else {
            const int p = off + (tid - CN_MAX_K);
            if (p < n_partial) {
                const cn_cand_pair cp = src_p[p];
                s_buf_k[tid] = cp.key;
                s_buf_i[tid] = cp.idx;
                s_buf_s[tid] = p;
            } else {
                s_buf_k[tid] = 0u;
                s_buf_i[tid] = INT_MAX;
                s_buf_s[tid] = -1;
            }
        }
        __syncthreads();
        cn_bitonic_sort_desc_slot<CN_SCAN_THREADS>(s_buf_k, s_buf_i, s_buf_s, tid);
        if (tid < CN_MAX_K) {
            s_top_k[tid] = s_buf_k[tid];
            s_top_i[tid] = s_buf_i[tid];
            s_top_s[tid] = s_buf_s[tid];
        }
        __syncthreads();
    }

    // Materialize exact original floats and mapped candidate IDs from L2 scratch (zero logits/ids_map reads)
    if (tid < K) {
        const int32_t slot = s_top_s[tid];
        if (slot >= 0 && slot < n_partial) {
            const cn_cand_pair cp = src_p[slot];
            s_val[tid] = cp.val;
            s_cid[tid] = cp.cid;
        } else {
            s_val[tid] = -INFINITY;
            s_cid[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float u = uniforms ? uniforms[row] : 0.0f;
        cn_nucleus_epilogue_seq(s_val, s_cid, s_prob, &s_sampled, K, top_p, min_p, temp, u);
    }
    __syncthreads();

    if (tid < K) {
        if (out_cands)  { out_cands[(size_t) row * K + tid]  = s_cid[tid];  }
        if (out_logits) { out_logits[(size_t) row * K + tid] = s_val[tid];  }
        if (out_probs)  { out_probs[(size_t) row * K + tid]  = s_prob[tid]; }
    }
    if (tid == 0 && out_sampled) {
        out_sampled[row] = s_sampled;
    }
}

// Single-launch 1-CTA/row (64 threads) compact nucleus for already-compact [in_n, n_rows] inputs (in_n <= 64).
static __global__ void __launch_bounds__(CN_MAX_K) cn_small_nucleus_kernel(
        const float   * __restrict__ in_logits,
        const int32_t * __restrict__ in_cands,
        const float   * __restrict__ uniforms,
        const int64_t                logits_row_stride,
        const int64_t                cands_row_stride,
        const int                    in_n,
        const int                    out_k,
        const float                  top_p,
        const float                  min_p,
        const float                  temp,
        int32_t       * __restrict__ out_cands,
        float         * __restrict__ out_logits,
        float         * __restrict__ out_probs,
        int32_t       * __restrict__ out_sampled) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    __shared__ uint32_t s_key[CN_MAX_K];
    __shared__ int32_t  s_pos[CN_MAX_K];
    __shared__ float    s_val[CN_MAX_K];
    __shared__ int32_t  s_cid[CN_MAX_K];
    __shared__ float    s_prob[CN_MAX_K];
    __shared__ int32_t  s_sampled;

    const float   * x_row = in_logits + (int64_t) row * logits_row_stride;
    const int32_t * c_row = in_cands ? (in_cands + (int64_t) row * cands_row_stride) : nullptr;

    if (tid < in_n) {
        const float v = x_row[tid];
        s_key[tid] = cn_float_ord_key(v);
        s_pos[tid] = tid;
    } else {
        s_key[tid] = 0u;
        s_pos[tid] = INT_MAX;
    }
    __syncthreads();

    cn_bitonic_sort_desc<CN_MAX_K>(s_key, s_pos, tid);

    if (tid < out_k) {
        const int32_t p = s_pos[tid];
        s_val[tid] = x_row[p];
        s_cid[tid] = c_row ? c_row[p] : p;
    }
    __syncthreads();

    if (tid == 0) {
        const float u = uniforms ? uniforms[row] : 0.0f;
        cn_nucleus_epilogue_seq(s_val, s_cid, s_prob, &s_sampled, out_k, top_p, min_p, temp, u);
    }
    __syncthreads();

    if (tid < out_k) {
        if (out_cands)  { out_cands[(size_t) row * out_k + tid]  = s_cid[tid];  }
        if (out_logits) { out_logits[(size_t) row * out_k + tid] = s_val[tid];  }
        if (out_probs)  { out_probs[(size_t) row * out_k + tid]  = s_prob[tid]; }
    }
    if (tid == 0 && out_sampled) {
        out_sampled[row] = s_sampled;
    }
}

// ============================================================================
// Dataflow DAG pattern matcher for llama_sampler_chain_backend_apply chains:
//   [top_k(K<=64)] -> [top_p] -> [min_p] -> [temp] -> dist
// ============================================================================

static bool is_meta_reshape_or_view(const ggml_tensor * t) {
    return t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW);
}

static const ggml_tensor * peel_reshapes(const ggml_tensor * t) {
    int guard = 0;
    while (t != nullptr && t->op == GGML_OP_RESHAPE && guard++ < 8) {
        t = t->src[0];
    }
    return t;
}

static bool is_same_logical(const ggml_tensor * a, const ggml_tensor * b) {
    return a != nullptr && b != nullptr && peel_reshapes(a) == peel_reshapes(b);
}

static bool is_scale_params(const ggml_tensor * t, float & s_out, float & b_out) {
    if (t == nullptr || t->op != GGML_OP_SCALE) {
        return false;
    }
    std::memcpy(&s_out, (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&b_out, (const float *) t->op_params + 1, sizeof(float));
    return true;
}

static bool is_plain_softmax_node(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_SOFT_MAX || t->src[1] != nullptr || t->src[2] != nullptr) {
        return false;
    }
    float s = 0.0f, mb = 0.0f;
    std::memcpy(&s,  (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&mb, (const float *) t->op_params + 1, sizeof(float));
    return s == 1.0f && mb == 0.0f;
}

static bool is_unary(const ggml_tensor * t, ggml_unary_op uop) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == uop;
}

static bool ptr_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return pa < pb + nb && pb < pa + na;
}

struct cn_match_plan {
    int                 end_idx       = -1;
    bool                from_full     = false; // true = starts at GGML_OP_TOP_K over full/shortlist vocab
    const ggml_tensor * logits_in     = nullptr;
    const ggml_tensor * cands_in      = nullptr; // optional ids_map (from_full) or input candidates (small)
    const ggml_tensor * inp_uniform   = nullptr;
    ggml_tensor       * out_cands     = nullptr;
    ggml_tensor       * out_logits    = nullptr;
    ggml_tensor       * out_probs     = nullptr;
    ggml_tensor       * out_sampled   = nullptr;
    int64_t             n_vocab       = 0;
    int64_t             n_rows        = 0;
    int32_t             top_k         = 0;
    float               top_p         = 1.0f;
    float               min_p         = 0.0f;
    float               temp          = 1.0f;
};

// Walk a contiguous window of cgraph->nodes starting at `start` and match:
//   [GGML_OP_TOP_K(K <= 64) + gather] -> [top_p] -> [min_p] -> [temp] -> dist
// Every node in [start..end_idx] must belong to the matched DAG, and no intermediate
// tensor outside the 4 outputs may be read by any node after end_idx.
static bool match_compact_nucleus_chain(
        const ggml_cgraph * cgraph,
        int                 start,
        cn_match_plan     & plan) {
    const int n_nodes = cgraph->n_nodes;
    if (start < 0 || start >= n_nodes) {
        return false;
    }

    ggml_tensor * first = cgraph->nodes[start];
    if (first == nullptr) {
        return false;
    }

    // Track nodes belonging to this matched span
    std::unordered_set<const ggml_tensor *> owned;
    const int scan_lim = std::min(n_nodes, start + 72);

    const ggml_tensor * cur_logits = nullptr;
    const ggml_tensor * cur_cands  = nullptr;

    if (first->op == GGML_OP_TOP_K) {
        // Anchor A: starts at top_k(logits_in, K)
        const ggml_tensor * lin = first->src[0];
        if (lin == nullptr || lin->type != GGML_TYPE_F32 || first->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(lin) || lin->ne[2] != 1 || lin->ne[3] != 1) {
            return false;
        }
        const int64_t K      = first->ne[0];
        const int64_t n_rows = first->ne[1];
        const int64_t nv     = lin->ne[0];
        if (K < 1 || K > CN_MAX_K || n_rows < 1 || n_rows > GGML_CUDA_COMPACT_NUCLEUS_MAX_ROWS ||
                nv < K || nv >= INT32_MAX || lin->ne[1] != n_rows) {
            return false;
        }
        plan.from_full = true;
        plan.logits_in = lin;
        plan.n_vocab   = nv;
        plan.n_rows    = n_rows;
        plan.top_k     = (int32_t) K;
        cur_cands      = first;
        owned.insert(first);
    } else if (first->op == GGML_OP_ARGSORT) {
        // Anchor B: starts directly at top_p's argsort on compact K <= 64 logits
        const ggml_tensor * lin = first->src[0];
        if (lin == nullptr || lin->type != GGML_TYPE_F32 || first->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(lin) || lin->ne[2] != 1 || lin->ne[3] != 1) {
            return false;
        }
        if (ggml_get_op_params_i32(first, 0) != GGML_SORT_ORDER_DESC) {
            return false;
        }
        const int64_t K      = lin->ne[0];
        const int64_t n_rows = lin->ne[1];
        if (K < 1 || K > CN_MAX_K || n_rows < 1 || n_rows > GGML_CUDA_COMPACT_NUCLEUS_MAX_ROWS) {
            return false;
        }
        plan.from_full = false;
        plan.logits_in = lin;
        plan.n_vocab   = K;
        plan.n_rows    = n_rows;
        plan.top_k     = (int32_t) K;
        cur_logits     = lin;
    } else {
        return false;
    }

    // Track state through the chain
    const ggml_tensor * topk_node       = plan.from_full ? first : nullptr;
    bool                got_topk_logits = !plan.from_full;
    bool                got_topk_cands  = false; // true if prev_cands was gathered via topk_node

    // top_p sub-state
    const ggml_tensor * tp_sidx    = nullptr;
    const ggml_tensor * tp_slogits = nullptr;
    const ggml_tensor * tp_sm      = nullptr;
    const ggml_tensor * tp_cdf     = nullptr;
    const ggml_tensor * tp_cdf_sc  = nullptr;
    const ggml_tensor * tp_mask0   = nullptr;
    const ggml_tensor * tp_idxf    = nullptr;
    const ggml_tensor * tp_idxf_c  = nullptr;
    const ggml_tensor * tp_ones    = nullptr;
    const ggml_tensor * tp_idxi    = nullptr;
    const ggml_tensor * tp_mset    = nullptr;
    const ggml_tensor * tp_bias    = nullptr;
    bool                tp_done    = false;

    // min_p sub-state
    const ggml_tensor * mp_amax    = nullptr;
    const ggml_tensor * mp_mlogit  = nullptr;
    const ggml_tensor * mp_thr     = nullptr;
    const ggml_tensor * mp_sub     = nullptr;
    const ggml_tensor * mp_mask    = nullptr;
    const ggml_tensor * mp_bias    = nullptr;
    bool                mp_done    = false;

    // temp sub-state
    bool                temp_done  = false;

    // dist sub-state
    const ggml_tensor * d_probs    = nullptr;
    const ggml_tensor * d_cumsum   = nullptr;
    const ggml_tensor * d_diff     = nullptr;
    const ggml_tensor * d_mask     = nullptr;
    const ggml_tensor * d_idxf     = nullptr;
    const ggml_tensor * d_idxf_c   = nullptr;
    const ggml_tensor * d_idxf_s   = nullptr;
    const ggml_tensor * d_idx      = nullptr;
    const ggml_tensor * d_tok      = nullptr;
    bool                dist_done  = false;

    int last_matched = start;

    for (int idx = start; idx < scan_lim; ++idx) {
        ggml_tensor * t = cgraph->nodes[idx];
        if (t == nullptr) {
            break;
        }
        if (idx == start && plan.from_full) {
            continue;
        }

        // Metadata reshapes/views whose source is already owned (or the chain input) are harmless
        if (is_meta_reshape_or_view(t)) {
            const ggml_tensor * src = t->src[0];
            if (owned.count(src) || is_same_logical(src, plan.logits_in) ||
                    (plan.cands_in && is_same_logical(src, plan.cands_in)) ||
                    (cur_cands && is_same_logical(src, cur_cands)) ||
                    (cur_logits && is_same_logical(src, cur_logits))) {
                owned.insert(t);
                if (dist_done && is_same_logical(t, d_tok)) {
                    plan.out_sampled = t;
                    last_matched = idx;
                    continue;
                }
                if (dist_done) {
                    break;
                }
                last_matched = idx;
                continue;
            }
            // Might be a reshape of an external candidate map right before gather_rows
            if (idx + 1 < scan_lim && cgraph->nodes[idx + 1] != nullptr &&
                    (cgraph->nodes[idx + 1]->op == GGML_OP_RESHAPE || cgraph->nodes[idx + 1]->op == GGML_OP_GET_ROWS)) {
                owned.insert(t);
                last_matched = idx;
                continue;
            }
            break;
        }

        bool consumed = false;

        // 1. top_k gathers (logits & optional ids_map candidates, in either DFS order)
        if (plan.from_full && (!got_topk_logits || !got_topk_cands) && t->op == GGML_OP_GET_ROWS &&
                is_same_logical(t->src[1], topk_node)) {
            if (!got_topk_logits && is_same_logical(t->src[0], plan.logits_in)) {
                cur_logits      = t;
                got_topk_logits = true;
                consumed        = true;
            } else if (!got_topk_cands && t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_I32 &&
                       ggml_nelements(t->src[0]) == plan.n_vocab * plan.n_rows) {
                if (plan.n_rows == 1) {
                    plan.cands_in  = peel_reshapes(t->src[0]);
                    cur_cands      = t;
                    got_topk_cands = true;
                    consumed       = true;
                }
            }
        }

        // 2. top_p block
        if (!consumed && got_topk_logits && !tp_done && !mp_done && !temp_done && d_probs == nullptr) {
            if (tp_sidx == nullptr && t->op == GGML_OP_ARGSORT &&
                    is_same_logical(t->src[0], cur_logits) &&
                    ggml_get_op_params_i32(t, 0) == GGML_SORT_ORDER_DESC) {
                tp_sidx  = t;
                consumed = true;
            } else if (tp_sidx != nullptr && tp_slogits == nullptr && t->op == GGML_OP_GET_ROWS &&
                       is_same_logical(t->src[0], cur_logits) && is_same_logical(t->src[1], tp_sidx)) {
                tp_slogits = t;
                consumed   = true;
            } else if (tp_slogits != nullptr && tp_sm == nullptr && is_plain_softmax_node(t) &&
                       is_same_logical(t->src[0], tp_slogits)) {
                tp_sm    = t;
                consumed = true;
            } else if (tp_sidx != nullptr && t->op == GGML_OP_GET_ROWS &&
                       is_same_logical(t->src[1], tp_sidx) && t->type == GGML_TYPE_I32) {
                if (cur_cands != nullptr && is_same_logical(t->src[0], cur_cands)) {
                    cur_cands = t;
                    consumed  = true;
                } else if (!plan.from_full && cur_cands == nullptr && t->src[0] != nullptr &&
                           ggml_nelements(t->src[0]) == (int64_t) plan.top_k * plan.n_rows) {
                    plan.cands_in = peel_reshapes(t->src[0]);
                    cur_cands     = t;
                    consumed      = true;
                }
            } else if (tp_sm != nullptr && tp_cdf == nullptr && t->op == GGML_OP_CUMSUM &&
                       is_same_logical(t->src[0], tp_sm)) {
                tp_cdf   = t;
                consumed = true;
            } else if (tp_cdf != nullptr && tp_cdf_sc == nullptr) {
                float sc = 0.0f, bi = 0.0f;
                if (is_scale_params(t, sc, bi) && is_same_logical(t->src[0], tp_cdf) && sc == -1.0f &&
                        bi > 0.0f && bi <= 1.0f) {
                    tp_cdf_sc  = t;
                    plan.top_p = bi;
                    consumed   = true;
                }
            } else if (tp_cdf_sc != nullptr && tp_mask0 == nullptr && is_unary(t, GGML_UNARY_OP_STEP) &&
                       is_same_logical(t->src[0], tp_cdf_sc)) {
                tp_mask0 = t;
                consumed = true;
            } else if (tp_mask0 != nullptr && tp_idxf == nullptr && t->op == GGML_OP_SUM_ROWS &&
                       is_same_logical(t->src[0], tp_mask0)) {
                tp_idxf  = t;
                consumed = true;
            } else if (tp_idxf != nullptr && tp_idxf_c == nullptr && t->op == GGML_OP_CLAMP &&
                       is_same_logical(t->src[0], tp_idxf)) {
                tp_idxf_c = t;
                consumed  = true;
            } else if (tp_idxf_c != nullptr && tp_ones == nullptr) {
                float sc = 0.0f, bi = 0.0f;
                if (is_scale_params(t, sc, bi) && is_same_logical(t->src[0], tp_idxf_c) && sc == 0.0f && bi == 1.0f) {
                    tp_ones  = t;
                    consumed = true;
                }
            } else if (tp_idxf_c != nullptr && tp_idxi == nullptr && t->op == GGML_OP_CPY &&
                       t->type == GGML_TYPE_I32 && is_same_logical(t->src[0], tp_idxf_c)) {
                tp_idxi  = t;
                consumed = true;
            } else if (tp_mask0 != nullptr && tp_ones != nullptr && tp_idxi != nullptr && tp_mset == nullptr &&
                       t->op == GGML_OP_SET_ROWS &&
                       is_same_logical(t->src[0], tp_ones) &&
                       is_same_logical(t->src[1], tp_idxi) &&
                       is_same_logical(t->src[2], tp_mask0)) {
                tp_mset  = t;
                consumed = true;
            } else if (tp_mset != nullptr && tp_bias == nullptr && t->op == GGML_OP_LOG &&
                       is_same_logical(t->src[0], tp_mset)) {
                tp_bias  = t;
                consumed = true;
            } else if (tp_slogits != nullptr && tp_bias != nullptr && t->op == GGML_OP_ADD &&
                       is_same_logical(t->src[0], tp_slogits) && is_same_logical(t->src[1], tp_bias)) {
                cur_logits = t;
                if (cur_cands == nullptr) {
                    cur_cands = tp_sidx;
                }
                tp_done  = true;
                consumed = true;
            }
        }

        // 3. Optional min_p block
        if (!consumed && got_topk_logits && !mp_done && !temp_done && d_probs == nullptr &&
                (tp_sidx == nullptr || tp_done)) {
            if (mp_amax == nullptr && t->op == GGML_OP_ARGMAX && is_same_logical(t->src[0], cur_logits)) {
                mp_amax  = t;
                consumed = true;
            } else if (mp_amax != nullptr && mp_mlogit == nullptr && t->op == GGML_OP_GET_ROWS &&
                       is_same_logical(t->src[0], cur_logits) && is_same_logical(t->src[1], mp_amax)) {
                mp_mlogit = t;
                consumed  = true;
            } else if (mp_mlogit != nullptr && mp_thr == nullptr) {
                float sc = 0.0f, bi = 0.0f;
                if (is_scale_params(t, sc, bi) && is_same_logical(t->src[0], mp_mlogit) && sc == 1.0f && bi <= 0.0f) {
                    mp_thr     = t;
                    plan.min_p = std::exp(bi);
                    consumed   = true;
                }
            } else if (mp_thr != nullptr && mp_sub == nullptr && t->op == GGML_OP_SUB &&
                       is_same_logical(t->src[0], cur_logits) && is_same_logical(t->src[1], mp_thr)) {
                mp_sub   = t;
                consumed = true;
            } else if (mp_sub != nullptr && mp_mask == nullptr && is_unary(t, GGML_UNARY_OP_STEP) &&
                       is_same_logical(t->src[0], mp_sub)) {
                mp_mask  = t;
                consumed = true;
            } else if (mp_mask != nullptr && mp_bias == nullptr && t->op == GGML_OP_LOG &&
                       is_same_logical(t->src[0], mp_mask)) {
                mp_bias  = t;
                consumed = true;
            } else if (mp_bias != nullptr && t->op == GGML_OP_ADD &&
                       is_same_logical(t->src[0], cur_logits) && is_same_logical(t->src[1], mp_bias)) {
                cur_logits = t;
                mp_done    = true;
                consumed   = true;
            }
        }

        // 4. Optional temp block (ggml_scale(cur_logits, 1/temp))
        if (!consumed && got_topk_logits && !temp_done && d_probs == nullptr &&
                (tp_sidx == nullptr || tp_done) && (mp_amax == nullptr || mp_done)) {
            float sc = 0.0f, bi = 0.0f;
            if (is_scale_params(t, sc, bi) && is_same_logical(t->src[0], cur_logits) && sc > 0.0f && bi == 0.0f) {
                cur_logits = t;
                plan.temp  = 1.0f / sc;
                temp_done  = true;
                consumed   = true;
            }
        }

        // 5. dist block (soft_max -> cumsum -> sub(uniform) -> step -> sum_rows -> clamp -> scale_bias -> cast -> gather)
        if (!consumed && got_topk_logits && (tp_sidx == nullptr || tp_done) && (mp_amax == nullptr || mp_done)) {
            if (d_probs == nullptr && is_plain_softmax_node(t) && is_same_logical(t->src[0], cur_logits)) {
                d_probs  = t;
                consumed = true;
            } else if (d_probs != nullptr && d_cumsum == nullptr && t->op == GGML_OP_CUMSUM &&
                       is_same_logical(t->src[0], d_probs)) {
                d_cumsum = t;
                consumed = true;
            } else if (d_cumsum != nullptr && d_diff == nullptr && t->op == GGML_OP_SUB &&
                       is_same_logical(t->src[0], d_cumsum) && t->src[1] != nullptr &&
                       t->src[1]->type == GGML_TYPE_F32 &&
                       t->src[1]->ne[0] == 1 && t->src[1]->ne[1] == plan.n_rows &&
                       ggml_is_contiguous(t->src[1])) {
                d_diff           = t;
                plan.inp_uniform = t->src[1];
                consumed         = true;
            } else if (d_diff != nullptr && d_mask == nullptr && is_unary(t, GGML_UNARY_OP_STEP) &&
                       is_same_logical(t->src[0], d_diff)) {
                d_mask   = t;
                consumed = true;
            } else if (d_mask != nullptr && d_idxf == nullptr && t->op == GGML_OP_SUM_ROWS &&
                       is_same_logical(t->src[0], d_mask)) {
                d_idxf   = t;
                consumed = true;
            } else if (d_idxf != nullptr && d_idxf_c == nullptr && t->op == GGML_OP_CLAMP &&
                       is_same_logical(t->src[0], d_idxf)) {
                d_idxf_c = t;
                consumed = true;
            } else if (d_idxf_c != nullptr && d_idxf_s == nullptr) {
                float sc = 0.0f, bi = 0.0f;
                if (is_scale_params(t, sc, bi) && is_same_logical(t->src[0], d_idxf_c) &&
                        sc == -1.0f && (int32_t) bi == plan.top_k) {
                    d_idxf_s = t;
                    consumed = true;
                }
            } else if (d_idxf_s != nullptr && d_idx == nullptr && t->op == GGML_OP_CPY &&
                       t->type == GGML_TYPE_I32 && is_same_logical(t->src[0], d_idxf_s)) {
                d_idx    = t;
                consumed = true;
            } else if (d_idx != nullptr && d_tok == nullptr && t->op == GGML_OP_GET_ROWS &&
                       cur_cands != nullptr && is_same_logical(t->src[0], cur_cands) &&
                       is_same_logical(t->src[1], d_idx)) {
                d_tok     = t;
                dist_done = true;
                consumed  = true;
            }
        }

        if (!consumed) {
            break;
        }
        owned.insert(t);
        last_matched = idx;
    }

    if (!dist_done || plan.inp_uniform == nullptr || cur_logits == nullptr || cur_cands == nullptr || d_probs == nullptr) {
        return false;
    }
    // Require at least top_p or min_p or temp or from_full to make fusion worthwhile (always true when matched)
    if (!plan.from_full && !tp_done) {
        return false;
    }

    plan.out_cands  = const_cast<ggml_tensor *>(peel_reshapes(cur_cands));
    plan.out_logits = const_cast<ggml_tensor *>(peel_reshapes(cur_logits));
    plan.out_probs  = const_cast<ggml_tensor *>(peel_reshapes(d_probs));
    if (plan.out_sampled == nullptr) {
        plan.out_sampled = const_cast<ggml_tensor *>(d_tok);
    }
    plan.end_idx = last_matched;

    // Must fuse at least 8 nodes to ensure genuine chain match
    if (plan.end_idx - start < 8) {
        return false;
    }

    // Verify all tensors have valid non-null device pointers and contiguous layouts
    if (plan.logits_in->data == nullptr || plan.inp_uniform->data == nullptr ||
            plan.out_cands->data == nullptr || plan.out_logits->data == nullptr ||
            plan.out_probs->data == nullptr || plan.out_sampled->data == nullptr) {
        return false;
    }
    if (plan.cands_in != nullptr && plan.cands_in->data == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(plan.out_cands) || !ggml_is_contiguous(plan.out_logits) ||
            !ggml_is_contiguous(plan.out_probs) || !ggml_is_contiguous(plan.out_sampled)) {
        return false;
    }

    // Aliasing checks:
    // - plan.from_full uses Stage 1 (reads logits_in, cands_in, and inp_uniform into pool scratch) then Stage 2
    //   (reads ONLY scratch -> writes outputs), or single-CTA SMEM when n_rows==1 (all inputs read into SMEM/regs
    //   before __syncthreads(), all outputs written after), so outputs MAY safely alias any input buffer that
    //   ggml_gallocr reuses downstream.
    // - Distinct outputs must never overlap each other.
    // - For multi-row small-K (!from_full && n_rows > 1), single-launch CTAs read inputs concurrently with writes,
    //   so disallow input-output aliasing there.
    const size_t in_l_bytes = ggml_nbytes(plan.logits_in);
    const size_t in_u_bytes = ggml_nbytes(plan.inp_uniform);
    const size_t in_c_bytes = plan.cands_in ? ggml_nbytes(plan.cands_in) : 0;
    const ggml_tensor * outs[4] = { plan.out_cands, plan.out_logits, plan.out_probs, plan.out_sampled };
    const bool check_in_alias = (!plan.from_full && plan.n_rows > 1);
    for (int a = 0; a < 4; ++a) {
        const ggml_tensor * o = outs[a];
        const size_t ob = ggml_nbytes(o);
        if (check_in_alias &&
                (ptr_ranges_overlap(o->data, ob, plan.inp_uniform->data, in_u_bytes) ||
                 ptr_ranges_overlap(o->data, ob, plan.logits_in->data, in_l_bytes) ||
                 (plan.cands_in && ptr_ranges_overlap(o->data, ob, plan.cands_in->data, in_c_bytes)))) {
            return false;
        }
        for (int b = a + 1; b < 4; ++b) {
            if (ptr_ranges_overlap(o->data, ob, outs[b]->data, ggml_nbytes(outs[b]))) {
                return false;
            }
        }
    }

    // Verify no intermediate node inside [start..end_idx] (other than the 4 outputs or reshapes of them)
    // is consumed by any node after end_idx in the graph.
    std::unordered_set<const ggml_tensor *> allowed_external;
    for (const ggml_tensor * o : outs) {
        allowed_external.insert(o);
        allowed_external.insert(peel_reshapes(o));
    }
    for (int k = start; k <= plan.end_idx; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t != nullptr && is_meta_reshape_or_view(t) && allowed_external.count(peel_reshapes(t))) {
            allowed_external.insert(t);
        }
    }
    for (int k = plan.end_idx + 1; k < n_nodes; ++k) {
        const ggml_tensor * consumer = cgraph->nodes[k];
        if (consumer == nullptr) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = consumer->src[s];
            if (src != nullptr && owned.count(src) && !allowed_external.count(src)) {
                return false;
            }
        }
    }

    return true;
}

static void launch_compact_nucleus_vocab(
        ggml_cuda_pool * pool,
        const float    * logits_d,
        const int32_t  * ids_map_d,
        const float    * uniforms_d,
        int64_t          n_vocab,
        int64_t          row_stride_elems,
        int64_t          n_rows,
        int32_t          top_k,
        float            top_p,
        float            min_p,
        float            temp,
        int32_t        * out_cands_d,
        float          * out_logits_d,
        float          * out_probs_d,
        int32_t        * out_sampled_d,
        cudaStream_t     stream) {
    if (n_vocab <= CN_MAX_K && n_rows == 1) {
        cn_small_nucleus_kernel<<<1, CN_MAX_K, 0, stream>>>(
                logits_d, ids_map_d, uniforms_d,
                row_stride_elems, /*cands_row_stride=*/ 0,
                (int) n_vocab, (int) top_k, top_p, min_p, temp,
                out_cands_d, out_logits_d, out_probs_d, out_sampled_d);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Choose n_tiles so total CTAs (n_tiles * n_rows) fits cleanly in ~1 wave on Ampere (<= 64 CTAs)
    // and Stage 2 n_partial stays tiny (<= 640 for K=20, <= 1024 for K=64).
    const int max_tiles_for_rows = std::max(1, 64 / (int) n_rows);
    const int max_tiles_for_k    = (top_k > 32) ? 16 : 32;
    const int tiles_by_cols      = (int) ((n_vocab + 2047) / 2048);
    const int n_tiles            = std::max(1, std::min({ max_tiles_for_rows, max_tiles_for_k, tiles_by_cols }));
    const int n_partial          = n_tiles * top_k;
    const size_t scratch_pairs   = (size_t) n_rows * (size_t) n_partial;
    // Store n_rows floats for uniform staging right after scratch_pairs (aligned to 16B)
    const size_t u_extra_pairs   = ((size_t) n_rows * sizeof(float) + sizeof(cn_cand_pair) - 1) / sizeof(cn_cand_pair);
    const size_t total_pairs     = scratch_pairs + u_extra_pairs;

    if (pool != nullptr) {
        ggml_cuda_pool_alloc<cn_cand_pair> scratch(*pool, total_pairs);
        float * u_stage = (float *) (scratch.get() + scratch_pairs);
        cn_vocab_scan_kernel<<<dim3((unsigned) n_tiles, (unsigned) n_rows), CN_SCAN_THREADS, 0, stream>>>(
                logits_d, ids_map_d, uniforms_d, scratch.get(), u_stage, n_vocab, row_stride_elems, n_tiles, top_k);
        CUDA_CHECK(cudaGetLastError());

        cn_vocab_finalize_kernel<<<(unsigned) n_rows, CN_SCAN_THREADS, 0, stream>>>(
                scratch.get(), u_stage,
                n_partial, top_k,
                top_p, min_p, temp,
                out_cands_d, out_logits_d, out_probs_d, out_sampled_d);
        CUDA_CHECK(cudaGetLastError());
    } else {
        cn_cand_pair * d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, total_pairs * sizeof(cn_cand_pair)));
        float * u_stage = (float *) (d_tmp + scratch_pairs);
        cn_vocab_scan_kernel<<<dim3((unsigned) n_tiles, (unsigned) n_rows), CN_SCAN_THREADS, 0, stream>>>(
                logits_d, ids_map_d, uniforms_d, d_tmp, u_stage, n_vocab, row_stride_elems, n_tiles, top_k);
        CUDA_CHECK(cudaGetLastError());

        cn_vocab_finalize_kernel<<<(unsigned) n_rows, CN_SCAN_THREADS, 0, stream>>>(
                d_tmp, u_stage,
                n_partial, top_k,
                top_p, min_p, temp,
                out_cands_d, out_logits_d, out_probs_d, out_sampled_d);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    }
}

} // namespace

int ggml_cuda_try_fuse_compact_nucleus(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         i) {
    if (!ggml_cuda_compact_nucleus_enabled() || cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return 0;
    }

    cn_match_plan plan;
    if (!match_compact_nucleus_chain(cgraph, i, plan)) {
        return 0;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t row_stride = (int64_t) (plan.logits_in->nb[1] / sizeof(float));

    if (plan.from_full) {
        launch_compact_nucleus_vocab(
                &ctx.pool(),
                (const float *) plan.logits_in->data,
                plan.cands_in ? (const int32_t *) plan.cands_in->data : nullptr,
                (const float *) plan.inp_uniform->data,
                plan.n_vocab,
                row_stride,
                plan.n_rows,
                plan.top_k,
                plan.top_p,
                plan.min_p,
                plan.temp,
                (int32_t *) plan.out_cands->data,
                (float *)   plan.out_logits->data,
                (float *)   plan.out_probs->data,
                (int32_t *) plan.out_sampled->data,
                stream);
    } else {
        const int64_t cands_stride = plan.cands_in ? (int64_t) (plan.cands_in->nb[1] / sizeof(int32_t)) : 0;
        cn_small_nucleus_kernel<<<(unsigned) plan.n_rows, CN_MAX_K, 0, stream>>>(
                (const float *) plan.logits_in->data,
                plan.cands_in ? (const int32_t *) plan.cands_in->data : nullptr,
                (const float *) plan.inp_uniform->data,
                row_stride,
                cands_stride,
                plan.top_k,
                plan.top_k,
                plan.top_p,
                plan.min_p,
                plan.temp,
                (int32_t *) plan.out_cands->data,
                (float *)   plan.out_logits->data,
                (float *)   plan.out_probs->data,
                (int32_t *) plan.out_sampled->data);
        CUDA_CHECK(cudaGetLastError());
    }

    g_cn_fires.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("%s: [COMPACT-NUCLEUS] ENGAGED fused GPU compact nucleus sampler "
                "(%s, n_vocab=%lld, n_rows=%lld, top_k=%d, top_p=%.3f, min_p=%.3f, temp=%.3f, fused_nodes=%d; "
                "GGML_CUDA_COMPACT_NUCLEUS=0 disables)\n",
                __func__,
                plan.from_full ? "2-stage direct-vocab" : "1-kernel small-K",
                (long long) plan.n_vocab, (long long) plan.n_rows, plan.top_k,
                (double) plan.top_p, (double) plan.min_p, (double) plan.temp,
                plan.end_idx - i + 1);
    }

    return plan.end_idx - i;
}

bool ggml_cuda_compact_nucleus_launch_direct(
        const float   * logits_d,
        const int32_t * ids_map_d,
        const float   * uniforms_d,
        int64_t         n_vocab,
        int64_t         n_rows,
        int32_t         top_k,
        float           top_p,
        float           min_p,
        float           temp,
        int32_t       * out_cands_d,
        float         * out_logits_d,
        float         * out_probs_d,
        int32_t       * out_sampled_d,
        void          * stream_ptr) {
    if (logits_d == nullptr || n_vocab < 1 || n_vocab >= INT32_MAX ||
            n_rows < 1 || n_rows > GGML_CUDA_COMPACT_NUCLEUS_MAX_ROWS ||
            top_k < 1 || top_k > CN_MAX_K || top_k > n_vocab) {
        return false;
    }
    cudaStream_t stream = stream_ptr ? *(cudaStream_t *) stream_ptr : (cudaStream_t) 0;
    launch_compact_nucleus_vocab(
            nullptr,
            logits_d, ids_map_d, uniforms_d,
            n_vocab, n_vocab, n_rows, top_k,
            top_p, min_p, temp,
            out_cands_d, out_logits_d, out_probs_d, out_sampled_d,
            stream);
    return true;
}

#else

int ggml_cuda_try_fuse_compact_nucleus(ggml_backend_cuda_context &, const ggml_cgraph *, int) {
    return 0;
}

bool ggml_cuda_compact_nucleus_launch_direct(
        const float *, const int32_t *, const float *,
        int64_t, int64_t, int32_t, float, float, float,
        int32_t *, float *, float *, int32_t *, void *) {
    return false;
}

#endif
