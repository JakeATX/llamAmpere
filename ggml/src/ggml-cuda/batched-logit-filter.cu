// Single-Sync Batched GPU Logit Filter for Ampere (sm_86) and general CUDA devices.
//
// Clean-room implementation filtering up to 32 output rows directly on GPU logits in one
// batched pass and transferring one compact packed D2H buffer (~4-16 KiB for 8 verify rows)
// into pinned host memory with zero intermediate host synchronizations.
//
// Modes:
//   - TOP_K (1..64):     2-stage tile threshold-gated bitonic top-K (single read of logits, exact lowest-id tie-break)
//   - MIN_P (top_k=0):   row_max -> exact (max + logf(min_p)) warp-ballot compact -> ascending id sort (<=256 survivors)
//   - TOP_K (65..256) /
//     TOP_P (top_k=0):   11-bit radix histogram pivot -> collect (+ FP64 Z_total for top_p) -> exact sort & cutoff (<=256)
//
// Any overflow (>256 survivors), NaN/+INF logit, or FP32/FP64 top_p boundary tie sets count=-1
// so the host pulls that single row on demand for exact CPU execution.
//
// Kill switches: LLAMA_GPU_LOGIT_FILTER=0, GGML_CUDA_BATCHED_LOGIT_FILTER=0, or LLAMA_DEFAULTS=legacy.

#include "batched-logit-filter.cuh"
#include "amp-top64.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-defaults.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

static bool blf_env_is_off(const char * v) {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    return strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
           strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 ||
           strcmp(v, "no") == 0 || strcmp(v, "NO") == 0;
}

static std::atomic<uint64_t> g_blf_fires{0};

} // namespace

bool ggml_cuda_batched_logit_filter_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const char * e1 = std::getenv("LLAMA_GPU_LOGIT_FILTER");
    if (e1 != nullptr && e1[0] != '\0') {
        return !blf_env_is_off(e1);
    }
    const char * e2 = std::getenv("GGML_CUDA_BATCHED_LOGIT_FILTER");
    if (e2 != nullptr && e2[0] != '\0') {
        return !blf_env_is_off(e2);
    }
    return !ggml_defaults_legacy();
#else
    return false;
#endif
}

uint64_t ggml_cuda_batched_logit_filter_fire_count() {
    return g_blf_fires.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int BLF_THREADS       = 256;
constexpr int BLF_HIST_BINS     = 2048; // 11-bit top prefix of IEEE-754 order-preserving key
constexpr int BLF_SCRATCH_CAP   = 1024; // max candidates collected in pivot+above for exact SMEM sort
constexpr int BLF_MAX_TILES     = 64;

struct __align__(16) blf_cand {
    uint32_t key;
    int32_t  idx;
    float    val;
    int32_t  _pad;
};

struct __align__(16) blf_row_state {
    uint32_t max_key;      // atomicMax over non-banned finite ord_keys
    int32_t  count;        // compacted count (min_p) or collected count (hist)
    uint32_t flags;        // bit 0: nonfinite (NaN/+INF), bit 1: overflow
    int32_t  pivot_bin;    // 11-bit pivot bin for hist path
    double   z_total;      // FP64 sum expf(v - row_max) for top_p path
};

// Monotonic order-preserving uint32 key for IEEE-754 float:
//   NaN   -> 0x00000000u (strictly below -INFINITY)
//   -INF  -> 0x007fffffu
//   -0.0f -> 0x80000000u (canonicalized with +0.0f)
//   +INF  -> 0xff800000u
__device__ __forceinline__ uint32_t blf_float_ord_key(float v) {
    if (isnan(v)) {
        return 0x00000000u;
    }
    if (v == 0.0f) {
        return 0x80000000u;
    }
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float blf_ord_key_to_float(uint32_t key) {
    if (key == 0x80000000u) {
        return 0.0f;
    }
    const uint32_t u = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    return __uint_as_float(u);
}

__device__ __forceinline__ bool blf_better_desc(uint32_t ka, int32_t ia, uint32_t kb, int32_t ib) {
    return (ka > kb) || (ka == kb && ia < ib);
}

__device__ __forceinline__ bool blf_is_banned(
        int32_t idx, int32_t ban_cnt, int32_t ban_min, int32_t ban_max, const int32_t * s_bans) {
    if (ban_cnt <= 0 || idx < ban_min || idx > ban_max) {
        return false;
    }
    for (int i = 0; i < ban_cnt; ++i) {
        if (s_bans[i] == idx) {
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ void blf_load_bans(
        const ggml_blf_batch_params & params, int r, int tid,
        int32_t * s_bans, int32_t & ban_cnt, int32_t & ban_min, int32_t & ban_max) {
    ban_cnt = params.rows[r].ban_cnt;
    ban_min = INT_MAX;
    ban_max = INT_MIN;
    if (ban_cnt > 0) {
        const int off = params.rows[r].ban_off;
        if (tid < ban_cnt) {
            s_bans[tid] = params.bans[off + tid];
        }
        __syncthreads();
        for (int i = 0; i < ban_cnt; ++i) {
            const int32_t b = s_bans[i];
            if (b < ban_min) { ban_min = b; }
            if (b > ban_max) { ban_max = b; }
        }
    }
}

__device__ __forceinline__ void blf_align_vec4(
        const float * row_ptr, int64_t beg, int64_t end, int64_t & vec_beg, int64_t & vec_end) {
    const int64_t mis = (int64_t) ((((uintptr_t) (row_ptr + beg)) >> 2) & 3u);
    vec_beg = beg + ((4 - mis) & 3);
    if (vec_beg < end) {
        vec_end = vec_beg + ((end - vec_beg) & ~3LL);
    } else {
        vec_beg = end;
        vec_end = end;
    }
}

__device__ __forceinline__ uint8_t * blf_row_out_ptr(uint8_t * base, int r, int cap) {
    const size_t stride = sizeof(ggml_blf_row_hdr) + (size_t) cap * (sizeof(int32_t) + sizeof(float));
    return base + (size_t) r * stride;
}

// In-place shared-memory bitonic sort of 256 (key, idx, val) tuples in descending blf_better_desc order.
__device__ __forceinline__ void blf_bitonic_sort_256_desc(
        uint32_t * s_key, int32_t * s_idx, float * s_val, int tid) {
#pragma unroll
    for (int k = 2; k <= 256; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t ka = s_key[tid];
                const int32_t  ia = s_idx[tid];
                const uint32_t kb = s_key[ixj];
                const int32_t  ib = s_idx[ixj];
                const bool want_desc = ((tid & k) == 0);
                const bool b_better  = blf_better_desc(kb, ib, ka, ia);
                if (want_desc ? b_better : !b_better) {
                    const float va = s_val[tid];
                    const float vb = s_val[ixj];
                    s_key[tid] = kb; s_idx[tid] = ib; s_val[tid] = vb;
                    s_key[ixj] = ka; s_idx[ixj] = ia; s_val[ixj] = va;
                }
            }
            __syncthreads();
        }
    }
}

// In-place shared-memory bitonic sort of 256 (idx, val) pairs in ascending idx order (for exact min-p order).
__device__ __forceinline__ void blf_bitonic_sort_256_id_asc(
        int32_t * s_idx, float * s_val, int tid) {
#pragma unroll
    for (int k = 2; k <= 256; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const int32_t ia = s_idx[tid];
                const int32_t ib = s_idx[ixj];
                const bool want_asc = ((tid & k) == 0);
                const bool b_smaller = (ib < ia);
                if (want_asc ? b_smaller : !b_smaller) {
                    const float va = s_val[tid];
                    const float vb = s_val[ixj];
                    s_idx[tid] = ib; s_val[tid] = vb;
                    s_idx[ixj] = ia; s_val[ixj] = va;
                }
            }
            __syncthreads();
        }
    }
}

// In-place shared-memory bitonic sort of N (power of 2 up to 1024) elements using 256 threads.
__device__ __forceinline__ void blf_bitonic_sort_1024_desc(
        uint32_t * s_key, int32_t * s_idx, float * s_val, int n_pow2, int tid) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += BLF_THREADS) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t ka = s_key[i];
                    const int32_t  ia = s_idx[i];
                    const uint32_t kb = s_key[ixj];
                    const int32_t  ib = s_idx[ixj];
                    const bool want_desc = ((i & k) == 0);
                    const bool b_better  = blf_better_desc(kb, ib, ka, ia);
                    if (want_desc ? b_better : !b_better) {
                        const float va = s_val[i];
                        const float vb = s_val[ixj];
                        s_key[i]   = kb; s_idx[i]   = ib; s_val[i]   = vb;
                        s_key[ixj] = ka; s_idx[ixj] = ia; s_val[ixj] = va;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// =================================================================================================
// State initialization kernel (clears row states and optional histogram in one tiny launch)
// =================================================================================================
__global__ void __launch_bounds__(256) blf_init_state_kernel(
        blf_row_state * __restrict__ states,
        uint32_t      * __restrict__ hists,
        int                          n_rows,
        int                          zero_hists) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_rows) {
        states[tid].max_key   = 0u;
        states[tid].count     = 0;
        states[tid].flags     = 0u;
        states[tid].pivot_bin = 0;
        states[tid].z_total   = 0.0;
    }
    if (zero_hists && hists != nullptr) {
        const int total = n_rows * BLF_HIST_BINS;
        const int stride = gridDim.x * blockDim.x;
        for (int i = tid; i < total; i += stride) {
            hists[i] = 0u;
        }
    }
}

// =================================================================================================
// FAST PATH 1: Leading TOP_K (1 <= top_k <= 64)
//   Stage 1: multi-CTA vectorized float4 scan with threshold-gated 256-slot bitonic top-K in SMEM
//   Stage 2: 1 CTA per row merges tile top-Ks into exact packed output row
// =================================================================================================
__global__ void __launch_bounds__(BLF_THREADS, 3) blf_topk64_stage1_kernel(
        const float * __restrict__ logits_d,
        int64_t                    n_vocab,
        ggml_blf_batch_params      params,
        int                        n_tiles,
        blf_cand * __restrict__    tile_cand,
        blf_row_state * __restrict__ states) {
    const int r    = (int) blockIdx.y;
    const int tile = (int) blockIdx.x;
    if (r >= params.n_rows) {
        return;
    }
    const ggml_blf_row_req req = params.rows[r];
    if (req.mode != GGML_BLF_MODE_TOP_K || req.top_k <= 0 || req.top_k > GGML_BLF_CAP_SMALL) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K    = req.top_k < (int) n_vocab ? req.top_k : (int) n_vocab;

    __shared__ uint32_t s_key[256];
    __shared__ int32_t  s_idx[256];
    __shared__ float    s_val[256];
    __shared__ int32_t  s_bans[GGML_BLF_MAX_BANS];
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_cnt;
    __shared__ uint32_t s_thr_key;
    __shared__ int32_t  s_thr_idx;
    __shared__ uint32_t s_nf;

    s_key[tid] = 0u;
    s_idx[tid] = INT_MAX;
    s_val[tid] = -INFINITY;
    if (tid == 0) {
        s_cnt     = K;
        s_thr_key = 0u;
        s_thr_idx = INT_MAX;
        s_nf      = 0u;
    }
    int32_t ban_cnt = 0, ban_min = INT_MAX, ban_max = INT_MIN;
    blf_load_bans(params, r, tid, s_bans, ban_cnt, ban_min, ban_max);
    __syncthreads();

    auto flush_sort = [&]() {
        if (tid >= s_cnt) {
            s_key[tid] = 0u;
            s_idx[tid] = INT_MAX;
            s_val[tid] = -INFINITY;
        }
        __syncthreads();
        blf_bitonic_sort_256_desc(s_key, s_idx, s_val, tid);
        if (tid == 0) {
            s_cnt     = K;
            s_thr_key = s_key[K - 1];
            s_thr_idx = s_idx[K - 1];
        }
        __syncthreads();
    };

    auto insert_one = [&](bool active, uint32_t key, int32_t idx, float val) {
        const uint32_t thr_k = s_thr_key;
        const int32_t  thr_i = s_thr_idx;
        const bool pass = active && blf_better_desc(key, idx, thr_k, thr_i);
        if (!__syncthreads_or(pass)) {
            return;
        }

        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, pass);
        const int wpop = __popc(wmask);
        const int woff = __popc(wmask & ((1u << lane) - 1u));
        if (lane == 0) {
            s_warp_cnt[warp] = wpop;
        }
        __syncthreads();

        int block_off = 0;
        int total_pass = 0;
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                block_off += s_warp_cnt[w];
            }
            total_pass += s_warp_cnt[w];
        }
        const int my_pos = block_off + woff;

        if (s_cnt + total_pass <= 256) {
            if (pass) {
                const int dst = s_cnt + my_pos;
                s_key[dst] = key;
                s_idx[dst] = idx;
                s_val[dst] = val;
            }
            __syncthreads();
            if (tid == 0) {
                s_cnt += total_pass;
            }
            __syncthreads();
            if (s_cnt >= 192) {
                flush_sort();
            }
            return;
        }

        // Flush existing buffer first so s_cnt == K <= 64 (at least 192 free slots).
        if (s_cnt > K) {
            flush_sort();
        }
        if (K + total_pass <= 256) {
            if (pass) {
                const int dst = K + my_pos;
                s_key[dst] = key;
                s_idx[dst] = idx;
                s_val[dst] = val;
            }
            __syncthreads();
            if (tid == 0) {
                s_cnt = K + total_pass;
            }
            __syncthreads();
            flush_sort();
            return;
        }

        // Rare first-iteration case: 193..256 passing threads -> split into 2 halves (each <= 128 <= 256 - K).
        int half_cnt = 0;
        for (int w = 0; w < 4; ++w) {
            half_cnt += s_warp_cnt[w];
        }
        if (pass && tid < 128) {
            const int dst = K + my_pos;
            s_key[dst] = key;
            s_idx[dst] = idx;
            s_val[dst] = val;
        }
        __syncthreads();
        if (tid == 0) {
            s_cnt = K + half_cnt;
        }
        __syncthreads();
        flush_sort();

        const int rem_cnt = total_pass - half_cnt;
        if (pass && tid >= 128) {
            const int dst = K + (my_pos - half_cnt);
            s_key[dst] = key;
            s_idx[dst] = idx;
            s_val[dst] = val;
        }
        __syncthreads();
        if (tid == 0) {
            s_cnt = K + rem_cnt;
        }
        __syncthreads();
        flush_sort();
    };

    const float * row_ptr = logits_d + (int64_t) req.src_row * n_vocab;
    const int64_t tile_sz = (n_vocab + n_tiles - 1) / n_tiles;
    const int64_t beg     = (int64_t) tile * tile_sz;
    const int64_t end     = min(n_vocab, beg + tile_sz);

    // Align vectorized float4 loop cleanly on 16-byte address boundaries (safe for any n_vocab).
    int64_t vec_beg = 0, vec_end = 0;
    blf_align_vec4(row_ptr, beg, end, vec_beg, vec_end);

    // Scalar head (at most 3 elements)
    if (beg < min(vec_beg, end)) {
        const int64_t c = beg + tid;
        const bool ok = (c < min(vec_beg, end));
        float v = -INFINITY;
        uint32_t k = 0u;
        if (ok) {
            v = blf_is_banned((int32_t) c, ban_cnt, ban_min, ban_max, s_bans) ? -INFINITY : __ldg(row_ptr + c);
            if (isnan(v) || v == INFINITY) {
                atomicOr(&s_nf, 1u);
            }
            k = blf_float_ord_key(v);
        }
        insert_one(ok, k, (int32_t) c, v);
    }

    // Vectorized float4 main loop
    const int64_t n_vec = (vec_end > vec_beg) ? ((vec_end - vec_beg) >> 2) : 0;
    const float4 * row_v4 = reinterpret_cast<const float4 *>(row_ptr + vec_beg);
    for (int64_t base = 0; base < n_vec; base += BLF_THREADS) {
        const int64_t vi = base + tid;
        const bool ok = (vi < n_vec);
        float4 fv = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        int32_t c0 = 0;
        if (ok) {
            fv = __ldg(row_v4 + vi);
            c0 = (int32_t) (vec_beg + (vi << 2));
            if (ban_cnt > 0 && c0 + 3 >= ban_min && c0 <= ban_max) {
                if (blf_is_banned(c0 + 0, ban_cnt, ban_min, ban_max, s_bans)) { fv.x = -INFINITY; }
                if (blf_is_banned(c0 + 1, ban_cnt, ban_min, ban_max, s_bans)) { fv.y = -INFINITY; }
                if (blf_is_banned(c0 + 2, ban_cnt, ban_min, ban_max, s_bans)) { fv.z = -INFINITY; }
                if (blf_is_banned(c0 + 3, ban_cnt, ban_min, ban_max, s_bans)) { fv.w = -INFINITY; }
            }
            if (isnan(fv.x) || fv.x == INFINITY ||
                isnan(fv.y) || fv.y == INFINITY ||
                isnan(fv.z) || fv.z == INFINITY ||
                isnan(fv.w) || fv.w == INFINITY) {
                atomicOr(&s_nf, 1u);
            }
        }
        const uint32_t k0 = ok ? blf_float_ord_key(fv.x) : 0u;
        const uint32_t k1 = ok ? blf_float_ord_key(fv.y) : 0u;
        const uint32_t k2 = ok ? blf_float_ord_key(fv.z) : 0u;
        const uint32_t k3 = ok ? blf_float_ord_key(fv.w) : 0u;
        const uint32_t tk = s_thr_key;
        const int32_t  ti = s_thr_idx;
        const bool any4 = ok && (
            blf_better_desc(k0, c0 + 0, tk, ti) ||
            blf_better_desc(k1, c0 + 1, tk, ti) ||
            blf_better_desc(k2, c0 + 2, tk, ti) ||
            blf_better_desc(k3, c0 + 3, tk, ti));
        if (__syncthreads_or(any4)) {
            if (s_cnt == 0) {
                s_key[tid] = k0;
                s_idx[tid] = ok ? (c0 + 0) : INT_MAX;
                s_val[tid] = ok ? fv.x : -INFINITY;
                __syncthreads();
                if (tid == 0) {
                    s_cnt = BLF_THREADS;
                }
                __syncthreads();
                flush_sort();
            } else {
                insert_one(ok, k0, c0 + 0, fv.x);
            }
            insert_one(ok, k1, c0 + 1, fv.y);
            insert_one(ok, k2, c0 + 2, fv.z);
            insert_one(ok, k3, c0 + 3, fv.w);
        }
    }

    // Scalar tail (at most 3 elements)
    if (vec_end < end && vec_end >= beg) {
        const int64_t c = vec_end + tid;
        const bool ok = (c < end);
        float v = -INFINITY;
        uint32_t k = 0u;
        if (ok) {
            v = blf_is_banned((int32_t) c, ban_cnt, ban_min, ban_max, s_bans) ? -INFINITY : __ldg(row_ptr + c);
            if (isnan(v) || v == INFINITY) {
                atomicOr(&s_nf, 1u);
            }
            k = blf_float_ord_key(v);
        }
        insert_one(ok, k, (int32_t) c, v);
    }

    if (s_cnt > K) {
        flush_sort();
    }
    if (tid == 0 && s_nf != 0u) {
        atomicOr(&states[r].flags, 1u);
    }
    if (tid < K) {
        const size_t out_off = ((size_t) r * (size_t) n_tiles + (size_t) tile) * (size_t) GGML_BLF_CAP_SMALL + (size_t) tid;
        blf_cand cd;
        cd.key  = s_key[tid];
        cd.idx  = s_idx[tid];
        cd.val  = s_val[tid];
        cd._pad = 0;
        tile_cand[out_off] = cd;
    }
}

__global__ void __launch_bounds__(BLF_THREADS, 4) blf_topk64_stage2_kernel(
        int64_t                         n_vocab,
        ggml_blf_batch_params           params,
        int                             n_tiles,
        const blf_cand * __restrict__   tile_cand,
        const blf_row_state * __restrict__ states,
        uint8_t * __restrict__          out_base) {
    const int r = (int) blockIdx.x;
    if (r >= params.n_rows) {
        return;
    }
    const ggml_blf_row_req req = params.rows[r];
    if (req.mode != GGML_BLF_MODE_TOP_K || req.top_k <= 0 || req.top_k > GGML_BLF_CAP_SMALL) {
        return;
    }
    const int tid = threadIdx.x;
    const int K   = req.top_k < (int) n_vocab ? req.top_k : (int) n_vocab;

    uint8_t * row_bytes = blf_row_out_ptr(out_base, r, params.out_cap);
    ggml_blf_row_hdr * hdr = reinterpret_cast<ggml_blf_row_hdr *>(row_bytes);

    if ((states[r].flags & 1u) != 0u) {
        if (tid == 0) {
            hdr->count     = -1;
            hdr->flags     = GGML_BLF_FLAG_FALLBACK;
            hdr->max_logit = -INFINITY;
            hdr->cap       = params.out_cap;
        }
        return;
    }

    __shared__ uint32_t s_key[256];
    __shared__ int32_t  s_idx[256];
    __shared__ float    s_val[256];

    s_key[tid] = 0u;
    s_idx[tid] = INT_MAX;
    s_val[tid] = -INFINITY;
    __syncthreads();

    const int total = n_tiles * K;
    const size_t row_tile_base = (size_t) r * (size_t) n_tiles * (size_t) GGML_BLF_CAP_SMALL;
    for (int base = 0; base < total; base += 192) {
        if (tid >= 64) {
            const int pos = base + (tid - 64);
            if (pos < total) {
                const int t_i = pos / K;
                const int k_i = pos - t_i * K;
                const blf_cand cd = tile_cand[row_tile_base + (size_t) t_i * GGML_BLF_CAP_SMALL + k_i];
                s_key[tid] = cd.key;
                s_idx[tid] = cd.idx;
                s_val[tid] = cd.val;
            } else {
                s_key[tid] = 0u;
                s_idx[tid] = INT_MAX;
                s_val[tid] = -INFINITY;
            }
        }
        __syncthreads();
        blf_bitonic_sort_256_desc(s_key, s_idx, s_val, tid);
        if (tid >= K && tid < 64) {
            s_key[tid] = 0u;
            s_idx[tid] = INT_MAX;
            s_val[tid] = -INFINITY;
        }
        __syncthreads();
    }

    int32_t * out_ids = reinterpret_cast<int32_t *>(row_bytes + sizeof(ggml_blf_row_hdr));
    float   * out_val = reinterpret_cast<float *>(row_bytes + sizeof(ggml_blf_row_hdr) + (size_t) params.out_cap * sizeof(int32_t));
    if (tid < K) {
        out_ids[tid] = s_idx[tid];
        out_val[tid] = s_val[tid];
    }
    if (tid == 0) {
        hdr->count     = K;
        hdr->flags     = GGML_BLF_FLAG_SORTED_DESC | GGML_BLF_FLAG_TOP_K_DONE;
        hdr->max_logit = s_val[0];
        hdr->cap       = params.out_cap;
    }
}

// =================================================================================================
// FAST PATH 2: Leading MIN_P (top_k == 0, 0 < min_p <= 1.0, min_keep <= 1)
//   Stage 1: vectorized float4 scan computes exact non-banned row_max (ord_key atomicMax)
//   Stage 2: vectorized float4 scan compacts all logit >= row_max + logf(min_p) via warp ballot
//   Stage 3: 1 CTA/row checks overflow (<=256) and sorts survivors by ascending token ID (bit-exact to PR #286)
// =================================================================================================
__global__ void __launch_bounds__(BLF_THREADS, 4) blf_minp_stage1_kernel(
        const float * __restrict__   logits_d,
        int64_t                      n_vocab,
        ggml_blf_batch_params        params,
        int                          n_tiles,
        blf_row_state * __restrict__ states) {
    const int r    = (int) blockIdx.y;
    const int tile = (int) blockIdx.x;
    if (r >= params.n_rows || params.rows[r].mode != GGML_BLF_MODE_MIN_P) {
        return;
    }
    const ggml_blf_row_req req = params.rows[r];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t  s_bans[GGML_BLF_MAX_BANS];
    __shared__ uint32_t s_wmax[8];
    int32_t ban_cnt = 0, ban_min = INT_MAX, ban_max = INT_MIN;
    blf_load_bans(params, r, tid, s_bans, ban_cnt, ban_min, ban_max);

    const float * row_ptr = logits_d + (int64_t) req.src_row * n_vocab;
    const int64_t tile_sz = (n_vocab + n_tiles - 1) / n_tiles;
    const int64_t beg     = (int64_t) tile * tile_sz;
    const int64_t end     = min(n_vocab, beg + tile_sz);
    int64_t vec_beg = 0, vec_end = 0;
    blf_align_vec4(row_ptr, beg, end, vec_beg, vec_end);

    uint32_t local_max = 0u;
    uint32_t local_nf  = 0u;

    auto upd = [&](int32_t c, float v) {
        if (ban_cnt > 0 && blf_is_banned(c, ban_cnt, ban_min, ban_max, s_bans)) {
            return;
        }
        if (isnan(v) || v == INFINITY) {
            local_nf = 1u;
            return;
        }
        const uint32_t k = blf_float_ord_key(v);
        if (k > local_max) {
            local_max = k;
        }
    };

    for (int64_t c = beg + tid; c < min(vec_beg, end); c += BLF_THREADS) {
        upd((int32_t) c, __ldg(row_ptr + c));
    }
    if (vec_end > vec_beg) {
        const int64_t n_vec = (vec_end - vec_beg) >> 2;
        const float4 * v4 = reinterpret_cast<const float4 *>(row_ptr + vec_beg);
        for (int64_t vi = tid; vi < n_vec; vi += BLF_THREADS) {
            const float4 fv = __ldg(v4 + vi);
            const int32_t c0 = (int32_t) (vec_beg + (vi << 2));
            upd(c0 + 0, fv.x);
            upd(c0 + 1, fv.y);
            upd(c0 + 2, fv.z);
            upd(c0 + 3, fv.w);
        }
    }
    for (int64_t c = max(vec_end, beg) + tid; c < end; c += BLF_THREADS) {
        upd((int32_t) c, __ldg(row_ptr + c));
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max = max(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        local_nf |= __shfl_xor_sync(0xFFFFFFFFu, local_nf, off);
    }
    if (lane == 0) {
        s_wmax[warp] = local_max;
        if (local_nf) {
            atomicOr(&states[r].flags, 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t bmax = 0u;
        for (int w = 0; w < 8; ++w) {
            bmax = max(bmax, s_wmax[w]);
        }
        if (bmax > 0u) {
            atomicMax(&states[r].max_key, bmax);
        }
    }
}

__global__ void __launch_bounds__(BLF_THREADS, 4) blf_minp_stage2_kernel(
        const float * __restrict__   logits_d,
        int64_t                      n_vocab,
        ggml_blf_batch_params        params,
        int                          n_tiles,
        blf_row_state * __restrict__ states,
        uint8_t * __restrict__       out_base) {
    const int r    = (int) blockIdx.y;
    const int tile = (int) blockIdx.x;
    if (r >= params.n_rows || params.rows[r].mode != GGML_BLF_MODE_MIN_P) {
        return;
    }
    const uint32_t st_flags = states[r].flags;
    const uint32_t max_key  = states[r].max_key;
    if ((st_flags & 1u) != 0u || max_key <= 0x007FFFFFu) {
        return; // non-finite or all -INF -> finalize emits fallback
    }

    const ggml_blf_row_req req = params.rows[r];
    const float max_logit = blf_ord_key_to_float(max_key);
    const float min_logit = max_logit + logf(req.min_p);
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    __shared__ int32_t s_bans[GGML_BLF_MAX_BANS];
    int32_t ban_cnt = 0, ban_min = INT_MAX, ban_max = INT_MIN;
    blf_load_bans(params, r, tid, s_bans, ban_cnt, ban_min, ban_max);

    uint8_t * row_bytes = blf_row_out_ptr(out_base, r, params.out_cap);
    int32_t * out_ids   = reinterpret_cast<int32_t *>(row_bytes + sizeof(ggml_blf_row_hdr));
    float   * out_val   = reinterpret_cast<float *>(row_bytes + sizeof(ggml_blf_row_hdr) + (size_t) params.out_cap * sizeof(int32_t));
    const int cap       = params.out_cap;

    auto emit_warp = [&](bool keep, int32_t idx, float val) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask == 0u) {
            return;
        }
        const int pop = __popc(mask);
        const int off = __popc(mask & ((1u << lane) - 1u));
        int base_pos = 0;
        if (lane == 0) {
            base_pos = atomicAdd(&states[r].count, pop);
        }
        base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0);
        if (keep) {
            const int dst = base_pos + off;
            if (dst < cap) {
                out_ids[dst] = idx;
                out_val[dst] = val;
            }
        }
    };

    const float * row_ptr = logits_d + (int64_t) req.src_row * n_vocab;
    const int64_t tile_sz = (n_vocab + n_tiles - 1) / n_tiles;
    const int64_t beg     = (int64_t) tile * tile_sz;
    const int64_t end     = min(n_vocab, beg + tile_sz);
    int64_t vec_beg = 0, vec_end = 0;
    blf_align_vec4(row_ptr, beg, end, vec_beg, vec_end);

    if (beg < min(vec_beg, end)) {
        const int64_t c = beg + tid;
        const bool ok = (c < min(vec_beg, end));
        float v = -INFINITY;
        bool keep = false;
        if (ok && !blf_is_banned((int32_t) c, ban_cnt, ban_min, ban_max, s_bans)) {
            v = __ldg(row_ptr + c);
            keep = (v >= min_logit);
        }
        emit_warp(keep, (int32_t) c, v);
    }

    if (vec_end > vec_beg) {
        const int64_t n_vec = (vec_end - vec_beg) >> 2;
        const float4 * v4 = reinterpret_cast<const float4 *>(row_ptr + vec_beg);
        for (int64_t base = 0; base < n_vec; base += BLF_THREADS) {
            const int64_t vi = base + tid;
            const bool ok = (vi < n_vec);
            float4 fv = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            int32_t c0 = 0;
            bool k0 = false, k1 = false, k2 = false, k3 = false;
            if (ok) {
                fv = __ldg(v4 + vi);
                c0 = (int32_t) (vec_beg + (vi << 2));
                if (ban_cnt > 0 && c0 + 3 >= ban_min && c0 <= ban_max) {
                    if (blf_is_banned(c0 + 0, ban_cnt, ban_min, ban_max, s_bans)) { fv.x = -INFINITY; }
                    if (blf_is_banned(c0 + 1, ban_cnt, ban_min, ban_max, s_bans)) { fv.y = -INFINITY; }
                    if (blf_is_banned(c0 + 2, ban_cnt, ban_min, ban_max, s_bans)) { fv.z = -INFINITY; }
                    if (blf_is_banned(c0 + 3, ban_cnt, ban_min, ban_max, s_bans)) { fv.w = -INFINITY; }
                }
                k0 = (fv.x >= min_logit);
                k1 = (fv.y >= min_logit);
                k2 = (fv.z >= min_logit);
                k3 = (fv.w >= min_logit);
            }
            emit_warp(k0, c0 + 0, fv.x);
            emit_warp(k1, c0 + 1, fv.y);
            emit_warp(k2, c0 + 2, fv.z);
            emit_warp(k3, c0 + 3, fv.w);
        }
    }

    if (vec_end < end && vec_end >= beg) {
        const int64_t c = vec_end + tid;
        const bool ok = (c < end);
        float v = -INFINITY;
        bool keep = false;
        if (ok && !blf_is_banned((int32_t) c, ban_cnt, ban_min, ban_max, s_bans)) {
            v = __ldg(row_ptr + c);
            keep = (v >= min_logit);
        }
        emit_warp(keep, (int32_t) c, v);
    }
}

__global__ void __launch_bounds__(BLF_THREADS, 4) blf_minp_finalize_kernel(
        ggml_blf_batch_params              params,
        const blf_row_state * __restrict__ states,
        uint8_t * __restrict__             out_base) {
    const int r = (int) blockIdx.x;
    if (r >= params.n_rows || params.rows[r].mode != GGML_BLF_MODE_MIN_P) {
        return;
    }
    const int tid = threadIdx.x;
    uint8_t * row_bytes = blf_row_out_ptr(out_base, r, params.out_cap);
    ggml_blf_row_hdr * hdr = reinterpret_cast<ggml_blf_row_hdr *>(row_bytes);

    const uint32_t st_flags = states[r].flags;
    const uint32_t max_key  = states[r].max_key;
    const int32_t  cnt      = states[r].count;

    if ((st_flags & 1u) != 0u || max_key <= 0x007FFFFFu || cnt <= 0 || cnt > params.out_cap) {
        if (tid == 0) {
            hdr->count     = -1;
            hdr->flags     = GGML_BLF_FLAG_FALLBACK;
            hdr->max_logit = -INFINITY;
            hdr->cap       = params.out_cap;
        }
        return;
    }

    int32_t * out_ids = reinterpret_cast<int32_t *>(row_bytes + sizeof(ggml_blf_row_hdr));
    float   * out_val = reinterpret_cast<float *>(row_bytes + sizeof(ggml_blf_row_hdr) + (size_t) params.out_cap * sizeof(int32_t));

    __shared__ int32_t s_idx[256];
    __shared__ float   s_val[256];
    if (tid < cnt) {
        s_idx[tid] = out_ids[tid];
        s_val[tid] = out_val[tid];
    } else {
        s_idx[tid] = INT_MAX;
        s_val[tid] = -INFINITY;
    }
    __syncthreads();

    blf_bitonic_sort_256_id_asc(s_idx, s_val, tid);

    if (tid < cnt) {
        out_ids[tid] = s_idx[tid];
        out_val[tid] = s_val[tid];
    }
    if (tid == 0) {
        hdr->count     = cnt;
        hdr->flags     = GGML_BLF_FLAG_MIN_P_DONE;
        hdr->max_logit = blf_ord_key_to_float(max_key);
        hdr->cap       = params.out_cap;
    }
}

// =================================================================================================
// FAST PATH 3: Leading TOP_K (65..256) and Leading TOP_P (top_k == 0, min_p == 0, 0 < top_p < 1)
//   Stage 1: 11-bit radix histogram + exact row_max (warp-aggregated via __match_any_sync)
//   Stage 1b: 1 CTA/row reverse prefix sum to locate exact 11-bit pivot bin
//   Stage 2: vectorized float4 collect of elements >= pivot_bin (+ FP64 Z_total for top_p)
//   Stage 3: 1 CTA/row exact SMEM bitonic sort + exact top_k / top_p cutoff (fallback on >256 or boundary tie)
// =================================================================================================
__device__ __forceinline__ bool blf_row_uses_hist(const ggml_blf_row_req & req) {
    return (req.mode == GGML_BLF_MODE_TOP_K && req.top_k > GGML_BLF_CAP_SMALL && req.top_k <= GGML_BLF_MAX_KEEP) ||
           (req.mode == GGML_BLF_MODE_TOP_P);
}

__global__ void __launch_bounds__(BLF_THREADS, 2) blf_hist_stage1_kernel(
        const float * __restrict__   logits_d,
        int64_t                      n_vocab,
        ggml_blf_batch_params        params,
        int                          n_tiles,
        uint32_t * __restrict__      hists,
        blf_row_state * __restrict__ states) {
    const int r    = (int) blockIdx.y;
    const int tile = (int) blockIdx.x;
    if (r >= params.n_rows || !blf_row_uses_hist(params.rows[r])) {
        return;
    }
    const ggml_blf_row_req req = params.rows[r];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[BLF_HIST_BINS];
    __shared__ int32_t  s_bans[GGML_BLF_MAX_BANS];
    __shared__ uint32_t s_wmax[8];

#pragma unroll
    for (int i = tid; i < BLF_HIST_BINS; i += BLF_THREADS) {
        s_hist[i] = 0u;
    }
    int32_t ban_cnt = 0, ban_min = INT_MAX, ban_max = INT_MIN;
    blf_load_bans(params, r, tid, s_bans, ban_cnt, ban_min, ban_max);
    __syncthreads();

    uint32_t local_max = 0u;
    uint32_t local_nf  = 0u;

    auto hist_add_warp = [&](bool valid, uint32_t bin) {
#if __CUDA_ARCH__ >= 700
        const uint32_t act = __ballot_sync(0xFFFFFFFFu, valid);
        if (act == 0u) {
            return;
        }
        if (valid) {
            const uint32_t same = __match_any_sync(act, bin);
            const int leader = __ffs(same) - 1;
            if (lane == leader) {
                atomicAdd(&s_hist[bin], (uint32_t) __popc(same));
            }
        }
#else
        if (valid) {
            atomicAdd(&s_hist[bin], 1u);
        }
#endif
    };

    auto proc_one = [&](bool ok, int32_t c, float v) {
        uint32_t bin = 0u;
        bool valid = false;
        if (ok) {
            if (ban_cnt > 0 && blf_is_banned(c, ban_cnt, ban_min, ban_max, s_bans)) {
                v = -INFINITY;
            }
            if (isnan(v) || v == INFINITY) {
                local_nf = 1u;
            } else {
                const uint32_t k = blf_float_ord_key(v);
                if (k > local_max) {
                    local_max = k;
                }
                bin   = k >> 21;
                valid = true;
            }
        }
        hist_add_warp(valid, bin);
    };

    const float * row_ptr = logits_d + (int64_t) req.src_row * n_vocab;
    const int64_t tile_sz = (n_vocab + n_tiles - 1) / n_tiles;
    const int64_t beg     = (int64_t) tile * tile_sz;
    const int64_t end     = min(n_vocab, beg + tile_sz);
    int64_t vec_beg = 0, vec_end = 0;
    blf_align_vec4(row_ptr, beg, end, vec_beg, vec_end);

    if (beg < min(vec_beg, end)) {
        const int64_t c = beg + tid;
        const bool ok = (c < min(vec_beg, end));
        proc_one(ok, (int32_t) c, ok ? __ldg(row_ptr + c) : -INFINITY);
    }
    if (vec_end > vec_beg) {
        const int64_t n_vec = (vec_end - vec_beg) >> 2;
        const float4 * v4 = reinterpret_cast<const float4 *>(row_ptr + vec_beg);
        for (int64_t base = 0; base < n_vec; base += BLF_THREADS) {
            const int64_t vi = base + tid;
            const bool ok = (vi < n_vec);
            float4 fv = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            int32_t c0 = 0;
            if (ok) {
                fv = __ldg(v4 + vi);
                c0 = (int32_t) (vec_beg + (vi << 2));
            }
            proc_one(ok, c0 + 0, fv.x);
            proc_one(ok, c0 + 1, fv.y);
            proc_one(ok, c0 + 2, fv.z);
            proc_one(ok, c0 + 3, fv.w);
        }
    }
    if (vec_end < end && vec_end >= beg) {
        const int64_t c = vec_end + tid;
        const bool ok = (c < end);
        proc_one(ok, (int32_t) c, ok ? __ldg(row_ptr + c) : -INFINITY);
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max = max(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        local_nf |= __shfl_xor_sync(0xFFFFFFFFu, local_nf, off);
    }
    if (lane == 0) {
        s_wmax[warp] = local_max;
        if (local_nf) {
            atomicOr(&states[r].flags, 1u);
        }
    }
    __syncthreads();

    uint32_t * g_hist = hists + (size_t) r * BLF_HIST_BINS;
#pragma unroll
    for (int i = tid; i < BLF_HIST_BINS; i += BLF_THREADS) {
        const uint32_t cnt = s_hist[i];
        if (cnt > 0u) {
            atomicAdd(&g_hist[i], cnt);
        }
    }
    if (tid == 0) {
        uint32_t bmax = 0u;
        for (int w = 0; w < 8; ++w) {
            bmax = max(bmax, s_wmax[w]);
        }
        if (bmax > 0u) {
            atomicMax(&states[r].max_key, bmax);
        }
    }
}

__global__ void __launch_bounds__(BLF_THREADS) blf_hist_pivot_kernel(
        int64_t                         n_vocab,
        ggml_blf_batch_params           params,
        const uint32_t * __restrict__   hists,
        blf_row_state * __restrict__    states) {
    const int r = (int) blockIdx.x;
    if (r >= params.n_rows || !blf_row_uses_hist(params.rows[r])) {
        return;
    }
    const ggml_blf_row_req req = params.rows[r];
    const int tid = threadIdx.x;

    // 1 CTA sums reverse 2048 bins into 256 chunks of 8 bins, scans chunks, finds exact pivot bin.
    __shared__ uint32_t s_chunk[256];
    const uint32_t * g_hist = hists + (size_t) r * BLF_HIST_BINS;

    // Reverse indexing: chunk 0 covers bins 2047..2040, chunk 255 covers bins 7..0.
    const int b_hi = (BLF_HIST_BINS - 1) - tid * 8;
    uint32_t csum = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        csum += g_hist[b_hi - i];
    }
    s_chunk[tid] = csum;
    __syncthreads();

    if (tid == 0) {
        const int target_k = (req.mode == GGML_BLF_MODE_TOP_K)
            ? min(req.top_k, (int) n_vocab)
            : min(GGML_BLF_MAX_KEEP, (int) n_vocab);
        uint32_t run = 0u;
        int piv = 0;
        for (int ch = 0; ch < 256; ++ch) {
            if (run + s_chunk[ch] >= (uint32_t) target_k) {
                const int bh = (BLF_HIST_BINS - 1) - ch * 8;
                for (int i = 0; i < 8; ++i) {
                    const int b = bh - i;
                    run += g_hist[b];
                    if (run >= (uint32_t) target_k) {
                        piv = b;
                        break;
                    }
                }
                break;
            }
            run += s_chunk[ch];
        }
        states[r].pivot_bin = piv;
        if (run > (uint32_t) BLF_SCRATCH_CAP) {
            states[r].flags |= 2u; // overflow: >1024 entries in pivot+above -> safe CPU fallback
        }
    }
}

__global__ void __launch_bounds__(BLF_THREADS, 4) blf_hist_collect_kernel(
        const float * __restrict__   logits_d,
        int64_t                      n_vocab,
        ggml_blf_batch_params        params,
        int                          n_tiles,
        blf_row_state * __restrict__ states,
        blf_cand * __restrict__      scratch) {
    const int r    = (int) blockIdx.y;
    const int tile = (int) blockIdx.x;
    if (r >= params.n_rows || !blf_row_uses_hist(params.rows[r])) {
        return;
    }
    const uint32_t st_flags = states[r].flags;
    const uint32_t max_key  = states[r].max_key;
    if ((st_flags & 3u) != 0u || max_key <= 0x007FFFFFu) {
        return;
    }

    const ggml_blf_row_req req = params.rows[r];
    const bool need_z    = (req.mode == GGML_BLF_MODE_TOP_P);
    const float max_l    = blf_ord_key_to_float(max_key);
    const uint32_t thr_k = ((uint32_t) states[r].pivot_bin) << 21;
    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;

    __shared__ int32_t s_bans[GGML_BLF_MAX_BANS];
    __shared__ double  s_wz[8];
    int32_t ban_cnt = 0, ban_min = INT_MAX, ban_max = INT_MIN;
    blf_load_bans(params, r, tid, s_bans, ban_cnt, ban_min, ban_max);

    blf_cand * row_scr = scratch + (size_t) r * BLF_SCRATCH_CAP;
    double local_z = 0.0;

    auto emit_warp = [&](bool keep, uint32_t key, int32_t idx, float val) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask == 0u) {
            return;
        }
        const int pop = __popc(mask);
        const int off = __popc(mask & ((1u << lane) - 1u));
        int base_pos = 0;
        if (lane == 0) {
            base_pos = atomicAdd(&states[r].count, pop);
        }
        base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0);
        if (keep) {
            const int dst = base_pos + off;
            if (dst < BLF_SCRATCH_CAP) {
                blf_cand cd;
                cd.key  = key;
                cd.idx  = idx;
                cd.val  = val;
                cd._pad = 0;
                row_scr[dst] = cd;
            }
        }
    };

    auto eval_one = [&](bool ok, int32_t c, float v) {
        bool keep = false;
        uint32_t k = 0u;
        if (ok) {
            if (ban_cnt > 0 && blf_is_banned(c, ban_cnt, ban_min, ban_max, s_bans)) {
                v = -INFINITY;
            }
            if (need_z && isfinite(v)) {
                local_z += (double) expf(v - max_l);
            }
            k = blf_float_ord_key(v);
            keep = (k >= thr_k);
        }
        emit_warp(keep, k, c, v);
    };

    const float * row_ptr = logits_d + (int64_t) req.src_row * n_vocab;
    const int64_t tile_sz = (n_vocab + n_tiles - 1) / n_tiles;
    const int64_t beg     = (int64_t) tile * tile_sz;
    const int64_t end     = min(n_vocab, beg + tile_sz);
    int64_t vec_beg = 0, vec_end = 0;
    blf_align_vec4(row_ptr, beg, end, vec_beg, vec_end);

    if (beg < min(vec_beg, end)) {
        const int64_t c = beg + tid;
        const bool ok = (c < min(vec_beg, end));
        eval_one(ok, (int32_t) c, ok ? __ldg(row_ptr + c) : -INFINITY);
    }
    if (vec_end > vec_beg) {
        const int64_t n_vec = (vec_end - vec_beg) >> 2;
        const float4 * v4 = reinterpret_cast<const float4 *>(row_ptr + vec_beg);
        for (int64_t base = 0; base < n_vec; base += BLF_THREADS) {
            const int64_t vi = base + tid;
            const bool ok = (vi < n_vec);
            float4 fv = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            int32_t c0 = 0;
            if (ok) {
                fv = __ldg(v4 + vi);
                c0 = (int32_t) (vec_beg + (vi << 2));
            }
            eval_one(ok, c0 + 0, fv.x);
            eval_one(ok, c0 + 1, fv.y);
            eval_one(ok, c0 + 2, fv.z);
            eval_one(ok, c0 + 3, fv.w);
        }
    }
    if (vec_end < end && vec_end >= beg) {
        const int64_t c = vec_end + tid;
        const bool ok = (c < end);
        eval_one(ok, (int32_t) c, ok ? __ldg(row_ptr + c) : -INFINITY);
    }

    if (need_z) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            local_z += __shfl_xor_sync(0xFFFFFFFFu, local_z, off);
        }
        if (lane == 0) {
            s_wz[warp] = local_z;
        }
        __syncthreads();
        if (tid == 0) {
            double bz = 0.0;
            for (int w = 0; w < 8; ++w) {
                bz += s_wz[w];
            }
            atomicAdd(&states[r].z_total, bz);
        }
    }
}

__global__ void __launch_bounds__(BLF_THREADS, 2) blf_hist_finalize_kernel(
        int64_t                            n_vocab,
        ggml_blf_batch_params              params,
        const blf_row_state * __restrict__ states,
        const blf_cand * __restrict__      scratch,
        uint8_t * __restrict__             out_base) {
    const int r = (int) blockIdx.x;
    if (r >= params.n_rows || !blf_row_uses_hist(params.rows[r])) {
        return;
    }
    const ggml_blf_row_req req = params.rows[r];
    const int tid = threadIdx.x;
    uint8_t * row_bytes = blf_row_out_ptr(out_base, r, params.out_cap);
    ggml_blf_row_hdr * hdr = reinterpret_cast<ggml_blf_row_hdr *>(row_bytes);

    const uint32_t st_flags = states[r].flags;
    const uint32_t max_key  = states[r].max_key;
    const int32_t  cnt      = states[r].count;

    if ((st_flags & 3u) != 0u || max_key <= 0x007FFFFFu || cnt <= 0 || cnt > BLF_SCRATCH_CAP) {
        if (tid == 0) {
            hdr->count     = -1;
            hdr->flags     = GGML_BLF_FLAG_FALLBACK;
            hdr->max_logit = -INFINITY;
            hdr->cap       = params.out_cap;
        }
        return;
    }

    int n_pow2 = 256;
    while (n_pow2 < cnt && n_pow2 < BLF_SCRATCH_CAP) {
        n_pow2 <<= 1;
    }

    __shared__ uint32_t s_key[BLF_SCRATCH_CAP];
    __shared__ int32_t  s_idx[BLF_SCRATCH_CAP];
    __shared__ float    s_val[BLF_SCRATCH_CAP];

    const blf_cand * row_scr = scratch + (size_t) r * BLF_SCRATCH_CAP;
    for (int i = tid; i < n_pow2; i += BLF_THREADS) {
        if (i < cnt) {
            const blf_cand cd = row_scr[i];
            s_key[i] = cd.key;
            s_idx[i] = cd.idx;
            s_val[i] = cd.val;
        } else {
            s_key[i] = 0u;
            s_idx[i] = INT_MAX;
            s_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    blf_bitonic_sort_1024_desc(s_key, s_idx, s_val, n_pow2, tid);

    __shared__ int32_t  s_keep;
    __shared__ uint32_t s_out_flags;

    if (tid == 0) {
        if (req.mode == GGML_BLF_MODE_TOP_K) {
            const int K = min(req.top_k, (int) n_vocab);
            if (cnt >= K && K <= params.out_cap) {
                s_keep      = K;
                s_out_flags = GGML_BLF_FLAG_SORTED_DESC | GGML_BLF_FLAG_TOP_K_DONE;
            } else {
                s_keep      = -1;
                s_out_flags = GGML_BLF_FLAG_FALLBACK;
            }
        } else {
            // GGML_BLF_MODE_TOP_P
            const double Z = states[r].z_total;
            const float max_l = blf_ord_key_to_float(max_key);
            const int lim = min(cnt, params.out_cap);
            const int min_keep = max(1, req.min_keep);
            if (!(Z > 0.0) || !isfinite(Z) || min_keep > lim) {
                s_keep      = -1;
                s_out_flags = GGML_BLF_FLAG_FALLBACK;
            } else {
                double cum = 0.0;
                double cum_prev = 0.0;
                int keep = -1;
                const double tp = (double) req.top_p;
                for (int i = 0; i < lim; ++i) {
                    cum_prev = cum;
                    const float l = s_val[i];
                    const double w = isfinite(l) ? (double) expf(l - max_l) : 0.0;
                    cum += w / Z;
                    if (cum >= tp && (i + 1) >= min_keep) {
                        keep = i + 1;
                        break;
                    }
                }
                // Guard against FP32 CPU summation order boundary flip within 1e-4 of top_p.
                // If within the guard band (and not forced by min_keep), fall back cleanly to CPU.
                const bool boundary_safe = (keep > 0) &&
                    (keep == min_keep || ((cum - tp) > 1e-4 && (tp - cum_prev) > 1e-4));
                if (boundary_safe) {
                    s_keep      = keep;
                    s_out_flags = GGML_BLF_FLAG_SORTED_DESC | GGML_BLF_FLAG_TOP_P_DONE;
                } else {
                    s_keep      = -1;
                    s_out_flags = GGML_BLF_FLAG_FALLBACK;
                }
            }
        }
    }
    __syncthreads();

    const int keep = s_keep;
    if (keep <= 0) {
        if (tid == 0) {
            hdr->count     = -1;
            hdr->flags     = GGML_BLF_FLAG_FALLBACK;
            hdr->max_logit = -INFINITY;
            hdr->cap       = params.out_cap;
        }
        return;
    }

    int32_t * out_ids = reinterpret_cast<int32_t *>(row_bytes + sizeof(ggml_blf_row_hdr));
    float   * out_val = reinterpret_cast<float *>(row_bytes + sizeof(ggml_blf_row_hdr) + (size_t) params.out_cap * sizeof(int32_t));
    if (tid < keep) {
        out_ids[tid] = s_idx[tid];
        out_val[tid] = s_val[tid];
    }
    if (tid == 0) {
        hdr->count     = keep;
        hdr->flags     = s_out_flags;
        hdr->max_logit = s_val[0];
        hdr->cap       = params.out_cap;
    }
}

static int blf_choose_ntiles(int64_t n_vocab, int n_rows, bool topk64_only) {
    // Keep stage-2 merge passes minimal for top_k <= 64 (e.g., 8 tiles x 20 = 160 -> 1 single pass; 16 tiles for 1 row),
    // while keeping ~128 CTAs across rows for min_p / histogram modes.
    int target_ctas = topk64_only ? (n_rows <= 2 ? 16 : 64) : 128;
    int nt = (target_ctas + n_rows - 1) / n_rows;
    if (topk64_only && nt > 16) {
        nt = 16;
    }
    const int max_by_vocab = (int) std::max<int64_t>(1, (n_vocab + 2047) / 2048);
    nt = std::min(nt, std::min(BLF_MAX_TILES, max_by_vocab));
    return std::max(1, nt);
}

static bool blf_launch_impl(
        const float                 * logits_d,
        int64_t                       n_vocab,
        int64_t                       n_total_rows,
        const ggml_blf_batch_params * params,
        void                        * host_out_pinned,
        uint8_t                     * ws_base,
        size_t                        ws_bytes,
        cudaStream_t                  stream) {
    if (!logits_d || !params || !host_out_pinned || !ws_base || n_vocab <= 0 || n_total_rows <= 0) {
        return false;
    }
    const int n_rows = params->n_rows;
    const int cap    = params->out_cap;
    if (n_rows <= 0 || n_rows > GGML_BLF_MAX_ROWS ||
        (cap != GGML_BLF_CAP_SMALL && cap != GGML_BLF_MAX_KEEP)) {
        return false;
    }

    bool any_topk64 = false;
    bool any_minp   = false;
    bool any_hist   = false;
    for (int r = 0; r < n_rows; ++r) {
        const auto & rq = params->rows[r];
        if (rq.src_row < 0 || rq.src_row >= n_total_rows) {
            return false;
        }
        if (rq.ban_cnt < 0 || rq.ban_off < 0 || rq.ban_off + rq.ban_cnt > params->n_bans || params->n_bans > GGML_BLF_MAX_BANS) {
            return false;
        }
        if (rq.mode == GGML_BLF_MODE_TOP_K) {
            if (rq.top_k <= 0 || rq.top_k > cap) {
                return false;
            }
            if (rq.top_k <= GGML_BLF_CAP_SMALL) {
                any_topk64 = true;
            } else {
                any_hist = true;
            }
        } else if (rq.mode == GGML_BLF_MODE_MIN_P) {
            if (!(rq.min_p > 0.0f && rq.min_p <= 1.0f) || rq.min_keep > 1) {
                return false;
            }
            any_minp = true;
        } else if (rq.mode == GGML_BLF_MODE_TOP_P) {
            if (!(rq.top_p > 0.0f && rq.top_p < 1.0f)) {
                return false;
            }
            any_hist = true;
        } else {
            return false;
        }
    }

    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~255u; };
    const int n_tiles = blf_choose_ntiles(n_vocab, n_rows, any_topk64 && !any_minp && !any_hist);

    const size_t out_bytes   = (size_t) n_rows * ggml_blf_row_bytes(cap);
    const size_t state_bytes = (size_t) n_rows * sizeof(blf_row_state);
    const bool   amp_top64   = any_topk64 && !any_minp && !any_hist && ggml_cuda_amp_top64_fits(n_vocab, params);
    const size_t tc_bytes    = amp_top64  ? ggml_cuda_amp_top64_ws_bytes(n_rows) :
                               any_topk64 ? ((size_t) n_rows * (size_t) n_tiles * GGML_BLF_CAP_SMALL * sizeof(blf_cand)) : 0u;
    const size_t hist_bytes  = any_hist   ? ((size_t) n_rows * BLF_HIST_BINS * sizeof(uint32_t)) : 0u;
    const size_t scr_bytes   = any_hist   ? ((size_t) n_rows * BLF_SCRATCH_CAP * sizeof(blf_cand)) : 0u;

    size_t off = 0u;
    uint8_t       * d_out   = ws_base + off; off += align256(out_bytes);
    blf_row_state * d_state = reinterpret_cast<blf_row_state *>(ws_base + off); off += align256(state_bytes);
    blf_cand      * d_tc    = any_topk64 ? reinterpret_cast<blf_cand *>(ws_base + off) : nullptr; off += align256(tc_bytes);
    uint32_t      * d_hist  = any_hist   ? reinterpret_cast<uint32_t *>(ws_base + off) : nullptr; off += align256(hist_bytes);
    blf_cand      * d_scr   = any_hist   ? reinterpret_cast<blf_cand *>(ws_base + off) : nullptr; off += align256(scr_bytes);
    if (off > ws_bytes) {
        return false;
    }

    if (amp_top64) {
        ggml_cuda_amp_top64_launch(logits_d, n_vocab, *params, d_tc, d_out, stream);
    } else {
        const int init_blocks = any_hist ? std::min(64, (n_rows * BLF_HIST_BINS + 255) / 256) : 1;
        blf_init_state_kernel<<<init_blocks, 256, 0, stream>>>(d_state, d_hist, n_rows, any_hist ? 1 : 0);
    }

    if (any_topk64 && !amp_top64) {
        dim3 g1(n_tiles, n_rows);
        blf_topk64_stage1_kernel<<<g1, BLF_THREADS, 0, stream>>>(
                logits_d, n_vocab, *params, n_tiles, d_tc, d_state);
        blf_topk64_stage2_kernel<<<n_rows, BLF_THREADS, 0, stream>>>(
                n_vocab, *params, n_tiles, d_tc, d_state, d_out);
    }

    if (any_minp) {
        dim3 g1(n_tiles, n_rows);
        blf_minp_stage1_kernel<<<g1, BLF_THREADS, 0, stream>>>(
                logits_d, n_vocab, *params, n_tiles, d_state);
        blf_minp_stage2_kernel<<<g1, BLF_THREADS, 0, stream>>>(
                logits_d, n_vocab, *params, n_tiles, d_state, d_out);
        blf_minp_finalize_kernel<<<n_rows, BLF_THREADS, 0, stream>>>(
                *params, d_state, d_out);
    }

    if (any_hist) {
        dim3 g1(n_tiles, n_rows);
        blf_hist_stage1_kernel<<<g1, BLF_THREADS, 0, stream>>>(
                logits_d, n_vocab, *params, n_tiles, d_hist, d_state);
        blf_hist_pivot_kernel<<<n_rows, BLF_THREADS, 0, stream>>>(
                n_vocab, *params, d_hist, d_state);
        blf_hist_collect_kernel<<<g1, BLF_THREADS, 0, stream>>>(
                logits_d, n_vocab, *params, n_tiles, d_state, d_scr);
        blf_hist_finalize_kernel<<<n_rows, BLF_THREADS, 0, stream>>>(
                n_vocab, *params, d_state, d_scr, d_out);
    }

    // ONE single compact async D2H copy covering all n_rows (~4-16 KiB for 8 verify rows).
    CUDA_CHECK(cudaMemcpyAsync(host_out_pinned, d_out, out_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaGetLastError());

    const uint64_t fires = g_blf_fires.fetch_add(1, std::memory_order_relaxed) + 1;
    if (fires == 1) {
        GGML_LOG_INFO("[BLF] single-sync batched GPU logit filter ENGAGED "
                      "(first batch: n_rows=%d, n_vocab=%lld, cap=%d, d2h=%zu B, mode0=%u; "
                      "LLAMA_GPU_LOGIT_FILTER=0 disables)\n",
                      n_rows, (long long) n_vocab, cap, out_bytes, params->rows[0].mode);
    }
    return true;
}

static size_t blf_calc_ws_bytes(int64_t n_vocab, const ggml_blf_batch_params * params) {
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~255u; };
    const int n_rows  = params->n_rows;
    const int cap     = params->out_cap;
    bool any_topk64 = false, any_minp = false, any_hist = false;
    for (int r = 0; r < n_rows; ++r) {
        const auto & rq = params->rows[r];
        if (rq.mode == GGML_BLF_MODE_TOP_K && rq.top_k <= GGML_BLF_CAP_SMALL) {
            any_topk64 = true;
        } else if (rq.mode == GGML_BLF_MODE_MIN_P) {
            any_minp = true;
        } else if (rq.mode == GGML_BLF_MODE_TOP_K || rq.mode == GGML_BLF_MODE_TOP_P) {
            any_hist = true;
        }
    }
    const int n_tiles = blf_choose_ntiles(n_vocab, n_rows, any_topk64 && !any_minp && !any_hist);
    size_t total = 0u;
    total += align256((size_t) n_rows * ggml_blf_row_bytes(cap));
    total += align256((size_t) n_rows * sizeof(blf_row_state));
    if (any_topk64) {
        total += align256(std::max(ggml_cuda_amp_top64_ws_bytes(n_rows), (size_t) n_rows * (size_t) n_tiles * GGML_BLF_CAP_SMALL * sizeof(blf_cand)));
    }
    if (any_hist) {
        total += align256((size_t) n_rows * BLF_HIST_BINS * sizeof(uint32_t));
        total += align256((size_t) n_rows * BLF_SCRATCH_CAP * sizeof(blf_cand));
    }
    return total + 256u;
}

// Per-device cached workspace for direct test launcher.
struct blf_direct_ws {
    std::mutex mtx;
    uint8_t *  ptr[GGML_CUDA_MAX_DEVICES] = {};
    size_t     cap[GGML_CUDA_MAX_DEVICES] = {};
};
static blf_direct_ws g_blf_direct_ws;

} // namespace

bool ggml_cuda_batched_logit_filter_async(
        ggml_backend_t                backend,
        const ggml_tensor           * t_logits,
        const ggml_blf_batch_params * params,
        void                        * host_out_pinned) {
    if (!ggml_cuda_batched_logit_filter_enabled() || !backend || !t_logits || !params || !host_out_pinned) {
        return false;
    }
    if (t_logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(t_logits) || t_logits->data == nullptr) {
        return false;
    }
    const char * bname = ggml_backend_name(backend);
    if (!bname || std::strncmp(bname, "CUDA", 4) != 0) {
        return false;
    }
    auto * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (!cuda_ctx) {
        return false;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const int64_t n_vocab      = t_logits->ne[0];
    const int64_t n_total_rows = t_logits->ne[1];
    const size_t  ws_bytes     = blf_calc_ws_bytes(n_vocab, params);

    ggml_cuda_pool_alloc<uint8_t> ws(cuda_ctx->pool(), ws_bytes);
    return blf_launch_impl(
            (const float *) t_logits->data,
            n_vocab, n_total_rows,
            params, host_out_pinned,
            ws.get(), ws_bytes,
            cuda_ctx->stream());
}

bool ggml_cuda_batched_logit_filter_direct(
        const float                 * logits_d,
        int64_t                       n_vocab,
        int64_t                       n_total_rows,
        const ggml_blf_batch_params * params,
        void                        * host_out_pinned,
        void                        * stream_ptr) {
    if (!logits_d || !params || !host_out_pinned || n_vocab <= 0 || n_total_rows <= 0) {
        return false;
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const size_t ws_bytes = blf_calc_ws_bytes(n_vocab, params);
    uint8_t * ws_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_blf_direct_ws.mtx);
        if (g_blf_direct_ws.cap[dev] < ws_bytes) {
            if (g_blf_direct_ws.ptr[dev] != nullptr) {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(g_blf_direct_ws.ptr[dev]));
                g_blf_direct_ws.ptr[dev] = nullptr;
                g_blf_direct_ws.cap[dev] = 0;
            }
            const size_t alloc_sz = std::max<size_t>(ws_bytes, 1u << 20);
            CUDA_CHECK(cudaMalloc(&g_blf_direct_ws.ptr[dev], alloc_sz));
            g_blf_direct_ws.cap[dev] = alloc_sz;
        }
        ws_ptr = g_blf_direct_ws.ptr[dev];
    }
    cudaStream_t stream = stream_ptr ? (cudaStream_t) stream_ptr : (cudaStream_t) 0;
    return blf_launch_impl(
            logits_d, n_vocab, n_total_rows,
            params, host_out_pinned,
            ws_ptr, ws_bytes,
            stream);
}

#else

bool ggml_cuda_batched_logit_filter_async(
        ggml_backend_t, const ggml_tensor *, const ggml_blf_batch_params *, void *) {
    return false;
}

bool ggml_cuda_batched_logit_filter_direct(
        const float *, int64_t, int64_t, const ggml_blf_batch_params *, void *, void *) {
    return false;
}

#endif
