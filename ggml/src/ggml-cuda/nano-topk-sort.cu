// Fast bit-exact Ampere (sm_80+) finalize kernel for TOPK_HIST_DIRECT (Mistral 5 Nano).
// Lever 3: GGML_CUDA_NANO_TOPK_SORT=1 (default OFF)
//   Replaces the 66-barrier SMEM bitonic sort (topk_hist_bitonic_sort_asc) with a 4-elem/lane
//   (128-elem/warp) warp-register bitonic sort that runs all stride <= 64 steps in registers
//   with zero __syncthreads() (reducing barriers from 66 to 14 for k = 2048). Exact integer parity.

#include "nano-topk-sort.cuh"
#include "topk-hist-direct-common.h"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static bool nano_topk_parse_env_on(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; val[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = val[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "0") == 0 || std::strcmp(lo, "off") == 0 ||
        std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return false;
    }
    if (std::strcmp(lo, "on") == 0 || std::strcmp(lo, "true") == 0 || std::strcmp(lo, "yes") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(val, &end, 10);
    return end != val && *end == '\0' && v != 0;
}

static bool nano_topk_sort_enabled() {
    static const bool on = nano_topk_parse_env_on(std::getenv("GGML_CUDA_NANO_TOPK_SORT"));
    return on;
}

static std::atomic<bool>     g_nano_topk_sort_logged{false};
static std::atomic<bool>     g_nano_topk_sort_atexit_reg{false};
static std::atomic<uint64_t> g_nano_topk_sort_runs{0};

static void nano_topk_sort_log_stats() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t n = g_nano_topk_sort_runs.load(std::memory_order_relaxed);
    if (n > 0) {
        std::fprintf(stderr, "[NANO-TOPK-SORT] runs=%llu\n", (unsigned long long) n);
        std::fflush(stderr);
    }
}

static void nano_topk_sort_register_atexit() {
    if (!g_nano_topk_sort_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nano_topk_sort_log_stats);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <int BLOCK>
static __device__ __forceinline__ int nano_topk_scan_excl(const int v, int * s_warp, int * total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        x += lane >= o ? y : 0;
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int w = lane < (BLOCK / 32) ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            w += lane >= o ? y : 0;
        }
        if (lane < (BLOCK / 32)) {
            s_warp[lane] = w;
        }
    }
    __syncthreads();
    *total = s_warp[BLOCK / 32 - 1];
    const int excl = x - v + (warp > 0 ? s_warp[warp - 1] : 0);
    __syncthreads();
    return excl;
}

static __device__ __forceinline__ void nano_cswap(int32_t & a, int32_t & b, const bool up) {
    const int32_t lo = min(a, b);
    const int32_t hi = max(a, b);
    a = up ? lo : hi;
    b = up ? hi : lo;
}

static __device__ __forceinline__ void nano_warp_shfl_bitonic_16(
        int32_t & v, const int lane, const bool up, const int max_j) {
    if (max_j >= 16) {
        const int32_t o = __shfl_xor_sync(0xffffffffu, v, 16);
        const bool keep_min = ((lane & 16) == 0) ? up : !up;
        v = keep_min ? min(v, o) : max(v, o);
    }
    if (max_j >= 8) {
        const int32_t o = __shfl_xor_sync(0xffffffffu, v, 8);
        const bool keep_min = ((lane & 8) == 0) ? up : !up;
        v = keep_min ? min(v, o) : max(v, o);
    }
    if (max_j >= 4) {
        const int32_t o = __shfl_xor_sync(0xffffffffu, v, 4);
        const bool keep_min = ((lane & 4) == 0) ? up : !up;
        v = keep_min ? min(v, o) : max(v, o);
    }
    if (max_j >= 2) {
        const int32_t o = __shfl_xor_sync(0xffffffffu, v, 2);
        const bool keep_min = ((lane & 2) == 0) ? up : !up;
        v = keep_min ? min(v, o) : max(v, o);
    }
    if (max_j >= 1) {
        const int32_t o = __shfl_xor_sync(0xffffffffu, v, 1);
        const bool keep_min = ((lane & 1) == 0) ? up : !up;
        v = keep_min ? min(v, o) : max(v, o);
    }
}

// 4-elem/lane (128-elem/warp) warp-register bitonic sort for 512 threads, pow2 n_sort in [2, 2048].
static __device__ __forceinline__ void nano_warp_bitonic_sort_asc_512(
        int32_t * s_buf, const int n_sort, const int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (n_sort < 128) {
        const int half_n = n_sort >> 1;
        for (int size = 2; size <= n_sort; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int p = tid; p < half_n; p += 512) {
                    const int lo  = (p & ~(stride - 1)) << 1;
                    const int i0  = lo + (p & (stride - 1));
                    const int i1  = i0 + stride;
                    const bool asc = ((i0 & size) == 0);
                    const int32_t a = s_buf[i0];
                    const int32_t b = s_buf[i1];
                    if ((a > b) == asc) {
                        s_buf[i0] = b;
                        s_buf[i1] = a;
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    const int n_warps = n_sort >> 7; // 1..16
    const int base    = warp << 7;

    // Phase 1: each active warp sorts its 128-element slice in registers (stages 2, 4, 8, 16, 32, 64, 128).
    if (warp < n_warps) {
        int32_t v0 = s_buf[base + lane];
        int32_t v1 = s_buf[base + 32 + lane];
        int32_t v2 = s_buf[base + 64 + lane];
        int32_t v3 = s_buf[base + 96 + lane];

        // size = 2, 4, 8, 16: direction depends only on lane & size
#pragma unroll
        for (int size = 2; size <= 16; size <<= 1) {
            const bool up = ((lane & size) == 0);
            const int max_j = size >> 1;
            nano_warp_shfl_bitonic_16(v0, lane, up, max_j);
            nano_warp_shfl_bitonic_16(v1, lane, up, max_j);
            nano_warp_shfl_bitonic_16(v2, lane, up, max_j);
            nano_warp_shfl_bitonic_16(v3, lane, up, max_j);
        }

        // size = 32: r=0,2 ascending, r=1,3 descending
        nano_warp_shfl_bitonic_16(v0, lane, true,  16);
        nano_warp_shfl_bitonic_16(v1, lane, false, 16);
        nano_warp_shfl_bitonic_16(v2, lane, true,  16);
        nano_warp_shfl_bitonic_16(v3, lane, false, 16);

        // size = 64: r=0,1 ascending, r=2,3 descending
        nano_cswap(v0, v1, true);
        nano_cswap(v2, v3, false);
        nano_warp_shfl_bitonic_16(v0, lane, true,  16);
        nano_warp_shfl_bitonic_16(v1, lane, true,  16);
        nano_warp_shfl_bitonic_16(v2, lane, false, 16);
        nano_warp_shfl_bitonic_16(v3, lane, false, 16);

        // size = 128: uniform direction across the warp = ((warp & 1) == 0)
        const bool up128 = ((warp & 1) == 0);
        nano_cswap(v0, v2, up128);
        nano_cswap(v1, v3, up128);
        nano_cswap(v0, v1, up128);
        nano_cswap(v2, v3, up128);
        nano_warp_shfl_bitonic_16(v0, lane, up128, 16);
        nano_warp_shfl_bitonic_16(v1, lane, up128, 16);
        nano_warp_shfl_bitonic_16(v2, lane, up128, 16);
        nano_warp_shfl_bitonic_16(v3, lane, up128, 16);

        s_buf[base + lane]      = v0;
        s_buf[base + 32 + lane] = v1;
        s_buf[base + 64 + lane] = v2;
        s_buf[base + 96 + lane] = v3;
    }
    __syncthreads();

    // Phase 2: inter-warp stages size = 256 .. n_sort.
    const int half_n = n_sort >> 1;
    for (int size = 256; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride >= 128; stride >>= 1) {
            for (int p = tid; p < half_n; p += 512) {
                const int lo   = (p & ~(stride - 1)) << 1;
                const int i0   = lo + (p & (stride - 1));
                const int i1   = i0 + stride;
                const bool asc = ((i0 & size) == 0);
                const int32_t a = s_buf[i0];
                const int32_t b = s_buf[i1];
                if ((a > b) == asc) {
                    s_buf[i0] = b;
                    s_buf[i1] = a;
                }
            }
            __syncthreads();
        }

        // Intra-warp finish: stride = 64, 32, 16, 8, 4, 2, 1 in registers with uniform up = ((base & size) == 0).
        if (warp < n_warps) {
            int32_t v0 = s_buf[base + lane];
            int32_t v1 = s_buf[base + 32 + lane];
            int32_t v2 = s_buf[base + 64 + lane];
            int32_t v3 = s_buf[base + 96 + lane];

            const bool up = ((base & size) == 0);
            nano_cswap(v0, v2, up);
            nano_cswap(v1, v3, up);
            nano_cswap(v0, v1, up);
            nano_cswap(v2, v3, up);
            nano_warp_shfl_bitonic_16(v0, lane, up, 16);
            nano_warp_shfl_bitonic_16(v1, lane, up, 16);
            nano_warp_shfl_bitonic_16(v2, lane, up, 16);
            nano_warp_shfl_bitonic_16(v3, lane, up, 16);

            s_buf[base + lane]      = v0;
            s_buf[base + 32 + lane] = v1;
            s_buf[base + 64 + lane] = v2;
            s_buf[base + 96 + lane] = v3;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ int nano_topk_next_pow2(int x) {
    int n = 1;
    while (n < x) {
        n <<= 1;
    }
    return n;
}

static __global__ void __launch_bounds__(512) k_nano_topk_hist12_finalize(
        const float    * __restrict__ src,
        const int32_t  * __restrict__ g_meta,
        const uint32_t * __restrict__ eq_key,
        const int32_t  * __restrict__ eq_col,
        int32_t        * __restrict__ dst,
        const int                     ncols,
        const int                     k) {
    __shared__ int32_t  s_hist[1024];
    __shared__ int32_t  s_out[TOPK_HIST_MAX_K];
    __shared__ int32_t  s_warp[16];
    __shared__ uint32_t s_digit;
    __shared__ int32_t  s_rank;
    __shared__ int32_t  s_done;
    __shared__ int32_t  s_write_cnt;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const uint32_t lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int row_id = blockIdx.x;

    const int32_t * m_row  = g_meta + (size_t) row_id * TOPK_HIST_META;
    const int b_thresh     = m_row[0];
    const int n_gt         = m_row[1];
    const int rem_eq       = m_row[2];
    const int count_eq     = m_row[3];
    const bool eq_fits     = (count_eq <= TOPK_HIST_EQ_CAP);

    const float    * src_row    = src + (size_t) row_id * ncols;
    const uint32_t * eq_key_row = eq_key + (size_t) row_id * TOPK_HIST_EQ_CAP;
    const int32_t  * eq_col_row = eq_col + (size_t) row_id * TOPK_HIST_EQ_CAP;
    int32_t        * dst_row    = dst + (size_t) row_id * k;

    for (int i = tid; i < n_gt; i += 512) {
        s_out[i] = dst_row[i];
    }
    if (tid == 0) {
        s_write_cnt = n_gt;
    }
    __syncthreads();

    if (count_eq == rem_eq && eq_fits) {
        for (int i = tid; i < rem_eq; i += 512) {
            s_out[n_gt + i] = eq_col_row[i];
        }
        __syncthreads();
    } else {
        const int n_scan  = eq_fits ? count_eq : ncols;
        const int n_iters = (n_scan + 511) >> 9;

        uint32_t prefix = (uint32_t) b_thresh << TOPK_HIST_SHIFT;
        uint32_t pmask  = 0xfff00000u;
        int      rank   = rem_eq;
        int      done   = 0;

        if (b_thresh == TOPK_HIST_BIN_NAN || b_thresh == TOPK_HIST_BIN_NINF || b_thresh == TOPK_HIST_BIN_PINF) {
            prefix = (b_thresh == TOPK_HIST_BIN_NAN)  ? 0x00000000u :
                     (b_thresh == TOPK_HIST_BIN_NINF) ? 0x007fffffu : 0xff800000u;
            pmask  = 0xffffffffu;
            done   = (count_eq == rem_eq) ? 1 : 0;
        } else {
            for (int pass = 0; pass < 2; ++pass) {
                const int shift = (pass == 0) ? 10 : 0;
                s_hist[tid]       = 0;
                s_hist[tid + 512] = 0;
                __syncthreads();

                for (int it = 0; it < n_iters; ++it) {
                    const int i = it * 512 + tid;
                    const bool in = i < n_scan;
                    const uint32_t key = in ? (eq_fits ? __ldg(eq_key_row + i) : topk_hist_ord_key(__ldg(src_row + i))) : 0u;
                    const bool valid = in && ((key & pmask) == prefix);
                    const uint32_t bin = valid ? ((key >> shift) & 0x3ffu) : 0xffffffffu;
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (valid && lane == (__ffs((int) peers) - 1)) {
                        atomicAdd(&s_hist[bin], __popc(peers));
                    }
                }
                __syncthreads();

                const int b0 = 1023 - 2 * tid;
                const int b1 = b0 - 1;
                const int h0 = s_hist[b0];
                const int h1 = s_hist[b1];
                int total = 0;
                const int above0 = nano_topk_scan_excl<512>(h0 + h1, s_warp, &total);
                if (above0 < rank && above0 + h0 >= rank) {
                    s_digit = (uint32_t) b0;
                    s_rank  = rank - above0;
                    s_done  = (h0 == rank - above0) ? 1 : 0;
                } else {
                    const int above1 = above0 + h0;
                    if (above1 < rank && above1 + h1 >= rank) {
                        s_digit = (uint32_t) b1;
                        s_rank  = rank - above1;
                        s_done  = (h1 == rank - above1) ? 1 : 0;
                    }
                }
                __syncthreads();
                prefix |= (s_digit << shift);
                pmask  |= (0x3ffu << shift);
                rank    = s_rank;
                done    = s_done;
                __syncthreads();
                if (done) {
                    break;
                }
            }
        }

        if (eq_fits) {
            uint32_t col_prefix = 0u;
            uint32_t col_pmask  = 0u;
            if (!done) {
                int col_rank = rank;
                const int start_shift = (ncols > (1 << 20)) ? 20 : ((ncols > (1 << 10)) ? 10 : 0);
                for (int shift = start_shift; shift >= 0; shift -= 10) {
                    s_hist[tid]       = 0;
                    s_hist[tid + 512] = 0;
                    __syncthreads();

                    for (int it = 0; it < n_iters; ++it) {
                        const int i = it * 512 + tid;
                        const bool in = i < n_scan;
                        const uint32_t key = in ? __ldg(eq_key_row + i) : 0u;
                        const uint32_t col = in ? (uint32_t) __ldg(eq_col_row + i) : 0u;
                        const bool valid = in && ((key & pmask) == prefix) && ((col & col_pmask) == col_prefix);
                        const uint32_t bin = valid ? ((col >> shift) & 0x3ffu) : 0xffffffffu;
                        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                        if (valid && lane == (__ffs((int) peers) - 1)) {
                            atomicAdd(&s_hist[bin], __popc(peers));
                        }
                    }
                    __syncthreads();

                    const int b0 = 2 * tid;
                    const int b1 = b0 + 1;
                    const int h0 = s_hist[b0];
                    const int h1 = s_hist[b1];
                    int total = 0;
                    const int below0 = nano_topk_scan_excl<512>(h0 + h1, s_warp, &total);
                    if (below0 < col_rank && below0 + h0 >= col_rank) {
                        s_digit = (uint32_t) b0;
                        s_rank  = col_rank - below0;
                        s_done  = (h0 == col_rank - below0) ? 1 : 0;
                    } else {
                        const int below1 = below0 + h0;
                        if (below1 < col_rank && below1 + h1 >= col_rank) {
                            s_digit = (uint32_t) b1;
                            s_rank  = col_rank - below1;
                            s_done  = (h1 == col_rank - below1) ? 1 : 0;
                        }
                    }
                    __syncthreads();
                    col_prefix |= (s_digit << shift);
                    col_pmask  |= (0x3ffu << shift);
                    col_rank    = s_rank;
                    const int cdone = s_done;
                    __syncthreads();
                    if (cdone) {
                        break;
                    }
                }
            }

            for (int it = 0; it < n_iters; ++it) {
                const int i = it * 512 + tid;
                const bool in = i < n_scan;
                const uint32_t key = in ? __ldg(eq_key_row + i) : 0u;
                const int32_t  col = in ? __ldg(eq_col_row + i) : -1;
                const uint32_t mk  = key & pmask;
                const bool take    = in && (mk > prefix || (mk == prefix && (done || (((uint32_t) col & col_pmask) <= col_prefix))));
                const uint32_t bt  = __ballot_sync(0xffffffffu, take);
                if (bt != 0u) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_write_cnt, __popc(bt));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take) {
                        const int pos = base + __popc(bt & lt);
                        if (pos < TOPK_HIST_MAX_K) {
                            s_out[pos] = col;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int ties_so_far = 0;
            for (int c0 = 0; c0 < ncols; c0 += 512) {
                const int c = c0 + tid;
                const bool in = c < ncols;
                const uint32_t key = in ? topk_hist_ord_key(__ldg(src_row + c)) : 0u;
                const bool in_bkt  = in && ((int) (key >> TOPK_HIST_SHIFT) == b_thresh);
                const uint32_t mk  = key & pmask;
                const bool is_gt_s = in_bkt && (mk > prefix);
                const bool is_tie  = in_bkt && (mk == prefix);
                bool take = false;
                if (done) {
                    take = is_gt_s || is_tie;
                } else {
                    int block_ties = 0;
                    const int tie_rank = nano_topk_scan_excl<512>(is_tie ? 1 : 0, s_warp, &block_ties);
                    take = is_gt_s || (is_tie && (ties_so_far + tie_rank < rank));
                    ties_so_far += block_ties;
                }
                const uint32_t bt = __ballot_sync(0xffffffffu, take);
                if (bt != 0u) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_write_cnt, __popc(bt));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take) {
                        const int pos = base + __popc(bt & lt);
                        if (pos < TOPK_HIST_MAX_K) {
                            s_out[pos] = c;
                        }
                    }
                }
                __syncthreads();
                const int write_cnt = s_write_cnt;
                __syncthreads();
                if (write_cnt >= k) {
                    break;
                }
            }
        }
    }

    const int n_sort = nano_topk_next_pow2(k);
    for (int i = k + tid; i < n_sort; i += 512) {
        s_out[i] = INT_MAX;
    }
    __syncthreads();
    if (n_sort > 1) {
        nano_warp_bitonic_sort_asc_512(s_out, n_sort, tid);
    }

    for (int i = tid; i < k; i += 512) {
        dst_row[i] = s_out[i];
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_topk_finalize_try(
        ggml_backend_cuda_context & ctx,
        const float    * src,
        const int32_t  * g_meta,
        const uint32_t * eq_key,
        const int32_t  * eq_col,
        int32_t        * dst,
        int              ncols,
        int              k,
        int              nrows,
        cudaStream_t     stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src, g_meta, eq_key, eq_col, dst, ncols, k, nrows, stream);
    return false;
#else
    if (!nano_topk_sort_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || k <= 0 || k > TOPK_HIST_MAX_K || nrows <= 0) {
        return false;
    }

    if (!g_nano_topk_sort_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "[NANO-TOPK-SORT] engaged device=%d nrows=%d ncols=%d k=%d\n",
                ctx.device, nrows, ncols, k);
    }
    nano_topk_sort_register_atexit();
    g_nano_topk_sort_runs.fetch_add(1, std::memory_order_relaxed);

    k_nano_topk_hist12_finalize<<<(unsigned) nrows, 512, 0, stream>>>(
        src, g_meta, eq_key, eq_col, dst, ncols, k);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
