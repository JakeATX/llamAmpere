// [Q4_QSA_TOPK_SPLIT] Multi-CTA bit-exact 2-stage radix Top-K for wide QSA indexer rows
// (ncols in [8193, 65536], k in [65, 1024], nrows in [1, 8]).
// Replaces 1-CTA/row topk_ampere_reg_kernel (45 us/call x 13 calls/rd) with 8..16 CTAs/row
// Stage 1 + L2-resident Stage 2 merge, emitting strictly ascending indices bit-for-bit
// identical to topk_ampere_reg_kernel on every float bit pattern (ties, -0/+0, -Inf, NaN).
// Switch: GGML_CUDA_Q4_QSA_TOPK_SPLIT=1 (default OFF).

#include "q4-qsa-topk-split.cuh"
#include "top-k-ampere.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_q4_qsa_topk_split_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_QSA_TOPK_SPLIT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_q4_qsa_topk_split_try(
        ggml_cuda_pool & pool,
        const float    * src,
        int            * dst,
        int64_t          ncols,
        int64_t          nrows,
        int64_t          k,
        cudaStream_t     stream) {
    GGML_UNUSED_VARS(pool, src, dst, ncols, nrows, k, stream);
    return false;
}

#else // NVIDIA CUDA

namespace {

template <int BLOCK, int PER>
static __global__ void __launch_bounds__(BLOCK, 2) q4_qsa_topk_stage1_kernel(
        const float * __restrict__ src,
        uint32_t    * __restrict__ cand_key,
        int32_t     * __restrict__ cand_col,
        const int                  ncols,
        const int                  n_tiles,
        const int                  k) {
    static_assert(BLOCK == 256, "q4_qsa_topk_stage1_kernel expects BLOCK=256");
    constexpr int W    = BLOCK / 32;
    constexpr int BINS = 256;

    __shared__ int      hist[BINS];
    __shared__ int      s_warp[W];
    __shared__ int      s_eq[W];
    __shared__ uint32_t s_digit;
    __shared__ int      s_rank;
    __shared__ int      s_done;

    const int tid      = threadIdx.x;
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int tile     = blockIdx.x;
    const int row_id   = blockIdx.y;
    const int tile_c0  = tile * (BLOCK * PER);
    const int tile_c1  = min(ncols, tile_c0 + BLOCK * PER);
    const int tile_n   = tile_c1 - tile_c0;

    const float * row     = src + (size_t) row_id * ncols;
    uint32_t    * out_key = cand_key + ((size_t) row_id * n_tiles + tile) * k;
    int32_t     * out_col = cand_col + ((size_t) row_id * n_tiles + tile) * k;

    if (tile_n <= k) {
        for (int i = tid; i < k; i += BLOCK) {
            if (i < tile_n) {
                out_key[i] = topk_ampere_ord_key(row[tile_c0 + i]);
                out_col[i] = tile_c0 + i;
            } else {
                out_key[i] = 0u;
                out_col[i] = -1;
            }
        }
        return;
    }

    hist[tid] = 0;
    __syncthreads();

    const int w_c0 = tile_c0 + warp * (32 * PER);
    uint32_t keys[PER];
    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int      c   = w_c0 + 32 * j + lane;
        const bool     in  = c < tile_c1;
        const uint32_t key = in ? topk_ampere_ord_key(row[c]) : 0u;
        keys[j] = key;
        if (in) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
        }
        const uint32_t bin = in ? (key >> 24) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
        if (in && lane == __ffs((int) peers) - 1) {
            atomicAdd(&hist[bin], __popc(peers));
        }
#else
        if (in) {
            atomicAdd(&hist[bin], 1);
        }
#endif
    }

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        const uint32_t ukey = topk_ampere_ord_key(row[tile_c0]);
        for (int i = tid; i < k; i += BLOCK) {
            out_key[i] = ukey;
            out_col[i] = tile_c0 + i;
        }
        return;
    }

    uint32_t prefix = 0u;
    uint32_t pmask  = 0u;
    int      rank   = k;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass > 0) {
            hist[tid] = 0;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int  c     = w_c0 + 32 * j + lane;
                const bool valid = c < tile_c1 && ((keys[j] & pmask) == prefix);
                if (__any_sync(0xffffffffu, valid)) {
                    const uint32_t bin = valid ? ((keys[j] >> shift) & 0xffu) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (valid && lane == __ffs((int) peers) - 1) {
                        atomicAdd(&hist[bin], __popc(peers));
                    }
#else
                    if (valid) {
                        atomicAdd(&hist[bin], 1);
                    }
#endif
                }
            }
            __syncthreads();
        }

        const int b = 255 - tid;
        const int h = hist[b];
        int total = 0;
        const int above = topk_ampere_scan_excl<BLOCK>(h, s_warp, &total);
        if (above < rank && above + h >= rank) {
            s_digit = (uint32_t) b;
            s_rank  = rank - above;
            s_done  = (h == rank - above) ? 1 : 0;
        }
        __syncthreads();
        prefix |= s_digit << shift;
        pmask  |= 0xffu << shift;
        rank    = s_rank;
        const int done = s_done;
        __syncthreads();
        if (done) {
            break;
        }
    }

    const unsigned lt = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int      c  = w_c0 + 32 * j + lane;
        const bool     in = c < tile_c1;
        const uint32_t mk = keys[j] & pmask;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
    }
    if (lane == 0) {
        s_warp[warp] = n_gt;
        s_eq[warp]   = n_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane]   : 0;
        const int gv = g;
        const int ev = e;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) {
                g += yg;
                e += ye;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
        }
    }
    __syncthreads();

    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
    int gt_rem = n_gt;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (gt_rem == 0 && eq_off >= rank) {
            break;
        }
        const int      c       = w_c0 + 32 * j + lane;
        const bool     in      = c < tile_c1;
        const uint32_t mk      = keys[j] & pmask;
        const bool     is_gt   = in && mk > prefix;
        const bool     is_eq   = in && mk == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            const int dst_i = gt_off + min(eq_off, rank) + __popc(bs & lt);
            out_key[dst_i] = keys[j];
            out_col[dst_i] = c;
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
}

template <int BLOCK, int PER>
static __global__ void __launch_bounds__(BLOCK, 1) q4_qsa_topk_stage2_kernel(
        const uint32_t * __restrict__ cand_key,
        const int32_t  * __restrict__ cand_col,
        int            * __restrict__ dst,
        const int                     n_cand,
        const int                     k) {
    static_assert(BLOCK == 512, "q4_qsa_topk_stage2_kernel expects BLOCK=512");
    constexpr int W    = BLOCK / 32; // 16
    constexpr int BINS = 256;

    __shared__ int      hist[BINS];
    __shared__ int      s_warp[W];
    __shared__ int      s_eq[W];
    __shared__ uint32_t s_digit;
    __shared__ int      s_rank;
    __shared__ int      s_done;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int row_id = blockIdx.x;

    const uint32_t * in_key = cand_key + (size_t) row_id * n_cand;
    const int32_t  * in_col = cand_col + (size_t) row_id * n_cand;
    int            * out    = dst + (size_t) row_id * k;

    if (tid < BINS) {
        hist[tid] = 0;
    }
    __syncthreads();

    const int w_i0 = warp * (32 * PER);
    uint32_t keys[PER];
    int32_t  cols[PER];
    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int      idx = w_i0 + 32 * j + lane;
        const int32_t  col = idx < n_cand ? in_col[idx] : -1;
        const bool     in  = col >= 0;
        const uint32_t key = in ? in_key[idx] : 0u;
        cols[j] = col;
        keys[j] = key;
        if (in) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
        }
        const uint32_t bin = in ? (key >> 24) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
        if (in && lane == __ffs((int) peers) - 1) {
            atomicAdd(&hist[bin], __popc(peers));
        }
#else
        if (in) {
            atomicAdd(&hist[bin], 1);
        }
#endif
    }

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        // Host guarantees tile_cols >= k, so tile 0 always provides >= k valid ascending entries at in_col[0..k-1].
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = in_col[i];
        }
        return;
    }

    uint32_t prefix = 0u;
    uint32_t pmask  = 0u;
    int      rank   = k;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass > 0) {
            if (tid < BINS) {
                hist[tid] = 0;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const bool valid = cols[j] >= 0 && ((keys[j] & pmask) == prefix);
                if (__any_sync(0xffffffffu, valid)) {
                    const uint32_t bin = valid ? ((keys[j] >> shift) & 0xffu) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (valid && lane == __ffs((int) peers) - 1) {
                        atomicAdd(&hist[bin], __popc(peers));
                    }
#else
                    if (valid) {
                        atomicAdd(&hist[bin], 1);
                    }
#endif
                }
            }
            __syncthreads();
        }

        const int b = 255 - tid;
        const int h = (tid < BINS) ? hist[b] : 0;
        int total = 0;
        const int above = topk_ampere_scan_excl<BLOCK>(h, s_warp, &total);
        if (tid < BINS && above < rank && above + h >= rank) {
            s_digit = (uint32_t) b;
            s_rank  = rank - above;
            s_done  = (h == rank - above) ? 1 : 0;
        }
        __syncthreads();
        prefix |= s_digit << shift;
        pmask  |= 0xffu << shift;
        rank    = s_rank;
        const int done = s_done;
        __syncthreads();
        if (done) {
            break;
        }
    }

    const unsigned lt = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool     in = cols[j] >= 0;
        const uint32_t mk = keys[j] & pmask;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
    }
    if (lane == 0) {
        s_warp[warp] = n_gt;
        s_eq[warp]   = n_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane]   : 0;
        const int gv = g;
        const int ev = e;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) {
                g += yg;
                e += ye;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
        }
    }
    __syncthreads();

    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
    int gt_rem = n_gt;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (gt_rem == 0 && eq_off >= rank) {
            break;
        }
        const bool     in      = cols[j] >= 0;
        const uint32_t mk      = keys[j] & pmask;
        const bool     is_gt   = in && mk > prefix;
        const bool     is_eq   = in && mk == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            const int dst_i = gt_off + min(eq_off, rank) + __popc(bs & lt);
            out[dst_i] = cols[j];
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
}

} // namespace

bool ggml_cuda_q4_qsa_topk_split_try(
        ggml_cuda_pool & pool,
        const float    * src,
        int            * dst,
        int64_t          ncols,
        int64_t          nrows,
        int64_t          k,
        cudaStream_t     stream) {
    if (!ggml_cuda_q4_qsa_topk_split_enabled()) {
        return false;
    }
    if (ncols <= 8192 || ncols > 65536 || k < 65 || k > 1024 || nrows < 1 || nrows > 8) {
        return false;
    }

    constexpr int BLOCK1 = 256;
    constexpr int BLOCK2 = 512;
    constexpr int MAX_CAND = BLOCK2 * 16; // 8192

    int tile_per = 0;
    int64_t tile_cols = 0;
    int64_t n_tiles   = 0;
    for (int tp : { 4, 8, 16 }) {
        const int64_t tc = (int64_t) BLOCK1 * tp;
        if (tc < k) {
            continue;
        }
        const int64_t nt = (ncols + tc - 1) / tc;
        if (nt >= 2 && nt <= 65535 && nt * k <= MAX_CAND) {
            tile_per  = tp;
            tile_cols = tc;
            n_tiles   = nt;
            break;
        }
    }
    if (tile_per == 0) {
        return false;
    }
    const int64_t n_cand = n_tiles * k;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q4_QSA_TOPK_SPLIT] engaged (ncols=%lld, nrows=%lld, k=%lld, n_tiles=%lld, tile_cols=%lld, n_cand=%lld)\n",
            (long long) ncols, (long long) nrows, (long long) k, (long long) n_tiles, (long long) tile_cols, (long long) n_cand);
    }

    ggml_cuda_pool_alloc<uint32_t> cand_key(pool, (size_t) nrows * (size_t) n_cand);
    ggml_cuda_pool_alloc<int32_t>  cand_col(pool, (size_t) nrows * (size_t) n_cand);

    const dim3 grid1((unsigned) n_tiles, (unsigned) nrows, 1);
    if (tile_per == 4) {
        q4_qsa_topk_stage1_kernel<BLOCK1, 4><<<grid1, BLOCK1, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), (int) ncols, (int) n_tiles, (int) k);
    } else if (tile_per == 8) {
        q4_qsa_topk_stage1_kernel<BLOCK1, 8><<<grid1, BLOCK1, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), (int) ncols, (int) n_tiles, (int) k);
    } else {
        q4_qsa_topk_stage1_kernel<BLOCK1, 16><<<grid1, BLOCK1, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), (int) ncols, (int) n_tiles, (int) k);
    }

    if (n_cand <= BLOCK2 * 4) {
        q4_qsa_topk_stage2_kernel<BLOCK2, 4><<<(unsigned) nrows, BLOCK2, 0, stream>>>(
            cand_key.get(), cand_col.get(), dst, (int) n_cand, (int) k);
    } else if (n_cand <= BLOCK2 * 8) {
        q4_qsa_topk_stage2_kernel<BLOCK2, 8><<<(unsigned) nrows, BLOCK2, 0, stream>>>(
            cand_key.get(), cand_col.get(), dst, (int) n_cand, (int) k);
    } else {
        q4_qsa_topk_stage2_kernel<BLOCK2, 16><<<(unsigned) nrows, BLOCK2, 0, stream>>>(
            cand_key.get(), cand_col.get(), dst, (int) n_cand, (int) k);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
