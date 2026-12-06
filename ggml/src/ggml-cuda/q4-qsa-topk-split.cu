// [Q4_QSA_TOPK_SPLIT] Multi-CTA bit-exact 2-stage radix Top-K for wide QSA indexer rows
// (ncols in [8193, 65536], k in [65, 1024], nrows in [1, 32]).
// Replaces 1-CTA/row topk_ampere_reg_kernel (45 us/call x 13 calls/rd) with 2..64 CTAs/row
// Stage 1 + L2-resident Stage 2 merge, emitting strictly ascending indices bit-for-bit
// identical to topk_ampere_reg_kernel on every float bit pattern (ties, -0/+0, -Inf, NaN).
// Switch: GGML_CUDA_Q4_QSA_TOPK_SPLIT=1 (default OFF).

#include "q4-qsa-topk-split.cuh"
#include "top-k-ampere.cuh"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static bool q4_env_is_off(const char * e) {
    if (!e || !*e) {
        return false;
    }
    char lo[8] = {};
    size_t i = 0;
    for (; e[i] && i + 1 < sizeof(lo); ++i) {
        char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return true;
    }
    // Reject all-zero numeric strings ("0", "00", " 0") cleanly.
    char * end = nullptr;
    const long val = std::strtol(e, &end, 10);
    return end != e && val == 0;
}

static int q4_qsa_topk_hist_mode() {
    static const int m = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_QSA_TOPK_HIST");
        if (!e || !*e || std::strcmp(e, "auto") == 0 || std::strcmp(e, "AUTO") == 0) {
            return -1; // auto: engage above Q4_QSA_TOPK_SPLIT's 65,536-pool ceiling (>262K ctx)
        }
        if (q4_env_is_off(e)) {
            return 0;
        }
        return std::strcmp(e, "2") == 0 ? 2 : 1;
    }();
    return m;
}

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

// [Q4_QSA_TOPK_HIST] Multi-CTA 11-bit global-threshold histogram Top-K for wide QSA indexer rows
// (ncols in [4097, 262144] -> up to 1M context, k in [65, 1024], nrows in [1, 32]).
// Replaces 8 radix passes (Stage 1 + 83-reg PER=16 Stage 2) with 1 multi-CTA 11-bit histogram pass +
// multi-CTA threshold extract + tiny boundary-bucket finalize + 512/1024-elem smem bitonic sort.
// Bit-for-bit identical to topk_ampere_reg_kernel on every float bit pattern (ties, -0/+0, -Inf, NaN).
constexpr int Q4_TOPK_HIST_BINS   = 2048; // top 11 bits of ordered float32 key (sign + 8 exp + 2 mant)
constexpr int Q4_TOPK_HIST_EQ_CAP = 4096; // L2 boundary-bucket capacity before streaming fallback
constexpr int Q4_TOPK_HIST_META   = 8;    // [0]=b_thresh [1]=n_gt [2]=rem_eq [3]=count_eq [4]=gt_cnt [5]=eq_cnt

static __global__ void __launch_bounds__(256) q4_qsa_topk_hist11_kernel(
        const float * __restrict__ src,
        int32_t     * __restrict__ g_hist,
        const int                  ncols,
        const int                  tile_cols) {
    __shared__ int32_t s_hist[Q4_TOPK_HIST_BINS];
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int row_id = blockIdx.y;
    const int c0     = blockIdx.x * tile_cols;
    const int c1     = min(ncols, c0 + tile_cols);

    for (int b = tid; b < Q4_TOPK_HIST_BINS; b += 256) {
        s_hist[b] = 0;
    }
    __syncthreads();

    const float * row = src + (size_t) row_id * ncols;
    const int n_iters = (tile_cols + 255) >> 8;
    for (int it = 0; it < n_iters; ++it) {
        const int c = c0 + it * 256 + tid;
        const bool in = c < c1;
        const uint32_t bin = in ? (topk_ampere_ord_key(__ldg(row + c)) >> 21) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
        if (in && lane == (__ffs((int) peers) - 1)) {
            atomicAdd(&s_hist[bin], __popc(peers));
        }
#else
        if (in) {
            atomicAdd(&s_hist[bin], 1);
        }
#endif
    }
    __syncthreads();

    int32_t * g_hist_row = g_hist + (size_t) row_id * Q4_TOPK_HIST_BINS;
    for (int b = tid; b < Q4_TOPK_HIST_BINS; b += 256) {
        const int32_t cnt = s_hist[b];
        if (cnt != 0) {
            atomicAdd(g_hist_row + b, cnt);
        }
    }
}

static __global__ void __launch_bounds__(512) q4_qsa_topk_thresh11_kernel(
        const int32_t * __restrict__ g_hist,
        int32_t       * __restrict__ g_meta,
        const int                    k) {
    __shared__ int s_warp[16];
    const int tid    = threadIdx.x;
    const int row_id = blockIdx.x;

    const int32_t * h_row = g_hist + (size_t) row_id * Q4_TOPK_HIST_BINS;
    const int b0 = (Q4_TOPK_HIST_BINS - 1) - 4 * tid;
    const int32_t hs[4] = {
        h_row[b0],
        h_row[b0 - 1],
        h_row[b0 - 2],
        h_row[b0 - 3],
    };
    const int my_sum = hs[0] + hs[1] + hs[2] + hs[3];
    int total = 0;
    int above = topk_ampere_scan_excl<512>(my_sum, s_warp, &total);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t h = hs[j];
        if (above < k && above + h >= k) {
            int32_t * m_row = g_meta + (size_t) row_id * Q4_TOPK_HIST_META;
            m_row[0] = b0 - j;     // b_thresh
            m_row[1] = above;      // n_gt_expect
            m_row[2] = k - above;  // rem_eq
            m_row[3] = h;          // count_eq
            m_row[4] = 0;          // gt_write_cnt
            m_row[5] = 0;          // eq_write_cnt
            break;
        }
        above += h;
    }
}

static __global__ void __launch_bounds__(256) q4_qsa_topk_extract11_kernel(
        const float   * __restrict__ src,
        int32_t       * __restrict__ g_meta,
        int           * __restrict__ dst,
        uint32_t      * __restrict__ eq_key,
        int32_t       * __restrict__ eq_col,
        const int                    ncols,
        const int                    k,
        const int                    tile_cols) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const uint32_t lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int row_id = blockIdx.y;
    const int c0     = blockIdx.x * tile_cols;
    const int c1     = min(ncols, c0 + tile_cols);

    int32_t * m_row = g_meta + (size_t) row_id * Q4_TOPK_HIST_META;
    const int b_thresh = __ldg(m_row + 0);
    const int count_eq = __ldg(m_row + 3);
    const bool eq_fits = (count_eq <= Q4_TOPK_HIST_EQ_CAP);

    const float * row        = src + (size_t) row_id * ncols;
    int         * dst_row    = dst + (size_t) row_id * k;
    uint32_t    * eq_key_row = eq_key + (size_t) row_id * Q4_TOPK_HIST_EQ_CAP;
    int32_t     * eq_col_row = eq_col + (size_t) row_id * Q4_TOPK_HIST_EQ_CAP;

    const int n_iters = (tile_cols + 255) >> 8;
    for (int it = 0; it < n_iters; ++it) {
        const int c = c0 + it * 256 + tid;
        const bool in = c < c1;
        const uint32_t key = in ? topk_ampere_ord_key(__ldg(row + c)) : 0u;
        const int bin      = in ? (int) (key >> 21) : -1;
        const bool is_gt   = in && (bin > b_thresh);
        const bool is_eq   = in && (bin == b_thresh) && eq_fits;

        const uint32_t bg = __ballot_sync(0xffffffffu, is_gt);
        if (bg != 0u) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(m_row + 4, __popc(bg));
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_gt) {
                dst_row[base + __popc(bg & lt)] = c;
            }
        }
        const uint32_t be = __ballot_sync(0xffffffffu, is_eq);
        if (be != 0u) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(m_row + 5, __popc(be));
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_eq) {
                const int pos = base + __popc(be & lt);
                eq_key_row[pos] = key;
                eq_col_row[pos] = c;
            }
        }
    }
}

static __global__ void __launch_bounds__(256) q4_qsa_topk_finalize11_kernel(
        const float    * __restrict__ src,
        const int32_t  * __restrict__ g_meta,
        const uint32_t * __restrict__ eq_key,
        const int32_t  * __restrict__ eq_col,
        int            * __restrict__ dst,
        const int                     ncols,
        const int                     k) {
    __shared__ int32_t  hist[256];
    __shared__ int32_t  s_warp[8];
    __shared__ int32_t  s_out[1024];
    __shared__ uint32_t s_digit;
    __shared__ int32_t  s_rank;
    __shared__ int32_t  s_done;
    __shared__ int32_t  s_write_cnt;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const uint32_t lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int row_id = blockIdx.x;

    const int32_t * m_row      = g_meta + (size_t) row_id * Q4_TOPK_HIST_META;
    const int b_thresh         = m_row[0];
    const int n_gt             = m_row[1];
    const int rem_eq           = m_row[2];
    const int count_eq         = m_row[3];
    const bool eq_fits         = (count_eq <= Q4_TOPK_HIST_EQ_CAP);

    const float    * src_row    = src + (size_t) row_id * ncols;
    const uint32_t * eq_key_row = eq_key + (size_t) row_id * Q4_TOPK_HIST_EQ_CAP;
    const int32_t  * eq_col_row = eq_col + (size_t) row_id * Q4_TOPK_HIST_EQ_CAP;
    int            * dst_row    = dst + (size_t) row_id * k;

    for (int i = tid; i < n_gt; i += 256) {
        s_out[i] = dst_row[i];
    }
    if (tid == 0) {
        s_write_cnt = n_gt;
    }
    __syncthreads();

    if (count_eq == rem_eq && eq_fits) {
        for (int i = tid; i < rem_eq; i += 256) {
            s_out[n_gt + i] = eq_col_row[i];
        }
        __syncthreads();
    } else {
        const int n_scan  = eq_fits ? count_eq : ncols;
        const int n_iters = (n_scan + 255) >> 8;

        // 3 descending radix passes over the remaining 21 low bits of key: [13..20], [5..12], [0..4]
        uint32_t prefix = (uint32_t) b_thresh << 21;
        uint32_t pmask  = 0xffe00000u;
        int      rank   = rem_eq;
        int      done   = 0;

        constexpr int      pass_shifts[3] = { 13, 5, 0 };
        constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };

        for (int pass = 0; pass < 3; ++pass) {
            const int      shift = pass_shifts[pass];
            const uint32_t mask  = pass_masks[pass];
            hist[tid] = 0;
            __syncthreads();

            for (int it = 0; it < n_iters; ++it) {
                const int i = it * 256 + tid;
                const bool in = i < n_scan;
                const uint32_t key = in ? (eq_fits ? __ldg(eq_key_row + i) : topk_ampere_ord_key(__ldg(src_row + i))) : 0u;
                const bool valid = in && ((key & pmask) == prefix);
                const uint32_t bin = valid ? ((key >> shift) & mask) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (valid && lane == (__ffs((int) peers) - 1)) {
                    atomicAdd(&hist[bin], __popc(peers));
                }
#else
                if (valid) {
                    atomicAdd(&hist[bin], 1);
                }
#endif
            }
            __syncthreads();

            const int b = 255 - tid;
            const int h = hist[b];
            int total = 0;
            const int above = topk_ampere_scan_excl<256>(h, s_warp, &total);
            if (above < rank && above + h >= rank) {
                s_digit = (uint32_t) b;
                s_rank  = rank - above;
                s_done  = (h == rank - above) ? 1 : 0;
            }
            __syncthreads();
            prefix |= (s_digit << shift);
            pmask  |= (mask << shift);
            rank    = s_rank;
            done    = s_done;
            __syncthreads();
            if (done) {
                break;
            }
        }

        // If exact float ties exist at rank k (!done), find the exact rank-th smallest col among tied keys
        // via 3 ascending 8-bit radix passes on col (col < 262144 < 2^18).
        uint32_t col_prefix = 0u;
        uint32_t col_pmask  = 0u;
        if (!done) {
            int col_rank = rank;
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = 16 - 8 * pass;
                hist[tid] = 0;
                __syncthreads();

                for (int it = 0; it < n_iters; ++it) {
                    const int i = it * 256 + tid;
                    const bool in = i < n_scan;
                    const uint32_t key = in ? (eq_fits ? __ldg(eq_key_row + i) : topk_ampere_ord_key(__ldg(src_row + i))) : 0u;
                    const uint32_t col = in ? (uint32_t) (eq_fits ? __ldg(eq_col_row + i) : i) : 0u;
                    const bool valid = in && ((key & pmask) == prefix) && ((col & col_pmask) == col_prefix);
                    const uint32_t bin = valid ? ((col >> shift) & 0xffu) : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (valid && lane == (__ffs((int) peers) - 1)) {
                        atomicAdd(&hist[bin], __popc(peers));
                    }
#else
                    if (valid) {
                        atomicAdd(&hist[bin], 1);
                    }
#endif
                }
                __syncthreads();

                const int h = hist[tid];
                int total = 0;
                const int below = topk_ampere_scan_excl<256>(h, s_warp, &total);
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

        // Emit selected boundary-bucket columns into s_out[n_gt..k)
        for (int it = 0; it < n_iters; ++it) {
            const int i = it * 256 + tid;
            const bool in = i < n_scan;
            const uint32_t key = in ? (eq_fits ? __ldg(eq_key_row + i) : topk_ampere_ord_key(__ldg(src_row + i))) : 0u;
            const int32_t  col = in ? (eq_fits ? __ldg(eq_col_row + i) : i) : -1;
            const bool in_bkt  = in && (eq_fits || ((int) (key >> 21) == b_thresh));
            const uint32_t mk  = key & pmask;
            const bool take    = in_bkt && (mk > prefix || (mk == prefix && (done || (((uint32_t) col & col_pmask) <= col_prefix))));
            const uint32_t bt  = __ballot_sync(0xffffffffu, take);
            if (bt != 0u) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_write_cnt, __popc(bt));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (take) {
                    s_out[base + __popc(bt & lt)] = col;
                }
            }
        }
        __syncthreads();
    }

    // Sort s_out[0..k) strictly ascending via smem bitonic sort (512 or 1024 power-of-2 size)
    const int n_sort = (k <= 512) ? 512 : 1024;
    for (int i = k + tid; i < n_sort; i += 256) {
        s_out[i] = INT_MAX;
    }
    __syncthreads();

    const int half_n = n_sort >> 1;
    for (int size = 2; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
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

    for (int i = tid; i < k; i += 256) {
        dst_row[i] = s_out[i];
    }
}

static __global__ void __launch_bounds__(256) q4_qsa_topk_hist11_check_kernel(
        const int * __restrict__ ref_dst,
        const int * __restrict__ act_dst,
        const int                total,
        const int                k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total && ref_dst[i] != act_dst[i]) {
        printf("Q4_QSA_TOPK_HIST check mismatch: row=%d idx=%d ref=%d act=%d\n", i / k, i % k, ref_dst[i], act_dst[i]);
        __trap();
    }
}

static void q4_qsa_topk_hist11_run(
        ggml_cuda_pool & pool,
        const float    * src,
        int            * dst,
        const int        ncols,
        const int        nrows,
        const int        k,
        cudaStream_t     stream) {
    const int tile_cols = ncols <= 32768 ? 1024 : (ncols <= 65536 ? 2048 : 4096);
    const int n_tiles   = (ncols + tile_cols - 1) / tile_cols;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4_QSA_TOPK_HIST] engaged (ncols=%d, nrows=%d, k=%d, n_tiles=%d, tile_cols=%d)\n",
            ncols, nrows, k, n_tiles, tile_cols);
    }

    ggml_cuda_pool_alloc<int32_t>  g_hist(pool, (size_t) nrows * Q4_TOPK_HIST_BINS);
    ggml_cuda_pool_alloc<int32_t>  g_meta(pool, (size_t) nrows * Q4_TOPK_HIST_META);
    ggml_cuda_pool_alloc<uint32_t> eq_key(pool, (size_t) nrows * Q4_TOPK_HIST_EQ_CAP);
    ggml_cuda_pool_alloc<int32_t>  eq_col(pool, (size_t) nrows * Q4_TOPK_HIST_EQ_CAP);

    CUDA_CHECK(cudaMemsetAsync(g_hist.get(), 0, (size_t) nrows * Q4_TOPK_HIST_BINS * sizeof(int32_t), stream));
    const dim3 grid_t((unsigned) n_tiles, (unsigned) nrows, 1);
    q4_qsa_topk_hist11_kernel<<<grid_t, 256, 0, stream>>>(src, g_hist.get(), ncols, tile_cols);
    q4_qsa_topk_thresh11_kernel<<<(unsigned) nrows, 512, 0, stream>>>(g_hist.get(), g_meta.get(), k);
    q4_qsa_topk_extract11_kernel<<<grid_t, 256, 0, stream>>>(
        src, g_meta.get(), dst, eq_key.get(), eq_col.get(), ncols, k, tile_cols);
    q4_qsa_topk_finalize11_kernel<<<(unsigned) nrows, 256, 0, stream>>>(
        src, g_meta.get(), eq_key.get(), eq_col.get(), dst, ncols, k);
    CUDA_CHECK(cudaGetLastError());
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
    const int hist_mode = q4_qsa_topk_hist_mode();
    const bool hist_auto_deep = (hist_mode == -1) && ggml_cuda_q4_qsa_topk_split_enabled() && ncols > 24576;
    if ((hist_mode > 0 || hist_auto_deep) && ncols > 4096 && ncols <= 262144 && k >= 65 && k <= 1024 && k < ncols && nrows >= 1 && nrows <= 32) {
        q4_qsa_topk_hist11_run(pool, src, dst, (int) ncols, (int) nrows, (int) k, stream);
        if (hist_mode == 2) {
            ggml_cuda_pool_alloc<int> ref_dst(pool, (size_t) nrows * (size_t) k);
            if (!ggml_cuda_top_k_ampere_launch(src, ref_dst.get(), ncols, nrows, k, stream)) {
                GGML_ABORT("Q4_QSA_TOPK_HIST=2: reference ampere topk unavailable for ncols=%lld k=%lld",
                    (long long) ncols, (long long) k);
            }
            const int total = (int) (nrows * k);
            q4_qsa_topk_hist11_check_kernel<<<(total + 255) / 256, 256, 0, stream>>>(ref_dst.get(), dst, total, (int) k);
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }
    if (!ggml_cuda_q4_qsa_topk_split_enabled()) {
        return false;
    }
    if (ncols <= 8192 || ncols > 65536 || k < 65 || k > 1024 || nrows < 1 || nrows > 32) {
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
        GGML_LOG_INFO("[Q4_QSA_TOPK_SPLIT] engaged (ncols=%lld, nrows=%lld, k=%lld, n_tiles=%lld, tile_cols=%lld, n_cand=%lld)\n",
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
