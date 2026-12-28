#include "topk-hist-direct.cuh"
#include "nano-topk-sort.cuh"
#include "topk-bitmap-compact.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-inkrel.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

// Defined in fattn.cu (non-static).
bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2);

bool ggml_cuda_topk_hist_direct_enabled() {
    static const bool enabled = ggml_cuda_topk_hist_direct_flag_enabled(std::getenv("GGML_CUDA_TOPK_HIST_DIRECT"));
    return enabled;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

template <int BLOCK>
static __device__ __forceinline__ int topk_hist_scan_excl(const int v, int * s_warp, int * total) {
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

static __device__ __forceinline__ void topk_hist_bitonic_sort_asc(int32_t * s_buf, const int n_sort, const int tid, const int nthr) {
    const int half_n = n_sort >> 1;
    for (int size = 2; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int p = tid; p < half_n; p += nthr) {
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
}

static __device__ __forceinline__ int topk_hist_next_pow2(int x) {
    int n = 1;
    while (n < x) {
        n <<= 1;
    }
    return n;
}

static __device__ __forceinline__ void topk_hist_accum_bin(
        int32_t * s_hist, const bool in, const float val, const int lane) {
    const uint32_t bin = in ? (topk_hist_ord_key(val) >> TOPK_HIST_SHIFT) : 0xffffffffu;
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

// Kernel 1: identity fill [0..k-1] when ncols == k <= 2048.
static __global__ void __launch_bounds__(256) k_topk_hist_identity(
        int * __restrict__ dst,
        const int          k) {
    const int row_id = blockIdx.x;
    int * dst_row = dst + (size_t) row_id * k;
    for (int i = threadIdx.x; i < k; i += 256) {
        dst_row[i] = i;
    }
}

// Kernel 2: Multi-CTA 12-bit histogram (4096 bins, 16 KB static smem -> 6 blocks/SM = 100% occ on sm_86).
// Optional mrange (I32 [2, ...]) skips dead causal tiles completely without reading scores from DRAM.
static __global__ void __launch_bounds__(256) k_topk_hist12_count(
        const float   * __restrict__ src,
        int32_t       * __restrict__ g_hist,
        const int                    ncols,
        const int                    tile_cols,
        const int32_t * __restrict__ range_mask,
        const int                    m_ne1,
        const int                    m_ne3,
        const size_t                 m_nb1,
        const size_t                 m_nb3) {
    __shared__ int32_t s_hist[TOPK_HIST_BINS];
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int row_id = blockIdx.y;
    const int c0     = blockIdx.x * tile_cols;
    const int c1     = min(ncols, c0 + tile_cols);

    int l0     = c0;
    int l1     = c1;
    int dead_n = 0;
    if (range_mask != nullptr) {
        const int r1 = row_id % m_ne1;
        const int r3 = (row_id / m_ne1) % m_ne3;
        const int32_t * mr = (const int32_t *) ((const char *) range_mask + (size_t) r1 * m_nb1 + (size_t) r3 * m_nb3);
        const int lo = max(0, min(ncols, (int) mr[0]));
        const int hi = max(lo, min(ncols, (int) mr[1]));
        l0 = max(c0, lo);
        l1 = min(c1, hi);
        if (l0 >= l1) {
            if (tid == 0 && c1 > c0) {
                atomicAdd(g_hist + (size_t) row_id * TOPK_HIST_BINS + TOPK_HIST_BIN_NINF, c1 - c0);
            }
            return;
        }
        dead_n = (c1 - c0) - (l1 - l0);
    }

    int4 * s_hist4 = reinterpret_cast<int4 *>(s_hist);
    const int4 zero4 = make_int4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_hist4[i * 256 + tid] = zero4;
    }
    __syncthreads();

    const float * row = src + (size_t) row_id * ncols;
    const int len = l1 - l0;
    if (len > 0) {
        const bool vec4_ok = (((uintptr_t) (row + l0)) & 15u) == 0u;
        if (vec4_ok) {
            const int n_vec = len >> 2;
            const float4 * row4 = reinterpret_cast<const float4 *>(row + l0);
            const int n_iters = (n_vec + 255) >> 8;
            for (int it = 0; it < n_iters; ++it) {
                const int v = it * 256 + tid;
                const bool in = v < n_vec;
                const float4 vals = in ? __ldg(row4 + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                topk_hist_accum_bin(s_hist, in, vals.x, lane);
                topk_hist_accum_bin(s_hist, in, vals.y, lane);
                topk_hist_accum_bin(s_hist, in, vals.z, lane);
                topk_hist_accum_bin(s_hist, in, vals.w, lane);
            }
            const int tail0 = l0 + (n_vec << 2);
            const int c = tail0 + tid;
            const bool in_tail = c < l1;
            topk_hist_accum_bin(s_hist, in_tail, in_tail ? __ldg(row + c) : 0.0f, lane);
        } else {
            const int n_iters = (len + 255) >> 8;
            for (int it = 0; it < n_iters; ++it) {
                const int c = l0 + it * 256 + tid;
                const bool in = c < l1;
                topk_hist_accum_bin(s_hist, in, in ? __ldg(row + c) : 0.0f, lane);
            }
        }
    }
    __syncthreads();

    int32_t * g_hist_row = g_hist + (size_t) row_id * TOPK_HIST_BINS;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx4 = i * 256 + tid;
        const int4 v = s_hist4[idx4];
        const int b = idx4 << 2;
        if (v.x != 0) atomicAdd(g_hist_row + b + 0, v.x);
        if (v.y != 0) atomicAdd(g_hist_row + b + 1, v.y);
        if (v.z != 0) atomicAdd(g_hist_row + b + 2, v.z);
        if (v.w != 0) atomicAdd(g_hist_row + b + 3, v.w);
    }
    if (tid == 0 && dead_n > 0) {
        atomicAdd(g_hist_row + TOPK_HIST_BIN_NINF, dead_n);
    }
}

// Kernel 3: Descending scan of 4096-bin histogram to locate threshold bin b_thresh.
static __global__ void __launch_bounds__(512) k_topk_hist12_thresh(
        const int32_t * __restrict__ g_hist,
        int32_t       * __restrict__ g_meta,
        const int                    k) {
    __shared__ int32_t s_warp[16];
    const int tid    = threadIdx.x;
    const int row_id = blockIdx.x;

    const int32_t * h_row = g_hist + (size_t) row_id * TOPK_HIST_BINS;
    const int b_lo = (TOPK_HIST_BINS - 8) - 8 * tid; // 4088, 4080, ..., 0 (32-byte aligned)
    const int4 lo4 = *reinterpret_cast<const int4 *>(h_row + b_lo);
    const int4 hi4 = *reinterpret_cast<const int4 *>(h_row + b_lo + 4);
    const int32_t hs[8] = { hi4.w, hi4.z, hi4.y, hi4.x, lo4.w, lo4.z, lo4.y, lo4.x };
    const int my_sum = (hs[0] + hs[1] + hs[2] + hs[3]) + (hs[4] + hs[5] + hs[6] + hs[7]);

    int total = 0;
    int above = topk_hist_scan_excl<512>(my_sum, s_warp, &total);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int32_t h = hs[j];
        if (above < k && above + h >= k) {
            int32_t * m_row = g_meta + (size_t) row_id * TOPK_HIST_META;
            m_row[0] = (b_lo + 7) - j; // b_thresh
            m_row[1] = above;          // n_gt
            m_row[2] = k - above;      // rem_eq
            m_row[3] = h;              // count_eq
            m_row[4] = 0;              // gt_write_cnt
            m_row[5] = 0;              // eq_write_cnt
            break;
        }
        above += h;
    }
}

static __device__ __forceinline__ void topk_hist_extract_emit(
        const bool in, const int c, const float val,
        const int b_thresh, const bool eq_fits, const int k,
        const int lane, const uint32_t lt,
        int32_t  * m_row,
        int      * dst_row,
        uint32_t * eq_key_row,
        int32_t  * eq_col_row) {
    const uint32_t key = in ? topk_hist_ord_key(val) : 0u;
    const int      bin = in ? (int) (key >> TOPK_HIST_SHIFT) : -1;
    const bool is_gt = in && (bin > b_thresh);
    const bool is_eq = in && (bin == b_thresh) && eq_fits;

    const uint32_t bg = __ballot_sync(0xffffffffu, is_gt);
    if (bg != 0u) {
        int base = 0;
        if (lane == 0) {
            base = atomicAdd(m_row + 4, __popc(bg));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_gt) {
            // the counts come from an earlier read of src: stay inside the row if the scores changed since
            const int pos = base + __popc(bg & lt);
            if (pos < k) {
                dst_row[pos] = c;
            }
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
            if (pos < TOPK_HIST_EQ_CAP) {
                eq_key_row[pos] = key;
                eq_col_row[pos] = c;
            }
        }
    }
}

// Kernel 4: Multi-CTA extraction of strictly-greater elements into dst and boundary-bin elements into eq buffer.
static __global__ void __launch_bounds__(256) k_topk_hist12_extract(
        const float   * __restrict__ src,
        int32_t       * __restrict__ g_meta,
        int           * __restrict__ dst,
        uint32_t      * __restrict__ eq_key,
        int32_t       * __restrict__ eq_col,
        const int                    ncols,
        const int                    k,
        const int                    tile_cols,
        const int32_t * __restrict__ range_mask,
        const int                    m_ne1,
        const int                    m_ne3,
        const size_t                 m_nb1,
        const size_t                 m_nb3) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const uint32_t lt = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int row_id = blockIdx.y;
    const int c0     = blockIdx.x * tile_cols;
    const int c1     = min(ncols, c0 + tile_cols);

    int32_t * m_row    = g_meta + (size_t) row_id * TOPK_HIST_META;
    const int b_thresh = __ldg(m_row + 0);
    const int n_gt     = __ldg(m_row + 1);
    const int count_eq = __ldg(m_row + 3);
    const bool eq_fits = (count_eq <= TOPK_HIST_EQ_CAP);

    if (n_gt == 0 && !eq_fits) {
        return;
    }

    int l0 = c0;
    int l1 = c1;
    if (range_mask != nullptr && b_thresh > TOPK_HIST_BIN_NINF) {
        const int r1 = row_id % m_ne1;
        const int r3 = (row_id / m_ne1) % m_ne3;
        const int32_t * mr = (const int32_t *) ((const char *) range_mask + (size_t) r1 * m_nb1 + (size_t) r3 * m_nb3);
        const int lo = max(0, min(ncols, (int) mr[0]));
        const int hi = max(lo, min(ncols, (int) mr[1]));
        l0 = max(c0, lo);
        l1 = min(c1, hi);
        if (l0 >= l1) {
            return;
        }
    }

    const float * row        = src + (size_t) row_id * ncols;
    int         * dst_row    = dst + (size_t) row_id * k;
    uint32_t    * eq_key_row = eq_key + (size_t) row_id * TOPK_HIST_EQ_CAP;
    int32_t     * eq_col_row = eq_col + (size_t) row_id * TOPK_HIST_EQ_CAP;

    const int len = l1 - l0;
    if (len <= 0) {
        return;
    }

    const bool vec4_ok = (((uintptr_t) (row + l0)) & 15u) == 0u;
    if (vec4_ok) {
        const int n_vec = len >> 2;
        const float4 * row4 = reinterpret_cast<const float4 *>(row + l0);
        const int n_iters = (n_vec + 255) >> 8;
        for (int it = 0; it < n_iters; ++it) {
            const int v = it * 256 + tid;
            const bool in = v < n_vec;
            const int base_c = l0 + (v << 2);
            const float4 vals = in ? __ldg(row4 + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            topk_hist_extract_emit(in, base_c + 0, vals.x, b_thresh, eq_fits, k, lane, lt, m_row, dst_row, eq_key_row, eq_col_row);
            topk_hist_extract_emit(in, base_c + 1, vals.y, b_thresh, eq_fits, k, lane, lt, m_row, dst_row, eq_key_row, eq_col_row);
            topk_hist_extract_emit(in, base_c + 2, vals.z, b_thresh, eq_fits, k, lane, lt, m_row, dst_row, eq_key_row, eq_col_row);
            topk_hist_extract_emit(in, base_c + 3, vals.w, b_thresh, eq_fits, k, lane, lt, m_row, dst_row, eq_key_row, eq_col_row);
        }
        const int tail0 = l0 + (n_vec << 2);
        const int c = tail0 + tid;
        const bool in_tail = c < l1;
        topk_hist_extract_emit(in_tail, c, in_tail ? __ldg(row + c) : 0.0f,
                               b_thresh, eq_fits, k, lane, lt, m_row, dst_row, eq_key_row, eq_col_row);
    } else {
        const int n_iters = (len + 255) >> 8;
        for (int it = 0; it < n_iters; ++it) {
            const int c = l0 + it * 256 + tid;
            const bool in = c < l1;
            topk_hist_extract_emit(in, c, in ? __ldg(row + c) : 0.0f,
                                   b_thresh, eq_fits, k, lane, lt, m_row, dst_row, eq_key_row, eq_col_row);
        }
    }
}

// Kernel 5: Exact boundary-bin refinement (2x 10-bit passes) + exact lowest-col tie-break + 2048-elem smem bitonic sort.
static __global__ void __launch_bounds__(512) k_topk_hist12_finalize(
        const float    * __restrict__ src,
        const int32_t  * __restrict__ g_meta,
        const uint32_t * __restrict__ eq_key,
        const int32_t  * __restrict__ eq_col,
        int            * __restrict__ dst,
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
    int            * dst_row    = dst + (size_t) row_id * k;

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

        // Single-value special bins (NaN, -Inf, +Inf) skip both 10-bit key refinement passes.
        if (b_thresh == TOPK_HIST_BIN_NAN || b_thresh == TOPK_HIST_BIN_NINF || b_thresh == TOPK_HIST_BIN_PINF) {
            prefix = (b_thresh == TOPK_HIST_BIN_NAN)  ? 0x00000000u :
                     (b_thresh == TOPK_HIST_BIN_NINF) ? 0x007fffffu : 0xff800000u;
            pmask  = 0xffffffffu;
            done   = (count_eq == rem_eq) ? 1 : 0;
        } else {
            // Two descending 10-bit passes over the remaining 20 low bits: [10..19], [0..9]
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
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                    const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                    if (valid && lane == (__ffs((int) peers) - 1)) {
                        atomicAdd(&s_hist[bin], __popc(peers));
                    }
#else
                    if (valid) {
                        atomicAdd(&s_hist[bin], 1);
                    }
#endif
                }
                __syncthreads();

                const int b0 = 1023 - 2 * tid;
                const int b1 = b0 - 1;
                const int h0 = s_hist[b0];
                const int h1 = s_hist[b1];
                int total = 0;
                const int above0 = topk_hist_scan_excl<512>(h0 + h1, s_warp, &total);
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
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                        const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                        if (valid && lane == (__ffs((int) peers) - 1)) {
                            atomicAdd(&s_hist[bin], __popc(peers));
                        }
#else
                        if (valid) {
                            atomicAdd(&s_hist[bin], 1);
                        }
#endif
                    }
                    __syncthreads();

                    const int b0 = 2 * tid;
                    const int b1 = b0 + 1;
                    const int h0 = s_hist[b0];
                    const int h1 = s_hist[b1];
                    int total = 0;
                    const int below0 = topk_hist_scan_excl<512>(h0 + h1, s_warp, &total);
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
            // Streaming fallback (count_eq > EQ_CAP): src_row is already in ascending column order,
            // so taking the first `rank` ties in chunked ascending scan is exact without column radix passes.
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
                    const int tie_rank = topk_hist_scan_excl<512>(is_tie ? 1 : 0, s_warp, &block_ties);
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
                // snapshot before the next chunk's atomicAdd (no barrier precedes it when done == 1)
                const int write_cnt = s_write_cnt;
                __syncthreads();
                if (write_cnt >= k) {
                    break;
                }
            }
        }
    }

    const int n_sort = topk_hist_next_pow2(k);
    for (int i = k + tid; i < n_sort; i += 512) {
        s_out[i] = INT_MAX;
    }
    __syncthreads();
    if (n_sort > 1) {
        topk_hist_bitonic_sort_asc(s_out, n_sort, tid, 512);
    }

    for (int i = tid; i < k; i += 512) {
        dst_row[i] = s_out[i];
    }
}

// Kernel 6: Direct sparse-index builder for ncols1 == 1 (T = 1..4 on Nano).
// Fast path O(n_top) when top_k is already strictly ascending; exact bitonic sort+dedup fallback if unsorted/duplicate.
static __global__ void __launch_bounds__(512) k_direct_sparse_nc1(
        const half    * __restrict__ orig_mask,
        const int32_t * __restrict__ top_k,
        int32_t       * __restrict__ indices,
        int32_t       * __restrict__ counts,
        const int                    n_kv,
        const int                    n_top,
        const int                    n_kv_max,
        const int                    m1,
        const int                    m3,
        const int64_t                sm1,
        const int64_t                sm3,
        const int64_t                sk1,
        const int64_t                sk3) {
    ggml_cuda_pdl_sync();

    __shared__ int32_t s_idx[TOPK_HIST_MAX_K];
    __shared__ int32_t s_warp[16];
    __shared__ int32_t s_is_asc;

    const int tid = threadIdx.x;
    const int q   = blockIdx.x;
    const int seq = blockIdx.y;

    const half    * mask_row = orig_mask + (q % m1) * sm1 + (seq % m3) * sm3;
    const int32_t * tk_row   = top_k     + (int64_t) q * sk1 + (int64_t) seq * sk3;
    const int64_t   list_idx = (int64_t) seq * gridDim.x + q;
    int32_t       * out      = indices + list_idx * n_kv_max;

    if (tid == 0) {
        s_is_asc = 1;
    }
    for (int i = tid; i < n_top; i += 512) {
        s_idx[i] = __ldg(tk_row + i);
    }
    __syncthreads();

    for (int i = tid; i < n_top; i += 512) {
        if (i > 0 && s_idx[i - 1] >= s_idx[i]) {
            atomicAnd(&s_is_asc, 0);
        }
    }
    __syncthreads();

    for (int i = tid; i < n_top; i += 512) {
        const int32_t c = s_idx[i];
        const bool ok = (c >= 0 && c < n_kv) && isfinite(__half2float(__ldg(mask_row + c)));
        s_idx[i] = ok ? c : INT_MAX;
    }
    __syncthreads();

    const bool is_asc = (s_is_asc != 0);
    if (!is_asc) {
        const int n_sort = topk_hist_next_pow2(n_top);
        for (int i = n_top + tid; i < n_sort; i += 512) {
            s_idx[i] = INT_MAX;
        }
        __syncthreads();
        if (n_sort > 1) {
            topk_hist_bitonic_sort_asc(s_idx, n_sort, tid, 512);
        }
    }

    const int i0 = tid * 4;
    const int i1 = min(i0 + 4, n_top);
    int cnt = 0;
    for (int i = i0; i < i1; ++i) {
        const int32_t v = s_idx[i];
        if (v != INT_MAX && (is_asc || i == 0 || v != s_idx[i - 1])) {
            ++cnt;
        }
    }
    int total = 0;
    int base = topk_hist_scan_excl<512>(cnt, s_warp, &total);

    for (int i = i0; i < i1 && base < n_kv_max; ++i) {
        const int32_t v = s_idx[i];
        if (v != INT_MAX && (is_asc || i == 0 || v != s_idx[i - 1])) {
            out[base++] = v;
        }
    }

    const int count = min(total, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += 512) {
        out[i] = -1;
    }
    if (tid == 0) {
        counts[list_idx] = count;
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

// Kernel 7: Direct sparse-index builder for multi-query groups (ncols1 == 2 or 4, or 4-query halves of ncols1 == 8).
template <int MAX_ELEMS, bool IS_HALF_STAGE>
static __global__ void __launch_bounds__(512) k_direct_sparse_multi(
        const half    * __restrict__ orig_mask,
        const int32_t * __restrict__ top_k,
        int32_t       * __restrict__ out_indices,
        int32_t       * __restrict__ out_counts,
        const int                    n_kv,
        const int                    n_queries,
        const int                    n_top,
        const int                    ncols1,
        const int                    n_kv_max,
        const int                    m1,
        const int                    m3,
        const int64_t                sm1,
        const int64_t                sm3,
        const int64_t                sk1,
        const int64_t                sk3) {
    if constexpr (!IS_HALF_STAGE) {
        ggml_cuda_pdl_sync();
    }

    __shared__ int32_t s_buf[MAX_ELEMS];
    __shared__ int32_t s_warp[16];

    const int tid   = threadIdx.x;
    const int group = blockIdx.x;
    const int seq   = blockIdx.y;
    const int half_id = IS_HALF_STAGE ? blockIdx.z : 0;

    const int q0_grp = group * ncols1 + (IS_HALF_STAGE ? half_id * 4 : 0);
    const int q_cap  = IS_HALF_STAGE ? min(group * ncols1 + ncols1, n_queries) : n_queries;
    const int m_max  = IS_HALF_STAGE ? 4 : ncols1;
    const int m      = max(0, min(m_max, q_cap - q0_grp));
    const int total_in = m * n_top;

    const int64_t out_slot = IS_HALF_STAGE
        ? (((int64_t) seq * gridDim.x + group) * 2 + half_id)
        : ((int64_t) seq * gridDim.x + group);
    const int out_cap = IS_HALF_STAGE ? MAX_ELEMS : n_kv_max;
    int32_t * out = out_indices + out_slot * out_cap;

    if (total_in == 0) {
        if constexpr (!IS_HALF_STAGE) {
            for (int i = tid; i < n_kv_max; i += 512) {
                out[i] = -1;
            }
        }
        if (tid == 0) {
            out_counts[out_slot] = 0;
        }
        if constexpr (!IS_HALF_STAGE) {
            __syncthreads();
            ggml_cuda_pdl_lc();
        }
        return;
    }

    for (int ql = 0; ql < m; ++ql) {
        const int q = q0_grp + ql;
        const half    * mask_row = orig_mask + (q % m1) * sm1 + (seq % m3) * sm3;
        const int32_t * tk_row   = top_k     + (int64_t) q * sk1 + (int64_t) seq * sk3;
        const int base_s = ql * n_top;
        for (int pos = tid; pos < n_top; pos += 512) {
            const int32_t c = __ldg(tk_row + pos);
            const bool ok = (c >= 0 && c < n_kv) && isfinite(__half2float(__ldg(mask_row + c)));
            s_buf[base_s + pos] = ok ? c : INT_MAX;
        }
    }

    const int n_sort = topk_hist_next_pow2(total_in);
    for (int i = total_in + tid; i < n_sort; i += 512) {
        s_buf[i] = INT_MAX;
    }
    __syncthreads();

    if (n_sort > 1) {
        topk_hist_bitonic_sort_asc(s_buf, n_sort, tid, 512);
    }

    const int per_thr = (total_in + 511) >> 9;
    const int i0 = min(tid * per_thr, total_in);
    const int i1 = min(i0 + per_thr, total_in);
    int cnt = 0;
    for (int i = i0; i < i1; ++i) {
        const int32_t v = s_buf[i];
        if (v != INT_MAX && (i == 0 || v != s_buf[i - 1])) {
            ++cnt;
        }
    }
    int total = 0;
    int base = topk_hist_scan_excl<512>(cnt, s_warp, &total);

    for (int i = i0; i < i1 && base < out_cap; ++i) {
        const int32_t v = s_buf[i];
        if (v != INT_MAX && (i == 0 || v != s_buf[i - 1])) {
            out[base++] = v;
        }
    }

    const int count = min(total, out_cap);
    if constexpr (!IS_HALF_STAGE) {
        for (int i = count + tid; i < n_kv_max; i += 512) {
            out[i] = -1;
        }
    }
    if (tid == 0) {
        out_counts[out_slot] = count;
    }
    if constexpr (!IS_HALF_STAGE) {
        __syncthreads();
        ggml_cuda_pdl_lc();
    }
}

// Kernel 8: Parallel Merge-Path deduplicating union of two sorted unique lists (Stage 2 for ncols1 == 8).
static __global__ void __launch_bounds__(512) k_direct_sparse_merge2(
        const int32_t * __restrict__ half_indices,
        const int32_t * __restrict__ half_counts,
        int32_t       * __restrict__ indices,
        int32_t       * __restrict__ counts,
        const int                    half_stride,
        const int                    n_kv_max) {
    ggml_cuda_pdl_sync();

    __shared__ int32_t s_warp[16];
    const int tid   = threadIdx.x;
    const int group = blockIdx.x;
    const int seq   = blockIdx.y;
    const int64_t list_idx = (int64_t) seq * gridDim.x + group;

    const int32_t * A    = half_indices + (list_idx * 2 + 0) * half_stride;
    const int32_t * B    = half_indices + (list_idx * 2 + 1) * half_stride;
    const int       lenA = half_counts[list_idx * 2 + 0];
    const int       lenB = half_counts[list_idx * 2 + 1];
    int32_t       * out  = indices + list_idx * n_kv_max;

    const int total_in = lenA + lenB;
    const int per_thr  = (total_in + 511) >> 9;
    const int diag0    = min(tid * per_thr, total_in);
    const int diag1    = min(diag0 + per_thr, total_in);

    int lo = max(0, diag0 - lenB);
    int hi = min(diag0, lenA);
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        const int b   = diag0 - mid;
        if (A[mid - 1] <= B[b]) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int a0 = lo;
    const int b0 = diag0 - lo;

    const int steps = diag1 - diag0;
    int ia = a0;
    int ib = b0;
    int cnt = 0;
    for (int s = 0; s < steps; ++s) {
        const bool take_a = (ia < lenA) && (ib >= lenB || A[ia] <= B[ib]);
        if (take_a) {
            ++ia;
            ++cnt;
        } else {
            const int32_t bv = B[ib++];
            if (ia == 0 || A[ia - 1] != bv) {
                ++cnt;
            }
        }
    }

    int total = 0;
    int base = topk_hist_scan_excl<512>(cnt, s_warp, &total);

    ia = a0;
    ib = b0;
    for (int s = 0; s < steps && base < n_kv_max; ++s) {
        const bool take_a = (ia < lenA) && (ib >= lenB || A[ia] <= B[ib]);
        if (take_a) {
            out[base++] = A[ia++];
        } else {
            const int32_t bv = B[ib++];
            if (ia == 0 || A[ia - 1] != bv) {
                out[base++] = bv;
            }
        }
    }

    const int count = min(total, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += 512) {
        out[i] = -1;
    }
    if (tid == 0) {
        counts[list_idx] = count;
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

static const ggml_tensor * tensor_view_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool is_local_cuda_tensor(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    const ggml_tensor * root = tensor_view_root(t);
    if (root == nullptr || root->buffer == nullptr) {
        return false;
    }
    return ggml_backend_buffer_get_type(root->buffer) == ggml_backend_cuda_buffer_type(ctx.device);
}

static void tensor_byte_span(const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
    lo = reinterpret_cast<uintptr_t>(t->data);
    size_t span = ggml_nbytes(t);
    const size_t blck = (size_t) ggml_blck_size(t->type);
    const size_t ts   = ggml_type_size(t->type);
    if (blck > 0 && ts > 0 && t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
        const size_t strided =
            ((size_t) (t->ne[0] - 1) / blck) * t->nb[0] +
            (size_t) (t->ne[1] - 1) * t->nb[1] +
            (size_t) (t->ne[2] - 1) * t->nb[2] +
            (size_t) (t->ne[3] - 1) * t->nb[3] + ts;
        if (strided > span) {
            span = strided;
        }
    }
    hi = lo + span;
}

static bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    uintptr_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    tensor_byte_span(a, a0, a1);
    tensor_byte_span(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

static bool node_is_view_or_noop(const ggml_tensor * t) {
    if (t == nullptr) {
        return true;
    }
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

// Conservative check that fa is guaranteed to take launch_fattn(use_sparse=true, ncols1=1) on F16 K/V,
// allowing TOP_K_MASK (sel) to be elided and orig_mask read directly for selected indices.
static bool fa_guaranteed_sparse_nc1(const int device, const ggml_tensor * fa, const ggml_tensor * sel, const ggml_tensor * orig_mask) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || cc == GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (fa->src[6] != nullptr || fa->src[8] != nullptr || fa->src[9] != nullptr) {
        return false;
    }
    if (ggml_flash_attn_ext_is_inkrel(fa) || ggml_flash_attn_ext_get_lse(fa) != nullptr) {
        return false;
    }
    const ggml_tensor * Q = fa->src[0];
    const ggml_tensor * K = fa->src[1];
    const ggml_tensor * V = fa->src[2];
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    if (Q->ne[3] != K->ne[3] || K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) {
        return false;
    }
    // Check identical shape & 16-byte stride alignment between orig_mask and sel.
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (orig_mask->ne[d] != sel->ne[d]) {
            return false;
        }
    }
    if ((K->ne[1] % 256) != 0) {
        return false;
    }
    for (const ggml_tensor * t : { Q, K, V, sel, orig_mask }) {
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            if ((t->nb[d] % 16) != 0) {
                return false;
            }
        }
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) fa->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) fa->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // Respect prefill ncols2 override if explicitly set.
    static const bool has_prefill_ncols2_override = [] {
        const char * e = std::getenv("GGML_CUDA_FA_PREFILL_NCOLS2");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (has_prefill_ncols2_override) {
        return false;
    }

    const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
    const int64_t DKQ = Q->ne[0];
    const int64_t DV  = V->ne[0];
    int ncols2 = 0;
    if (DKQ == 256 && DV == 256) {
        if (gqa_ratio <= 4 || Q->ne[1] > 4) {
            return false;
        }
        ncols2 = 8;
    } else if (DKQ == 512 && DV == 512) {
        if (gqa_ratio <= 4) {
            return false;
        }
        ncols2 = 8;
    } else if (DKQ == 576 && DV == 512) {
        if (gqa_ratio < 16 || (gqa_ratio % 16) != 0) {
            return false;
        }
        ncols2 = 16;
    } else {
        return false;
    }

    return ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, fa, 1, ncols2);
}

} // namespace

bool ggml_cuda_topk_hist_direct_try_ex(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool force_enable) {
    if ((!force_enable && !ggml_cuda_topk_hist_direct_enabled()) || dst == nullptr || dst->op != GGML_OP_TOP_K) {
        return false;
    }
    const int device = ctx.device;
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    if (src0 == nullptr || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const int64_t k     = dst->ne[0];
    if (!ggml_cuda_topk_hist_direct_top_k_fits(ncols, nrows, k)) {
        return false;
    }

    const float * src0_d = static_cast<const float *>(src0->data);
    int         * dst_d  = static_cast<int *>(dst->data);
    cudaStream_t  stream = ctx.stream();

    if (ncols == k) {
        k_topk_hist_identity<<<(unsigned) nrows, 256, 0, stream>>>(dst_d, (int) k);
        CUDA_CHECK(cudaGetLastError());
        ctx.fusion_stats.topk_hist_direct++;
        return true;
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

    const int tile_cols = ggml_cuda_topk_hist_direct_tile_cols(ncols, nrows);
    const int n_tiles   = (int) ((ncols + tile_cols - 1) / tile_cols);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[TOPK_HIST_DIRECT] engaged (ncols=%lld, nrows=%lld, k=%lld, n_tiles=%d, tile_cols=%d, range_mask=%d)\n",
            (long long) ncols, (long long) nrows, (long long) k, n_tiles, tile_cols, range_mask != nullptr ? 1 : 0);
    }

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<int32_t>  g_hist(pool, (size_t) nrows * TOPK_HIST_BINS);
    ggml_cuda_pool_alloc<int32_t>  g_meta(pool, (size_t) nrows * TOPK_HIST_META);
    ggml_cuda_pool_alloc<uint32_t> eq_key(pool, (size_t) nrows * TOPK_HIST_EQ_CAP);
    ggml_cuda_pool_alloc<int32_t>  eq_col(pool, (size_t) nrows * TOPK_HIST_EQ_CAP);

    const int32_t * mr_d   = range_mask ? (const int32_t *) range_mask->data : nullptr;
    const int       m_ne1  = range_mask ? (int) range_mask->ne[1] : 1;
    const int       m_ne3  = range_mask ? (int) range_mask->ne[3] : 1;
    const size_t    m_nb1  = range_mask ? range_mask->nb[1] : 0;
    const size_t    m_nb3  = range_mask ? range_mask->nb[3] : 0;

    CUDA_CHECK(cudaMemsetAsync(g_hist.get(), 0, (size_t) nrows * TOPK_HIST_BINS * sizeof(int32_t), stream));
    const dim3 grid_t((unsigned) n_tiles, (unsigned) nrows, 1);
    k_topk_hist12_count<<<grid_t, 256, 0, stream>>>(
        src0_d, g_hist.get(), (int) ncols, tile_cols, mr_d, m_ne1, m_ne3, m_nb1, m_nb3);
    k_topk_hist12_thresh<<<(unsigned) nrows, 512, 0, stream>>>(g_hist.get(), g_meta.get(), (int) k);
    k_topk_hist12_extract<<<grid_t, 256, 0, stream>>>(
        src0_d, g_meta.get(), dst_d, eq_key.get(), eq_col.get(), (int) ncols, (int) k, tile_cols,
        mr_d, m_ne1, m_ne3, m_nb1, m_nb3);
    if (!ggml_cuda_nano_topk_finalize_try(
            ctx, src0_d, g_meta.get(), eq_key.get(), eq_col.get(), dst_d, (int) ncols, (int) k, (int) nrows, stream)) {
        k_topk_hist12_finalize<<<(unsigned) nrows, 512, 0, stream>>>(
            src0_d, g_meta.get(), eq_key.get(), eq_col.get(), dst_d, (int) ncols, (int) k);
        CUDA_CHECK(cudaGetLastError());
    }

    ctx.fusion_stats.topk_hist_direct++;
    return true;
}

bool ggml_cuda_topk_hist_direct_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    return ggml_cuda_topk_hist_direct_try_ex(ctx, dst, false);
}

void ggml_cuda_topk_hist_direct_add_alloc_deps(
        const ggml_cgraph *                 cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_topk_hist_direct_enabled() || cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * fa = cgraph->nodes[i];
        const ggml_tensor * sel       = nullptr;
        const ggml_tensor * orig_mask = nullptr;
        const ggml_tensor * top_k     = nullptr;
        if (!ggml_cuda_topk_hist_direct_match_fa_mask(fa, &sel, &orig_mask, &top_k)) {
            continue;
        }
        // Keep orig_mask and top_k allocated until fa completes so ggml_gallocr never aliases them.
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(orig_mask), fa);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(top_k), fa);
        if (orig_mask->view_src != nullptr) {
            params->add_alloc_dep(params->user_data, orig_mask->view_src, fa);
        }
        if (top_k->view_src != nullptr) {
            params->add_alloc_dep(params->user_data, top_k->view_src, fa);
        }
    }
}

void ggml_cuda_topk_hist_direct_plan(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        std::vector<uint8_t> &      skip_mask) {
    ctx.topk_hist_direct_fas.clear();
    skip_mask.clear();

    if (!ggml_cuda_topk_hist_direct_enabled() || cgraph == nullptr || cgraph->n_nodes <= 0) {
        return;
    }
    static const bool disable_fusion = [] {
        const char * e = std::getenv("GGML_CUDA_DISABLE_FUSION");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (disable_fusion) {
        return;
    }

    // Count all uses of every tensor (as src or view_src) and map tensor -> node index.
    std::unordered_map<const ggml_tensor *, int> node_idx;
    std::unordered_map<const ggml_tensor *, int> use_cnt;
    node_idx.reserve((size_t) cgraph->n_nodes * 2);
    use_cnt.reserve((size_t) cgraph->n_nodes * 2);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        node_idx[t] = i;
        if (t->view_src != nullptr) {
            use_cnt[t->view_src]++;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr) {
                use_cnt[t->src[s]]++;
            }
        }
    }

    for (int i_fa = 0; i_fa < cgraph->n_nodes; ++i_fa) {
        const ggml_tensor * fa        = cgraph->nodes[i_fa];
        const ggml_tensor * sel       = nullptr;
        const ggml_tensor * orig_mask = nullptr;
        const ggml_tensor * top_k     = nullptr;
        if (!ggml_cuda_topk_hist_direct_match_fa_mask(fa, &sel, &orig_mask, &top_k)) {
            continue;
        }
        auto it_sel = node_idx.find(sel);
        if (it_sel == node_idx.end() || it_sel->second >= i_fa) {
            continue;
        }
        const int i_sel = it_sel->second;
        if (!is_local_cuda_tensor(ctx, orig_mask) || !is_local_cuda_tensor(ctx, top_k) || !is_local_cuda_tensor(ctx, fa)) {
            continue;
        }

        // Verify no intervening write (or fa's own output) overwrites orig_mask or top_k.
        bool safe = !tensors_overlap(fa, orig_mask) && !tensors_overlap(fa, top_k);
        for (int j = i_sel + 1; j < i_fa && safe; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (node_is_view_or_noop(n)) {
                continue;
            }
            if (tensors_overlap(n, orig_mask) || tensors_overlap(n, top_k)) {
                safe = false;
                break;
            }
            if ((n->op == GGML_OP_SET_ROWS || n->op == GGML_OP_CPY) && n->src[1] != nullptr) {
                if (tensors_overlap(n->src[1], orig_mask) || tensors_overlap(n->src[1], top_k)) {
                    safe = false;
                    break;
                }
            }
        }
        if (!safe) {
            continue;
        }

        bool can_elide = false;
        auto it_use = use_cnt.find(sel);
        // elide only for decode/verify widths (Q rows <= 4) on device-resident K/V of a computed FA node
        if (it_use != use_cnt.end() && it_use->second == 1 &&
                (sel->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (fa->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && fa->src[0]->ne[1] <= 4 &&
                is_local_cuda_tensor(ctx, fa->src[1]) && is_local_cuda_tensor(ctx, fa->src[2]) &&
                fa_guaranteed_sparse_nc1(ctx.device, fa, sel, orig_mask)) {
            can_elide = true;
            if (skip_mask.empty()) {
                skip_mask.assign((size_t) cgraph->n_nodes, 0u);
            }
            skip_mask[i_sel] = 1u;
            ctx.fusion_stats.topk_hist_direct_mask_elide++;
        }

        ctx.topk_hist_direct_fas.push_back({ fa, orig_mask, top_k, can_elide });
    }
}

void ggml_cuda_topk_hist_direct_finish(ggml_backend_cuda_context & ctx, const bool check_consumed) {
    if (check_consumed) {
        for (const auto & e : ctx.topk_hist_direct_fas) {
            // an elided TOP_K_MASK is never written: any FA route other than sparse ncols1 == 1 read garbage
            GGML_ASSERT((!e.elide_mask || e.mask_consumed) && "[TOPK_HIST_DIRECT] elided TOP_K_MASK read by a non-sparse FA route");
        }
    }
    ctx.topk_hist_direct_fas.clear();
}

const ggml_tensor * ggml_cuda_topk_hist_direct_effective_mask(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               fa,
        const int                         ncols1) {
    if (ncols1 != 1 || ctx.topk_hist_direct_fas.empty()) {
        return nullptr;
    }
    for (const auto & e : ctx.topk_hist_direct_fas) {
        if (e.fa == fa && e.elide_mask) {
            e.mask_consumed = true;
            return e.orig_mask;
        }
    }
    return nullptr;
}

bool ggml_cuda_topk_hist_direct_get_for_union(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               fa,
        const ggml_tensor **              out_orig_mask,
        const ggml_tensor **              out_top_k) {
    if (!ggml_cuda_topk_hist_direct_enabled() || ctx.topk_hist_direct_fas.empty() || fa == nullptr) {
        return false;
    }
    for (const auto & e : ctx.topk_hist_direct_fas) {
        if (e.fa == fa) {
            e.mask_consumed = true;
            if (out_orig_mask != nullptr) {
                *out_orig_mask = e.orig_mask;
            }
            if (out_top_k != nullptr) {
                *out_top_k = e.top_k;
            }
            return true;
        }
    }
    return false;
}

bool ggml_cuda_topk_hist_direct_sparse_indices(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         fa,
        int32_t *                   indices,
        int32_t *                   counts,
        const int32_t               n_queries,
        const int32_t               ncols1,
        const int32_t               n_kv_max,
        const int64_t               n_lists) {
    if (!ggml_cuda_topk_hist_direct_enabled() || ctx.topk_hist_direct_fas.empty() || fa == nullptr) {
        return false;
    }
    const ggml_backend_cuda_context::topk_hist_direct_fa_entry * entry = nullptr;
    for (const auto & e : ctx.topk_hist_direct_fas) {
        if (e.fa == fa) {
            entry = &e;
            break;
        }
    }
    if (entry == nullptr) {
        return false;
    }
    if (ncols1 != 1 && ncols1 != 2 && ncols1 != 4 && ncols1 != 8) {
        GGML_ASSERT(!entry->elide_mask && "elided TOP_K_MASK requires ncols1 == 1");
        return false;
    }
    const ggml_tensor * orig_mask = entry->orig_mask;
    const ggml_tensor * top_k     = entry->top_k;
    const int32_t n_groups = (n_queries + ncols1 - 1) / ncols1;
    const int32_t n_seqs   = (int32_t) top_k->ne[3];
    if (n_lists != (int64_t) n_groups * n_seqs) {
        GGML_ASSERT(!entry->elide_mask && "elided TOP_K_MASK list count mismatch");
        return false;
    }

    const int32_t n_kv  = (int32_t) orig_mask->ne[0];
    const int32_t n_top = (int32_t) top_k->ne[0];
    const int32_t m1    = (int32_t) orig_mask->ne[1];
    const int32_t m3    = (int32_t) orig_mask->ne[3];
    const int64_t sm1   = (int64_t) (orig_mask->nb[1] / sizeof(half));
    const int64_t sm3   = (int64_t) (orig_mask->nb[3] / sizeof(half));
    const int64_t sk1   = (int64_t) (top_k->nb[1] / sizeof(int32_t));
    const int64_t sk3   = (int64_t) (top_k->nb[3] / sizeof(int32_t));
    cudaStream_t stream = ctx.stream();

    if (ggml_cuda_topk_bitmap_compact_enabled() && ggml_cuda_topk_bitmap_compact_launch(
                orig_mask->data, static_cast<const int32_t *>(top_k->data), indices, counts,
                n_kv, n_queries, n_seqs, n_top, ncols1, n_kv_max, m1, m3, sm1, sm3, sk1, sk3, stream)) {
        ctx.fusion_stats.topk_hist_direct_sparse++;
        return true;
    }

    if (ncols1 == 1) {
        const dim3 grid((unsigned) n_queries, (unsigned) n_seqs, 1);
        const ggml_cuda_kernel_launch_params lp(grid, dim3(512, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(k_direct_sparse_nc1, lp,
            static_cast<const half *>(orig_mask->data),
            static_cast<const int32_t *>(top_k->data),
            indices, counts, n_kv, n_top, n_kv_max, m1, m3, sm1, sm3, sk1, sk3);
    } else if (ncols1 == 2) {
        const dim3 grid((unsigned) n_groups, (unsigned) n_seqs, 1);
        const ggml_cuda_kernel_launch_params lp(grid, dim3(512, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(k_direct_sparse_multi<4096, false>, lp,
            static_cast<const half *>(orig_mask->data),
            static_cast<const int32_t *>(top_k->data),
            indices, counts, n_kv, n_queries, n_top, 2, n_kv_max, m1, m3, sm1, sm3, sk1, sk3);
    } else if (ncols1 == 4) {
        const dim3 grid((unsigned) n_groups, (unsigned) n_seqs, 1);
        const ggml_cuda_kernel_launch_params lp(grid, dim3(512, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(k_direct_sparse_multi<8192, false>, lp,
            static_cast<const half *>(orig_mask->data),
            static_cast<const int32_t *>(top_k->data),
            indices, counts, n_kv, n_queries, n_top, 4, n_kv_max, m1, m3, sm1, sm3, sk1, sk3);
    } else {
        // ncols1 == 8: Stage 1 builds sorted unique 4-query halves (<= 8192 each), Stage 2 merges via Merge-Path.
        constexpr int HALF_STRIDE = 8192;
        const size_t n_halves = (size_t) n_lists * 2;
        ggml_cuda_pool_alloc<int32_t> half_idx(ctx.pool(), n_halves * HALF_STRIDE);
        ggml_cuda_pool_alloc<int32_t> half_cnt(ctx.pool(), n_halves);

        const dim3 grid1((unsigned) n_groups, (unsigned) n_seqs, 2);
        k_direct_sparse_multi<HALF_STRIDE, true><<<grid1, 512, 0, stream>>>(
            static_cast<const half *>(orig_mask->data),
            static_cast<const int32_t *>(top_k->data),
            half_idx.get(), half_cnt.get(), n_kv, n_queries, n_top, 8, n_kv_max, m1, m3, sm1, sm3, sk1, sk3);

        const dim3 grid2((unsigned) n_groups, (unsigned) n_seqs, 1);
        const ggml_cuda_kernel_launch_params lp2(grid2, dim3(512, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(k_direct_sparse_merge2, lp2,
            half_idx.get(), half_cnt.get(), indices, counts, HALF_STRIDE, n_kv_max);
    }
    CUDA_CHECK(cudaGetLastError());

    ctx.fusion_stats.topk_hist_direct_sparse++;
    return true;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_cuda_topk_hist_direct_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

bool ggml_cuda_topk_hist_direct_try_ex(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool force_enable) {
    GGML_UNUSED_VARS(ctx, dst, force_enable);
    return false;
}

void ggml_cuda_topk_hist_direct_add_alloc_deps(
        const ggml_cgraph *                 cgraph,
        ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED_VARS(cgraph, params);
}

void ggml_cuda_topk_hist_direct_plan(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        std::vector<uint8_t> &      skip_mask) {
    ctx.topk_hist_direct_fas.clear();
    skip_mask.clear();
    GGML_UNUSED(cgraph);
}

void ggml_cuda_topk_hist_direct_finish(ggml_backend_cuda_context & ctx, const bool check_consumed) {
    GGML_UNUSED(check_consumed);
    ctx.topk_hist_direct_fas.clear();
}

const ggml_tensor * ggml_cuda_topk_hist_direct_effective_mask(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               fa,
        int                               ncols1) {
    GGML_UNUSED_VARS(ctx, fa, ncols1);
    return nullptr;
}

bool ggml_cuda_topk_hist_direct_sparse_indices(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         fa,
        int32_t *                   indices,
        int32_t *                   counts,
        int32_t                     n_queries,
        int32_t                     ncols1,
        int32_t                     n_kv_max,
        int64_t                     n_lists) {
    GGML_UNUSED_VARS(ctx, fa, indices, counts, n_queries, ncols1, n_kv_max, n_lists);
    return false;
}

bool ggml_cuda_topk_hist_direct_get_for_union(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               fa,
        const ggml_tensor **              out_orig_mask,
        const ggml_tensor **              out_top_k) {
    GGML_UNUSED_VARS(ctx, fa, out_orig_mask, out_top_k);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
