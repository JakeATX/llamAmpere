#include "argsort.cuh"

#include <atomic>
#include "top-k.cuh"
#include "ggml-top-k-mr.h"
#include "top-k-ampere.cuh"
#include "qsa-topk-fattn.cuh"
#include "q4p-mu.cuh"
#include "q4-qsa-topk-split.cuh"
#include "qsa-prefill-tc.cuh"
#include "topk-hist-direct.cuh"
#include "topk-bisect.cuh"
#include "amp-vtopk.cuh"
#include "ggml-defaults.h"
#include "fast-topk-sample.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

// order-preserving key with NaN below every number and -0.0f == +0.0f, as the CPU top_k ranks them
struct top_k_cub_key {
    __host__ __device__ uint32_t operator()(const float v) const {
        uint32_t bits = cuda::std::bit_cast<uint32_t>(v);
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
            return 0u;
        }
        bits = bits == 0x80000000u ? 0u : bits;
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }
};

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);
    auto keys_in    = cuda::make_transform_iterator(src, top_k_cub_key{});

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, keys_in, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, keys_in, cuda::discard_iterator(), indexes_in,
                         dst, ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}


// Two-stage top-k for wide rows: a global top-k element has at most k-1 larger
// elements, so at most k-1 inside its own tile and tiling cannot drop a winner.
#define TOPK_CAND  1024   // argsort_f32_i32_cuda_bitonic's row limit

// measured on H200 and A10G
#define TOPK_BLOCK     256
#define TOPK_TILE_WIDE 8192
#define TOPK_TILE      4096

template <int TILE, int BLOCK>
static __global__ void topk_tile(const float * src, float * cand_val, int * cand_idx,
                                 const int ncols, const int ntiles, const int k) {
    __shared__ uint64_t smem[BLOCK];

    const int     row     = blockIdx.x / ntiles;
    const int     tile    = blockIdx.x % ntiles;
    const float * row_ptr = src + (size_t) row * ncols;

    uint64_t keys[TILE / BLOCK];
#pragma unroll
    for (int i = 0; i < TILE / BLOCK; ++i) {
        const int col = tile * TILE + threadIdx.x + i * BLOCK;
        uint32_t  b   = col < ncols ? __float_as_uint(row_ptr[col]) : 0;
        { const bool is_nan = (b & 0x7FFFFFFFu) > 0x7F800000u;  // NaN (either sign) ranks below -inf, as on the CPU
          b = is_nan ? 1u : ((b & 0x80000000u) ? ~b : (b | 0x80000000u)); }
        keys[i] = col < ncols ? (((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col)) : 0;
    }

    const size_t out = ((size_t) row * ntiles + tile) * k;
    for (int j = 0; j < k; ++j) {
        uint64_t local = 0;
#pragma unroll
        for (int i = 0; i < TILE / BLOCK; ++i) {
            local = max(local, keys[i]);
        }
        smem[threadIdx.x] = local;
        __syncthreads();
        for (int s = BLOCK / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                smem[threadIdx.x] = max(smem[threadIdx.x], smem[threadIdx.x + s]);
            }
            __syncthreads();
        }
        const uint64_t best = smem[0];
        if (threadIdx.x == 0) {
            const int col = ncols - 1 - (int) (best & 0xFFFFFFFFu);
            cand_val[out + j] = best ? row_ptr[col] : -INFINITY;
            cand_idx[out + j] = best ? col : 0;
        }
#pragma unroll
        for (int i = 0; i < TILE / BLOCK; ++i) {
            if (keys[i] == best) {
                keys[i] = 0;
            }
        }
        __syncthreads();
    }
}

// The argsort ranks candidates; turn its positions back into columns.
static __global__ void topk_unmap(const int * cand_idx, const int * order, int * dst,
                                  const int ncand, const int k) {
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        dst[(size_t) blockIdx.x * k + i] = cand_idx[(size_t) blockIdx.x * ncand + order[(size_t) blockIdx.x * ncand + i]];
    }
}

// [QSA tie] GGML_CUDA_TOPK_TIE_KEY=1 (default off; port of the AIPMERGE tie-break ship branch): large-k selections
// (the pooled-block pick of cross-sequence pooled attention) break ties by the lowest column instead of by candidate
// position, so the picked set and its order follow the values alone, not the column offset of a sequence's pools.
// Unset / 0 = the selection is exactly the default one.
static bool ggml_cuda_top_k_tie_key() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_TOPK_TIE_KEY"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// INFO line per key path on its 1st, 2nd, 4th, 8th ... call (gate proof that the flag engaged on a real shape, also
// late in a run; log2 of the call count lines in all)
static void ggml_cuda_top_k_tie_key_note(std::atomic<uint64_t> & calls, const char * path, int64_t ncols, int64_t nrows, int64_t k) {
    const uint64_t n = ++calls;
    if ((n & (n - 1)) == 0) {
        ggml_log_internal(GGML_LOG_LEVEL_INFO, "top_k tie key: %s engaged (call %llu, ncols %lld, nrows %lld, k %lld)\n", path,
                          (unsigned long long) n, (long long) ncols, (long long) nrows, (long long) k);
    }
}
static std::atomic<uint64_t> g_topk_tie_note_narrow{0};
static std::atomic<uint64_t> g_topk_tie_note_merge{0};

// [PREFILLFAST] GGML_CUDA_TOPK_TILE_SELECT (default on): the per-tile candidate pick by radix select
static bool ggml_cuda_top_k_tile_select() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_TOPK_TILE_SELECT"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// [QSA tie] rows of 2+ tiles with k >= 128 (GGML_CUDA_TOPK_TIE_KEY=1): rank the tiles' candidates by the tile select's
// own 64-bit key (ordered value bits, then the lowest global column) instead of the float argsort, whose order among
// equal values follows the candidate position. A tile's slots past its valid columns are padding (key 0, sorts last).
// One block per row; n2 = ncand rounded up to a power of two (<= TOPK_CAND, checked by the caller).
static __global__ void topk_merge_keys(const float * cand_val, const int * cand_idx, int * dst, const int ncols,
                                       const int ntiles, const int k, const int tile, const int n2) {
    __shared__ uint64_t s_keys[TOPK_CAND];
    const size_t in = (size_t) blockIdx.x * ntiles * k;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        uint64_t key = 0;
        if (i < ntiles * k && i % k < min(tile, ncols - (i / k) * tile)) {
            uint32_t b = __float_as_uint(cand_val[in + i]);
            { const bool is_nan = (b & 0x7FFFFFFFu) > 0x7F800000u;  // NaN (either sign) ranks below -inf, as on the CPU
              b = is_nan ? 1u : ((b & 0x80000000u) ? ~b : (b | 0x80000000u)); }
            key = ((uint64_t) b << 32) | (uint32_t) (ncols - 1 - cand_idx[in + i]);
        }
        s_keys[i] = key;
    }
    __syncthreads();
    for (int kk = 2; kk <= n2; kk *= 2) {
        for (int j = kk / 2; j > 0; j /= 2) {
            for (int c = threadIdx.x; c < n2; c += blockDim.x) {
                const int x = c ^ j;
                if (x > c) {
                    const uint64_t a = s_keys[c], b = s_keys[x];
                    if ((c & kk) == 0 ? a < b : a > b) { s_keys[c] = b; s_keys[x] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        dst[(size_t) blockIdx.x * k + i] = ncols - 1 - (int) (s_keys[i] & 0xFFFFFFFFu);
    }
}

// true when ggml_cuda_top_k_tiled takes the row (narrow rows go to the bitonic sort, wide ones with a large k to the
// sort fallback). [QSA tie] with GGML_CUDA_TOPK_TIE_KEY=1 a narrow row with a large k (the pooled-block selection below
// 1,025 pools) takes the one-tile key path too, so its ties break by the lowest column (the sort's tie order depends on
// position). k < 256 (MoE routing, groups) keeps the sort.
static bool ggml_cuda_top_k_tiled_fits(const int64_t ncols, const int64_t k) {
    const int64_t tile = ncols >= 65536 ? TOPK_TILE_WIDE : TOPK_TILE;
    // (only with the radix tile select on: without it the narrow row would take topk_tile + argsort, slower and without
    // the key order)
    const bool narrow_key = ggml_cuda_top_k_tie_key() && ggml_cuda_top_k_tile_select() && k >= 256 && k < ncols;
    return (ncols > TOPK_CAND || narrow_key) && ((ncols + tile - 1) / tile) * k <= TOPK_CAND;
}

// [PREFILLFAST] GGML_CUDA_TOPK_TILE_SELECT=1: the per-tile candidate pick by radix select (defined below)
static bool topk_tile_select_launch(const float * src, float * cand_val, int * cand_idx, int ncols, int nrows, int ntiles,
                                    int k, int tile, cudaStream_t stream);

static bool ggml_cuda_top_k_tiled(ggml_cuda_pool & pool, const float * src, int * dst,
                                  const int ncols, const int nrows, const int k,
                                  cudaStream_t stream) {
    // Narrow rows are already handled whole by the bitonic sort below.
    const int tile   = ncols >= 65536 ? TOPK_TILE_WIDE : TOPK_TILE;
    const int ntiles = (ncols + tile - 1) / tile;
    const int ncand  = ntiles * k;
    if (!ggml_cuda_top_k_tiled_fits(ncols, k)) {
        return false;
    }

    const bool tile_select = ggml_cuda_top_k_tile_select();
    if (tile_select && ggml_cuda_top_k_tie_key() && ntiles == 1 && ncols <= TOPK_CAND) {
        // [QSA tie] a narrow row (only those GGML_CUDA_TOPK_TIE_KEY newly admits above; wider one-tile rows keep the
        // argsort, whose order a gather such as minimax-m3's follows): the radix select already writes the top k by
        // (value, lowest column) in key order, one row of k per row, which is dst's layout
        ggml_cuda_pool_alloc<float> one_val(pool, (size_t) nrows * k);
        if (topk_tile_select_launch(src, one_val.get(), dst, ncols, nrows, 1, k, tile, stream)) {
            ggml_cuda_top_k_tie_key_note(g_topk_tie_note_narrow, "narrow one-tile select", ncols, nrows, k);
            return true;
        }
    }
    ggml_cuda_pool_alloc<float> cand_val(pool, (size_t) nrows * ncand);
    ggml_cuda_pool_alloc<int>   cand_idx(pool, (size_t) nrows * ncand);

    if (tile_select && topk_tile_select_launch(src, cand_val.get(), cand_idx.get(), ncols, nrows, ntiles, k, tile, stream)) {
        // same candidates in the same order as topk_tile
    } else if (tile == TOPK_TILE_WIDE) {
        topk_tile<TOPK_TILE_WIDE, TOPK_BLOCK><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    } else {
        topk_tile<TOPK_TILE, TOPK_BLOCK><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    }
    // k < 128 (samplers, routing) keeps the argsort below
    if (ggml_cuda_top_k_tie_key() && ntiles >= 2 && k >= 128) {
        int n2 = 1;
        while (n2 < ncand) { n2 *= 2; }
        topk_merge_keys<<<nrows, TOPK_BLOCK, 0, stream>>>(cand_val.get(), cand_idx.get(), dst, ncols, ntiles, k, tile, n2);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_top_k_tie_key_note(g_topk_tie_note_merge, "multi-tile key merge", ncols, nrows, k);
        return true;
    }
    ggml_cuda_pool_alloc<int> order(pool, (size_t) nrows * ncand);
    argsort_f32_i32_cuda_bitonic(cand_val.get(), order.get(), ncand, nrows,
            GGML_SORT_ORDER_DESC, stream);
    topk_unmap<<<nrows, TOPK_BLOCK, 0, stream>>>(cand_idx.get(), order.get(), dst, ncand, k);
    return true;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    // HIP requires a 64-bit mask also for a 32-wide warp
    constexpr uint64_t ballot_mask = ~(lane_mask_t) 0;
    const auto popc = [](const lane_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const lane_mask_t ties    = (lane_mask_t) __ballot_sync(ballot_mask, is_tie);
        const int         tie_pos = pos + popc(ties & (((lane_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// fork: opt-in exact radix select for wide rows (GGML_CUDA_TOPK_SELECT=1, 2 = also compare with the sort).
// One block per row finds the k-th largest key in three digit passes (11, 11, 10 bits), then writes every
// index above it plus the lowest-index ties. That is the set the stable descending radix sort below keeps
// (equal keys stay in index order, -0.0 sorts as +0.0), without sorting the whole row. The output is the
// set in index order, not sorted by value: GGML_OP_TOP_K promises an unordered result.
#define TOPK_SEL_BLOCK 256
#define TOPK_SEL_BINS  2048

static __device__ __forceinline__ uint32_t topk_sel_key(const float v) {
    uint32_t b = __float_as_uint(v);
    b = b == 0x80000000u ? 0u : b;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// exclusive prefix sum over the block in thread order; *total gets the block sum
template <int BLOCK>
static __device__ __forceinline__ int topk_sel_scan(const int v, int * s_warp, int * total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, x, o);
        x += lane >= o ? y : 0;
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int w = lane < BLOCK/32 ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, w, o);
            w += lane >= o ? y : 0;
        }
        if (lane < BLOCK/32) {
            s_warp[lane] = w;
        }
    }
    __syncthreads();
    *total = s_warp[BLOCK/32 - 1];
    const int excl = x - v + (warp > 0 ? s_warp[warp - 1] : 0);
    __syncthreads();
    return excl;
}

template <int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_select_rows(const float * __restrict__ src, int * __restrict__ dst,
                                                                 const int ncols, const int k) {
    constexpr int BPT = TOPK_SEL_BINS / BLOCK;
    __shared__ int hist[TOPK_SEL_BINS];
    __shared__ int s_warp[BLOCK/32];
    __shared__ int s_digit;
    __shared__ int s_rank;

    const int     tid = threadIdx.x;
    const float * row = src + (size_t) blockIdx.x * ncols;
    int *         out = dst + (size_t) blockIdx.x * k;

    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    int      rank   = k; // the wanted key is the rank-th largest of the keys that match the prefix

#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t dmask = pass == 2 ? 0x3FFu : 0x7FFu;
        for (int i = tid; i < TOPK_SEL_BINS; i += BLOCK) {
            hist[i] = 0;
        }
        __syncthreads();
        for (int c = tid; c < ncols; c += BLOCK) {
            const uint32_t key = topk_sel_key(row[c]);
            if ((key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & dmask], 1);
            }
        }
        __syncthreads();

        // thread t owns bins from the top down: TOPK_SEL_BINS-1-BPT*t ... ; the scan counts the keys above them
        int own = 0;
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            own += hist[TOPK_SEL_BINS - 1 - BPT*tid - j];
        }
        int total;
        int above = topk_sel_scan<BLOCK>(own, s_warp, &total);
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int b = TOPK_SEL_BINS - 1 - BPT*tid - j;
            const int h = hist[b];
            if (above < rank && above + h >= rank) {
                s_digit = b;
                s_rank  = rank - above;
            }
            above += h;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        pmask  |= dmask << shift;
        rank    = s_rank;
        __syncthreads();
    }

    // prefix is now the k-th largest key; take all keys above it and its first `rank` copies in index order
    const int n_gt_want = k - rank;
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll 1
    for (int base = 0; base < ncols && (n_gt < n_gt_want || n_eq < rank); base += BLOCK) {
        const int      c   = base + tid;
        const uint32_t key = c < ncols ? topk_sel_key(row[c]) : 0u;
        const int      gt  = c < ncols && key > prefix;
        const int      eq  = c < ncols && key == prefix;
        int total;
        const int excl = topk_sel_scan<BLOCK>(gt | (eq << 16), s_warp, &total);
        if (gt) {
            out[n_gt + (excl & 0xFFFF)] = c;
        }
        if (eq) {
            const int p = n_eq + (excl >> 16);
            if (p < rank) {
                out[n_gt_want + p] = c;
            }
        }
        n_gt += total & 0xFFFF;
        n_eq += total >> 16;
    }
}

// [ROUNDFIX] same output as topk_select_rows (the k-th largest key by three digit passes, then every index above it
// and the lowest-index ties, in index order), faster for one wide row (the QSA pool select runs one row of n_ctx/4):
//  - 1024 threads, and lanes of a warp that hit the same bin add once (__match_any_sync), so the shared histogram
//    is not serialized on the few bins the leading digits of similar scores fall into;
//  - the final pass gives each warp one contiguous segment: count, one block scan, write with warp ballots. Index
//    order is kept because segments are in warp order. GGML_CUDA_TOPK_SELECT_FAST=1 (needs the select path above).
template <int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_select_rows_fast(const float * __restrict__ src, int * __restrict__ dst,
                                                                      const int ncols, const int k) {
    constexpr int BPT = TOPK_SEL_BINS / BLOCK;
    static_assert(BPT >= 1 && TOPK_SEL_BINS % BLOCK == 0, "bad block");
    __shared__ int hist[TOPK_SEL_BINS];
    __shared__ int s_warp[BLOCK/32];
    __shared__ int s_digit;
    __shared__ int s_rank;

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const float * row  = src + (size_t) blockIdx.x * ncols;
    int *         out  = dst + (size_t) blockIdx.x * k;

    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    int      rank   = k;

#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t dmask = pass == 2 ? 0x3FFu : 0x7FFu;
        for (int i = tid; i < TOPK_SEL_BINS; i += BLOCK) {
            hist[i] = 0;
        }
        __syncthreads();
        for (int base = 0; base < ncols; base += BLOCK) {
            const int      c     = base + tid;
            const uint32_t key   = c < ncols ? topk_sel_key(row[c]) : 0u;
            const bool     valid = c < ncols && (key & pmask) == prefix;
            const uint32_t bin   = valid ? (key >> shift) & dmask : 0xFFFFFFFFu;
            const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bin);
            if (valid && lane == __ffs(peers) - 1) {
                atomicAdd(&hist[bin], __popc(peers));
            }
        }
        __syncthreads();

        int own = 0;
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            own += hist[TOPK_SEL_BINS - 1 - BPT*tid - j];
        }
        int total;
        int above = topk_sel_scan<BLOCK>(own, s_warp, &total);
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int b = TOPK_SEL_BINS - 1 - BPT*tid - j;
            const int h = hist[b];
            if (above < rank && above + h >= rank) {
                s_digit = b;
                s_rank  = rank - above;
            }
            above += h;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        pmask  |= dmask << shift;
        rank    = s_rank;
        __syncthreads();
    }

    // each warp owns one contiguous segment and reads it 32 columns at a time (coalesced); lanes find their place
    // inside the warp with a ballot, warps with one block scan of the per-warp counts
    const int n_gt_want = k - rank;
    const int warp      = tid >> 5;
    const int seg       = (((ncols + BLOCK/32 - 1) / (BLOCK/32)) + 31) & ~31;
    const int c0        = min(ncols, warp*seg);
    const int c1        = min(ncols, c0 + seg);
    const unsigned lt   = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const uint32_t key = c < c1 ? topk_sel_key(row[c]) : 0u;
        n_gt += __popc(__ballot_sync(0xFFFFFFFFu, c < c1 && key > prefix));
        n_eq += __popc(__ballot_sync(0xFFFFFFFFu, c < c1 && key == prefix));
    }
    // the scan wants one value per thread: lane 0 carries the warp count
    int total;
    int gt_off = topk_sel_scan<BLOCK>(lane == 0 ? n_gt : 0, s_warp, &total);
    int eq_off = topk_sel_scan<BLOCK>(lane == 0 ? n_eq : 0, s_warp, &total);
    gt_off = __shfl_sync(0xFFFFFFFFu, gt_off, 0);
    eq_off = __shfl_sync(0xFFFFFFFFu, eq_off, 0);
    for (int c = c0 + lane; c - lane < c1 && (n_gt > 0 || eq_off < rank); c += 32) {
        const uint32_t key = c < c1 ? topk_sel_key(row[c]) : 0u;
        const unsigned bg  = __ballot_sync(0xFFFFFFFFu, c < c1 && key > prefix);
        const unsigned be  = __ballot_sync(0xFFFFFFFFu, c < c1 && key == prefix);
        if (c < c1 && key > prefix) {
            out[gt_off + __popc(bg & lt)] = c;
        } else if (c < c1 && key == prefix) {
            const int e = eq_off + __popc(be & lt);
            if (e < rank) {
                out[n_gt_want + e] = c;
            }
        }
        gt_off += __popc(bg);
        n_gt   -= __popc(bg);
        eq_off += __popc(be);
    }
}

// [TOPKREG] topk_select_rows_fast with the row read once: each lane keeps its PER keys of the warp's segment in
// registers (the layout of the final pass), so the three histogram passes and the count/write pass read no global
// memory. Same digits, same ties, same index order, so the same output. GGML_CUDA_TOPK_SELECT_REG=1, rows up to
// 1024*PER columns (the QSA pool select at 100K has about 25K).
template <int BLOCK, int PER>
static __global__ void __launch_bounds__(BLOCK) topk_select_rows_reg(const float * __restrict__ src, int * __restrict__ dst,
                                                                     const int ncols, const int k) {
    constexpr int BPT = TOPK_SEL_BINS / BLOCK;
    static_assert(BPT >= 1 && TOPK_SEL_BINS % BLOCK == 0, "bad block");
    __shared__ int hist[TOPK_SEL_BINS];
    __shared__ int s_warp[BLOCK/32];
    __shared__ int s_digit;
    __shared__ int s_rank;

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     warp = tid >> 5;
    const float * row  = src + (size_t) blockIdx.x * ncols;
    int *         out  = dst + (size_t) blockIdx.x * k;
    const int     seg  = (((ncols + BLOCK/32 - 1) / (BLOCK/32)) + 31) & ~31;
    const int     c0   = min(ncols, warp*seg);
    const int     c1   = min(ncols, c0 + seg);

    uint32_t keys[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = c0 + lane + 32*j;
        keys[j] = c < c1 ? topk_sel_key(row[c]) : 0u;
    }

    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    int      rank   = k;

#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t dmask = pass == 2 ? 0x3FFu : 0x7FFu;
        for (int i = tid; i < TOPK_SEL_BINS; i += BLOCK) {
            hist[i] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const bool     valid = c0 + lane + 32*j < c1 && (keys[j] & pmask) == prefix;
            const uint32_t bin   = valid ? (keys[j] >> shift) & dmask : 0xFFFFFFFFu;
            const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bin);
            if (valid && lane == __ffs(peers) - 1) {
                atomicAdd(&hist[bin], __popc(peers));
            }
        }
        __syncthreads();

        int own = 0;
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            own += hist[TOPK_SEL_BINS - 1 - BPT*tid - j];
        }
        int total;
        int above = topk_sel_scan<BLOCK>(own, s_warp, &total);
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int b = TOPK_SEL_BINS - 1 - BPT*tid - j;
            const int h = hist[b];
            if (above < rank && above + h >= rank) {
                s_digit = b;
                s_rank  = rank - above;
            }
            above += h;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        pmask  |= dmask << shift;
        rank    = s_rank;
        __syncthreads();
    }

    const int      n_gt_want = k - rank;
    const unsigned lt        = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool in = c0 + lane + 32*j < c1;
        n_gt += __popc(__ballot_sync(0xFFFFFFFFu, in && keys[j] > prefix));
        n_eq += __popc(__ballot_sync(0xFFFFFFFFu, in && keys[j] == prefix));
    }
    int total;
    int gt_off = topk_sel_scan<BLOCK>(lane == 0 ? n_gt : 0, s_warp, &total);
    int eq_off = topk_sel_scan<BLOCK>(lane == 0 ? n_eq : 0, s_warp, &total);
    gt_off = __shfl_sync(0xFFFFFFFFu, gt_off, 0);
    eq_off = __shfl_sync(0xFFFFFFFFu, eq_off, 0);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int      c  = c0 + lane + 32*j;
        const bool     in = c < c1;
        const unsigned bg = __ballot_sync(0xFFFFFFFFu, in && keys[j] > prefix);
        const unsigned be = __ballot_sync(0xFFFFFFFFu, in && keys[j] == prefix);
        if (in && keys[j] > prefix) {
            out[gt_off + __popc(bg & lt)] = c;
        } else if (in && keys[j] == prefix) {
            const int e = eq_off + __popc(be & lt);
            if (e < rank) {
                out[n_gt_want + e] = c;
            }
        }
        gt_off += __popc(bg);
        eq_off += __popc(be);
    }
}

// [PREFILLFAST] same candidates as topk_tile, by radix select: per tile the top k by the 64-bit key (value bits, then
// the lower column first), written in descending key order. Keys are unique (the column is part of them), so the set and
// the order are fully determined, and a tile with fewer than k columns ends with (-inf, 0) like topk_tile.
template <int TILE, int BLOCK, int KMAX>
static __global__ void __launch_bounds__(BLOCK) topk_tile_select(const float * src, float * cand_val, int * cand_idx,
                                                                 const int ncols, const int ntiles, const int k) {
    constexpr int PER = TILE / BLOCK;
    constexpr int BPT = TOPK_SEL_BINS / BLOCK;
    __shared__ int      hist[TOPK_SEL_BINS];
    __shared__ int      s_warp[BLOCK/32];
    __shared__ int      s_digit;
    __shared__ int      s_rank;
    __shared__ int      s_n;
    __shared__ uint64_t s_keys[KMAX];
    const int     row     = blockIdx.x / ntiles;
    const int     tile    = blockIdx.x % ntiles;
    const float * row_ptr = src + (size_t) row * ncols;
    const int     tid     = threadIdx.x;
    uint32_t hi[PER];
    int n_valid = 0;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int col = tile * TILE + tid + i * BLOCK;
        uint32_t  b   = col < ncols ? __float_as_uint(row_ptr[col]) : 0;
        { const bool is_nan = (b & 0x7FFFFFFFu) > 0x7F800000u;  // NaN (either sign) ranks below -inf, as on the CPU
          b = is_nan ? 1u : ((b & 0x80000000u) ? ~b : (b | 0x80000000u)); }
        hi[i] = b;
        n_valid += col < ncols;
    }
    // valid columns of this tile (a prefix of the tile, so the same for every thread layout)
    const int tile_valid = min(TILE, ncols - tile * TILE);
    const int want = min(k, tile_valid);

    uint32_t prefix = 0, pmask = 0;
    int rank = want;
    if (want < tile_valid) {
#pragma unroll 1
        for (int pass = 0; pass < 3; ++pass) {
            const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
            const uint32_t dmask = pass == 2 ? 0x3FFu : 0x7FFu;
            for (int i = tid; i < TOPK_SEL_BINS; i += BLOCK) hist[i] = 0;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                const int col = tile * TILE + tid + i * BLOCK;
                if (col < ncols && (hi[i] & pmask) == prefix) atomicAdd(&hist[(hi[i] >> shift) & dmask], 1);
            }
            __syncthreads();
            int own = 0;
#pragma unroll
            for (int j = 0; j < BPT; ++j) own += hist[TOPK_SEL_BINS - 1 - BPT*tid - j];
            int total;
            int above = topk_sel_scan<BLOCK>(own, s_warp, &total);
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                const int b = TOPK_SEL_BINS - 1 - BPT*tid - j;
                const int h = hist[b];
                if (above < rank && above + h >= rank) { s_digit = b; s_rank = rank - above; }
                above += h;
            }
            __syncthreads();
            prefix |= (uint32_t) s_digit << shift;
            pmask  |= dmask << shift;
            rank    = s_rank;
            __syncthreads();
        }
    }
    // selected: value key above the threshold, or equal to it and among the first `rank` such columns by column order
    if (tid == 0) s_n = 0;
    __syncthreads();
    int n_eq_before = 0; // equal keys in earlier columns, counted in column order: i major, thread minor
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int  col = tile * TILE + tid + i * BLOCK;
        const bool ok  = col < ncols;
        bool sel;
        bool eq = false;
        if (want == tile_valid) {
            sel = ok;
        } else {
            sel = ok && hi[i] > prefix;
            eq  = ok && hi[i] == prefix;
        }
        int total;
        const int excl = topk_sel_scan<BLOCK>(eq ? 1 : 0, s_warp, &total);
        if (eq && n_eq_before + excl < rank) sel = true;
        n_eq_before += total;
        if (sel) {
            const int p = atomicAdd(&s_n, 1);
            s_keys[p] = ((uint64_t) hi[i] << 32) | (uint32_t) (ncols - 1 - col);
        }
    }
    __syncthreads();
    // pad to KMAX with 0 (sorts last), bitonic sort descending over KMAX keys
    for (int i = want + tid; i < KMAX; i += BLOCK) s_keys[i] = 0;
    __syncthreads();
    for (int kk = 2; kk <= KMAX; kk *= 2) {
        for (int j = kk / 2; j > 0; j /= 2) {
            for (int c = tid; c < KMAX; c += BLOCK) {
                const int x = c ^ j;
                if (x > c) {
                    const uint64_t a = s_keys[c], b = s_keys[x];
                    const bool desc = (c & kk) == 0;
                    if (desc ? a < b : a > b) { s_keys[c] = b; s_keys[x] = a; }
                }
            }
            __syncthreads();
        }
    }
    const size_t out = ((size_t) row * ntiles + tile) * k;
    for (int j = tid; j < k; j += BLOCK) {
        const uint64_t best = s_keys[j];
        const int col = ncols - 1 - (int) (best & 0xFFFFFFFFu);
        cand_val[out + j] = best ? row_ptr[col] : -INFINITY;
        cand_idx[out + j] = best ? col : 0;
    }
}


// topk_tile spends k block-wide max reductions per tile (about 60 ms for 12,288 rows of 6,144 columns at k 512 on a
// 3090 Ti); this finds the same top k of the tile's unique (value, -column) keys with three histogram passes, then sorts
// only those k. Same candidates, same order, so the argsort and the result are unchanged.
static bool topk_tile_select_launch(const float * src, float * cand_val, int * cand_idx, int ncols, int nrows, int ntiles,
                                    int k, int tile, cudaStream_t stream) {
    if (k > 1024 || (tile != TOPK_TILE && tile != TOPK_TILE_WIDE)) {
        return false;
    }
    const dim3 grid(nrows * ntiles);
#define TOPK_TS_CASE(T, KM) topk_tile_select<T, TOPK_BLOCK, KM><<<grid, TOPK_BLOCK, 0, stream>>>(src, cand_val, cand_idx, ncols, ntiles, k)
    if (tile == TOPK_TILE) {
        if      (k <= 128) { TOPK_TS_CASE(TOPK_TILE, 128); }
        else if (k <= 256) { TOPK_TS_CASE(TOPK_TILE, 256); }
        else if (k <= 512) { TOPK_TS_CASE(TOPK_TILE, 512); }
        else               { TOPK_TS_CASE(TOPK_TILE, 1024); }
    } else {
        if      (k <= 128) { TOPK_TS_CASE(TOPK_TILE_WIDE, 128); }
        else if (k <= 256) { TOPK_TS_CASE(TOPK_TILE_WIDE, 256); }
        else if (k <= 512) { TOPK_TS_CASE(TOPK_TILE_WIDE, 512); }
        else               { TOPK_TS_CASE(TOPK_TILE_WIDE, 1024); }
    }
#undef TOPK_TS_CASE
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __device__ __forceinline__ unsigned long long topk_sel_mix(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ull;
    x  = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x  = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// rows whose selected live sets differ (order-free hash of the picked indices whose score is above -inf; which -inf
// entries fill a short row does not matter to the QSA selection, which sends them to dump rows)
static __global__ void topk_select_compare(const float * src, const int * a, const int * b, const int ncols, const int k,
                                           unsigned long long * n_diff) {
    __shared__ unsigned long long ha;
    __shared__ unsigned long long hb;
    if (threadIdx.x == 0) {
        ha = 0;
        hb = 0;
    }
    __syncthreads();
    const float * row = src + (size_t) blockIdx.x * ncols;
    unsigned long long sa = 0;
    unsigned long long sb = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int ia = a[(size_t) blockIdx.x * k + i];
        const int ib = b[(size_t) blockIdx.x * k + i];
        const bool la = ia < 0 || ia >= ncols || row[ia] > -INFINITY; // out of range counts as live, so it shows up
        const bool lb = ib < 0 || ib >= ncols || row[ib] > -INFINITY;
        sa += la ? topk_sel_mix((unsigned long long) (unsigned int) ia) : 0ull;
        sb += lb ? topk_sel_mix((unsigned long long) (unsigned int) ib) : 0ull;
    }
    atomicAdd(&ha, sa);
    atomicAdd(&hb, sb);
    __syncthreads();
    if (threadIdx.x == 0 && ha != hb) {
        atomicAdd(n_diff, 1ull);
    }
}

// upstream b12274 algorithm selection (bitonic / radix / CUB DeviceTopK / CUB argsort), opt-in with
// GGML_CUDA_TOPK_UPSTREAM=1 for the rows the fork paths above do not take. It can order ties differently from ours.
static void ggml_cuda_top_k_sort_fallback_upstream(ggml_cuda_pool & pool, const float * src0_d, int * dst_d, const int64_t ncols,
                                          const int64_t nrows, const int64_t k, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

// fork (v0.6.3 selection, the default): CUB DeviceTopK per row when available, else a stable bitonic / CUB argsort and
// copy (on HIP without CUB, radix select above 1024 columns). Routing ties and order stay those of v0.6.3.
static void ggml_cuda_top_k_sort_fallback_ours(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const float * src0_d,
                                               int * dst_d, const int64_t ncols, const int64_t nrows, cudaStream_t stream) {
    ggml_cuda_pool & pool = ctx.pool();
    const int64_t k = dst->ne[0];
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    // src0 is contiguous (asserted by the caller), so its row stride nb01 is ncols floats
    int          chunk_nrows    = ggml_cuda_chunk_nrows(ncols * sizeof(float), nrows);
#if defined(USE_CUDA_GRAPH) && !defined(GGML_USE_MUSA)
    // fork: both captured radix sorts are stable over ascending column IDs. The eager segmented sort has no such guarantee.
    if (dst->op_params[0] == 1 && ggml_top_k_mr_fits(ncols, nrows, k)) {
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status == cudaStreamCaptureStatusActive) {
            chunk_nrows = 1;
            ctx.fusion_stats.top_k_mr++;
        }
    }
#endif

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
#if defined(GGML_USE_HIP)
    if (ncols > 1024) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    } else {
#endif // defined(GGML_USE_HIP)
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
        int *                     tmp_dst = temp_dst_alloc.get();
        argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                     cudaMemcpyDeviceToDevice, stream));
#if defined(GGML_USE_HIP)
    }
#endif // defined(GGML_USE_HIP)
#endif
}

static void ggml_cuda_top_k_sort_fallback(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const float * src0_d,
                                          int * dst_d, const int64_t ncols, const int64_t nrows, cudaStream_t stream) {
    static const bool upstream = [] { const char * e = getenv("GGML_CUDA_TOPK_UPSTREAM"); return e && atoi(e) != 0; }();
    if (upstream) {
        ggml_cuda_top_k_sort_fallback_upstream(ctx.pool(), src0_d, dst_d, ncols, nrows, dst->ne[0], stream);
    } else {
        ggml_cuda_top_k_sort_fallback_ours(ctx, dst, src0_d, dst_d, ncols, nrows, stream);
    }
}

// [HOSTGAP08] split top-k for wide rows with a small k (the 27B target verify rows: 248,320 columns, k 20-64, 4-32 rows).
// Stage 1: one block per (tile of TOPK_SPLIT_TILE columns, row) sorts its tile's keys in shared memory and keeps the k
// best. Stage 2: one block per row sorts the ntiles*k kept keys and writes the k best columns. A key is the ordered
// float bits over (ncols-1-col), so a larger key is a larger value and, on equal values, the lower column: the result
// is the first k of a stable descending sort, in that order (-0 counts as +0; the CPU heap top-k gives the same set up to
// equal logits, and the sampler chain re-sorts). A global top-k entry has fewer than k
// larger entries, so fewer than k inside its own tile, and the tiling cannot drop it.
// GGML_CUDA_TOPK_SPLIT=0 off, 1 (default) rows the tiled path cannot take (they would go to the radix select or the
// full-row sort), 2 also the wide rows the tiled path takes (comparison only).
#define TOPK_SPLIT_TILE  4096
#define TOPK_SPLIT_BLOCK 512
#define TOPK_SPLIT_KMAX  64

static __device__ __forceinline__ uint64_t topk_split_key(const float v, const int col, const int ncols) {
    uint32_t b = __float_as_uint(v);
    b = b == 0x80000000u ? 0u : b;  // -0 ranks as +0
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    b = v != v ? 1u : b;            // NaN (either sign) ranks below -inf, as on the CPU; its raw bits ranked above +inf
    return ((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col);
}

// descending bitonic sort of N keys in shared memory by the whole block
template <int N, int BLOCK>
static __device__ __forceinline__ void topk_split_sort_desc(uint64_t * s) {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
#pragma unroll
            for (int t = threadIdx.x; t < N/2; t += BLOCK) {
                const int i = 2*t - (t & (stride - 1));
                const int j = i + stride;
                const uint64_t a = s[i];
                const uint64_t b = s[j];
                if ((a < b) == ((i & size) == 0)) {
                    s[i] = b;
                    s[j] = a;
                }
            }
        }
    }
    __syncthreads();
}

template <int TILE, int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_split_tile(const float * __restrict__ src, uint64_t * __restrict__ cand,
        const int ncols, const int ntiles, const int k) {
    __shared__ uint64_t s[TILE];
    const int     tile = blockIdx.x;
    const int     row  = blockIdx.y;
    const float * r    = src + (size_t) row * ncols;
#pragma unroll
    for (int i = threadIdx.x; i < TILE; i += BLOCK) {
        const int col = tile * TILE + i;
        s[i] = col < ncols ? topk_split_key(r[col], col, ncols) : 0;
    }
    topk_split_sort_desc<TILE, BLOCK>(s);
    uint64_t * out = cand + ((size_t) row * ntiles + tile) * k;
    for (int i = threadIdx.x; i < k; i += BLOCK) {
        out[i] = s[i];
    }
}

template <int N, int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_split_merge(const uint64_t * __restrict__ cand, int * __restrict__ dst,
        const int ncand, const int ncols, const int k) {
    __shared__ uint64_t s[N];
    const int        row = blockIdx.x;
    const uint64_t * c   = cand + (size_t) row * ncand;
#pragma unroll
    for (int i = threadIdx.x; i < N; i += BLOCK) {
        s[i] = i < ncand ? c[i] : 0;
    }
    topk_split_sort_desc<N, BLOCK>(s);
    for (int i = threadIdx.x; i < k; i += BLOCK) {
        dst[(size_t) row * k + i] = ncols - 1 - (int) (uint32_t) s[i];
    }
}


// [TOPK-THR] default on Ampere, GGML_CUDA_TOPK_THR=0 off: the same keys, tiles and result as the split path above, with a cheaper
// per-block select. Each thread holds NPT keys in registers. The k-th largest of the BLOCK per-thread maxima is a key T
// with at least k keys >= T in the block (k distinct threads reach it), so every key of the block's top k is >= T. Only
// keys >= T are gathered (typically about k of NPT*BLOCK) and sorted; more than TOPK_THR_CAP of them (heavy ties at T,
// e.g. a row of -inf) sorts all keys instead. Keys are unique (column in the low bits), so the result is the exact top k
// in descending key order whichever branch runs and whatever order the atomics gather in.
#define TOPK_THR_BLOCK 256
#define TOPK_THR_NPT   (TOPK_SPLIT_TILE / TOPK_THR_BLOCK)
#define TOPK_THR_CAP   1024

template <int N, int BLOCK>
static __device__ __forceinline__ void topk_thr_sort_desc(uint64_t * s, const int n) {
    // descending bitonic sort of the first n (a power of two <= N) keys by the whole block
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int t = threadIdx.x; t < n/2; t += BLOCK) {
                const int i = 2*t - (t & (stride - 1));
                const int j = i + stride;
                const uint64_t a = s[i];
                const uint64_t b = s[j];
                if ((a < b) == ((i & size) == 0)) {
                    s[i] = b;
                    s[j] = a;
                }
            }
        }
    }
    __syncthreads();
}

// On return s_all[0..k) holds the block's k largest keys in descending order.
template <int NPT, int BLOCK>
static __device__ __forceinline__ void topk_thr_select(const uint64_t (&v)[NPT], uint64_t * s_all, uint64_t * s_max,
        int * s_cnt, const int k) {
    uint64_t m = v[0];
#pragma unroll
    for (int i = 1; i < NPT; ++i) {
        m = v[i] > m ? v[i] : m;
    }
    s_max[threadIdx.x] = m;
    if (threadIdx.x == 0) {
        *s_cnt = 0;
    }
    topk_thr_sort_desc<BLOCK, BLOCK>(s_max, BLOCK);
    const uint64_t thr = s_max[k - 1];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        if (v[i] >= thr) {
            const int slot = atomicAdd(s_cnt, 1);
            if (slot < TOPK_THR_CAP) {
                s_all[slot] = v[i];
            }
        }
    }
    __syncthreads();
    const int n = *s_cnt;
    if (n <= TOPK_THR_CAP) {
        int p = 64;
        while (p < n) {
            p <<= 1;
        }
        for (int i = n + threadIdx.x; i < p; i += BLOCK) {
            s_all[i] = 0;
        }
        topk_thr_sort_desc<TOPK_THR_CAP, BLOCK>(s_all, p);
    } else {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            s_all[i*BLOCK + threadIdx.x] = v[i];
        }
        topk_thr_sort_desc<NPT*BLOCK, BLOCK>(s_all, NPT*BLOCK);
    }
}

template <int NPT, int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_thr_tile(const float * __restrict__ src, uint64_t * __restrict__ cand,
        const int ncols, const int ntiles, const int k) {
    __shared__ uint64_t s_all[NPT*BLOCK];
    __shared__ uint64_t s_max[BLOCK];
    __shared__ int      s_cnt;
    const int     tile = blockIdx.x;
    const int     row  = blockIdx.y;
    const float * r    = src + (size_t) row * ncols;
    uint64_t v[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int col = tile * (NPT*BLOCK) + i*BLOCK + threadIdx.x;
        v[i] = col < ncols ? topk_split_key(r[col], col, ncols) : 0;
    }
    topk_thr_select<NPT, BLOCK>(v, s_all, s_max, &s_cnt, k);
    uint64_t * out = cand + ((size_t) row * ntiles + tile) * k;
    for (int i = threadIdx.x; i < k; i += BLOCK) {
        out[i] = s_all[i];
    }
}

template <int NPT, int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_thr_merge(const uint64_t * __restrict__ cand, int * __restrict__ dst,
        const int ncand, const int ncols, const int k) {
    __shared__ uint64_t s_all[NPT*BLOCK];
    __shared__ uint64_t s_max[BLOCK];
    __shared__ int      s_cnt;
    const int        row = blockIdx.x;
    const uint64_t * c   = cand + (size_t) row * ncand;
    uint64_t v[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int j = i*BLOCK + threadIdx.x;
        v[i] = j < ncand ? c[j] : 0;
    }
    topk_thr_select<NPT, BLOCK>(v, s_all, s_max, &s_cnt, k);
    for (int i = threadIdx.x; i < k; i += BLOCK) {
        dst[(size_t) row * k + i] = ncols - 1 - (int) (uint32_t) s_all[i];
    }
}

// -1 = not set: on for Ampere cards, also for the rows the tiled path takes (logits of a sampler that runs on the card)
static int ggml_cuda_top_k_thr_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_TOPK_THR");
        return e != nullptr && e[0] != '\0' ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    return mode;
}

static bool ggml_cuda_top_k_thr_default() {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return ggml_cuda_top_k_thr_mode() < 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

static bool ggml_cuda_top_k_thr_enabled() {
    return ggml_cuda_top_k_thr_mode() > 0 || ggml_cuda_top_k_thr_default();
}

static int ggml_cuda_top_k_split_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_TOPK_SPLIT");
        return e != nullptr ? atoi(e) : 1;
    }();
    return mode;
}

static bool ggml_cuda_top_k_split_fits(const int64_t ncols, const int64_t nrows, const int64_t k) {
    const int64_t ntiles = (ncols + TOPK_SPLIT_TILE - 1) / TOPK_SPLIT_TILE;
    return ncols > 2*TOPK_SPLIT_TILE && ncols <= INT_MAX && k >= 1 && k <= TOPK_SPLIT_KMAX &&
        ntiles * k <= TOPK_SPLIT_TILE && nrows >= 1 && nrows <= 65535;
}

static void ggml_cuda_top_k_split(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols, const int nrows,
                                  const int k, cudaStream_t stream) {
    const int ntiles = (ncols + TOPK_SPLIT_TILE - 1) / TOPK_SPLIT_TILE;
    const int ncand  = ntiles * k;
    ggml_cuda_pool_alloc<uint64_t> cand(pool, (size_t) nrows * ncand);
    if (ggml_cuda_top_k_thr_enabled()) {
        static_assert(TOPK_THR_NPT*TOPK_THR_BLOCK == TOPK_SPLIT_TILE, "same tiles as the split path");
        topk_thr_tile<TOPK_THR_NPT, TOPK_THR_BLOCK><<<dim3(ntiles, nrows), TOPK_THR_BLOCK, 0, stream>>>(
                src, cand.get(), ncols, ntiles, k);
        topk_thr_merge<TOPK_THR_NPT, TOPK_THR_BLOCK><<<nrows, TOPK_THR_BLOCK, 0, stream>>>(
                cand.get(), dst, ncand, ncols, k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    topk_split_tile<TOPK_SPLIT_TILE, TOPK_SPLIT_BLOCK><<<dim3(ntiles, nrows), TOPK_SPLIT_BLOCK, 0, stream>>>(
            src, cand.get(), ncols, ntiles, k);
    topk_split_merge<TOPK_SPLIT_TILE, TOPK_SPLIT_BLOCK><<<nrows, TOPK_SPLIT_BLOCK, 0, stream>>>(
            cand.get(), dst, ncand, ncols, k);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    if (ggml_cuda_topk_bisect_try(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (ctx.curr_stream_no == 0 && ctx.router_f32_done && ctx.device == ggml_cuda_get_device() && ggml_cuda_amp_vtopk_takes(ctx.device, dst)) {
        ggml_cuda_amp_vtopk_rows r = {};
        r.n     = (int) nrows;
        r.ncols = (int) ncols;
        r.k     = (int) k;
        for (int i = 0; i < r.n; ++i) {
            r.x[i]   = src0_d + i*ncols;
            r.ids[i] = dst_d + i*k;
        }
        ggml_cuda_amp_vtopk_run(ctx, r);
        return;
    }

    // fork: opt-in radix select for wide rows with a large k, where the fallback sorts whole rows. It keeps the set the
    // stable sort fallback keeps, so 1 uses it only for rows the default path sends to that fallback: the tiled path
    // breaks ties across tiles in a different order, so rows it takes stay on it and the result is unchanged.
    // 2 = like 1, and also run the default path and count rows whose live sets differ. 3 = select for every row it
    // can take, the tiled ones too (faster below 8,192 columns at k 512, but ties at the k-th value may differ).
    static const int select_mode = [] {
        const char * value = getenv("GGML_CUDA_TOPK_SELECT");
        return value != nullptr ? atoi(value) : 0;
    }();
    static const bool ampere_topk_enabled = [] {
        // default off for every model (keeps the stock tie order); the qwen4exp runtime defaults turn it on for that arch
        const char * value = getenv("GGML_CUDA_TOPK_AMPERE");
        return value != nullptr && atoi(value) != 0;
    }();
    const bool explicit_select_fast = getenv("GGML_CUDA_TOPK_SELECT_FAST") != nullptr;
    const bool explicit_upstream    = getenv("GGML_CUDA_TOPK_UPSTREAM") != nullptr && atoi(getenv("GGML_CUDA_TOPK_UPSTREAM")) != 0;
    const int  split_mode           = ggml_cuda_top_k_split_mode();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int  cc                   = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool can_ampere_topk      = ampere_topk_enabled && GGML_CUDA_CC_IS_NVIDIA(cc);
    static const bool radix_2048_env = [] {
        const char * e = getenv("GGML_CUDA_TOPK_RADIX_2048");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    const bool radix_2048_req = GGML_CUDA_CC_IS_NVIDIA(cc) && (dst->op_params[1] == 1 || radix_2048_env);
#else
    const bool can_ampere_topk      = false;
    const bool radix_2048_req       = false;
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // [RADIX-2048] Opt-in batched multi-pass histogram radix top-k (k <= 2048, exact lowest-column tie-break).
    // Multi-CTA 12-bit histogram saturates all SMs on long rows when nrows <= 32; 1-launch 11-bit histogram
    // (zero pool scratch, mrange-aware) serves wider batches / medium rows; Ampere register radix serves small ncols.
    if (radix_2048_req && select_mode < 2 && split_mode != 2 && !explicit_upstream && !explicit_select_fast &&
            k >= 65 && k <= 2048) {
        if (nrows <= TOPK_HIST_MAX_ROWS && ncols > 16384 &&
                ggml_cuda_topk_hist_direct_try_ex(ctx, dst, true)) {
            return;
        }
        if (ggml_cuda_qsa_prefill_tc_topk_try_ex(ctx, dst, true)) {
            return;
        }
        if (ggml_cuda_top_k_ampere_launch(src0_d, dst_d, ncols, nrows, k, stream)) {
            return;
        }
    }
    // [TOPK_HIST_DIRECT] Opt-in multi-CTA 12-bit histogram Top-K (k <= 2048, nrows <= 32, ncols <= 16M).
    if (select_mode < 2 && split_mode != 2 && !explicit_upstream && !explicit_select_fast &&
            ggml_cuda_topk_hist_direct_try(ctx, dst)) {
        return;
    }
#endif
    // [HOSTGAP08] wide rows (> 32768), small k (<= 64): multi-CTA split path across SMs for 248K vocab logits.
    // When GGML_CUDA_TOPK_AMPERE=1 (can_ampere_topk) is requested for strict ascending index order, defer to the
    // Ampere exact path unless split_mode >= 2 explicitly forces the split path (fixes TOPK-TIES-STRICT on ne=202048 k=64).
    if (select_mode != 2 && select_mode != 3 && split_mode > 0 && ggml_cuda_top_k_split_fits(ncols, nrows, k) &&
            (!can_ampere_topk || split_mode >= 2) &&
            (split_mode >= 2 || !ggml_cuda_top_k_tiled_fits(ncols, k) || ggml_cuda_top_k_thr_default())) {
        // [FTK] same list as the split path (same keys, descending), one register pass per tile instead of a tile sort
        // Against the threshold path below (RTX 3090): k 64, 151,936 to 248,320 columns, 18 against 36 us for one row, 79 against 189 for 32; k 1 to 40, 200,000 columns,
        // 11.5 to 13.0 against 22.5 to 24.7 for one row, 33 to 35 against 75 to 79 for 16
        static const int fast_min_k = [] {
            const char * e = getenv("GGML_CUDA_FAST_TOPK_MIN_K"); // from which k on, where both can run
            return e && *e ? atoi(e) : 1;
        }();
        if (split_mode == 1 && (!ggml_cuda_top_k_thr_enabled() || (ggml_cuda_top_k_thr_default() && k >= fast_min_k)) &&
                ggml_cuda_fast_topk_try(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
            return;
        }
        if (ggml_cuda_top_k_thr_default()) {
            static std::atomic_flag logged = ATOMIC_FLAG_INIT;
            if (!logged.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_WARN("[TOPK_THR] threshold top-k (first: %lld of %lld values, %lld row(s)); GGML_CUDA_TOPK_THR=0 turns it off\n",
                        (long long) k, (long long) ncols, (long long) nrows);
            }
        }
        ggml_cuda_top_k_split(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // [QSA-PREFILL-TC] Single-pass fused 11-bit histogram + radix-select Top-K (prefill nrows >= 64).
    if (can_ampere_topk && !explicit_select_fast && !explicit_upstream && select_mode < 2 && split_mode != 2 &&
            ggml_cuda_qsa_prefill_tc_topk_try(ctx, dst)) {
        return;
    }
    // [Q4_QSA_TOPK_SPLIT] Opt-in multi-CTA exact 2-stage radix split for wide QSA indexer rows (ncols 8193..65536, k 65..1024, nrows 1..32).
    if (can_ampere_topk && !explicit_select_fast && !explicit_upstream && select_mode < 2 && split_mode != 2 &&
            ggml_cuda_q4_qsa_topk_split_try(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    // [Q4P_MU] Opt-in range-aware Ampere register/streaming top-k for pooled indexer scores + multi-CTA vocab split.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && !explicit_select_fast && !explicit_upstream && select_mode < 2 && split_mode != 2 &&
            ggml_cuda_q4p_mu_top_k_try(ctx, dst)) {
        return;
    }
    // [Q4P_QSATOPK] Opt-in multi-CTA exact radix split for wide rows (ncols > 32768, k <= 64) that otherwise fall into
    // 1-CTA/row topk_ampere_stream_kernel (e.g. 248K verify / 65K draft vocab logits at k=20). Bit-identical output.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && !explicit_select_fast && !explicit_upstream && select_mode < 2 && split_mode != 2 &&
            ggml_cuda_q4p_top_k_split_try(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    // Zero-scratch deterministic Ampere radix select (bypassed only when comparison/diagnostic modes are active)
    if (can_ampere_topk && !explicit_select_fast && !explicit_upstream && select_mode < 2 && split_mode != 2 &&
            ggml_cuda_top_k_ampere_launch(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
#endif
    if (select_mode > 0 && ncols > 1024 && k >= 64 && k <= ncols && nrows <= INT_MAX &&
            (select_mode == 3 || !ggml_cuda_top_k_tiled_fits(ncols, k))) {
        static const bool select_fast = [] {
            const char * value = getenv("GGML_CUDA_TOPK_SELECT_FAST");
            return value == nullptr || atoi(value) != 0;
        }();
        static const bool select_reg = [] {
            const char * value = getenv("GGML_CUDA_TOPK_SELECT_REG");
            return value != nullptr && atoi(value) != 0;
        }();
        if (select_fast && select_reg && ncols <= 8*1024) {
            topk_select_rows_reg<1024, 8><<<nrows, 1024, 0, stream>>>(src0_d, dst_d, ncols, k);
        } else if (select_fast && select_reg && ncols <= 16*1024) {
            topk_select_rows_reg<1024, 16><<<nrows, 1024, 0, stream>>>(src0_d, dst_d, ncols, k);
        } else if (select_fast && select_reg && ncols <= 32*1024) {
            topk_select_rows_reg<1024, 32><<<nrows, 1024, 0, stream>>>(src0_d, dst_d, ncols, k);
        } else if (select_fast) {
            topk_select_rows_fast<1024><<<nrows, 1024, 0, stream>>>(src0_d, dst_d, ncols, k);
        } else {
            topk_select_rows<TOPK_SEL_BLOCK><<<nrows, TOPK_SEL_BLOCK, 0, stream>>>(src0_d, dst_d, ncols, k);
        }
        CUDA_CHECK(cudaGetLastError());
        if (select_mode == 2) {
            static unsigned long long n_calls = 0, n_diff_total = 0, n_rows_total = 0;
            ggml_cuda_pool_alloc<int> ref(pool, nrows * k);
            const bool tiled = ggml_cuda_top_k_tiled(pool, src0_d, ref.get(), ncols, nrows, k, stream);
            if (!tiled) {
                ggml_cuda_top_k_sort_fallback(ctx, dst, src0_d, ref.get(), ncols, nrows, stream);
            }
            ggml_cuda_pool_alloc<unsigned long long> n_diff(pool, 1);
            CUDA_CHECK(cudaMemsetAsync(n_diff.get(), 0, sizeof(unsigned long long), stream));
            topk_select_compare<<<nrows, 128, 0, stream>>>(src0_d, ref.get(), dst_d, ncols, k, n_diff.get());
            unsigned long long h_diff = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_diff, n_diff.get(), sizeof(h_diff), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            n_calls++; n_diff_total += h_diff; n_rows_total += nrows;
            if (h_diff != 0 || (n_calls & (n_calls - 1)) == 0) {
                ggml_log_internal(h_diff != 0 ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,
                    "%s: TOPK_SELECT check call %llu (ncols %lld nrows %lld k %lld, vs %s): %llu differing rows, total %llu of %llu\n",
                    __func__, n_calls, (long long) ncols, (long long) nrows, (long long) k, tiled ? "tiled" : "sort",
                    h_diff, n_diff_total, n_rows_total);
            }
        }
        return;
    }

    if (ggml_cuda_top_k_tiled(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }

    // [FTK] wide rows at 64 < k <= 128 (LLAMA_TOPK_K128 verify handoff): the k first of a stable descending sort without
    // sorting the row (the fallback below keeps the same set up to ties at the k-th value, unsorted with CUB DeviceTopK)
    if (select_mode == 0 && split_mode == 1 && !explicit_upstream && ncols > 32768 && k > 64 &&
            ggml_cuda_fast_topk_try(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }

    ggml_cuda_top_k_sort_fallback(ctx, dst, src0_d, dst_d, ncols, nrows, stream);
}
