#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "kv-tier-buf.cuh"
#include "fattn-sjkvarn-wide.cuh"
#include "../ggml-sjkvarn.h"
#include "sjkvarn-compact-rule.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {

// fork: keep the union in original position order; the n_kv_max contract bounds its fixed graph-safe storage.
// Two phases over 2048-position chunks so the whole card scans the mask (one block per chunk) instead of one block
// walking all positions: phase 1 counts the live positions of each chunk, phase 2 turns the chunk counts into offsets
// and writes the ordered position list plus the -1 padding. Both phases use the same liveness test, so the list is the
// exact union of the finite mask entries of every query row.
constexpr int FATTN_SJ_COMPACT_CHUNK = 256*8;

static __device__ __forceinline__ uint32_t fattn_sj_compact_live_ballot(
        const half * mask, const int pitch, const int queries, const int positions, const int p) {
    bool live = false;
    if (p < positions) {
        for (int q = 0; q < queries; ++q) {
            live |= __half2float(mask[size_t(q)*pitch + p]) != -INFINITY;
        }
    }
    return __ballot_sync(0xFFFFFFFF, live);
}

static __global__ void fattn_sj_compact_count(
        const half * mask, const int pitch, const int queries, const int positions, int32_t * chunk_counts) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = 256/warp_size;
    __shared__ int warp_counts[nwarps];
    const int tid = threadIdx.x;
    const int warp = tid/warp_size;
    const int lane = tid%warp_size;
    const int p0 = blockIdx.x*FATTN_SJ_COMPACT_CHUNK;
    int count = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int p = p0 + (warp*8 + item)*warp_size + lane;
        count += __popc(fattn_sj_compact_live_ballot(mask, pitch, queries, positions, p));
    }
    if (lane == 0) {
        warp_counts[warp] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int w = 0; w < nwarps; ++w) {
            total += warp_counts[w];
        }
        chunk_counts[blockIdx.x] = total;
    }
}

static __global__ void fattn_sj_compact_indices(
        const half * mask, const int pitch, const int queries, const int positions,
        const int32_t * chunk_counts, const int n_chunks, int32_t * indices, int32_t * total_out, const int capacity) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = 256/warp_size;
    __shared__ int warp_offsets[nwarps];
    __shared__ int before, total;
    const int tid = threadIdx.x;
    const int warp = tid/warp_size;
    const int lane = tid%warp_size;
    if (tid == 0) {
        int sum_before = 0, sum_all = 0;
        for (int c = 0; c < n_chunks; ++c) {
            sum_all += chunk_counts[c];
            sum_before += c < blockIdx.x ? chunk_counts[c] : 0;
        }
        before = sum_before;
        total = sum_all;
    }
    __syncthreads();
    if (total > capacity) {
        if (tid == 0 && blockIdx.x == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
            printf("SJ compact: mask union %d exceeds n_kv_max bound %d\n", total, capacity);
#endif
            __trap();
        }
        return;
    }
    const int p0 = blockIdx.x*FATTN_SJ_COMPACT_CHUNK;
    uint32_t selected[8];
    int count = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int p = p0 + (warp*8 + item)*warp_size + lane;
        selected[item] = fattn_sj_compact_live_ballot(mask, pitch, queries, positions, p);
        count += __popc(selected[item]);
    }
    if (lane == 0) {
        warp_offsets[warp] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int prefix = 0;
        for (int w = 0; w < nwarps; ++w) {
            const int count_w = warp_offsets[w];
            warp_offsets[w] = prefix;
            prefix += count_w;
        }
    }
    __syncthreads();
    const uint32_t earlier = lane == 0 ? 0 : (uint32_t(1) << lane) - 1;
    int item_prefix = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int dst = before + warp_offsets[warp] + item_prefix + __popc(selected[item] & earlier);
        if (selected[item] & (uint32_t(1) << lane)) {
            indices[dst] = p0 + (warp*8 + item)*warp_size + lane;
        }
        item_prefix += __popc(selected[item]);
    }
    // -1 padding after the last live position, spread over all blocks
    for (int i = total + blockIdx.x*256 + tid; i < capacity; i += gridDim.x*256) {
        indices[i] = -1;
    }
    if (blockIdx.x == 0 && tid == 0) {
        // [0] live count, [1] the attended row bound: live count padded to whole 256-row strides, at least one stride
        total_out[0] = total;
        total_out[1] = max(256, int(GGML_PAD(total, 256)));
    }
}

static __global__ void fattn_sj_compact_mask(
        const half * src, const int pitch, const int32_t * indices, half * dst, const int capacity, const int queries) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < capacity*queries) {
        const int q = i/capacity;
        const int p = indices[i%capacity];
        dst[i] = p < 0 ? __float2half(-INFINITY) : src[size_t(q)*pitch + p];
    }
}

// [Q4_SJKVARN_COMPACT_PACKED] Direct 1-bit packed mask (GGML_TYPE_I32, n_kv/32 words/row) kernels:
// skips ggml_cuda_fattn_mask_expand (50 KB -> 800 KB at 100K T=4) and shrinks count/indices mask bandwidth 16x.
// Bit-for-bit identical indices, live_count, and compact_mask to the F16 expanded path.
static __global__ void __launch_bounds__(64) fattn_sj_compact_count_packed(
        const uint32_t * __restrict__ mask, const int pitch_u32, const int queries,
        const int n_words, int32_t * __restrict__ chunk_counts) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "SJ compact packed count requires 32-lane warps");
    __shared__ int warp_counts[2];
    const int tid = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int w_idx = blockIdx.x * 64 + tid;
    uint32_t live = 0;
    if (w_idx < n_words) {
        for (int q = 0; q < queries; ++q) {
            live |= mask[size_t(q) * pitch_u32 + w_idx];
        }
    }
    int c = __popc(live);
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        c += __shfl_down_sync(0xFFFFFFFFu, c, offset);
    }
    if (lane == 0) {
        warp_counts[warp] = c;
    }
    __syncthreads();
    if (tid == 0) {
        chunk_counts[blockIdx.x] = warp_counts[0] + warp_counts[1];
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_compact_indices_packed(
        const uint32_t * __restrict__ mask, const int pitch_u32, const int queries,
        const int n_words, const int32_t * __restrict__ chunk_counts, const int n_chunks,
        int32_t * __restrict__ indices, int32_t * __restrict__ total_out, const int capacity) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "SJ compact packed indices requires 32-lane warps");
    constexpr int nwarps = 256 / warp_size;
    __shared__ int warp_offsets[nwarps];
    __shared__ int before, total;
    const int tid = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    if (tid == 0) {
        int sum_before = 0, sum_all = 0;
        for (int c = 0; c < n_chunks; ++c) {
            sum_all += chunk_counts[c];
            sum_before += c < blockIdx.x ? chunk_counts[c] : 0;
        }
        before = sum_before;
        total = sum_all;
    }
    __syncthreads();
    if (total > capacity) {
        if (tid == 0 && blockIdx.x == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
            printf("SJ compact packed: mask union %d exceeds n_kv_max bound %d\n", total, capacity);
#endif
            __trap();
        }
        return;
    }
    const int p0 = blockIdx.x * FATTN_SJ_COMPACT_CHUNK;
    const int w0 = blockIdx.x * 64 + warp * 8;
    uint32_t selected[8];
    int count = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int w_idx = w0 + item;
        uint32_t live = 0;
        if (w_idx < n_words) {
            for (int q = 0; q < queries; ++q) {
                live |= mask[size_t(q) * pitch_u32 + w_idx];
            }
        }
        selected[item] = live;
        count += __popc(live);
    }
    if (lane == 0) {
        warp_offsets[warp] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int prefix = 0;
        for (int w = 0; w < nwarps; ++w) {
            const int count_w = warp_offsets[w];
            warp_offsets[w] = prefix;
            prefix += count_w;
        }
    }
    __syncthreads();
    const uint32_t earlier = lane == 0 ? 0u : (1u << lane) - 1u;
    int item_prefix = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int dst = before + warp_offsets[warp] + item_prefix + __popc(selected[item] & earlier);
        if (selected[item] & (1u << lane)) {
            indices[dst] = p0 + (warp * 8 + item) * warp_size + lane;
        }
        item_prefix += __popc(selected[item]);
    }
    for (int i = total + blockIdx.x * 256 + tid; i < capacity; i += gridDim.x * 256) {
        indices[i] = -1;
    }
    if (blockIdx.x == 0 && tid == 0) {
        total_out[0] = total;
        total_out[1] = max(256, int(GGML_PAD(total, 256)));
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_compact_mask_packed(
        const uint32_t * __restrict__ src, const int pitch_u32,
        const int32_t * __restrict__ indices, half * __restrict__ dst,
        const int capacity, const int queries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity * queries) {
        const int q = i / capacity;
        const int p = indices[i % capacity];
        if (p < 0) {
            dst[i] = __float2half(-INFINITY);
        } else {
            const uint32_t w = src[size_t(q) * pitch_u32 + (p >> 5)];
            dst[i] = ((w >> (p & 31)) & 1u) ? __float2half(0.0f) : __float2half(-INFINITY);
        }
    }
}

// [Q4_SJKVARN_COMPACT_DIRECT_SEL] Single-CTA O(K*T) union directly from QSA selected-cell rows (src[8]):
// eliminates rows_to_mask_bits + n_kv/32 bitmask scans (constant work independent of context length up to 1M).
// Produces bit-for-bit identical indices, live_count, and compact_mask to the packed-mask scan path.
constexpr int FATTN_SJ_COMPACT_DIRECT_SEL_MAX_ITEMS = 10496;

static __global__ void __launch_bounds__(256, 1) fattn_sj_compact_direct_sel(
        const int32_t * __restrict__ rows,
        const int64_t s_row,
        const int n_sel,
        const int queries,
        const int positions,
        const int capacity,
        const int buf_elems,
        int32_t * __restrict__ indices,
        int32_t * __restrict__ total_out,
        half    * __restrict__ compact_mask) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "SJ compact direct_sel requires 32-lane warps");
    extern __shared__ uint32_t smem[];
    uint32_t * buf0      = smem;
    uint32_t * buf1      = smem + buf_elems;
    uint16_t * warp_hist = (uint16_t *) (smem + 2 * buf_elems); // 8 x 256 u16 = 4096 B

    __shared__ int s_warp[8];
    __shared__ int s_count;
    __shared__ int s_max_cell;
    __shared__ int s_total;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt = lane == 0 ? 0u : ((1u << lane) - 1u);

    if (tid == 0) {
        s_count    = 0;
        s_max_cell = 0;
        s_total    = 0;
    }
    __syncthreads();

    // Step 0: compact live entries (0 <= c < positions) into buf0[0..M) as ((uint32_t)c << 5) | (1u << q)
    int local_max = 0;
    const int n_iters = (n_sel + 255) >> 8;
    for (int q = 0; q < queries; ++q) {
        const int32_t * row_q = rows + (int64_t) q * s_row;
        const uint32_t qbit   = 1u << q;
        for (int it = 0; it < n_iters; ++it) {
            const int s = it * 256 + tid;
            const int32_t c = s < n_sel ? __ldg(row_q + s) : -1;
            const bool valid = c >= 0 && c < positions;
            if (valid && c > local_max) {
                local_max = c;
            }
            const uint32_t mask_v = __ballot_sync(0xFFFFFFFFu, valid);
            const int cnt_v = __popc(mask_v);
            if (cnt_v > 0) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_count, cnt_v);
                }
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (valid) {
                    buf0[base + __popc(mask_v & lane_lt)] = ((uint32_t) c << 5) | qbit;
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = max(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0 && local_max > 0) {
        atomicMax(&s_max_cell, local_max);
    }
    __syncthreads();

    const int M        = s_count;
    const int max_cell = s_max_cell;
    uint32_t * cur = buf0;
    uint32_t * alt = buf1;

    // Step 1: 8-bit LSD radix sort by cell = key >> 5 (1..3 passes covering up to 2^20 = 1,048,576 positions)
    if (M > 1) {
        const int n_passes = max_cell < 256 ? 1 : (max_cell < 65536 ? 2 : 3);
        const int per_warp = (M + 7) >> 3;
        const int w_lo     = min(M, warp * per_warp);
        const int w_hi     = min(M, w_lo + per_warp);
        const int w_iters  = (w_hi - w_lo + 31) >> 5;
        uint16_t * my_hist = warp_hist + warp * 256;

        for (int pass = 0; pass < n_passes; ++pass) {
            const int shift = 5 + 8 * pass;
            const uint32_t bin_mask = (pass == 2) ? 0x0Fu : 0xFFu;

            for (int i = tid; i < 8 * 256; i += 256) {
                warp_hist[i] = 0;
            }
            __syncthreads();

            for (int it = 0; it < w_iters; ++it) {
                const int idx = w_lo + it * 32 + lane;
                const bool in = idx < w_hi;
                const uint32_t bin = in ? ((cur[idx] >> shift) & bin_mask) : 0xFFFFFFFFu;
                const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bin);
                const int leader = __ffs((int) peers) - 1;
                if (in && lane == leader) {
                    my_hist[bin] += (uint16_t) __popc(peers);
                }
            }
            __syncthreads();

            uint16_t wc[8];
            int bin_total = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                wc[w] = warp_hist[w * 256 + tid];
                bin_total += (int) wc[w];
            }
            int v = bin_total;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, v, off);
                if (lane >= off) {
                    v += y;
                }
            }
            if (lane == 31) {
                s_warp[warp] = v;
            }
            __syncthreads();
            if (warp == 0) {
                int wv = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const int y = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) {
                        wv += y;
                    }
                }
                if (lane < 8) {
                    s_warp[lane] = wv;
                }
            }
            __syncthreads();
            int bin_base = (v - bin_total) + (warp > 0 ? s_warp[warp - 1] : 0);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                warp_hist[w * 256 + tid] = (uint16_t) bin_base;
                bin_base += (int) wc[w];
            }
            __syncthreads();

            for (int it = 0; it < w_iters; ++it) {
                const int idx = w_lo + it * 32 + lane;
                const bool in = idx < w_hi;
                const uint32_t kv  = in ? cur[idx] : 0u;
                const uint32_t bin = in ? ((kv >> shift) & bin_mask) : 0xFFFFFFFFu;
                const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bin);
                const int leader = __ffs((int) peers) - 1;
                const int rank_in_bin = __popc(peers & lane_lt);
                int base_pos = 0;
                if (in && lane == leader) {
                    base_pos = (int) my_hist[bin];
                    my_hist[bin] = (uint16_t) (base_pos + __popc(peers));
                }
                __syncwarp(0xFFFFFFFFu);
                base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, leader);
                if (in) {
                    alt[base_pos + rank_in_bin] = kv;
                }
            }
            __syncthreads();
            uint32_t * tmp = cur;
            cur = alt;
            alt = tmp;
        }
    }

    // Step 2: deduplicate sorted cur[0..M) and OR per-query masks into alt[0..total_unique)
    int total_unique = 0;
    if (M > 0) {
        const int chunk = (M + 255) >> 8;
        const int t_lo  = min(M, tid * chunk);
        const int t_hi  = min(M, t_lo + chunk);
        int local_heads = 0;
        for (int i = t_lo; i < t_hi; ++i) {
            if (i == 0 || (cur[i] >> 5) != (cur[i - 1] >> 5)) {
                ++local_heads;
            }
        }
        int v = local_heads;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) {
                v += y;
            }
        }
        if (lane == 31) {
            s_warp[warp] = v;
        }
        __syncthreads();
        if (warp == 0) {
            int wv = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                if (lane >= off) {
                    wv += y;
                }
            }
            if (lane < 8) {
                s_warp[lane] = wv;
            }
            if (lane == 7) {
                s_total = wv;
            }
        }
        __syncthreads();
        const int out_base = (v - local_heads) + (warp > 0 ? s_warp[warp - 1] : 0);
        total_unique = s_total;
        if (total_unique > capacity) {
            if (tid == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
                printf("SJ compact direct_sel: union %d exceeds n_kv_max bound %d\n", total_unique, capacity);
#endif
                __trap();
            }
            return;
        }
        for (int u = tid; u < total_unique; u += 256) {
            alt[u] = 0u;
        }
        __syncthreads();
        if (t_lo < t_hi) {
            const bool starts_mid_run = (t_lo > 0) && ((cur[t_lo] >> 5) == (cur[t_lo - 1] >> 5));
            int cur_u = starts_mid_run ? (out_base - 1) : out_base;
            uint32_t run_cell = cur[t_lo] >> 5;
            uint32_t run_qm   = cur[t_lo] & 31u;
            bool is_boundary  = starts_mid_run;
            for (int i = t_lo + 1; i < t_hi; ++i) {
                const uint32_t kv   = cur[i];
                const uint32_t cell = kv >> 5;
                if (cell == run_cell) {
                    run_qm |= (kv & 31u);
                } else {
                    const uint32_t packed = (run_cell << 5) | run_qm;
                    if (is_boundary) {
                        atomicOr(&alt[cur_u], packed);
                        is_boundary = false;
                    } else {
                        alt[cur_u] = packed;
                    }
                    ++cur_u;
                    run_cell = cell;
                    run_qm   = kv & 31u;
                }
            }
            atomicOr(&alt[cur_u], (run_cell << 5) | run_qm);
        }
        __syncthreads();
    }

    // Step 3: emit live_count, indices[0..capacity), and compact_mask[0..queries*capacity)
    if (tid == 0) {
        total_out[0] = total_unique;
        total_out[1] = max(256, int(GGML_PAD(total_unique, 256)));
    }
    const half h_zero = __float2half(0.0f);
    const half h_ninf = __float2half(-INFINITY);
    for (int r = tid; r < capacity; r += 256) {
        const bool live = r < total_unique;
        const uint32_t packed = live ? alt[r] : 0u;
        indices[r] = live ? (int32_t) (packed >> 5) : -1;
        const uint32_t qm = live ? (packed & 31u) : 0u;
        for (int q = 0; q < queries; ++q) {
            compact_mask[(size_t) q * capacity + r] = ((qm >> q) & 1u) ? h_zero : h_ninf;
        }
    }
}

static __global__ void __launch_bounds__(256) fattn_sj_compact_direct_sel_check(
        const int32_t * __restrict__ ref_live, const int32_t * __restrict__ act_live,
        const int32_t * __restrict__ ref_idx,  const int32_t * __restrict__ act_idx,
        const half    * __restrict__ ref_mask, const half    * __restrict__ act_mask,
        const int capacity, const int queries) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        if (ref_live[0] != act_live[0] || ref_live[1] != act_live[1]) {
            printf("SJ compact direct_sel check: live_count mismatch ref=(%d,%d) act=(%d,%d)\n",
                ref_live[0], ref_live[1], act_live[0], act_live[1]);
            __trap();
        }
    }
    if (tid < capacity && ref_idx[tid] != act_idx[tid]) {
        printf("SJ compact direct_sel check: indices[%d] mismatch ref=%d act=%d\n", tid, ref_idx[tid], act_idx[tid]);
        __trap();
    }
    const int total_m = capacity * queries;
    for (int i = tid; i < total_m; i += gridDim.x * blockDim.x) {
        uint16_t a, b;
        memcpy(&a, &ref_mask[i], sizeof(a));
        memcpy(&b, &act_mask[i], sizeof(b));
        if (a != b) {
            printf("SJ compact direct_sel check: mask[%d] mismatch ref=%04x act=%04x\n", i, (unsigned) a, (unsigned) b);
            __trap();
        }
    }
}

static __device__ __forceinline__ half2 fattn_sj_nibbles_to_half2(const uint32_t n0, const uint32_t n1) {
    // Exact for n0, n1 in [0, 15]: 0x6400 == 1024.0f in fp16 (ulp = 1.0 on [1024, 2048)).
    const uint32_t bits = (0x6400u | n0) | ((0x6400u | n1) << 16);
    const uint32_t b1024 = 0x64006400u;
    half2 v, bias;
    memcpy(&v, &bits, sizeof(v));
    memcpy(&bias, &b1024, sizeof(bias));
    return __hsub2(v, bias);
}

// [KVPAGE Step 1] Warp-coalesced 0x6400 LOP3 decode for 4-cell QSA CLOCK pages.
// Reuses canonical m.meta ordering (k_ch_idx / v_ch_idx) via exact closed-form lane strides:
//   k_ch_idx(8*lane + 2*it + e) = it*64 + 2*lane + e      -> 4x coalesced 128B half2 loads
//   v_ch_idx(8*lane + 2*it + e) = (2*it + e)*32 + lane    -> 8x coalesced 64B half loads
// Nibble words load 1x uint32_t (128B coalesced) per K/V, and K/V outputs issue 1x 512B uint4
// coalesced warp store each when COALESCED_STORE is true (zero SMEM transpose needed).
template <bool COALESCED_STORE>
static __device__ __forceinline__ void fattn_sj_compact_clock_row(
        const fattn_sj_kvarn_ctx & kv, const int record, const int token,
        const int lane, half2 * __restrict__ k_out, half2 * __restrict__ v_out, const size_t out) {
    const auto & m = *kv.resident_map;
    if (m.cells != GGML_QSA_PAGE_CELLS || m.group != 128u) {
        if (lane == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
            printf("SJ compact clock: expected 4-cell G128 CLOCK map (cells=%u group=%u)\n", m.cells, m.group);
#endif
            __trap();
        }
        return;
    }
    if (record < 0 || (uint32_t) record >= m.records) {
        if (lane == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
            printf("SJ compact clock: record %d out of bounds (records=%u)\n", record, m.records);
#endif
            __trap();
        }
        return;
    }
    const int page = record * 32 + (token >> 2);
    const int slot = __ldg(m.table + page);
    const char * row = (slot >= 0)
            ? m.card + (size_t(slot) * m.heads + kv.resident_head) * GGML_QSA_PAGE_HEAD_BYTES
            : (slot <= -3 && m.stage != nullptr)
                ? m.stage + (size_t(-3 - slot) * m.heads + kv.resident_head) * GGML_QSA_PAGE_HEAD_BYTES
                : nullptr;
    const char * meta = m.meta + (size_t(record) * m.heads + kv.resident_head) * GGML_QSA_META_HEAD_BYTES;
    const int t = token & 3;
    const char * hsrc = (!row && m.host != nullptr && token >= 0 && token < 128)
            ? (m.host + size_t(record) * m.stride + size_t(kv.resident_head) * (m.stride / m.heads))
            : nullptr;
    if (!row && !hsrc) {
        if constexpr (COALESCED_STORE) {
            reinterpret_cast<uint4 *>(k_out + out)[lane] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4 *>(v_out + out)[lane] = make_uint4(0u, 0u, 0u, 0u);
        } else {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                k_out[out + lane * 4 + it] = make_half2(0.0f, 0.0f);
                v_out[out + lane * 4 + it] = make_half2(0.0f, 0.0f);
            }
        }
        return;
    }
    half2 vals[4];
    {
        half2 ktok;
        uint32_t kw = 0u;
        if (row) {
            ktok = __half2half2(__ldg(reinterpret_cast<const half *>(row + 1024) + t));
            kw   = __ldg(reinterpret_cast<const uint32_t *>(row + t * 128) + lane);
        } else {
            ktok = __half2half2(__ldg(reinterpret_cast<const half *>(hsrc + 33792) + token));
            const uint32_t * kpay = reinterpret_cast<const uint32_t *>(hsrc);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int d = 2 * (4 * lane + it);
                const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d,     false, 256, 128, 4);
                const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, false, 256, 128, 4);
                const uint32_t bv = ((kpay[b0 / 32] >> (b0 % 32)) & 15u) |
                                   (((kpay[b1 / 32] >> (b1 % 32)) & 15u) << 4);
                kw |= bv << (8u * it);
            }
        }
        const half2 * ks_h2 = reinterpret_cast<const half2 *>(meta);
        const half2 * kz_h2 = reinterpret_cast<const half2 *>(meta + 512);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const uint32_t sh = 8u * it;
            const half2 kcode = fattn_sj_nibbles_to_half2((kw >> sh) & 15u, (kw >> (sh + 4u)) & 15u);
            const half2 ks    = __ldg(ks_h2 + it * 32 + lane);
            const half2 kz    = __ldg(kz_h2 + it * 32 + lane);
            vals[it] = __hmul2(__hfma2(kcode, ks, kz), ktok);
        }
        if constexpr (COALESCED_STORE) {
            uint4 ku4;
            memcpy(&ku4, vals, sizeof(ku4));
            reinterpret_cast<uint4 *>(k_out + out)[lane] = ku4;
        } else {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                k_out[out + lane * 4 + it] = vals[it];
            }
        }
    }
    {
        half2 vs, vz;
        uint32_t vw = 0u;
        if (row) {
            vs = __half2half2(__ldg(reinterpret_cast<const half *>(row + 1032) + t));
            vz = __half2half2(__ldg(reinterpret_cast<const half *>(row + 1040) + t));
            vw = __ldg(reinterpret_cast<const uint32_t *>(row + 512 + t * 128) + lane);
        } else {
            vs = __half2half2(__ldg(reinterpret_cast<const half *>(hsrc + 34560) + token));
            vz = __half2half2(__ldg(reinterpret_cast<const half *>(hsrc + 34816) + token));
            const uint32_t * vpay = reinterpret_cast<const uint32_t *>(hsrc + 16384);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int d = 2 * (4 * lane + it);
                const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d,     true, 256, 128, 4);
                const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, true, 256, 128, 4);
                const uint32_t bv = ((vpay[b0 / 32] >> (b0 % 32)) & 15u) |
                                   (((vpay[b1 / 32] >> (b1 % 32)) & 15u) << 4);
                vw |= bv << (8u * it);
            }
        }
        const half * vch_h = reinterpret_cast<const half *>(meta + 1024);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const uint32_t sh = 8u * it;
            const half2 vcode = fattn_sj_nibbles_to_half2((vw >> sh) & 15u, (vw >> (sh + 4u)) & 15u);
            const half2 vch   = __halves2half2(
                __ldg(vch_h + (2 * it)     * 32 + lane),
                __ldg(vch_h + (2 * it + 1) * 32 + lane));
            vals[it] = __hmul2(__hfma2(vcode, vs, vz), vch);
        }
        if constexpr (COALESCED_STORE) {
            uint4 vu4;
            memcpy(&vu4, vals, sizeof(vu4));
            reinterpret_cast<uint4 *>(v_out + out)[lane] = vu4;
        } else {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                v_out[out + lane * 4 + it] = vals[it];
            }
        }
    }
}

// [Q4_SJKVARN_COMPACT_FAST_GATHER] Vectorized fragment-order K/V gather + live_count[1] early-out:
// skips dead padding rows >= live_count[1] (stream-K skips kb0 >= kb0_stop in fattn-mma-f16.cuh),
// cuts K code loads 4x (2 u32/lane), V code & v_ch loads 2x (4 u32 + 4 half2/lane + 1 warp xor-shfl),
// and produces bit-for-bit identical K/V rows for all rows < live_count[1].
// When COALESCED_STORE is true, repacks K and V through a 2 KiB per-CTA shared buffer so global stores
// issue one coalesced 512-byte uint4 transaction per row instead of strided half2 stores.
template <bool COALESCED_STORE = false>
static __global__ void __launch_bounds__(128) fattn_sj_compact_gather_fast(
        const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ body, const int32_t * __restrict__ desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        const int32_t * __restrict__ indices, const int32_t * __restrict__ live_padded,
        half2 * __restrict__ k_out, half2 * __restrict__ v_out, const int capacity) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "SJ compact fast gather requires 32-lane warps");
    __shared__ __align__(16) half2 s_row[COALESCED_STORE ? 4 : 1][COALESCED_STORE ? 128 : 1];
    const int row_out = blockIdx.x * blockDim.y + threadIdx.y;
    const int row_limit = live_padded ? min(capacity, *live_padded) : capacity;
    if (row_out >= row_limit) {
        return;
    }
    const int p = indices[row_out];
    const int head = blockIdx.y;
    const size_t out = (size_t(head) * capacity + row_out) * 128;
    const int lane = threadIdx.x;
    if (p < 0) {
        // Padding rows inside [live_count[0], live_count[1]) must stay finite zero for the last live tile.
        if constexpr (COALESCED_STORE) {
            reinterpret_cast<uint4 *>(k_out + out)[lane] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4 *>(v_out + out)[lane] = make_uint4(0u, 0u, 0u, 0u);
        } else {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                k_out[out + lane * 4 + it] = make_half2(0.0f, 0.0f);
                v_out[out + lane * 4 + it] = make_half2(0.0f, 0.0f);
            }
        }
        return;
    }
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    if (kv.G != 128 || kv.body_type != GGML_TYPE_F32) {
        if (lane == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
            printf("SJ compact: expected scalar4/4 D256/G128 descriptor\n");
#endif
            __trap();
        }
        return;
    }
    if (p >= kv.S && p < kv.B) {
        const int group = (p - kv.S) / kv.G;
        const int token = (p - kv.S) % kv.G;
        if (kv.resident_map && kv.resident_map->ctl[3]) {
            const int record = kv.table ? kv.table[group] : group;
            fattn_sj_compact_clock_row<COALESCED_STORE>(kv, record, token, lane, k_out, v_out, out);
            return;
        }
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        const half2 ktok = __half2half2(__ldg((const half *) (rec + kv.k_tok) + token));
        const half2 vs   = __half2half2(__ldg((const half *) (rec + kv.v_scale) + token));
        const half2 vz   = __half2half2(__ldg((const half *) (rec + kv.v_zero) + token));

        const int s  = token >> 4;
        const int tt = token & 15;

        // Vectorized K: 64 fragment words across 32 lanes (2 iters/lane), 64-bit k_scale/k_zero loads.
        {
            const int col = lane & 3;
            const int c0  = lane >> 2;
            const int k_sh = (tt >> 3) * 4;
            const uint32_t * k_u32 = (const uint32_t *) rec + (s * 16) * 32 + 4 * (tt & 7) + col;
            const uint2 * ks_u2    = (const uint2 *) (rec + kv.k_scale) + col * 16;
            const uint2 * kz_u2    = (const uint2 *) (rec + kv.k_zero)  + col * 16;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int c = c0 + it * 8;
                const uint32_t kw = __ldg(k_u32 + c * 32) >> k_sh;
                const half2 kcode0 = fattn_sj_nibbles_to_half2(kw & 15u, (kw >> 16) & 15u);
                const half2 kcode1 = fattn_sj_nibbles_to_half2((kw >> 8) & 15u, (kw >> 24) & 15u);
                const uint2 ks2 = __ldg(ks_u2 + c);
                const uint2 kz2 = __ldg(kz_u2 + c);
                half2 ks0, ks1, kz0, kz1;
                memcpy(&ks0, &ks2.x, sizeof(ks0));
                memcpy(&ks1, &ks2.y, sizeof(ks1));
                memcpy(&kz0, &kz2.x, sizeof(kz0));
                memcpy(&kz1, &kz2.y, sizeof(kz1));
                if constexpr (COALESCED_STORE) {
                    s_row[threadIdx.y][c * 8 + col]     = __hmul2(__hfma2(kcode0, ks0, kz0), ktok);
                    s_row[threadIdx.y][c * 8 + col + 4] = __hmul2(__hfma2(kcode1, ks1, kz1), ktok);
                } else {
                    k_out[out + c * 8 + col]     = __hmul2(__hfma2(kcode0, ks0, kz0), ktok);
                    k_out[out + c * 8 + col + 4] = __hmul2(__hfma2(kcode1, ks1, kz1), ktok);
                }
            }
            if constexpr (COALESCED_STORE) {
                __syncwarp();
                reinterpret_cast<uint4 *>(k_out + out)[lane] =
                    reinterpret_cast<const uint4 *>(s_row[threadIdx.y])[lane];
                __syncwarp();
            }
        }

        // Vectorized V: 128 fragment words across 32 lanes (4 iters/lane), half2 v_ch loads + xor-1 repack for coalesced stores.
        {
            const int r     = lane & 7;
            const int c_grp = lane >> 3;
            const int v_sh  = (2 * (tt >> 3) + 4 * (tt & 1)) * 4;
            const uint32_t * v_u32 = (const uint32_t *) (rec + kv.v_payload) + (s * 16) * 32 + 4 * r + ((tt >> 1) & 3);
            const half2 * vch_h2   = (const half2 *) (rec + kv.v_ch) + r * 16;
            const int store_off    = ((r & 1) << 2) + (r >> 1);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c = c_grp + it * 4;
                const uint32_t vw = __ldg(v_u32 + c * 32) >> v_sh;
                const half2 vcode = fattn_sj_nibbles_to_half2(vw & 15u, (vw >> 4) & 15u);
                const half2 vch   = __ldg(vch_h2 + c);
                const half2 vpair = __hmul2(__hfma2(vcode, vs, vz), vch);
                uint32_t vp_u32;
                memcpy(&vp_u32, &vpair, sizeof(vp_u32));
                const uint32_t nb_u32 = __shfl_xor_sync(0xFFFFFFFFu, vp_u32, 1);
                const uint32_t out_u32 = (r & 1)
                    ? ((vp_u32 & 0xFFFF0000u) | (nb_u32 >> 16))
                    : ((vp_u32 & 0x0000FFFFu) | (nb_u32 << 16));
                half2 v_store;
                memcpy(&v_store, &out_u32, sizeof(v_store));
                if constexpr (COALESCED_STORE) {
                    s_row[threadIdx.y][c * 8 + store_off] = v_store;
                } else {
                    v_out[out + c * 8 + store_off] = v_store;
                }
            }
            if constexpr (COALESCED_STORE) {
                __syncwarp();
                reinterpret_cast<uint4 *>(v_out + out)[lane] =
                    reinterpret_cast<const uint4 *>(s_row[threadIdx.y])[lane];
            }
        }
    } else {
        const float tq6_mag = TQ6_CENTROIDS[32 + lane];
        const int row = p < kv.S ? p : kv.S + (p - kv.S) % kv.cap;
        const bool sink = p < kv.S && kv.sink_type == GGML_TYPE_F16;
        const char * kh = K + size_t(head) * k_head_stride;
        const char * vh = V + size_t(head) * v_head_stride;
        const char * kr = sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + size_t(row) * k_row_stride;
        const char * vr = sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true)  : vh + size_t(row) * v_row_stride;
        for (int pair = lane; pair < 128; pair += warp_size) {
            k_out[out + pair] = fattn_sj_kvarn_ring_pair_warp(kr, pair, sink ? GGML_TYPE_F16 : kv.type_k, tq6_mag);
            v_out[out + pair] = fattn_sj_kvarn_ring_pair_warp(vr, pair, sink ? GGML_TYPE_F16 : kv.type_v, tq6_mag);
        }
    }
}

static __global__ void __launch_bounds__(128) fattn_sj_compact_gather_fast_check(
        const uint32_t * __restrict__ ref_k, const uint32_t * __restrict__ ref_v,
        const uint32_t * __restrict__ act_k, const uint32_t * __restrict__ act_v,
        const int32_t  * __restrict__ live_padded, const int capacity, const int hkv) {
    const int row_limit = min(capacity, *live_padded);
    const int row = blockIdx.x;
    if (row >= row_limit) {
        return;
    }
    const int head = blockIdx.y;
    const size_t base = (size_t(head) * capacity + row) * 128;
    const int tid = threadIdx.x;
    if (tid < 128) {
        const uint32_t rk = ref_k[base + tid];
        const uint32_t ak = act_k[base + tid];
        if (rk != ak) {
            printf("SJ compact fast_gather check: K head=%d row=%d pair=%d ref=%08x act=%08x\n", head, row, tid, rk, ak);
            __trap();
        }
        const uint32_t rv = ref_v[base + tid];
        const uint32_t av = act_v[base + tid];
        if (rv != av) {
            printf("SJ compact fast_gather check: V head=%d row=%d pair=%d ref=%08x act=%08x\n", head, row, tid, rv, av);
            __trap();
        }
    }
}

static constexpr int64_t FATTN_SJ_COMPACT_DIRECT_SEL_AUTO_MIN_POS = 229376; // 224K: bitset wins at 100K, direct-sel wins at 256K-1M

static bool sj_compact_env_is_off(const char * e) {
    if (!e || !*e) {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; e[i] && i + 1 < sizeof(lo); ++i) {
        char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (strcmp(lo, "off") == 0 || strcmp(lo, "false") == 0 || strcmp(lo, "no") == 0) {
        return true;
    }
    char * end = nullptr;
    const long val = strtol(e, &end, 10);
    return end != e && val == 0;
}

static int sj_kvarn_compact_direct_sel_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT_DIRECT_SEL");
        if (!e || !*e || strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0) {
            return -1; // auto: engage at deep context (>224K positions), where direct union beats bitset scan
        }
        if (sj_compact_env_is_off(e)) {
            return 0;
        }
        return strcmp(e, "2") == 0 ? 2 : 1;
    }();
    return m;
}

static bool sj_kvarn_compact_direct_sel_want(const int dsel_mode, const int64_t positions, const bool fast_only) {
    if (dsel_mode == -1) {
        return positions > FATTN_SJ_COMPACT_DIRECT_SEL_AUTO_MIN_POS;
    }
    return fast_only ? (dsel_mode == 1) : (dsel_mode > 0);
}

static int sj_kvarn_compact_fast_gather_mode(const bool q16_shape) {
    static const char * const env = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT_FAST_GATHER");
    static const bool legacy = ggml_defaults_legacy();
    static const char * const compact_env = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT");
    return sj_compact_q16_sub_switch(env, compact_env, q16_shape, legacy);
}

static bool sj_kvarn_compact_clock_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT_CLOCK");
        return !sj_compact_env_is_off(e);
    }();
    return enabled;
}

static bool sj_kvarn_compact_direct_sel_ensure_smem(const int device, const size_t needed, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return needed + 1024u <= 48u * 1024u;
    }
    static std::atomic<int> configured[GGML_CUDA_MAX_DEVICES];
    const int cur = configured[device].load(std::memory_order_acquire);
    if (needed <= (size_t) cur) {
        return true;
    }
    // Eagerly raise opt-in SMEM to target outside stream capture even on small shapes (e.g. T=1 warmup)
    // so subsequent larger verify shapes (T=2..5) during CUDA graph fast_recapture already see needed <= cur.
    if (cur == 0 || needed + 1024u > 48u * 1024u) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = stream != nullptr &&
                (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
        if (!capturing) {
            int max_optin = 0;
            if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess) {
                const size_t limit = max_optin > 1024 ? (size_t) (max_optin - 1024) : 0u;
                const size_t target = std::min<size_t>(
                    limit,
                    (size_t(2) * FATTN_SJ_COMPACT_DIRECT_SEL_MAX_ITEMS + 1024u) * sizeof(uint32_t));
                if (target > 0) {
                    ggml_cuda_set_device(device);
                    if (cudaFuncSetAttribute(fattn_sj_compact_direct_sel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) target) == cudaSuccess) {
                        configured[device].store((int) target, std::memory_order_release);
                        return needed <= target;
                    }
                }
            }
        }
    }
    return needed + 1024u <= 48u * 1024u;
}

static bool sj_kvarn_compact_direct_sel_rows_meta_ok(const ggml_tensor * dst, size_t & smem_bytes_out) {
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        return false;
    }
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[8];
    if (mask == nullptr || mask->type != GGML_TYPE_I32 || mask->op != GGML_OP_FILL || rows == nullptr) {
        return false;
    }
    const int64_t queries = dst->src[0]->ne[1];
    const int64_t positions = ggml_get_op_params_i32(dst, 6);
    if (queries < 1 || queries > 5 || positions <= 0 || positions > (1 << 20)) {
        return false;
    }
    if (rows->type != GGML_TYPE_I32 || rows->nb[0] != sizeof(int32_t) ||
            rows->ne[0] <= 0 || rows->ne[1] < queries || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            (rows->nb[1] % sizeof(int32_t)) != 0 || (rows->nb[1] / sizeof(int32_t)) > INT32_MAX ||
            ((uintptr_t) rows->data % sizeof(int32_t)) != 0) {
        return false;
    }
    const int64_t total_items = rows->ne[0] * queries;
    if (total_items > FATTN_SJ_COMPACT_DIRECT_SEL_MAX_ITEMS) {
        return false;
    }
    const size_t buf_elems = (size_t) GGML_PAD(total_items, 32);
    smem_bytes_out = (size_t(2) * buf_elems + 1024u) * sizeof(uint32_t);
    return true;
}

static bool sj_kvarn_compact_direct_sel_rows_ok(const int device, const ggml_tensor * dst, cudaStream_t stream) {
    size_t smem_bytes = 0;
    if (!sj_kvarn_compact_direct_sel_rows_meta_ok(dst, smem_bytes)) {
        return false;
    }
    return sj_kvarn_compact_direct_sel_ensure_smem(device, smem_bytes, stream);
}

static __device__ __forceinline__ half fattn_sj_compact_code(
        const char * payload, const int token, const int d, const bool is_v) {
    const uint32_t bit = ggml_sj_kvarn::code_bit(token, d, is_v, 256, 128, 4);
    const uint32_t word = __ldg((const uint32_t *) payload + bit/32);
    return __float2half_rn(float((word >> (bit%32)) & 15));
}

static __global__ void fattn_sj_compact_gather(
        const char * K, const char * V, const char * body, const int32_t * desc,
        const size_t k_row_stride, const size_t k_head_stride, const size_t v_row_stride, const size_t v_head_stride,
        const int32_t * indices, half2 * k_out, half2 * v_out, const int capacity, const bool clock_fast) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row_out = blockIdx.x*blockDim.y + threadIdx.y;
    // rows past the live union still get finite zeros: a stream-K block whose KV range starts beyond the device KV
    // bound runs its first tile anyway (the kernel's last iteration is unconditional), and 0*garbage could be NaN
    if (row_out >= capacity) {
        return;
    }
    const int p = indices[row_out];
    const int head = blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];
    const size_t out = (size_t(head)*capacity + row_out)*128;
    if (kv.G != 128 || kv.body_type != GGML_TYPE_F32) {
        if (threadIdx.x == 0) {
#ifdef GGML_CUDA_SJKVARN_DEBUG
            printf("SJ compact: expected scalar4/4 D256/G128 descriptor\n");
#endif
            __trap();
        }
        return;
    }
    if (p >= kv.S && p < kv.B) {
        const int group = (p - kv.S)/kv.G;
        const int token = (p - kv.S)%kv.G;
        if (kv.resident_map && kv.resident_map->ctl[3]) {
            const int record = kv.table ? kv.table[group] : group;
            if (clock_fast) {
                fattn_sj_compact_clock_row<false>(kv, record, token, threadIdx.x, k_out, v_out, out);
                return;
            }
            for (int pair = threadIdx.x; pair < 128; pair += warp_size) {
                k_out[out + pair] = fattn_sj_resident_pair<false>(kv, record, token, pair);
                v_out[out + pair] = fattn_sj_resident_pair<true>(kv, record, token, pair);
            }
            return;
        }
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        const half2 ktok = __half2half2(__ldg((const half *) (rec + kv.k_tok) + token));
        const half2 vs = __half2half2(__ldg((const half *) (rec + kv.v_scale) + token));
        const half2 vz = __half2half2(__ldg((const half *) (rec + kv.v_zero) + token));
        for (int pair = threadIdx.x; pair < 128; pair += warp_size) {
            const int d = 2*pair;
            const int kd = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
            const half2 ks = __ldg((const half2 *) (rec + kv.k_scale) + kd/2);
            const half2 kz = __ldg((const half2 *) (rec + kv.k_zero) + kd/2);
            const half2 kcode = __halves2half2(fattn_sj_compact_code(rec, token, d, false), fattn_sj_compact_code(rec, token, d + 1, false));
            k_out[out + pair] = __hmul2(__hfma2(kcode, ks, kz), ktok);
            const half2 vcode = __halves2half2(fattn_sj_compact_code(rec + kv.v_payload, token, d, true), fattn_sj_compact_code(rec + kv.v_payload, token, d + 1, true));
            const half2 vch = __halves2half2(
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d, 256, 128, 4)),
                __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)));
            v_out[out + pair] = __hmul2(__hfma2(vcode, vs, vz), vch);
        }
    } else {
        const int row = p < kv.S ? p : kv.S + (p - kv.S)%kv.cap;
        const bool sink = p >= 0 && p < kv.S && kv.sink_type == GGML_TYPE_F16;
        const char * kh = K + size_t(head)*k_head_stride;
        const char * vh = V + size_t(head)*v_head_stride;
        const char * kr = p < 0 ? nullptr : sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + size_t(row)*k_row_stride;
        const char * vr = p < 0 ? nullptr : sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true) : vh + size_t(row)*v_row_stride;
        for (int pair = threadIdx.x; pair < 128; pair += warp_size) {
            k_out[out + pair] = p < 0 ? make_half2(0.0f, 0.0f) : fattn_sj_kvarn_ring_pair_warp(kr, pair, sink ? GGML_TYPE_F16 : kv.type_k, tq6_mag);
            v_out[out + pair] = p < 0 ? make_half2(0.0f, 0.0f) : fattn_sj_kvarn_ring_pair_warp(vr, pair, sink ? GGML_TYPE_F16 : kv.type_v, tq6_mag);
        }
    }
}

static __global__ void fattn_sj_compact_compare(const float * ref, const float * actual, const int n) {
    __shared__ float difference[256], reference[256], maximum[256];
    __shared__ int words[256], invalid[256];
    const int tid = threadIdx.x;
    float diff = 0.0f, norm = 0.0f, error = 0.0f;
    int mismatches = 0, nonfinite = 0;
    for (int i = tid; i < n; i += 256) {
        const float a = ref[i], b = actual[i];
        const float delta = a - b;
        diff += delta*delta;
        norm += a*a;
        error = fmaxf(error, fabsf(delta));
        mismatches += __float_as_uint(a) != __float_as_uint(b);
        nonfinite |= !isfinite(a) || !isfinite(b);
    }
    difference[tid] = diff;
    reference[tid] = norm;
    maximum[tid] = error;
    words[tid] = mismatches;
    invalid[tid] = nonfinite;
    __syncthreads();
    for (int step = 128; step > 0; step /= 2) {
        if (tid < step) {
            difference[tid] += difference[tid + step];
            reference[tid] += reference[tid + step];
            maximum[tid] = fmaxf(maximum[tid], maximum[tid + step]);
            words[tid] += words[tid + step];
            invalid[tid] |= invalid[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float relative_l2_squared = difference[0]/fmaxf(reference[0], 1e-30f);
        printf("SJ compact check: relative_l2_squared=%g maxabs=%g changed_words=%d/%d nonfinite=%d\n", relative_l2_squared, maximum[0], words[0], n, invalid[0]);
        if (invalid[0] || !isfinite(relative_l2_squared) || relative_l2_squared > 1e-4f) {
            __trap();
        }
    }
}

static __global__ void fattn_sj_compact_gather_check(
        const char * body, const int32_t * desc, const size_t k_head_stride, const size_t v_head_stride,
        const int32_t * indices, const half2 * k, const half2 * v, const int capacity) {
    const int row = blockIdx.x;
    const int p = indices[row];
    const int head = blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, k_head_stride, v_head_stride);
    if (p < kv.S || p >= kv.B) {
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    const int token = (p - kv.S)%128;
    const int first = token/16*16;
    const char * rec = fattn_sj_kvarn_rec(kv, (p - kv.S)/128);
    extern __shared__ half2 tile[];
    for (int is_v = 0; is_v < 2; ++is_v) {
        if (is_v) {
            flash_attn_ext_sj_kvarn_load_tile<128, false, 16, 128, 128, false, true>(rec, first, kv, tile, 16);
        } else {
            flash_attn_ext_sj_kvarn_load_tile<128, false, 16, 128, 128, false, false>(rec, first, kv, tile, 16);
        }
        __syncthreads();
        const uint32_t expected = ((const uint32_t *) tile)[(token - first)*128 + tid];
        const uint32_t actual = ((const uint32_t *) (is_v ? v : k))[(size_t(head)*capacity + row)*128 + tid];
        if (expected != actual) {
            printf("SJ compact gather: row=%d head=%d V=%d pair=%d differs %08x vs %08x\n", row, head, is_v, tid, expected, actual);
            __trap();
        }
        __syncthreads();
    }
}

static int64_t sj_compact_parse_env_i64(const char * name, int64_t def, int64_t lo, int64_t hi) {
    const char * value = getenv(name);
    if (!value || !*value) {
        return def;
    }
    errno = 0;
    char * end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || *end != '\0') {
        return def;
    }
    if (errno == ERANGE) {
        return parsed == LLONG_MIN ? lo : hi;
    }
    return std::clamp<int64_t>(parsed, lo, hi);
}

static bool sj_kvarn_compact_group_ok(
        const int device, const ggml_tensor * dst, cudaStream_t stream, bool allow_device_read) {
    const ggml_tensor * body = dst->src[5];
    const int32_t body_g = ggml_get_op_params_i32(body, 1);
    if (body_g != 0) {
        return body_g == 128;
    }
    const ggml_tensor * desc = dst->src[6];
    if (desc != nullptr && desc->data != nullptr && ggml_nelements(desc) > GGML_SJKVARN_DESC_G) {
        if (desc->buffer != nullptr && ggml_backend_buffer_is_host(desc->buffer)) {
            return ((const int32_t *) desc->data)[GGML_SJKVARN_DESC_G] == 128;
        }
        if (allow_device_read) {
            ggml_cuda_set_device(device);
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                int32_t desc_g = 0;
                if (cudaMemcpyAsync(&desc_g, (const int32_t *) desc->data + GGML_SJKVARN_DESC_G,
                        sizeof(desc_g), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                        cudaStreamSynchronize(stream) == cudaSuccess) {
                    return desc_g == 128;
                }
                return false;
            }
        }
    }
    const size_t rec_128 = ggml_sj_kvarn::make_layout(256, 128, 4, 4).bytes * (size_t) dst->src[1]->ne[2];
    return rec_128 > 0 && (ggml_nbytes(body) % rec_128) == 0;
}

static bool sj_kvarn_compact_eligible(
        const int device, const ggml_tensor * dst, const bool packed_mask, const bool allow_rot,
        cudaStream_t stream, bool allow_device_read,
        int & mode_out, int & capacity_out, bool & q4_heads16_out) {
    static const int mode = [] {
        // Default on (VATTN2 READY 2026-10-22: KL inside same-setup yardsticks, +15% writing); 0 = off, 2 = in-op check.
        const char * value = getenv("GGML_SJKVARN_COMPACT");
        return !value || !*value ? 1 : strcmp(value, "1") == 0 ? 1 : strcmp(value, "2") == 0 ? 2 : 0;
    }();
    // GGML_SJKVARN_COMPACT_MAX_BOUND: largest per-row n_kv_max bound taken (default 4096; the opt-in LSA probe on
    // SJ-KVaRN sets it, its kept set is ~10-20K cells); larger bounds keep the dense SJ-KVaRN kernels
    static const int64_t max_bound = sj_compact_parse_env_i64("GGML_SJKVARN_COMPACT_MAX_BOUND", 4096, 1, 1 << 18);
    // GGML_SJKVARN_COMPACT_HEADS4=1: also take 4 KV heads (Swift / Qwen3.8-27B). Set only by the opt-in LSA probe
    // (LLAMA_LSA_SJ_COMPACT=1); unset = the shipped 2-KV-head behaviour, so default runs never compact a 4-head cache
    static const bool heads4 = [] {
        const char * value = getenv("GGML_SJKVARN_COMPACT_HEADS4");
        return value && strcmp(value, "1") == 0;
    }();
    // [Q4_SJKVARN_COMPACT] 16 query heads / 2 KV heads (gqa=8): on by shape, see sjkvarn-compact-rule.h
    static const char * const q4_compact_env = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT");
    static const bool legacy = ggml_defaults_legacy();
    const bool q4_heads16 = sj_compact_q16_switch(q4_compact_env, true, legacy) != 0;
    // [Q4_SJKVARN_COMPACT_MAX_Q] Maximum query rows (1..8, default 8) routed through compact for 16-head GQA-8 models.
    // Reuses the existing <256, 256, 8, 8> tile instance at 5..8 rows so deep speculative verifies avoid the dense cliff.
    static const int64_t q4_max_q = sj_compact_parse_env_i64("GGML_CUDA_Q4_SJKVARN_COMPACT_MAX_Q", 8, 1, 8);
    static const char * const q4_packed_env = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT_PACKED");
    const int direct_sel_mode = sj_kvarn_compact_direct_sel_mode();
    mode_out = mode;
    q4_heads16_out = q4_heads16;
    const bool q16_shape = sj_compact_q16_shape(dst->src[0]->ne[2], dst->src[1]->ne[2]);
    // unset, the packed mask path follows the shape too; other head counts keep it off unless the variable asks
    const bool q4_packed = sj_compact_q16_sub_switch(q4_packed_env, q4_compact_env, q16_shape, legacy) != 0;
    if (mode == 0) {
        return false;
    }
    if (packed_mask) {
        if (mode != 1) {
            return false;
        }
        size_t dsel_smem = 0;
        const int64_t pos_check = ggml_get_op_params_i32(dst, 6);
        const bool dsel_eligible = sj_kvarn_compact_direct_sel_want(direct_sel_mode, pos_check, /*fast_only=*/false) &&
                sj_kvarn_compact_direct_sel_rows_meta_ok(dst, dsel_smem);
        if (!q4_packed && !dsel_eligible) {
            return false;
        }
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * body_root = dst->src[5];
    while (body_root && body_root->view_src) {
        body_root = body_root->view_src;
    }
    const ggml_backend_buffer_type_t body_buft = (body_root && body_root->buffer) ?
            ggml_backend_buffer_get_type(body_root->buffer) : nullptr;
    const bool is_clock_pages = dst->src[5] != nullptr &&
            (ggml_cuda_qsa_clock_is_buft(body_buft) || ggml_cuda_kv_tier_buft_is_tiered(body_buft)) &&
            ((reinterpret_cast<uintptr_t>(ggml_cuda_qsa_clock_body(dst->src[5])) & 3u) == 3u);
    const int64_t bound = ggml_get_op_params_i32(dst, 4);
    const int64_t positions = ggml_get_op_params_i32(dst, 6);
    const int cc = ggml_cuda_info().devices[device].cc;
    float max_bias;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(max_bias));
    const bool is_q4_gqa8 = q4_heads16 && q16_shape;
    const bool heads_ok = (Q->ne[2] == 24 && (K->ne[2] == 2 || (heads4 && K->ne[2] == 4))) || is_q4_gqa8;
    const int64_t max_q = is_q4_gqa8 ? q4_max_q : 5;
    // rot_unfused (fattn.cu:5406) always strips SJ_KVARN_ROT before dispatch for 4-cell QSA CLOCK (direct_supported
    // and verify/v16/w8/wide all decline resident_is_buft); allow_rot permits pre-rot packed_native/skip checks.
    const bool rot_ok = !ggml_cuda_fattn_sj_kvarn_rot(dst) ||
            (allow_rot && (!packed_mask || (is_clock_pages && sj_kvarn_compact_clock_enabled())));
    if ((cc != 800 && cc != 860) || !ampere_mma_available(cc) || max_bias != 0.0f || dst->src[5] == nullptr || dst->src[6] == nullptr ||
            ggml_flash_attn_ext_get_lse(dst) != nullptr ||
            ggml_flash_attn_ext_get_lsa_block(dst) != 0 || ggml_flash_attn_ext_get_lsa_vk(dst) ||
            ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0 ||
            ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) || ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32 ||
            !rot_ok || Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->nb[0] != sizeof(float) ||
            Q->ne[1] < 1 || Q->ne[1] > max_q || !heads_ok || Q->ne[3] != 1 ||
            Q->view_offs % 8 != 0 || (Q->data != nullptr && ((uintptr_t) Q->data % 8) != 0) ||
            Q->nb[1] % 16 != 0 || Q->nb[2] % 8 != 0 ||
            K->ne[0] != 256 || V->ne[0] != 256 || V->ne[2] != K->ne[2] || K->ne[3] != 1 || V->ne[3] != 1 ||
            (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) || V->type != K->type ||
            dst->type != GGML_TYPE_F32 || dst->ne[0] != 256 || !ggml_is_contiguous(dst) ||
            dst->view_offs % 8 != 0 || (dst->data != nullptr && ((uintptr_t) dst->data % 8) != 0) ||
            mask == nullptr || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            bound <= 0 || bound > max_bound || positions <= 0 || positions > (1 << 20) || positions%256 != 0 ||
            !sj_kvarn_compact_group_ok(device, dst, stream, allow_device_read)) {
        return false;
    }
    if (packed_mask) {
        // Non-CLOCK resident bodies and LSA strips/pages expect F16 visibility; packed compact allows regular VRAM and 4-cell QSA CLOCK.
        if (is_clock_pages) {
            const ggml_tensor * ids = dst->src[7];
            const bool ids_ok = ids != nullptr &&
                    ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
                    ids->ne[0] > 0 && ids->ne[1] >= Q->ne[1] && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                    (ids->nb[1] % sizeof(int32_t)) == 0 &&
                    ((uintptr_t) ids->data % sizeof(int32_t)) == 0 &&
                    (dst->src[8] == nullptr || ids == dst->src[8]);
            if (!sj_kvarn_compact_clock_enabled() || !ids_ok) {
                return false;
            }
        } else if (body_buft && (ggml_cuda_qsa_resident_is_buft(body_buft) || ggml_cuda_qsa_clock_is_buft(body_buft))) {
            return false;
        }
        if (mask->type != GGML_TYPE_I32 || mask->nb[0] != sizeof(uint32_t) ||
                mask->ne[0] * 32 < positions || (mask->nb[1] % sizeof(uint32_t)) != 0 ||
                (mask->nb[1] / sizeof(uint32_t)) > INT32_MAX ||
                ((uintptr_t) mask->data % sizeof(uint32_t)) != 0) {
            return false;
        }
    } else {
        // Mirror resident/CLOCK guards on the F16-mask branch as well.
        if (is_clock_pages) {
            const ggml_tensor * ids = dst->src[7];
            const bool ids_ok = ids != nullptr &&
                    ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
                    ids->ne[0] > 0 && ids->ne[1] >= Q->ne[1] && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                    (ids->nb[1] % sizeof(int32_t)) == 0 &&
                    ((uintptr_t) ids->data % sizeof(int32_t)) == 0;
            if (!sj_kvarn_compact_clock_enabled() || !ids_ok) {
                return false;
            }
        } else if (body_buft && (ggml_cuda_qsa_resident_is_buft(body_buft) || ggml_cuda_qsa_clock_is_buft(body_buft))) {
            return false;
        }
        if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) ||
                mask->ne[0] < positions || mask->nb[1]%16 != 0 || mask->nb[1]/sizeof(half) > INT32_MAX) {
            return false;
        }
    }
    const int capacity = int(GGML_PAD(std::min(positions, bound*Q->ne[1]), 256));
    const int64_t cap_limit = (is_q4_gqa8 && Q->ne[1] > 5) ? ((positions * 5) / 8) : (positions / 2);
    if (capacity >= cap_limit) {
        return false;
    }
    capacity_out = capacity;
    return true;
}

} // namespace
#endif

bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_packed_ok(
        int device, const ggml_tensor * dst, cudaStream_t stream, bool allow_device_read) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst, stream, allow_device_read);
    return false;
#else
    int mode = 0, capacity = 0;
    bool q4_heads16 = false;
    return sj_kvarn_compact_eligible(device, dst, /*packed_mask=*/true, /*allow_rot=*/true, stream, allow_device_read, mode, capacity, q4_heads16);
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_would_run(
        int device, const ggml_tensor * dst, cudaStream_t stream, bool allow_device_read) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst, stream, allow_device_read);
    return false;
#else
    if (ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(dst)) {
        return true;
    }
    const ggml_tensor * mask = dst->src[3];
    const bool packed_mask = mask != nullptr && mask->type == GGML_TYPE_I32;
    int mode = 0, capacity = 0;
    bool q4_heads16 = false;
    return sj_kvarn_compact_eligible(device, dst, packed_mask, /*allow_rot=*/true, stream, allow_device_read, mode, capacity, q4_heads16);
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#else
    // Only skip rows_to_mask_bits in fast mode (=1, or auto at >224K positions); mode=2 needs the bitmask populated for parity verification.
    const int dsel_mode = sj_kvarn_compact_direct_sel_mode();
    const int64_t positions = ggml_get_op_params_i32(dst, 6);
    if (!sj_kvarn_compact_direct_sel_want(dsel_mode, positions, /*fast_only=*/true)) {
        return false;
    }
    if (ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(dst)) {
        return false;
    }
    int mode = 0, capacity = 0;
    bool q4_heads16 = false;
    if (!sj_kvarn_compact_eligible(ctx.device, dst, /*packed_mask=*/true, /*allow_rot=*/true, ctx.stream(), /*allow_device_read=*/true, mode, capacity, q4_heads16)) {
        return false;
    }
    return sj_kvarn_compact_direct_sel_rows_ok(ctx.device, dst, ctx.stream());
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*run_reference)(ggml_backend_cuda_context &, ggml_tensor *)) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst, run_reference);
    return false;
#else
    if (ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(dst)) {
        ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run(ctx, dst);
        return true;
    }
    const ggml_tensor * mask = dst->src[3];
    const bool packed_mask = mask != nullptr && mask->type == GGML_TYPE_I32;
    int mode = 0, capacity = 0;
    bool q4_heads16 = false;
    if (!sj_kvarn_compact_eligible(ctx.device, dst, packed_mask, /*allow_rot=*/false, ctx.stream(), /*allow_device_read=*/true, mode, capacity, q4_heads16)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int64_t bound = ggml_get_op_params_i32(dst, 4);
    const int64_t positions = ggml_get_op_params_i32(dst, 6);
    const int direct_sel_mode  = sj_kvarn_compact_direct_sel_mode();
    const bool q16_shape = sj_compact_q16_shape(Q->ne[2], K->ne[2]);
    const int fast_gather_mode = sj_kvarn_compact_fast_gather_mode(q16_shape);
    const bool use_direct_sel  = packed_mask &&
            sj_kvarn_compact_direct_sel_want(direct_sel_mode, positions, /*fast_only=*/false) &&
            sj_kvarn_compact_direct_sel_rows_ok(ctx.device, dst, ctx.stream());
    if (use_direct_sel) {
        static std::atomic<bool> logged_dsel{false};
        if (!logged_dsel.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT_DIRECT_SEL] engaged (mode=%d, n_q=%lld, hq=%lld, hkv=%lld, pos=%lld, n_sel=%lld, cap=%d)\n",
                direct_sel_mode, (long long) Q->ne[1], (long long) Q->ne[2], (long long) K->ne[2],
                (long long) positions, (long long) dst->src[8]->ne[0], capacity);
        }
    } else if (packed_mask) {
        static std::atomic<bool> logged_packed{false};
        if (!logged_packed.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT_PACKED] engaged (n_q=%lld, hq=%lld, hkv=%lld, pos=%lld, bound=%lld, cap=%d)\n",
                (long long) Q->ne[1], (long long) Q->ne[2], (long long) K->ne[2],
                (long long) positions, (long long) bound, capacity);
        }
    } else if (q4_heads16 && Q->ne[2] == 16) {
        static std::atomic<bool> logged_q4{false};
        if (!logged_q4.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT] engaged (n_q=%lld, hq=%lld, hkv=%lld, pos=%lld, bound=%lld, cap=%d)\n",
                (long long) Q->ne[1], (long long) Q->ne[2], (long long) K->ne[2],
                (long long) positions, (long long) bound, capacity);
        }
    }
    if (fast_gather_mode > 0) {
        static std::atomic<bool> logged_fg{false};
        if (!logged_fg.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT_FAST_GATHER] engaged (mode=%d, n_q=%lld, hkv=%lld, cap=%d)\n",
                fast_gather_mode, (long long) Q->ne[1], (long long) K->ne[2], capacity);
        }
    }
    const int queries = int(Q->ne[1]);
    const int hkv = int(K->ne[2]); // 2 (main model of the QSA lane) or 4 (Swift / Qwen3.8-27B)
    const size_t elements = size_t(capacity)*256*hkv;
    ggml_cuda_pool_alloc<int32_t> indices(ctx.pool(), capacity);
    ggml_cuda_pool_alloc<half> compact_mask(ctx.pool(), size_t(capacity)*queries);
    ggml_cuda_pool_alloc<half> kv(ctx.pool(), 2*elements);
    ggml_cuda_pool_alloc<float> reference(ctx.pool());
    if (mode == 2) {
        reference.alloc(ggml_nelements(dst));
        run_reference(ctx, dst);
        CUDA_CHECK(cudaMemcpyAsync(reference.ptr, dst->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    ggml_cuda_pool_alloc<int32_t> live_count(ctx.pool(), 2);
    if (use_direct_sel) {
        const ggml_tensor * rows = dst->src[8];
        const int n_sel = int(rows->ne[0]);
        const int64_t s_row = int64_t(rows->nb[1] / sizeof(int32_t));
        const int buf_elems = int(GGML_PAD(int64_t(n_sel) * queries, 32));
        const size_t smem_bytes = (size_t(2) * buf_elems + 1024u) * sizeof(uint32_t);
        fattn_sj_compact_direct_sel<<<1, 256, smem_bytes, ctx.stream()>>>(
            (const int32_t *) rows->data, s_row, n_sel, queries, int(positions), capacity, buf_elems,
            indices.ptr, live_count.ptr, compact_mask.ptr);
        CUDA_CHECK(cudaGetLastError());
        if (direct_sel_mode == 2) {
            const int n_chunks = int((positions + FATTN_SJ_COMPACT_CHUNK - 1) / FATTN_SJ_COMPACT_CHUNK);
            ggml_cuda_pool_alloc<int32_t> chunk_counts(ctx.pool(), n_chunks);
            ggml_cuda_pool_alloc<int32_t> ref_live(ctx.pool(), 2);
            ggml_cuda_pool_alloc<int32_t> ref_idx(ctx.pool(), capacity);
            ggml_cuda_pool_alloc<half>    ref_mask(ctx.pool(), size_t(capacity) * queries);
            const uint32_t * m_u32 = (const uint32_t *) mask->data;
            const int pitch_u32 = int(mask->nb[1] / sizeof(uint32_t));
            const int n_words = int(positions >> 5);
            fattn_sj_compact_count_packed<<<n_chunks, 64, 0, ctx.stream()>>>(
                m_u32, pitch_u32, queries, n_words, chunk_counts.ptr);
            CUDA_CHECK(cudaGetLastError());
            fattn_sj_compact_indices_packed<<<n_chunks, 256, 0, ctx.stream()>>>(
                m_u32, pitch_u32, queries, n_words,
                chunk_counts.ptr, n_chunks, ref_idx.ptr, ref_live.ptr, capacity);
            CUDA_CHECK(cudaGetLastError());
            fattn_sj_compact_mask_packed<<<(capacity * queries + 255) / 256, 256, 0, ctx.stream()>>>(
                m_u32, pitch_u32, ref_idx.ptr, ref_mask.ptr, capacity, queries);
            CUDA_CHECK(cudaGetLastError());
            fattn_sj_compact_direct_sel_check<<<(capacity * queries + 255) / 256, 256, 0, ctx.stream()>>>(
                ref_live.ptr, live_count.ptr, ref_idx.ptr, indices.ptr, ref_mask.ptr, compact_mask.ptr,
                capacity, queries);
            CUDA_CHECK(cudaGetLastError());
        }
    } else if (packed_mask) {
        const int n_chunks = int((positions + FATTN_SJ_COMPACT_CHUNK - 1)/FATTN_SJ_COMPACT_CHUNK);
        ggml_cuda_pool_alloc<int32_t> chunk_counts(ctx.pool(), n_chunks);
        const uint32_t * m_u32 = (const uint32_t *) mask->data;
        const int pitch_u32 = int(mask->nb[1] / sizeof(uint32_t));
        const int n_words = int(positions >> 5);
        fattn_sj_compact_count_packed<<<n_chunks, 64, 0, ctx.stream()>>>(
            m_u32, pitch_u32, queries, n_words, chunk_counts.ptr);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_indices_packed<<<n_chunks, 256, 0, ctx.stream()>>>(
            m_u32, pitch_u32, queries, n_words,
            chunk_counts.ptr, n_chunks, indices.ptr, live_count.ptr, capacity);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_mask_packed<<<(capacity*queries + 255)/256, 256, 0, ctx.stream()>>>(
            m_u32, pitch_u32, indices.ptr, compact_mask.ptr, capacity, queries);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int n_chunks = int((positions + FATTN_SJ_COMPACT_CHUNK - 1)/FATTN_SJ_COMPACT_CHUNK);
        ggml_cuda_pool_alloc<int32_t> chunk_counts(ctx.pool(), n_chunks);
        fattn_sj_compact_count<<<n_chunks, 256, 0, ctx.stream()>>>(
            (const half *) mask->data, int(mask->nb[1]/sizeof(half)), queries, int(positions), chunk_counts.ptr);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_indices<<<n_chunks, 256, 0, ctx.stream()>>>(
            (const half *) mask->data, int(mask->nb[1]/sizeof(half)), queries, int(positions),
            chunk_counts.ptr, n_chunks, indices.ptr, live_count.ptr, capacity);
        CUDA_CHECK(cudaGetLastError());
        fattn_sj_compact_mask<<<(capacity*queries + 255)/256, 256, 0, ctx.stream()>>>(
            (const half *) mask->data, int(mask->nb[1]/sizeof(half)), indices.ptr, compact_mask.ptr, capacity, queries);
        CUDA_CHECK(cudaGetLastError());
    }
    const char * body_ptr = ggml_cuda_qsa_resident_body(dst->src[5]);
    const uintptr_t body_tag = reinterpret_cast<uintptr_t>(body_ptr) & 3u;
    const bool is_clock_body = body_tag == 3u;
    const bool clock_fast_on = sj_kvarn_compact_clock_enabled();
    // Verify 8-byte alignment of sealed record metadata (layout::bytes=35072, k_scale=32768, k_zero=33280, v_ch=34048)
    // before issuing 64-bit uint2 loads in fattn_sj_compact_gather_fast.
    const auto sj_lay = ggml_sj_kvarn::make_layout(256, 128, 4, 4);
    const bool fast_gather_aligned =
            ((body_tag == 0u && ((uintptr_t) body_ptr & 7u) == 0u) ||
             (is_clock_body && clock_fast_on && dst->src[7] != nullptr)) &&
            (sj_lay.bytes % 8u) == 0 && (sj_lay.k_scale % 8u) == 0 &&
            (sj_lay.k_zero % 8u) == 0 && (sj_lay.v_ch % 4u) == 0;
    if (is_clock_body && clock_fast_on && dst->src[7] != nullptr) {
        static std::atomic<bool> logged_clock{false};
        if (!logged_clock.exchange(true)) {
            GGML_LOG_INFO("[Q4_SJKVARN_COMPACT_CLOCK] engaged (fast_gather=%d, packed=%d, direct_sel=%d, hkv=%d, cap=%d)\n",
                fast_gather_aligned ? fast_gather_mode : 0, packed_mask ? 1 : 0, use_direct_sel ? 1 : 0, hkv, capacity);
        }
    }
    if (fast_gather_mode > 0 && fast_gather_aligned) {
        static const char * const coal_env = getenv("GGML_CUDA_Q4_SJKVARN_GATHER_COAL");
        static const bool coal_legacy = ggml_defaults_legacy();
        static const char * const compact_env = getenv("GGML_CUDA_Q4_SJKVARN_COMPACT");
        const int coal_mode = sj_compact_q16_coal_switch(coal_env, compact_env, q16_shape, coal_legacy);
        const bool use_coal = coal_mode > 0 && (((uintptr_t) kv.ptr & 15u) == 0u);
        if (use_coal) {
            fattn_sj_compact_gather_fast<true><<<dim3((capacity + 3)/4, hkv), dim3(32, 4), 0, ctx.stream()>>>(
                (const char *) K->data, (const char *) V->data, body_ptr, (const int32_t *) dst->src[6]->data,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], indices.ptr, live_count.ptr + 1,
                (half2 *) kv.ptr, (half2 *) (kv.ptr + elements), capacity);
            static std::atomic<bool> logged_coal{false};
            if (!logged_coal.exchange(true)) {
                GGML_LOG_WARN("[Q4_SJKVARN_GATHER_COAL] engaged (mode=%d, hkv=%d, cap=%d)\n", coal_mode, hkv, capacity);
            }
        } else {
            fattn_sj_compact_gather_fast<false><<<dim3((capacity + 3)/4, hkv), dim3(32, 4), 0, ctx.stream()>>>(
                (const char *) K->data, (const char *) V->data, body_ptr, (const int32_t *) dst->src[6]->data,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], indices.ptr, live_count.ptr + 1,
                (half2 *) kv.ptr, (half2 *) (kv.ptr + elements), capacity);
        }
        CUDA_CHECK(cudaGetLastError());
        if (fast_gather_mode == 2 || coal_mode == 2) {
            ggml_cuda_pool_alloc<half> ref_kv(ctx.pool(), 2 * elements);
            fattn_sj_compact_gather<<<dim3((capacity + 3)/4, hkv), dim3(32, 4), 0, ctx.stream()>>>(
                (const char *) K->data, (const char *) V->data, body_ptr, (const int32_t *) dst->src[6]->data,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], indices.ptr, (half2 *) ref_kv.ptr, (half2 *) (ref_kv.ptr + elements), capacity, false);
            CUDA_CHECK(cudaGetLastError());
            fattn_sj_compact_gather_fast_check<<<dim3(capacity, hkv), 128, 0, ctx.stream()>>>(
                (const uint32_t *) ref_kv.ptr, (const uint32_t *) (ref_kv.ptr + elements),
                (const uint32_t *) kv.ptr, (const uint32_t *) (kv.ptr + elements),
                live_count.ptr + 1, capacity, hkv);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        fattn_sj_compact_gather<<<dim3((capacity + 3)/4, hkv), dim3(32, 4), 0, ctx.stream()>>>(
            (const char *) K->data, (const char *) V->data, body_ptr, (const int32_t *) dst->src[6]->data,
            K->nb[1], K->nb[2], V->nb[1], V->nb[2], indices.ptr, (half2 *) kv.ptr, (half2 *) (kv.ptr + elements), capacity,
            is_clock_body && clock_fast_on);
        CUDA_CHECK(cudaGetLastError());
    }
    if (mode == 2) {
        fattn_sj_compact_gather_check<<<dim3(capacity, hkv), dim3(32, 4), 16*128*sizeof(half2), ctx.stream()>>>(
            ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data, K->nb[2], V->nb[2],
            indices.ptr, (const half2 *) kv.ptr, (const half2 *) (kv.ptr + elements), capacity);
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_tensor k = *K, v = *V, m = *mask, out = *dst;
    for (ggml_tensor * t : {&k, &v}) {
        t->type = GGML_TYPE_F16;
        t->ne[1] = capacity;
        t->nb[0] = sizeof(half);
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            t->nb[d] = t->nb[d - 1]*t->ne[d - 1];
        }
        t->view_src = nullptr;
        t->view_offs = 0;
        t->buffer = nullptr;
    }
    k.data = kv.ptr;
    v.data = kv.ptr + elements;
    m.type = GGML_TYPE_F16;
    m.data = compact_mask.ptr;
    m.ne[0] = capacity;
    m.ne[1] = queries;
    m.nb[0] = sizeof(half);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        m.nb[d] = m.nb[d - 1]*m.ne[d - 1];
    }
    m.view_src = nullptr;
    m.view_offs = 0;
    m.buffer = nullptr;
    out.src[1] = &k;
    out.src[2] = &v;
    out.src[3] = &m;
    out.src[5] = nullptr;
    out.src[6] = nullptr;
    out.src[8] = nullptr;
    for (int i : {4, 5, 6, 7}) {
        ggml_set_op_params_i32(&out, i, 0);
    }
    GGML_ASSERT(ggml_flash_attn_ext_get_lse(dst) == nullptr && "SJ-KVaRN compact gather writes no LSE output");
    // one query tile and one sequence: the kernel stops at live_count[1] instead of walking the whole capacity
    ggml_cuda_fattn_kv_max_override = live_count.ptr + 1;
    if (queries == 1) {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 1, 8>(ctx, &out, false);
    } else if (queries <= 4) { // 2-4 verify rows share one 4-row query tile
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 4, 8>(ctx, &out, false);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 8, 8>(ctx, &out, false);
    }
    ggml_cuda_fattn_kv_max_override = nullptr;
    if (mode == 2) {
        fattn_sj_compact_compare<<<1, 256, 0, ctx.stream()>>>(reference.ptr, (const float *) dst->data, int(ggml_nelements(dst)));
        CUDA_CHECK(cudaGetLastError());
    }
    ++ctx.fusion_stats.sj_compact;
    return true;
#endif
}
