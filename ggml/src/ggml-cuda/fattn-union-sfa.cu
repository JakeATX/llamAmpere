#include "fattn-union-sfa.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "topk-hist-direct.cuh"
#include "ggml-fa-mask.h"
#include "ggml-inkrel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace ggml_cuda_mma;

bool ggml_cuda_union_sfa_enabled() {
    static const bool enabled = ggml_cuda_union_sfa_flag_enabled(std::getenv("GGML_CUDA_UNION_SFA"));
    return enabled;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

// Opt-in host-mapped device-updated telemetry (GGML_CUDA_UNION_SFA_STATS=1, default OFF).
// Gated so normal runs incur zero PCIe atomicAdd round trips on the critical path; the one-shot
// engagement log does not require these counters.
static bool union_sfa_stats_enabled() {
    static const bool enabled = ggml_cuda_union_sfa_flag_enabled(std::getenv("GGML_CUDA_UNION_SFA_STATS"));
    return enabled;
}

struct union_sfa_stats_t {
    unsigned long long calls;
    unsigned long long union_entries;
    unsigned long long sum_row_entries;
};

struct union_sfa_stats_holder {
    union_sfa_stats_t * host_ptr = nullptr;
    union_sfa_stats_t * dev_ptr  = nullptr;

    union_sfa_stats_holder() {
        union_sfa_stats_t * hp = nullptr;
        const cudaError_t err = cudaHostAlloc(&hp, sizeof(union_sfa_stats_t), cudaHostAllocPortable | cudaHostAllocMapped);
        if (err == cudaSuccess && hp != nullptr) {
            std::memset(hp, 0, sizeof(union_sfa_stats_t));
            union_sfa_stats_t * dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                host_ptr = hp;
                dev_ptr  = dp;
            } else {
                cudaFreeHost(hp);
            }
        } else {
            // Clear sticky error if host-mapped alloc is unsupported.
            (void) cudaGetLastError();
        }
    }

    ~union_sfa_stats_holder() {
        if (host_ptr != nullptr) {
            (void) cudaFreeHost(host_ptr);
        }
    }
};

static union_sfa_stats_holder & union_sfa_stats() {
    static union_sfa_stats_holder holder;
    return holder;
}

// ============================================================================
// Device helper: 512-thread exclusive block scan & in-SMEM uint32 bitonic sort
// ============================================================================

template <int BLOCK_THREADS>
static __device__ __forceinline__ int union_sfa_scan_excl(int val, int32_t * s_warp, int * out_total) {
    static_assert(BLOCK_THREADS % 32 == 0 && BLOCK_THREADS <= 1024, "bad block size");
    constexpr int NWARPS = BLOCK_THREADS / 32;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) {
            x += y;
        }
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();

    int warp_off = 0;
    int total    = 0;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        const int cw = s_warp[w];
        if (w < warp) {
            warp_off += cw;
        }
        total += cw;
    }
    __syncthreads();

    if (out_total != nullptr) {
        *out_total = total;
    }
    return warp_off + x - val;
}

static __device__ __forceinline__ void union_sfa_bitonic_sort_u32(
        uint32_t * s_buf, const int n_sort, const int tid, const int nthreads) {
    for (int k = 2; k <= n_sort; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_sort; i += nthreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = s_buf[i];
                    const uint32_t b = s_buf[ixj];
                    const bool ascending = (i & k) == 0;
                    if ((a > b) == ascending) {
                        s_buf[i]   = b;
                        s_buf[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 1A: Build sorted union block list directly from (top_k, orig_mask)
// Used when TOPK_HIST_DIRECT=1 planned this FA node (avoids O(n_kv) mask scan).
// One 512-thread CTA per stream; all sorting & bitmask ORing runs in 32 KiB SMEM.
// ============================================================================

static __global__ void __launch_bounds__(512) k_union_sfa_build_from_topk(
        const half    * __restrict__ orig_mask,
        const int32_t * __restrict__ top_k,
        uint32_t      * __restrict__ out_entries,
        int32_t       * __restrict__ out_counts,
        int32_t       * __restrict__ out_row_sums,
        union_sfa_stats_t *          stats,
        const int                    n_kv,
        const int                    n_rows,
        const int                    n_top,
        const int                    max_union,
        const int                    m1,
        const int                    m3,
        const int                    k3,
        const int64_t                sm1,
        const int64_t                sm3,
        const int64_t                sk1,
        const int64_t                sk3) {
    __shared__ uint32_t s_buf[UNION_SFA_MAX_UNION];
    __shared__ int32_t  s_warp[16];

    const int tid = threadIdx.x;
    const int seq = blockIdx.x;

    const int total_in = n_rows * n_top;
    int n_sort = 1;
    while (n_sort < total_in) {
        n_sort <<= 1;
    }

    const int m_seq = seq % m3;
    const int k_seq = seq % k3;
    const half    * mask_s = orig_mask + (int64_t) m_seq * sm3;
    const int32_t * topk_s = top_k     + (int64_t) k_seq * sk3;

    for (int i = tid; i < n_sort; i += 512) {
        uint32_t key = UNION_SFA_SENTINEL;
        if (i < total_in) {
            const int r = i / n_top;
            const int j = i - r * n_top;
            const int32_t p = topk_s[(int64_t) r * sk1 + j];
            if (p >= 0 && p < n_kv && (uint32_t) p <= UNION_SFA_MAX_BLOCK_ID) {
                const half mv = mask_s[(int64_t) (r % m1) * sm1 + p];
                // Contract: GGML_FA_UNION_CONTIG_SEQ_BIT guarantees a plain 0/-inf causal/sparse mask (no finite non-zero bias).
                if (isfinite(__half2float(mv))) {
                    key = union_sfa_pack((uint32_t) p, 1u << r);
                }
            }
        }
        s_buf[i] = key;
    }
    __syncthreads();

    if (n_sort > 1) {
        union_sfa_bitonic_sort_u32(s_buf, n_sort, tid, 512);
    }

    const int per_thr = (total_in + 511) >> 9;
    const int i0      = min(tid * per_thr, total_in);
    const int i1      = min(i0 + per_thr, total_in);

    int uniq_local = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t v = s_buf[i];
        if (v != UNION_SFA_SENTINEL && (i == 0 || union_sfa_block_id(v) != union_sfa_block_id(s_buf[i - 1]))) {
            ++uniq_local;
        }
    }

    int total_unique = 0;
    int out_pos      = union_sfa_scan_excl<512>(uniq_local, s_warp, &total_unique);

    uint32_t * dst_entries = out_entries + (int64_t) seq * max_union;
    int row_sum_local = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t v = s_buf[i];
        if (v != UNION_SFA_SENTINEL && (i == 0 || union_sfa_block_id(v) != union_sfa_block_id(s_buf[i - 1]))) {
            const uint32_t blk = union_sfa_block_id(v);
            uint32_t rmask = union_sfa_row_mask(v);
            int j = i + 1;
            while (j < total_in && s_buf[j] != UNION_SFA_SENTINEL && union_sfa_block_id(s_buf[j]) == blk) {
                rmask |= union_sfa_row_mask(s_buf[j]);
                ++j;
            }
            row_sum_local += __popc(rmask);
            if (out_pos < max_union) {
                dst_entries[out_pos++] = union_sfa_pack(blk, rmask);
            }
        }
    }

    // Block-reduce row_sum_local for compression-ratio telemetry.
    int total_row_entries = 0;
    (void) union_sfa_scan_excl<512>(row_sum_local, s_warp, &total_row_entries);

    if (tid == 0) {
        const int count = min(total_unique, max_union);
        out_counts[seq]   = count;
        out_row_sums[seq] = total_row_entries;
        if (stats != nullptr) {
            atomicAdd(&stats->calls, 1ULL);
            atomicAdd(&stats->union_entries, (unsigned long long) count);
            atomicAdd(&stats->sum_row_entries, (unsigned long long) total_row_entries);
        }
    }
}

// ============================================================================
// Kernel 1B: Two-pass multi-CTA chunked union builder from materialized F16 mask
// Used when TOPK_HIST_DIRECT=0 (or when FA node was not in topk_hist_direct_fas).
// ============================================================================

template <int N_ROWS>
static __global__ void __launch_bounds__(256) k_union_sfa_mask_count(
        const half * __restrict__ mask_ptr,
        int32_t    * __restrict__ chunk_counts,
        int32_t    * __restrict__ chunk_row_sums,
        const int                 n_kv,
        const int                 m3,
        const int64_t             sm1,
        const int64_t             sm3,
        const int                 n_chunks) {
    __shared__ int32_t s_cnt[8];
    __shared__ int32_t s_row[8];

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int chunk = blockIdx.x;
    const int seq   = blockIdx.y;

    const half * mask_s = mask_ptr + (int64_t) (seq % m3) * sm3;
    const int p0 = chunk * UNION_SFA_MASK_CHUNK;

    int warp_cnt = 0;
    int warp_row = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int p = p0 + (warp * 8 + item) * 32 + lane;
        uint32_t rmask = 0u;
        if (p < n_kv) {
#pragma unroll
            for (int r = 0; r < N_ROWS; ++r) {
                // Contract: plain 0/-inf causal/sparse mask (finite <=> 0.0f visible; no finite non-zero additive bias).
                if (isfinite(__half2float(mask_s[(int64_t) r * sm1 + p]))) {
                    rmask |= (1u << r);
                }
            }
        }
        const uint32_t live_ballot = __ballot_sync(0xFFFFFFFFu, rmask != 0u);
        warp_cnt += __popc(live_ballot);

        int rpop = __popc(rmask);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            rpop += __shfl_xor_sync(0xFFFFFFFFu, rpop, off);
        }
        if (lane == 0) {
            warp_row += rpop;
        }
    }

    if (lane == 0) {
        s_cnt[warp] = warp_cnt;
        s_row[warp] = warp_row;
    }
    __syncthreads();

    if (tid == 0) {
        int tot_c = 0;
        int tot_r = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_c += s_cnt[w];
            tot_r += s_row[w];
        }
        const int64_t idx = (int64_t) seq * n_chunks + chunk;
        chunk_counts[idx]   = tot_c;
        chunk_row_sums[idx] = tot_r;
    }
}

template <int N_ROWS>
static __global__ void __launch_bounds__(256) k_union_sfa_mask_emit(
        const half    * __restrict__ mask_ptr,
        const int32_t * __restrict__ chunk_counts,
        const int32_t * __restrict__ chunk_row_sums,
        uint32_t      * __restrict__ out_entries,
        int32_t       * __restrict__ out_counts,
        int32_t       * __restrict__ out_row_sums,
        union_sfa_stats_t *          stats,
        const int                    n_kv,
        const int                    m3,
        const int64_t                sm1,
        const int64_t                sm3,
        const int                    n_chunks,
        const int                    max_union) {
    __shared__ int32_t s_warp[8];
    __shared__ int32_t s_before;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int chunk = blockIdx.x;
    const int seq   = blockIdx.y;

    const int32_t * cc_s = chunk_counts   + (int64_t) seq * n_chunks;
    const int32_t * cr_s = chunk_row_sums + (int64_t) seq * n_chunks;

    // Parallel prefix sum over chunk_counts (< chunk) and full sum on chunk 0.
    int before_local = 0;
    int total_local  = 0;
    int rsum_local   = 0;
    for (int c = tid; c < n_chunks; c += 256) {
        const int cnt = cc_s[c];
        if (c < chunk) {
            before_local += cnt;
        }
        if (chunk == 0) {
            total_local += cnt;
            rsum_local  += cr_s[c];
        }
    }

    int before_total = 0;
    (void) union_sfa_scan_excl<256>(before_local, s_warp, &before_total);
    if (tid == 0) {
        s_before = before_total;
    }
    if (chunk == 0) {
        int tot_u = 0;
        int tot_r = 0;
        (void) union_sfa_scan_excl<256>(total_local, s_warp, &tot_u);
        (void) union_sfa_scan_excl<256>(rsum_local,  s_warp, &tot_r);
        if (tid == 0) {
            const int count = min(tot_u, max_union);
            out_counts[seq]   = count;
            out_row_sums[seq] = tot_r;
            if (stats != nullptr) {
                atomicAdd(&stats->calls, 1ULL);
                atomicAdd(&stats->union_entries, (unsigned long long) count);
                atomicAdd(&stats->sum_row_entries, (unsigned long long) tot_r);
            }
        }
    }
    __syncthreads();

    const int base_chunk = s_before;
    if (base_chunk >= max_union || cc_s[chunk] == 0) {
        return;
    }

    const half * mask_s = mask_ptr + (int64_t) (seq % m3) * sm3;
    const int p0 = chunk * UNION_SFA_MASK_CHUNK;

    uint32_t rmask_item[8];
    uint32_t ballot_item[8];
    int warp_cnt = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int p = p0 + (warp * 8 + item) * 32 + lane;
        uint32_t rmask = 0u;
        if (p < n_kv) {
#pragma unroll
            for (int r = 0; r < N_ROWS; ++r) {
                // Contract: plain 0/-inf causal/sparse mask (finite <=> 0.0f visible; no finite non-zero additive bias).
                if (isfinite(__half2float(mask_s[(int64_t) r * sm1 + p]))) {
                    rmask |= (1u << r);
                }
            }
        }
        rmask_item[item]  = rmask;
        ballot_item[item] = __ballot_sync(0xFFFFFFFFu, rmask != 0u);
        warp_cnt += __popc(ballot_item[item]);
    }

    if (lane == 0) {
        s_warp[warp] = warp_cnt;
    }
    __syncthreads();

    int warp_off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            warp_off += s_warp[w];
        }
    }

    uint32_t * dst_entries = out_entries + (int64_t) seq * max_union;
    const uint32_t lane_mask = lane == 0 ? 0u : ((1u << lane) - 1u);
    int item_off = 0;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const uint32_t bm = ballot_item[item];
        if (rmask_item[item] != 0u) {
            const int dst = base_chunk + warp_off + item_off + __popc(bm & lane_mask);
            if (dst < max_union) {
                const int p = p0 + (warp * 8 + item) * 32 + lane;
                dst_entries[dst] = union_sfa_pack((uint32_t) p, rmask_item[item]);
            }
        }
        item_off += __popc(bm);
    }
}

// ============================================================================
// Kernel 2: Ampere sm_80+ Tensor-Core Union Sparse Attention with Split-K
//           and PV-Overlapped Next-Step Block Pointer Lookup
//
// Geometry:
//   DKQ = 256, DV = 256, BLOCK_N = 32, GQA <= 16, N_ROWS in {2, 3, 4}.
//   4 warps (128 threads/CTA): warp r owns verify row r across all <=16 Q heads.
//   Dynamic SMEM (49,472 B -> 2 CTAs/SM on Ampere sm_86: 2 * (smem + 1 KiB reserved/block) <= 100 KiB):
//     tile_K[2]       : 2 * 32 * 128 * 4 B = 32,768 B (XOR-swizzled)
//     tile_V          : 1 * 32 * 128 * 4 B = 16,384 B (XOR-swizzled)
//     s_pos[2][32]    : 256 B (precomputed next-step KV row indices, -1 = padding; shared by K and V)
//     s_rmask[2][32]  :  64 B (packed 4-bit row visibility masks)
// ============================================================================

static constexpr size_t UNION_SFA_TILE_BYTES = UNION_SFA_BLOCK_N * (UNION_SFA_DKQ / 2) * sizeof(half2); // 16,384 B
static constexpr size_t UNION_SFA_SMEM_BYTES =
    2 * UNION_SFA_TILE_BYTES +       // tile_K[0], tile_K[1]
    1 * UNION_SFA_TILE_BYTES +       // tile_V
    2 * UNION_SFA_BLOCK_N * sizeof(int32_t) +       // s_pos[2][32]
    2 * UNION_SFA_BLOCK_N * sizeof(uint8_t);        // s_rmask[2][32]

static_assert(UNION_SFA_SMEM_BYTES == 49472, "unexpected dynamic SMEM size");
// sm_86: 100 KiB smem/SM and 1 KiB reserved per CTA; at 50,240 B only 1 CTA/SM fit (2 x 51,264 > 102,400).
static_assert(2 * (UNION_SFA_SMEM_BYTES + 1024) <= 102400, "union SFA attention must fit 2 CTAs/SM on sm_86");

#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE) && defined(TURING_MMA_AVAILABLE)

static __device__ __forceinline__ void union_sfa_precompute_step_pos(
        const uint32_t * __restrict__ union_list,
        const int                     union_len,
        const int                     tile_idx,
        int32_t        * __restrict__ dst_pos,
        uint8_t        * __restrict__ dst_rmask) {
    const int lane = threadIdx.x;
    const int idx  = tile_idx * UNION_SFA_BLOCK_N + lane;
    if (idx < union_len) {
        const uint32_t e = union_list[idx];
        dst_pos[lane]   = (int32_t) union_sfa_block_id(e); // <= UNION_SFA_MAX_BLOCK_ID < INT32_MAX
        dst_rmask[lane] = (uint8_t) union_sfa_row_mask(e);
    } else {
        dst_pos[lane]   = -1;
        dst_rmask[lane] = 0u;
    }
}

// Cooperative 128-thread coalesced tile load: 1 warp per KV row (32 lanes x 16 B = 512 B/row)
// into XOR-swizzled SMEM (zero bank conflicts on write and ldmatrix read).
static __device__ __forceinline__ void union_sfa_load_kv_tile_async(
        half2 * __restrict__          dst_tile,
        const int32_t * __restrict__  row_pos,
        const half2 * __restrict__    base,
        const int64_t                 stride_h2) {
    const unsigned int dst_smem_32 = ggml_cuda_cvta_generic_to_shared(dst_tile);
    const int warp = threadIdx.y;
    const int lane = threadIdx.x; // 16-byte chunk index [0..31] along D=256 (512 B)
#pragma unroll
    for (int r_step = 0; r_step < UNION_SFA_BLOCK_N / 4; ++r_step) {
        const int row = r_step * 4 + warp;
        const int32_t pos = row_pos[row];
        const int swz_chunk = lane ^ (row & 7);
        const int dst_byte  = row * 512 + (swz_chunk << 4);
        if (pos >= 0) {
            const half2 * src_row = base + (int64_t) pos * stride_h2;
            cp_async_cg_16<128>(dst_smem_32 + (unsigned int) dst_byte, (const char *) src_row + (lane << 4));
        } else {
            *(uint4 *) ((char *) dst_tile + dst_byte) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_async_commit_group();
}

#endif // defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE) && defined(TURING_MMA_AVAILABLE)

template <int N_ROWS>
__launch_bounds__(128, 2)
static __global__ void k_union_sfa_attn(
        const char     * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const uint32_t * __restrict__ union_entries,
        const int32_t  * __restrict__ union_counts,
        float2         * __restrict__ ml_part,
        float2         * __restrict__ o_part,
        const float                   scale,
        const int                     gqa_ratio,
        const int                     n_head_q,
        const int                     max_union,
        const int                     n_splits,
        const int64_t                 nb01,
        const int64_t                 nb02,
        const int64_t                 nb03,
        const int64_t                 nb11,
        const int64_t                 nb12,
        const int64_t                 nb13,
        const int64_t                 nb21,
        const int64_t                 nb22,
        const int64_t                 nb23) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE) && defined(TURING_MMA_AVAILABLE)
    extern __shared__ char smem_raw[];

    const int split_id = blockIdx.x;
    const int kv_head  = blockIdx.y;
    const int seq      = blockIdx.z;
    const int warp_id  = threadIdx.y;
    const int lane     = threadIdx.x;

    const int union_len = union_counts[seq];
    const int n_tiles   = (union_len + UNION_SFA_BLOCK_N - 1) / UNION_SFA_BLOCK_N;
    const int t_start   = (split_id * n_tiles) / n_splits;
    const int t_end     = ((split_id + 1) * n_tiles) / n_splits;

    const int head_base = kv_head * gqa_ratio;

    // Empty split fast-exit: record empty softmax state (l = 0) and skip Q/KV traffic completely.
    if (t_start >= t_end) {
        if (warp_id < N_ROWS && (lane & 3) == 0) {
            const int h0 = lane >> 2;
            const int h1 = h0 + 8;
            if (h0 < gqa_ratio) {
                const int64_t slot0 = ((int64_t) (seq * N_ROWS + warp_id) * n_head_q + (head_base + h0)) * n_splits + split_id;
                ml_part[slot0] = make_float2(-INFINITY, 0.0f);
            }
            if (h1 < gqa_ratio) {
                const int64_t slot1 = ((int64_t) (seq * N_ROWS + warp_id) * n_head_q + (head_base + h1)) * n_splits + split_id;
                ml_part[slot1] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    // Helper lambdas to derive SMEM sub-buffers on demand (reduces live pointer registers).
    auto get_tile_K = [&](int b) -> half2 * {
        return reinterpret_cast<half2 *>(smem_raw + (size_t) b * UNION_SFA_TILE_BYTES);
    };
    auto get_tile_V = [&]() -> half2 * {
        return reinterpret_cast<half2 *>(smem_raw + 2 * UNION_SFA_TILE_BYTES);
    };
    auto get_pos = [&](int b) -> int32_t * {
        return reinterpret_cast<int32_t *>(smem_raw + 3 * UNION_SFA_TILE_BYTES) + b * UNION_SFA_BLOCK_N;
    };
    auto get_rmask = [&](int b) -> uint8_t * {
        return reinterpret_cast<uint8_t *>(
            reinterpret_cast<int32_t *>(smem_raw + 3 * UNION_SFA_TILE_BYTES) + 2 * UNION_SFA_BLOCK_N) + b * UNION_SFA_BLOCK_N;
    };

    // 1. Load scaled Q into registers (Q_reg[16]) using tile_K0 + tile_K1 as temporary 32 KiB scratch.
    tile<16, 8, half2> Q_reg[16];
    if (warp_id < N_ROWS) {
        half2 * const q_smem = get_tile_K(0) + warp_id * (16 * 128);
        const char * const q_row_base = Q_ptr + (int64_t) seq * nb03 + (int64_t) head_base * nb02 + (int64_t) warp_id * nb01;
#pragma unroll
        for (int idx = lane; idx < 16 * 128; idx += 32) {
            const int h  = idx >> 7;
            const int d2 = idx & 127;
            if (h < gqa_ratio) {
                const float2 qv = reinterpret_cast<const float2 *>(q_row_base + (int64_t) h * nb02)[d2];
                q_smem[idx] = __float22half2_rn(make_float2(qv.x * scale, qv.y * scale));
            } else {
                q_smem[idx] = make_half2(0.0f, 0.0f);
            }
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            load_ldmatrix(Q_reg[k], q_smem + k * 8, 128);
        }
    }

    const uint32_t * const union_list  = union_entries + (int64_t) seq * max_union;
    const half2    * const K_base      = reinterpret_cast<const half2 *>(K_ptr + (int64_t) seq * nb13 + (int64_t) kv_head * nb12);
    const half2    * const V_base      = reinterpret_cast<const half2 *>(V_ptr + (int64_t) seq * nb23 + (int64_t) kv_head * nb22);
    const int64_t          stride_K_h2 = nb11 / (int64_t) sizeof(half2);
    const int64_t          stride_V_h2 = nb21 / (int64_t) sizeof(half2);

    // Precompute step 0 KV row indices and row masks into buffer 0 before releasing q_smem.
    if (warp_id == 0) {
        union_sfa_precompute_step_pos(union_list, union_len, t_start, get_pos(0), get_rmask(0));
    }
    __syncthreads();

    // 2. Prologue: issue K(0) and V(0) async transfers -> 2 pending cp.async groups.
    union_sfa_load_kv_tile_async(get_tile_K(0), get_pos(0), K_base, stride_K_h2);
    union_sfa_load_kv_tile_async(get_tile_V(),  get_pos(0), V_base, stride_V_h2);

    // Per-warp online softmax state & FP32 output accumulators for 16 Q heads x 256 DV.
    float m_cur[2] = { -INFINITY, -INFINITY };
    float l_cur[2] = { 0.0f, 0.0f };
    tile<16, 16, float> O_acc[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            O_acc[d].x[l] = 0.0f;
        }
    }

    const int n_my_tiles = t_end - t_start;
    for (int step = 0; step < n_my_tiles; ++step) {
        const int  buf      = step & 1;
        const int  next_buf = buf ^ 1;
        const bool has_next = (step + 1) < n_my_tiles;

        // Stage 1: Wait for K(step); V(step) remains in flight during QK Tensor Core MMA.
        cp_async_wait_group<1>();
        __syncthreads();

        uint32_t tile_vis_mask = 0u;
        tile<16, 8, half2> P_A[2];
        if (warp_id < N_ROWS) {
            // Pack this row's 32-entry visibility mask into a single 32-bit register via warp ballot.
            tile_vis_mask = __ballot_sync(0xFFFFFFFFu, ((get_rmask(buf)[lane] >> warp_id) & 1u) != 0u);
        }
        if (warp_id < N_ROWS && tile_vis_mask != 0u) {
            half2 * const tile_K_cur = get_tile_K(buf);
            tile<16, 16, float> S[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    S[b].x[l] = 0.0f;
                }
            }

            // Compute S = Q_reg @ K(step)^T (16 Q heads x 32 KV entries in FP32).
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                tile<16, 8, half2> K_B;
                load_ldmatrix<true>(K_B, tile_K_cur,  0, k * 8, 128);
                mma(S[0], Q_reg[k], K_B);
                load_ldmatrix<true>(K_B, tile_K_cur, 16, k * 8, 128);
                mma(S[1], Q_reg[k], K_B);
            }

            // Stage 2: Exact per-row masking from union bitmask + online softmax rescale.
            float m_tile[2] = { -INFINITY, -INFINITY };
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int col = b * 16 + tile<16, 16, float>::get_j(l);
                    const int h_idx = (l >> 1) & 1; // 0 -> h0 (lane/4), 1 -> h1 (lane/4 + 8)
                    if (((tile_vis_mask >> col) & 1u) == 0u) {
                        S[b].x[l] = -INFINITY;
                    } else {
                        m_tile[h_idx] = fmaxf(m_tile[h_idx], S[b].x[l]);
                    }
                }
            }

            // Reduce row max across the 4 lanes owning each Q head (offsets 2 and 1).
#pragma unroll
            for (int h_idx = 0; h_idx < 2; ++h_idx) {
                m_tile[h_idx] = fmaxf(m_tile[h_idx], __shfl_xor_sync(0xFFFFFFFFu, m_tile[h_idx], 2));
                m_tile[h_idx] = fmaxf(m_tile[h_idx], __shfl_xor_sync(0xFFFFFFFFu, m_tile[h_idx], 1));
            }

            float m_new[2];
            float alpha[2];
#pragma unroll
            for (int h_idx = 0; h_idx < 2; ++h_idx) {
                m_new[h_idx] = fmaxf(m_cur[h_idx], m_tile[h_idx]);
                const bool valid_m = (m_new[h_idx] > -INFINITY);
                alpha[h_idx] = (valid_m && m_cur[h_idx] > -INFINITY) ? expf(m_cur[h_idx] - m_new[h_idx]) : 0.0f;
            }

            // Rescale existing FP32 output accumulators.
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                O_acc[d].x[0] *= alpha[0];
                O_acc[d].x[1] *= alpha[0];
                O_acc[d].x[2] *= alpha[1];
                O_acc[d].x[3] *= alpha[1];
                O_acc[d].x[4] *= alpha[0];
                O_acc[d].x[5] *= alpha[0];
                O_acc[d].x[6] *= alpha[1];
                O_acc[d].x[7] *= alpha[1];
            }

            float l_add[2] = { 0.0f, 0.0f };
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int   h_idx = (l >> 1) & 1;
                    const float s_val = S[b].x[l];
                    const float p_val = (m_new[h_idx] > -INFINITY && s_val > -INFINITY)
                        ? expf(s_val - m_new[h_idx]) : 0.0f;
                    S[b].x[l] = p_val;
                    l_add[h_idx] += p_val;
                }
            }

#pragma unroll
            for (int h_idx = 0; h_idx < 2; ++h_idx) {
                l_add[h_idx] += __shfl_xor_sync(0xFFFFFFFFu, l_add[h_idx], 2);
                l_add[h_idx] += __shfl_xor_sync(0xFFFFFFFFu, l_add[h_idx], 1);
                l_cur[h_idx] = alpha[h_idx] * l_cur[h_idx] + l_add[h_idx];
                m_cur[h_idx] = m_new[h_idx];
            }

            // Pack P into half2 A-fragments (reduces live registers before next-step pointer lookup & PV).
            P_A[0] = get_half2(S[0]);
            P_A[1] = get_half2(S[1]);
        }

        // Stage 3: Precompute next-step KV row indices into SMEM after online-softmax rescale,
        // wait for V(step), then immediately launch K(step+1) async gather overlapped with PV.
        if (has_next && warp_id == 0) {
            union_sfa_precompute_step_pos(union_list, union_len, t_start + step + 1, get_pos(next_buf), get_rmask(next_buf));
        }
        cp_async_wait_group<0>();
        __syncthreads();

        if (has_next) {
            union_sfa_load_kv_tile_async(get_tile_K(next_buf), get_pos(next_buf), K_base, stride_K_h2);
        }

        // Stage 4: Compute O_acc += P_A @ V(step) (FP32 accumulate) overlapped with K(step+1) DRAM gather.
        if (warp_id < N_ROWS && tile_vis_mask != 0u) {
            half2 * const tile_V = get_tile_V();
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                tile<16, 8, half2> V_B;
                load_ldmatrix_trans<true>(V_B, tile_V,  0, d * 8, 128);
                mma(O_acc[d], P_A[0], V_B);
                load_ldmatrix_trans<true>(V_B, tile_V, 16, d * 8, 128);
                mma(O_acc[d], P_A[1], V_B);
            }
        }

        // Stage 5: Issue V(step+1) async gather once all warps finish reading tile_V.
        __syncthreads();
        if (has_next) {
            union_sfa_load_kv_tile_async(get_tile_V(), get_pos(next_buf), V_base, stride_V_h2);
        }
    }

    // 3. Epilogue: write per-split (m, l) and coalesced FP32 partial O directly to L2/DRAM.
    if (warp_id < N_ROWS) {
        const int h0 = lane >> 2;      // [0..7]
        const int h1 = h0 + 8;         // [8..15]
        const int pair_in_quad = lane & 3; // [0..3] -> float2 offset inside 8-float half-tile

        if (pair_in_quad == 0) {
            if (h0 < gqa_ratio) {
                const int64_t slot0 = ((int64_t) (seq * N_ROWS + warp_id) * n_head_q + (head_base + h0)) * n_splits + split_id;
                ml_part[slot0] = make_float2(m_cur[0], l_cur[0]);
            }
            if (h1 < gqa_ratio) {
                const int64_t slot1 = ((int64_t) (seq * N_ROWS + warp_id) * n_head_q + (head_base + h1)) * n_splits + split_id;
                ml_part[slot1] = make_float2(m_cur[1], l_cur[1]);
            }
        }

        if (h0 < gqa_ratio && l_cur[0] > 0.0f) {
            const int64_t slot0 = ((int64_t) (seq * N_ROWS + warp_id) * n_head_q + (head_base + h0)) * n_splits + split_id;
            float2 * const dst0 = o_part + slot0 * (UNION_SFA_DV / 2);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                dst0[d * 8 + pair_in_quad]     = make_float2(O_acc[d].x[0], O_acc[d].x[1]);
                dst0[d * 8 + pair_in_quad + 4] = make_float2(O_acc[d].x[4], O_acc[d].x[5]);
            }
        }
        if (h1 < gqa_ratio && l_cur[1] > 0.0f) {
            const int64_t slot1 = ((int64_t) (seq * N_ROWS + warp_id) * n_head_q + (head_base + h1)) * n_splits + split_id;
            float2 * const dst1 = o_part + slot1 * (UNION_SFA_DV / 2);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                dst1[d * 8 + pair_in_quad]     = make_float2(O_acc[d].x[2], O_acc[d].x[3]);
                dst1[d * 8 + pair_in_quad + 4] = make_float2(O_acc[d].x[6], O_acc[d].x[7]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, union_entries, union_counts, ml_part, o_part,
        scale, gqa_ratio, n_head_q, max_union, n_splits,
        nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE) && defined(TURING_MMA_AVAILABLE)
}

// ============================================================================
// Kernel 3: Split-K FP32 LSE Combine (1 CTA per (seq, row, head), 128 threads)
// ============================================================================

static __global__ void __launch_bounds__(128) k_union_sfa_combine(
        const float2 * __restrict__ ml_part,
        const float2 * __restrict__ o_part,
        float2       * __restrict__ dst_out,
        const int                   n_splits) {
    __shared__ float s_m[UNION_SFA_MAX_SPLITS];
    __shared__ float s_l[UNION_SFA_MAX_SPLITS];
    __shared__ float s_w[UNION_SFA_MAX_SPLITS];
    __shared__ float s_l_tot;

    const int tid = threadIdx.x; // [0..127] -> float2 along DV=256
    const int64_t row_head_seq = (int64_t) blockIdx.x;
    const int64_t base_ml      = row_head_seq * n_splits;

    if (tid < n_splits) {
        const float2 ml = ml_part[base_ml + tid];
        s_m[tid] = ml.x;
        s_l[tid] = ml.y;
    }
    __syncthreads();

    if (tid == 0) {
        float mg = -INFINITY;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (s_l[sp] > 0.0f) {
                mg = fmaxf(mg, s_m[sp]);
            }
        }
        float lt = 0.0f;
        const bool valid_mg = (mg > -INFINITY);
        for (int sp = 0; sp < n_splits; ++sp) {
            const float w = (valid_mg && s_l[sp] > 0.0f) ? expf(s_m[sp] - mg) : 0.0f;
            s_w[sp] = w;
            lt += w * s_l[sp];
        }
        s_l_tot = lt;
    }
    __syncthreads();

    const float l_tot = s_l_tot;
    float2 acc = make_float2(0.0f, 0.0f);
    if (l_tot > 0.0f) {
        const float2 * const o_base = o_part + base_ml * (UNION_SFA_DV / 2);
        for (int sp = 0; sp < n_splits; ++sp) {
            const float w = s_w[sp];
            if (w != 0.0f) {
                const float2 ov = o_base[(int64_t) sp * (UNION_SFA_DV / 2) + tid];
                acc.x += w * ov.x;
                acc.y += w * ov.y;
            }
        }
        const float inv_l = 1.0f / l_tot;
        acc.x *= inv_l;
        acc.y *= inv_l;
    }
    dst_out[row_head_seq * (UNION_SFA_DV / 2) + tid] = acc;
}

static bool union_sfa_eligible(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!ggml_cuda_union_sfa_enabled() || dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev_info.cc) || dev_info.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if ((size_t) dev_info.smpbo < UNION_SFA_SMEM_BYTES) {
        return false;
    }
    // Plain F16 KV sparse FA only (no sinks, SJ-KVaRN, QSA rows, kv_rows, LSE, INKREL, arbitrary mask, or row groups).
    if (dst->src[4] != nullptr || dst->src[5] != nullptr || dst->src[6] != nullptr ||
            dst->src[7] != nullptr || dst->src[8] != nullptr || dst->src[9] != nullptr) {
        return false;
    }
    if (ggml_flash_attn_ext_is_inkrel(dst) || ggml_flash_attn_ext_is_mask_arbitrary(dst) ||
            ggml_flash_attn_ext_get_row_groups(dst) != 0u) {
        return false;
    }
    // Require strict same-seq-id + contiguous-positions verification from graph build.
    if (!ggml_flash_attn_ext_is_union_contig_seq(dst)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (Q == nullptr || K == nullptr || V == nullptr || mask == nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
            dst->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (Q->ne[0] != UNION_SFA_DKQ || K->ne[0] != UNION_SFA_DKQ ||
            V->ne[0] != UNION_SFA_DV || dst->ne[0] != UNION_SFA_DV) {
        return false;
    }
    const int64_t n_rows = Q->ne[1];
    if (n_rows < UNION_SFA_MIN_ROWS || n_rows > UNION_SFA_MAX_ROWS) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || (Q->ne[2] % K->ne[2]) != 0) {
        return false;
    }
    const int64_t gqa_ratio = Q->ne[2] / K->ne[2];
    if (gqa_ratio < 1 || gqa_ratio > UNION_SFA_MAX_GQA) {
        return false;
    }
    if (Q->ne[3] < 1 || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3] || dst->ne[3] != Q->ne[3]) {
        return false;
    }
    if (dst->ne[1] != Q->ne[2] || dst->ne[2] != n_rows || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_kv = K->ne[1];
    if (V->ne[1] != n_kv || mask->ne[0] != n_kv || mask->ne[1] < n_rows || mask->ne[2] != 1 ||
            (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3])) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0 || n_kv_max > UNION_SFA_MAX_TOPK) {
        return false;
    }
    const int64_t min_kv = std::max<int64_t>(4096, 2LL * n_kv_max);
    if (n_kv < min_kv || n_kv > (int64_t) UNION_SFA_MAX_BLOCK_ID + 1) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // Strict alignment for float2 Q loads and 16-byte cp.async.cg K/V loads.
    if (Q->nb[0] != sizeof(float) || (Q->nb[1] % sizeof(float2)) != 0 ||
            (Q->nb[2] % sizeof(float2)) != 0 || (Q->nb[3] % sizeof(float2)) != 0 ||
            ((uintptr_t) Q->data % sizeof(float2)) != 0) {
        return false;
    }
    if (K->nb[0] != sizeof(half) || (K->nb[1] % 16) != 0 || (K->nb[2] % 16) != 0 ||
            (K->nb[3] % 16) != 0 || ((uintptr_t) K->data % 16) != 0) {
        return false;
    }
    if (V->nb[0] != sizeof(half) || (V->nb[1] % 16) != 0 || (V->nb[2] % 16) != 0 ||
            (V->nb[3] % 16) != 0 || ((uintptr_t) V->data % 16) != 0) {
        return false;
    }
    if (mask->nb[0] != sizeof(half) || (mask->nb[1] % sizeof(half)) != 0 || (mask->nb[3] % sizeof(half)) != 0) {
        return false;
    }
    if (((uintptr_t) dst->data % sizeof(float2)) != 0) {
        return false;
    }
    return true;
}

template <int N_ROWS>
static void union_sfa_ensure_smem_optin(const int device) {
    static std::atomic<uint32_t> configured[GGML_CUDA_MAX_DEVICES];
    const uint32_t bit = 1u << N_ROWS;
    if ((configured[device].load(std::memory_order_acquire) & bit) == 0u) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_union_sfa_attn<N_ROWS>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int) UNION_SFA_SMEM_BYTES));
        configured[device].fetch_or(bit, std::memory_order_release);
    }
}

} // namespace

bool ggml_cuda_union_sfa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!union_sfa_eligible(ctx, dst)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale = 1.0f;
    std::memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const int32_t n_kv_max  = ggml_get_op_params_i32(dst, 4);
    const int     n_rows    = (int) Q->ne[1];
    const int     n_head_q  = (int) Q->ne[2];
    const int     n_head_kv = (int) K->ne[2];
    const int     gqa_ratio = n_head_q / n_head_kv;
    const int     n_stream  = (int) Q->ne[3];
    const int64_t n_kv      = K->ne[1];

    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_splits = union_sfa_plan_splits(nsm, n_stream, n_head_kv, n_kv, n_rows, n_kv_max);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // Check TOPK_HIST_DIRECT plan (only after all eligibility guards passed so we are committed to execute).
    // Note: ggml_cuda_topk_hist_direct_match_fa_mask only matches plain GGML_OP_TOP_K_MASK with top_k->ne[0] <= 2048;
    // once get_for_union marks mask_consumed=true, declining or reading a potentially elided sel->data is illegal.
    const ggml_tensor * orig_mask = nullptr;
    const ggml_tensor * top_k     = nullptr;
    const bool use_direct_topk = ggml_cuda_topk_hist_direct_get_for_union(ctx, dst, &orig_mask, &top_k);
    if (use_direct_topk) {
        // Matched by ggml_cuda_topk_hist_direct_match_fa_mask; never fall back to a potentially elided sel->data.
        GGML_ASSERT(orig_mask != nullptr && top_k != nullptr &&
            top_k->ne[0] >= 1 && top_k->ne[0] <= UNION_SFA_MAX_TOPK &&
            top_k->ne[1] >= n_rows && (top_k->ne[3] == 1 || top_k->ne[3] == n_stream) &&
            orig_mask->ne[0] == n_kv && orig_mask->ne[1] >= 1 && orig_mask->ne[3] >= 1);
    }

    // Union capacity. Direct path: bounded by its own top_k width. Mask-scan path: every visible cell, since a
    // row may hold more than n_kv_max finite cells (e.g. LLAMA_LSA_MIN_POS dense rows); a smaller cap would drop the
    // newest cells (diagonal included) silently.
    const int max_union = use_direct_topk
        ? (int) std::min<int64_t>(n_kv, (int64_t) n_rows * top_k->ne[0])
        : (int) n_kv;

    ggml_cuda_pool_alloc<uint32_t> union_entries(pool, (size_t) n_stream * (size_t) max_union);
    ggml_cuda_pool_alloc<int32_t>  union_counts(pool,  (size_t) n_stream);
    ggml_cuda_pool_alloc<int32_t>  union_row_sums(pool, (size_t) n_stream);

    const bool stats_on = union_sfa_stats_enabled();
    union_sfa_stats_t * stats_dev  = stats_on ? union_sfa_stats().dev_ptr  : nullptr;
    union_sfa_stats_t * stats_host = stats_on ? union_sfa_stats().host_ptr : nullptr;

    // Step 1: Build compact sorted union block list (block_id << 4) | row_bitmask.
    if (use_direct_topk) {
        k_union_sfa_build_from_topk<<<(unsigned) n_stream, 512, 0, stream>>>(
            static_cast<const half *>(orig_mask->data),
            static_cast<const int32_t *>(top_k->data),
            union_entries.get(),
            union_counts.get(),
            union_row_sums.get(),
            stats_dev,
            (int) n_kv,
            n_rows,
            (int) top_k->ne[0],
            max_union,
            (int) orig_mask->ne[1],
            (int) orig_mask->ne[3],
            (int) top_k->ne[3],
            (int64_t) (orig_mask->nb[1] / sizeof(half)),
            (int64_t) (orig_mask->nb[3] / sizeof(half)),
            (int64_t) (top_k->nb[1] / sizeof(int32_t)),
            (int64_t) (top_k->nb[3] / sizeof(int32_t)));
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int n_chunks = (int) ((n_kv + UNION_SFA_MASK_CHUNK - 1) / UNION_SFA_MASK_CHUNK);
        ggml_cuda_pool_alloc<int32_t> chunk_counts(pool,   (size_t) n_stream * (size_t) n_chunks);
        ggml_cuda_pool_alloc<int32_t> chunk_row_sums(pool, (size_t) n_stream * (size_t) n_chunks);
        const dim3 grid_m((unsigned) n_chunks, (unsigned) n_stream, 1);
        const int  m3  = (int) mask->ne[3];
        const int64_t sm1 = (int64_t) (mask->nb[1] / sizeof(half));
        const int64_t sm3 = (int64_t) (mask->nb[3] / sizeof(half));
        if (n_rows == 2) {
            k_union_sfa_mask_count<2><<<grid_m, 256, 0, stream>>>(
                static_cast<const half *>(mask->data), chunk_counts.get(), chunk_row_sums.get(),
                (int) n_kv, m3, sm1, sm3, n_chunks);
            k_union_sfa_mask_emit<2><<<grid_m, 256, 0, stream>>>(
                static_cast<const half *>(mask->data), chunk_counts.get(), chunk_row_sums.get(),
                union_entries.get(), union_counts.get(), union_row_sums.get(), stats_dev,
                (int) n_kv, m3, sm1, sm3, n_chunks, max_union);
        } else if (n_rows == 3) {
            k_union_sfa_mask_count<3><<<grid_m, 256, 0, stream>>>(
                static_cast<const half *>(mask->data), chunk_counts.get(), chunk_row_sums.get(),
                (int) n_kv, m3, sm1, sm3, n_chunks);
            k_union_sfa_mask_emit<3><<<grid_m, 256, 0, stream>>>(
                static_cast<const half *>(mask->data), chunk_counts.get(), chunk_row_sums.get(),
                union_entries.get(), union_counts.get(), union_row_sums.get(), stats_dev,
                (int) n_kv, m3, sm1, sm3, n_chunks, max_union);
        } else {
            k_union_sfa_mask_count<4><<<grid_m, 256, 0, stream>>>(
                static_cast<const half *>(mask->data), chunk_counts.get(), chunk_row_sums.get(),
                (int) n_kv, m3, sm1, sm3, n_chunks);
            k_union_sfa_mask_emit<4><<<grid_m, 256, 0, stream>>>(
                static_cast<const half *>(mask->data), chunk_counts.get(), chunk_row_sums.get(),
                union_entries.get(), union_counts.get(), union_row_sums.get(), stats_dev,
                (int) n_kv, m3, sm1, sm3, n_chunks, max_union);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // Step 2: Split-K Ampere Tensor-Core Union Attention.
    const size_t n_rh  = (size_t) n_stream * (size_t) n_rows * (size_t) n_head_q;
    const size_t n_spl = n_rh * (size_t) n_splits;
    ggml_cuda_pool_alloc<float2> ml_part(pool, n_spl);
    ggml_cuda_pool_alloc<float2> o_part(pool,  n_spl * (UNION_SFA_DV / 2));

    const dim3 grid_attn((unsigned) n_splits, (unsigned) n_head_kv, (unsigned) n_stream);
    const dim3 block_attn(32, 4, 1);

    if (n_rows == 2) {
        union_sfa_ensure_smem_optin<2>(ctx.device);
        k_union_sfa_attn<2><<<grid_attn, block_attn, UNION_SFA_SMEM_BYTES, stream>>>(
            static_cast<const char *>(Q->data),
            static_cast<const char *>(K->data),
            static_cast<const char *>(V->data),
            union_entries.get(), union_counts.get(),
            ml_part.get(), o_part.get(),
            scale, gqa_ratio, n_head_q, max_union, n_splits,
            (int64_t) Q->nb[1], (int64_t) Q->nb[2], (int64_t) Q->nb[3],
            (int64_t) K->nb[1], (int64_t) K->nb[2], (int64_t) K->nb[3],
            (int64_t) V->nb[1], (int64_t) V->nb[2], (int64_t) V->nb[3]);
    } else if (n_rows == 3) {
        union_sfa_ensure_smem_optin<3>(ctx.device);
        k_union_sfa_attn<3><<<grid_attn, block_attn, UNION_SFA_SMEM_BYTES, stream>>>(
            static_cast<const char *>(Q->data),
            static_cast<const char *>(K->data),
            static_cast<const char *>(V->data),
            union_entries.get(), union_counts.get(),
            ml_part.get(), o_part.get(),
            scale, gqa_ratio, n_head_q, max_union, n_splits,
            (int64_t) Q->nb[1], (int64_t) Q->nb[2], (int64_t) Q->nb[3],
            (int64_t) K->nb[1], (int64_t) K->nb[2], (int64_t) K->nb[3],
            (int64_t) V->nb[1], (int64_t) V->nb[2], (int64_t) V->nb[3]);
    } else {
        union_sfa_ensure_smem_optin<4>(ctx.device);
        k_union_sfa_attn<4><<<grid_attn, block_attn, UNION_SFA_SMEM_BYTES, stream>>>(
            static_cast<const char *>(Q->data),
            static_cast<const char *>(K->data),
            static_cast<const char *>(V->data),
            union_entries.get(), union_counts.get(),
            ml_part.get(), o_part.get(),
            scale, gqa_ratio, n_head_q, max_union, n_splits,
            (int64_t) Q->nb[1], (int64_t) Q->nb[2], (int64_t) Q->nb[3],
            (int64_t) K->nb[1], (int64_t) K->nb[2], (int64_t) K->nb[3],
            (int64_t) V->nb[1], (int64_t) V->nb[2], (int64_t) V->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());

    // Step 3: Split-K FP32 LSE Combine.
    k_union_sfa_combine<<<(unsigned) n_rh, 128, 0, stream>>>(
        ml_part.get(), o_part.get(), static_cast<float2 *>(dst->data), n_splits);
    CUDA_CHECK(cudaGetLastError());

    // Step 4: One-shot engagement + periodic measured compression-ratio telemetry (CUDA-graph safe).
    static std::atomic<bool> logged_engage{false};
    static std::atomic<bool> logged_ratio{false};
    static std::atomic<uint64_t> host_calls{0};
    const uint64_t call_no = host_calls.fetch_add(1, std::memory_order_relaxed) + 1;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool cap_ok = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess);
    const bool capturing = !cap_ok || cap_status != cudaStreamCaptureStatusNone;
    const char * mode_str = use_direct_topk ? "direct-topk" : "mask-scan";

    if (!logged_engage.exchange(true, std::memory_order_relaxed)) {
        if (!capturing) {
            std::vector<int32_t> h_cnt((size_t) n_stream, 0);
            std::vector<int32_t> h_sum((size_t) n_stream, 0);
            CUDA_CHECK(cudaMemcpyAsync(h_cnt.data(), union_counts.get(),   (size_t) n_stream * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_sum.data(), union_row_sums.get(), (size_t) n_stream * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int64_t u_tot = 0, r_tot = 0;
            for (int s = 0; s < n_stream; ++s) {
                u_tot += h_cnt[s];
                r_tot += h_sum[s];
            }
            const double ratio = r_tot > 0 ? (double) u_tot / (double) r_tot : 0.0;
            GGML_LOG_INFO("[UNION-SFA] engaged (mode=%s, DKQ=%d, DV=%d, gqa=%d, N=%d, n_stream=%d, n_kv=%lld, n_kv_max=%d, splits=%d, union=%lld, sum_rows=%lld, compression=%.4f)\n",
                mode_str, UNION_SFA_DKQ, UNION_SFA_DV, gqa_ratio, n_rows, n_stream,
                (long long) n_kv, (int) n_kv_max, n_splits, (long long) u_tot, (long long) r_tot, ratio);
            logged_ratio.store(true, std::memory_order_relaxed);
        } else {
            GGML_LOG_INFO("[UNION-SFA] engaged (captured, mode=%s, DKQ=%d, DV=%d, gqa=%d, N=%d, n_stream=%d, n_kv=%lld, n_kv_max=%d, splits=%d)\n",
                mode_str, UNION_SFA_DKQ, UNION_SFA_DV, gqa_ratio, n_rows, n_stream,
                (long long) n_kv, (int) n_kv_max, n_splits);
        }
    } else if (stats_host != nullptr) {
        const unsigned long long c = stats_host->calls;
        const unsigned long long u = stats_host->union_entries;
        const unsigned long long r = stats_host->sum_row_entries;
        if (r > 0 && (!logged_ratio.load(std::memory_order_relaxed) || (call_no % 256 == 0))) {
            logged_ratio.store(true, std::memory_order_relaxed);
            GGML_LOG_INFO("[UNION-SFA] telemetry (streams=%llu, union=%llu, sum_rows=%llu, compression=%.4f, mode=%s, N=%d)\n",
                c, u, r, (double) u / (double) r, mode_str, n_rows);
        }
    }

    return true;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_cuda_union_sfa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
