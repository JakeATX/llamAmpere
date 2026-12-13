// [Q4P_QSATOPK] Opt-in block-level radix top-k over QSA pooled scores + pool-level union +
// direct Split-K pool-indexed Flash Attention for decode/verify (T = 1..8, F16 KV & SJ-KVaRN 4/4).
// Switch: GGML_CUDA_Q4P_QSATOPK=1 (default OFF).

#include "qsa-topk-fattn.cuh"
#include "cp-async.cuh"
#include "fattn-common.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "mma.cuh"
#include "qsa-resident.cuh"
#include "qsa-resident-clock.cuh"
#include "kv-tier-buf.cuh"
#include "top-k-ampere.cuh"
#include "top-k-rows-packed.cuh"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_q4p_qsatopk_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4P_QSATOPK");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_q4p_qsa_topk_rows_packed_no_glob(const ggml_tensor * dst) {
    GGML_UNUSED(dst);
    return false;
}

bool ggml_cuda_try_q4p_qsa_topk_rows_packed(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    GGML_UNUSED_VARS(ctx, cgraph, node_idx);
    return false;
}

bool ggml_cuda_q4p_qsa_fattn_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

size_t ggml_cuda_q4p_qsa_fattn_alloc_size(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    return ggml_nbytes(dst);
}

bool ggml_cuda_q4p_qsa_fattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

bool ggml_cuda_q4p_top_k_split_try(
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

using namespace ggml_cuda_mma;

// Ordered key of -INFINITY under topk_ampere_ord_key: ~0xff800000u = 0x007fffffu.
// Any score > -INFINITY (finite or +INFINITY) has ord_key > KEY_NINF; NaN has ord_key == 0u.
constexpr uint32_t Q4P_KEY_NINF   = 0x007fffffu;
constexpr int      Q4P_MAX_POOLS  = 65536;
constexpr int      Q4P_MAX_GROUP  = 8;
constexpr int      Q4P_MAX_EXTRA  = 8;
constexpr int      Q4P_CAND_CAP   = 3072; // 3072 * 4 B = 12 KiB <= 24 KiB in hist[1..3]

struct q4p_topk_rows_params {
    const int32_t * top_k;
    const float   * score;
    const int32_t * blocks;
    const int32_t * extra;
    int32_t       * out_rows;
    uint32_t      * out_bits;
    int32_t       * out_counts;
    int32_t         n_kv;
    int32_t         n_res;
    int32_t         n_group;
    int32_t         K;
    int32_t         kpool;
    int32_t         n_pick;
    int32_t         n_extra;
    int32_t         n_grp1;
    int32_t         ne2;
    int32_t         n_groups;
    int64_t         sk1, sk2, sk3;
    int64_t         ss1, ss2, ss3;
    int64_t         sb1;
    int64_t         se1, se2, se3;
};

static q4p_topk_rows_params q4p_make_params(const ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv      = ggml_get_op_params_i32(dst, 0);
    const int32_t n_res     = ggml_get_op_params_i32(dst, 1);
    const int32_t n_group   = ggml_get_op_params_i32(dst, 2);
    const bool    emit_bits = ggml_get_op_params_i32(dst, 3) != 0;

    const int32_t n_grp1   = (int32_t) (top_k->ne[1] / n_group);
    const int32_t ne2      = (int32_t) top_k->ne[2];
    const int32_t n_groups = (int32_t) (n_grp1 * top_k->ne[2] * top_k->ne[3]);
    const int32_t w_row    = n_res / 32;

    int32_t  * out_rows   = (int32_t *) dst->data;
    uint32_t * out_bits   = emit_bits ? (uint32_t *) (out_rows + (size_t) n_groups * n_res) : nullptr;
    int32_t  * out_counts = out_rows + (size_t) n_groups * n_res + (emit_bits ? (size_t) n_groups * n_group * w_row : 0);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    q4p_topk_rows_params p = {};
    p.top_k      = (const int32_t *) top_k->data;
    p.score      = score  ? (const float *)   score->data  : nullptr;
    p.blocks     = blocks ? (const int32_t *) blocks->data : nullptr;
    p.extra      = extra  ? (const int32_t *) extra->data  : nullptr;
    p.out_rows   = out_rows;
    p.out_bits   = out_bits;
    p.out_counts = out_counts;
    p.n_kv       = n_kv;
    p.n_res      = n_res;
    p.n_group    = n_group;
    p.K          = (int32_t) top_k->ne[0];
    p.kpool      = blocks ? (int32_t) blocks->ne[0] : 1;
    p.n_pick     = blocks ? (int32_t) blocks->ne[1] : (score ? (int32_t) score->ne[0] : n_kv);
    p.n_extra    = extra  ? (int32_t) extra->ne[0]  : 0;
    p.n_grp1     = n_grp1;
    p.ne2        = ne2;
    p.n_groups   = n_groups;
    p.sk1        = (int64_t) (top_k->nb[1] / si);
    p.sk2        = (int64_t) (top_k->nb[2] / si);
    p.sk3        = (int64_t) (top_k->nb[3] / si);
    p.ss1        = score  ? (int64_t) (score->nb[1] / sf) : 0;
    p.ss2        = score  ? (int64_t) (score->nb[2] / sf) : 0;
    p.ss3        = score  ? (int64_t) (score->nb[3] / sf) : 0;
    p.sb1        = blocks ? (int64_t) (blocks->nb[1] / si) : 0;
    p.se1        = extra  ? (int64_t) (extra->nb[1] / si) : 0;
    p.se2        = extra  ? (int64_t) (extra->nb[2] / si) : 0;
    p.se3        = extra  ? (int64_t) (extra->nb[3] / si) : 0;
    return p;
}

static bool q4p_topk_rows_packed_node_ok(const ggml_tensor * pk_node) {
    if (!pk_node || pk_node->op != GGML_OP_TOP_K_ROWS_PACKED || !ggml_cuda_top_k_rows_packed_supported(pk_node)) {
        return false;
    }
    const ggml_tensor * top_k  = pk_node->src[0];
    const ggml_tensor * score  = pk_node->src[1];
    const ggml_tensor * blocks = pk_node->src[2];
    const ggml_tensor * extra  = pk_node->src[3];
    if (!score || score->type != GGML_TYPE_F32 || !ggml_is_contiguous(score) || !ggml_is_contiguous(top_k)) {
        return false;
    }
    const int32_t n_kv    = ggml_get_op_params_i32(pk_node, 0);
    const int32_t n_res   = ggml_get_op_params_i32(pk_node, 1);
    const int32_t n_group = ggml_get_op_params_i32(pk_node, 2);
    const int64_t kpool   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score->ne[0];
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    if (n_kv <= 0 || n_kv > (1 << 24) || n_group < 1 || n_group > Q4P_MAX_GROUP) {
        return false;
    }
    if (n_extra > Q4P_MAX_EXTRA || n_pick <= 0 || n_pick > Q4P_MAX_POOLS || kpool < 1 || kpool > 16) {
        return false;
    }
    const int64_t max_cells = std::min<int64_t>(n_kv, (int64_t) n_group * (top_k->ne[0] * kpool + n_extra));
    // Require n_res to cover all live cells (always true in QSA; deliberate truncation tests use top-k-rows-packed.cu).
    if (n_res < max_cells) {
        return false;
    }
    // Limit to decode/verify batch widths (<= 32 query rows total).
    if (ggml_nrows(score) <= 0 || ggml_nrows(score) > 32) {
        return false;
    }
    return true;
}

// ============================================================================
// Part 1: Block-Level Radix Top-K + Pool-Level Union Emitter
// ============================================================================

// Batcher's odd-even mergesort: sorts A[0..N-1] strictly ascending in-place without
// ever reading or writing indices >= N (every comparator is ascending).
template <int BLOCK>
static __device__ __forceinline__ void q4p_oddeven_sort_u32(uint32_t * A, const int N) {
    if (N <= 1) {
        return;
    }
    int p2 = 1;
    while (p2 < N) {
        p2 <<= 1;
    }
    const int tid = threadIdx.x;
    for (int p = 1; p < p2; p <<= 1) {
        const int shift2p = __ffs(p); // log2(p) + 1 -> >> shift2p == / (2*p)
        for (int k = p; k >= 1; k >>= 1) {
            const int j_start = (k == p) ? 0 : k;
            const int mask2k  = 2 * k - 1;
            for (int idx = tid; idx < N; idx += BLOCK) {
                const int off = idx - j_start;
                if (off >= 0 && ((off & mask2k) < k)) {
                    const int partner = idx + k;
                    if (partner < N && ((idx >> shift2p) == (partner >> shift2p))) {
                        const uint32_t va = A[idx];
                        const uint32_t vb = A[partner];
                        if (va > vb) {
                            A[idx]     = vb;
                            A[partner] = va;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int BLOCK>
static __device__ __forceinline__ int q4p_block_sum(const int val, int * s_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, o);
    }
    if (lane == 0) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int w = (lane < (BLOCK / 32)) ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            w += __shfl_xor_sync(0xffffffffu, w, o);
        }
        if (lane == 0) {
            s_warp[0] = w;
        }
    }
    __syncthreads();
    const int total = s_warp[0];
    __syncthreads();
    return total;
}

template <int BLOCK>
static __device__ __forceinline__ bool q4p_check_uniform_val(
        uint32_t lmin, uint32_t lmax, uint32_t * s_min, uint32_t * s_max, uint32_t * out_val) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if (lane == 0) {
        s_min[warp] = lmin;
        s_max[warp] = lmax;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t gmin = (lane < (BLOCK / 32)) ? s_min[lane] : 0xffffffffu;
        uint32_t gmax = (lane < (BLOCK / 32)) ? s_max[lane] : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gmin = min(gmin, __shfl_xor_sync(0xffffffffu, gmin, o));
            gmax = max(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
        }
        if (lane == 0) {
            s_min[0] = (gmin == gmax) ? 1u : 0u;
            s_max[0] = gmax;
        }
    }
    __syncthreads();
    const bool uniform = s_min[0] != 0u;
    *out_val = s_max[0];
    __syncthreads();
    return uniform;
}

template <int BLOCK, int BINS>
static __device__ __forceinline__ void q4p_hist_scan_pick(
        const int * __restrict__ hist0,
        int       * __restrict__ s_warp,
        uint32_t  * __restrict__ s_digit,
        int       * __restrict__ s_rank,
        int       * __restrict__ s_cnt,
        const int                rank) {
    constexpr int BPT = (BINS + BLOCK - 1) / BLOCK;
    const int tid = threadIdx.x;
    int own = 0;
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        const int idx = BPT * tid + j;
        if (idx < BINS) {
            own += hist0[BINS - 1 - idx];
        }
    }
    int total = 0;
    int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        const int idx = BPT * tid + j;
        if (idx < BINS) {
            const int b = BINS - 1 - idx;
            const int h = hist0[b];
            if (above < rank && above + h >= rank) {
                *s_digit = (uint32_t) b;
                *s_rank  = rank - above;
                *s_cnt   = h;
            }
            above += h;
        }
    }
    __syncthreads();
}

// Single-row emit of selected cells for sel_group == 1 (fused inside the top-k CTA).
// Reads the strictly-ascending top_k row just written by this CTA, filters by score > -INFINITY,
// expands blocks + extra into out_rows[row_idx], and falls back to in-place odd-even sort+dedup
// only if cells are not already strictly monotonic.
template <int BLOCK, bool emit_bits>
static __device__ __forceinline__ void q4p_emit_group1_inplace(
        const q4p_topk_rows_params p,
        const int64_t              row_idx,
        const int32_t * __restrict__ tk_row,
        const float   * __restrict__ sc_row,
        int           * __restrict__ s_warp,
        int           * __restrict__ s_flag) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t * dst_r = p.out_rows + row_idx * p.n_res;

    // 1-scan expansion: each thread owns a contiguous run of K selected pool slots.
    const int kpt = (p.K + BLOCK - 1) / BLOCK;
    const int k0  = min(tid * kpt, p.K);
    const int k1  = min(k0 + kpt, p.K);
    int my_cells = 0;
    for (int ki = k0; ki < k1; ++ki) {
        const int32_t id = tk_row[ki];
        if (id >= 0 && id < p.n_pick && sc_row[id] > -INFINITY) {
            for (int m = 0; m < p.kpool; ++m) {
                const int32_t cand = p.blocks ? p.blocks[(int64_t) id * p.sb1 + m] : id;
                if (cand >= 0 && cand < p.n_kv) {
                    ++my_cells;
                }
            }
        }
    }
    int total_pool_cells = 0;
    int out_pos = topk_ampere_scan_excl<BLOCK>(my_cells, s_warp, &total_pool_cells);
    for (int ki = k0; ki < k1 && out_pos < p.n_res; ++ki) {
        const int32_t id = tk_row[ki];
        if (id >= 0 && id < p.n_pick && sc_row[id] > -INFINITY) {
            for (int m = 0; m < p.kpool && out_pos < p.n_res; ++m) {
                const int32_t cand = p.blocks ? p.blocks[(int64_t) id * p.sb1 + m] : id;
                if (cand >= 0 && cand < p.n_kv) {
                    dst_r[out_pos++] = cand;
                }
            }
        }
    }
    __syncthreads();
    int raw_cnt = min(total_pool_cells, p.n_res);

    // Append valid extra (tail) cells sorted ascending in 1 warp (n_extra <= Q4P_MAX_EXTRA = 8).
    if (p.extra && p.n_extra > 0) {
        if (tid == 0) {
            const int64_t i3  = row_idx / ((int64_t) p.ne2 * p.n_grp1);
            const int64_t rem = row_idx % ((int64_t) p.ne2 * p.n_grp1);
            const int64_t i2  = rem / p.n_grp1;
            const int64_t g1  = rem % p.n_grp1;
            const int32_t * ex_row = p.extra + g1 * p.se1 + i2 * p.se2 + i3 * p.se3;
            int32_t tmp[Q4P_MAX_EXTRA];
            int nt = 0;
            for (int e = 0; e < p.n_extra; ++e) {
                const int32_t c = ex_row[e];
                if (c >= 0 && c < p.n_kv) {
                    int j = nt;
                    while (j > 0 && tmp[j - 1] > c) {
                        tmp[j] = tmp[j - 1];
                        --j;
                    }
                    if (j == 0 || tmp[j - 1] != c) {
                        tmp[j] = c;
                        ++nt;
                    } else {
                        // shift back duplicate
                        for (int q = j; q < nt; ++q) {
                            tmp[q] = tmp[q + 1];
                        }
                    }
                }
            }
            for (int e = 0; e < nt && raw_cnt < p.n_res; ++e) {
                dst_r[raw_cnt++] = tmp[e];
            }
            *s_flag = raw_cnt;
        }
        __syncthreads();
        raw_cnt = *s_flag;
    }

    // Check strict monotonicity: fast path (99.99% of runs) skips sort & dedup completely.
    if (tid == 0) {
        *s_flag = 0;
    }
    __syncthreads();
    for (int i = tid + 1; i < raw_cnt; i += BLOCK) {
        if (dst_r[i] <= dst_r[i - 1]) {
            atomicExch(s_flag, 1);
            break;
        }
    }
    __syncthreads();

    int cnt = raw_cnt;
    if (*s_flag != 0 && raw_cnt > 1) {
        q4p_oddeven_sort_u32<BLOCK>(reinterpret_cast<uint32_t *>(dst_r), raw_cnt);
        // Deduplicate sorted dst_r[0..raw_cnt-1] in-place in BLOCK-wide chunks.
        int w_out = 0;
        for (int base = 0; base < raw_cnt; base += BLOCK) {
            const int i = base + tid;
            int32_t v = -1;
            bool keep = false;
            if (i < raw_cnt) {
                v = dst_r[i];
                keep = (i == 0) || (v != dst_r[i - 1]);
            }
            int chunk_total = 0;
            const int excl = topk_ampere_scan_excl<BLOCK>(keep ? 1 : 0, s_warp, &chunk_total);
            if (keep) {
                dst_r[w_out + excl] = v;
            }
            w_out += chunk_total;
            __syncthreads();
        }
        cnt = w_out;
    }

    for (int i = cnt + tid; i < p.n_res; i += BLOCK) {
        dst_r[i] = -1;
    }
    if (tid == 0) {
        p.out_counts[row_idx] = cnt;
    }
    if constexpr (emit_bits) {
        const int w_row = p.n_res / 32;
        uint32_t * grp_bits = p.out_bits + row_idx * w_row;
        for (int w = warp; w < w_row; w += BLOCK / 32) {
            const int i = w * 32 + lane;
            const uint32_t word = __ballot_sync(0xffffffffu, i < cnt);
            if (lane == 0) {
                grp_bits[w] = word;
            }
        }
    }
}

// Register-cached block-level radix Top-K for ncols <= 32768 (0 SMEM key spills, 4-bank Pass 0 hist,
// SMEM candidate compaction for Pass 2, zero-radix fast path when total_vis <= k).
// When FUSE_GROUP1 == true, also emits packed rows/counts for sel_group == 1 inside the same CTA.
template <int BLOCK, int PER, int BINS, bool FUSE_GROUP1, bool EMIT_BITS>
static __global__ void __launch_bounds__(BLOCK, 1) q4p_qsa_topk_reg_kernel(
        const float * __restrict__ src,
        int32_t     *              tk_dst,
        const int                  ncols,
        const int                  k_top,
        const q4p_topk_rows_params p) {
    constexpr int W          = BLOCK / 32;
    constexpr int NBANKS     = 4;
    constexpr int NUM_PASSES = (BINS == 256) ? 4 : 3;
    static_assert(BINS == 256 || BINS == 2048, "bad bins");

    extern __shared__ uint32_t smem[];
    int      * hist    = (int *) smem;                              // NBANKS * BINS ints (32 KiB for 2048)
    int      * s_warp  = hist + NBANKS * BINS;                      // W ints
    int      * s_eq    = s_warp + W;                                // W ints
    uint32_t * s_digit = (uint32_t *) (s_eq + W);                   // 1
    int      * s_rank  = (int *) (s_digit + 1);                     // 1
    int      * s_cnt   = s_rank + 1;                                // 1
    int      * s_candn = s_cnt + 1;                                 // 1
    int      * s_flag  = s_candn + 1;                               // 1

    const int     tid     = threadIdx.x;
    const int     lane    = tid & 31;
    const int     warp    = tid >> 5;
    const int     bank    = warp & (NBANKS - 1);
    const int64_t row_idx = blockIdx.x;
    const float * row     = src + row_idx * ncols;
    int32_t     * out     = tk_dst + row_idx * k_top;

    if (k_top == ncols) {
        for (int i = tid; i < k_top; i += BLOCK) {
            out[i] = i;
        }
        __syncthreads();
        if constexpr (FUSE_GROUP1) {
            q4p_emit_group1_inplace<BLOCK, EMIT_BITS>(p, row_idx, out, row, s_warp, s_flag);
        }
        return;
    }

    const int seg    = (((ncols + W - 1) / W) + 31) & ~31;
    const int c0     = min(ncols, warp * seg);
    const int c1     = min(ncols, c0 + seg);
    const int c_base = c0 + lane;
    const int n_mine = (c1 > c_base) ? ((c1 - c_base + 31) >> 5) : 0;

    // Zero all 4 histogram banks before fused Load + Pass 0.
    for (int i = tid; i < NBANKS * BINS; i += BLOCK) {
        hist[i] = 0;
    }
    __syncthreads();

    constexpr int      shift0 = (BINS == 256) ? 24 : 21;
    constexpr uint32_t dmask0 = (BINS == 256) ? 0xffu : 0x7ffu;
    int * my_hist = hist + bank * BINS;

    uint32_t keys[PER];
    uint32_t lmin    = 0xffffffffu;
    uint32_t lmax    = 0u;
    uint32_t vis_min = 0xffffffffu;
    uint32_t vis_max = 0u;
    int      my_vis  = 0;
    int      my_ninf = 0;

#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool in = j < n_mine;
        uint32_t key = 0u;
        bool is_vis = false;
        if (in) {
            key = topk_ampere_ord_key(row[c_base + 32 * j]);
            lmin = min(lmin, key);
            lmax = max(lmax, key);
            if (key > Q4P_KEY_NINF) {
                is_vis = true;
                ++my_vis;
                vis_min = min(vis_min, key);
                vis_max = max(vis_max, key);
            } else if (key == Q4P_KEY_NINF) {
                ++my_ninf;
            }
        }
        keys[j] = key;
        const uint32_t bin = is_vis ? ((key >> shift0) & dmask0) : 0xffffffffu;
        const unsigned vm  = __ballot_sync(0xffffffffu, is_vis);
        if (vm != 0u) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            const uint32_t peers = __match_any_sync(0xffffffffu, bin);
            if (is_vis && lane == __ffs((int) peers) - 1) {
                atomicAdd(&my_hist[bin], __popc(peers));
            }
#else
            if (is_vis) {
                atomicAdd(&my_hist[bin], 1);
            }
#endif
        }
    }
    __syncthreads();

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k_top; i += BLOCK) {
            out[i] = i;
        }
        __syncthreads();
        if constexpr (FUSE_GROUP1) {
            q4p_emit_group1_inplace<BLOCK, EMIT_BITS>(p, row_idx, out, row, s_warp, s_flag);
        }
        return;
    }

    const int total_vis = q4p_block_sum<BLOCK>(my_vis, s_warp);

    uint32_t prefix = 0u;
    int      rank   = k_top;

    uint32_t vis_uval = 0u;
    if (total_vis <= k_top) {
        // Zero-radix fast exit (3K..8K fill, or short context): all visible elements are strictly selected.
        if (total_vis == k_top) {
            prefix = Q4P_KEY_NINF;
            rank   = 0;
        } else {
            const int total_ninf = q4p_block_sum<BLOCK>(my_ninf, s_warp);
            if (total_vis + total_ninf >= k_top) {
                prefix = Q4P_KEY_NINF;
                rank   = k_top - total_vis;
            } else {
                prefix = 0u;
                rank   = k_top - total_vis - total_ninf;
            }
        }
    } else if (q4p_check_uniform_val<BLOCK>(vis_min, vis_max, (uint32_t *) s_warp, (uint32_t *) s_eq, &vis_uval)) {
        // All visible elements share one exact value (e.g. uniform 0.0f scores over visible range).
        prefix = vis_uval;
        rank   = k_top;
    } else {
        // Merge 4 histogram banks into hist[0..BINS-1].
        for (int b = tid; b < BINS; b += BLOCK) {
            hist[b] = hist[b] + hist[BINS + b] + hist[2 * BINS + b] + hist[3 * BINS + b];
        }
        __syncthreads();

        q4p_hist_scan_pick<BLOCK, BINS>(hist, s_warp, s_digit, s_rank, s_cnt, k_top);
        prefix         = (*s_digit) << shift0;
        uint32_t pmask = dmask0 << shift0;
        rank           = *s_rank;
        int cnt_bucket = *s_cnt;
        __syncthreads();

        // Early exit if the entire pivot bucket is selected (no split needed) and prefix is strictly
        // above Q4P_KEY_NINF (for BINS == 256, bin 0 spans both -Inf/NaN and [-FLT_MAX, -1.7e38f]).
        if (cnt_bucket > rank || prefix <= Q4P_KEY_NINF) {
            if constexpr (BINS == 2048) {
                // 3-pass (11, 11, 10). Use SMEM candidate compaction in hist[1..3] when cnt_bucket <= Q4P_CAND_CAP.
                if (cnt_bucket <= Q4P_CAND_CAP) {
                    uint32_t * s_cand_key = (uint32_t *) (hist + BINS);
                    for (int i = tid; i < BINS; i += BLOCK) {
                        hist[i] = 0;
                    }
                    if (tid == 0) {
                        *s_candn = 0;
                    }
                    __syncthreads();

                    // Pass 1 + compact matching keys into s_cand_key[0..cnt_bucket-1].
#pragma unroll
                    for (int j = 0; j < PER; ++j) {
                        const bool valid = (j < n_mine) && ((keys[j] & pmask) == prefix);
                        const unsigned m = __ballot_sync(0xffffffffu, valid);
                        if (m != 0u) {
                            const int n_m = __popc(m);
                            int base_off = 0;
                            if (lane == 0) {
                                base_off = atomicAdd(s_candn, n_m);
                            }
                            base_off = __shfl_sync(0xffffffffu, base_off, 0);
                            if (valid) {
                                const int pos = base_off + __popc(m & ((1u << lane) - 1u));
                                s_cand_key[pos] = keys[j];
                                atomicAdd(&hist[(keys[j] >> 10) & 0x7ffu], 1);
                            }
                        }
                    }
                    __syncthreads();

                    q4p_hist_scan_pick<BLOCK, BINS>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                    prefix    |= (*s_digit) << 10;
                    pmask     |= 0x7ffu << 10;
                    rank       = *s_rank;
                    cnt_bucket = *s_cnt;
                    const int n_cand = *s_candn;
                    __syncthreads();

                    if (cnt_bucket > rank) {
                        // Pass 2 over compacted s_cand_key[0..n_cand-1] (only 1..3 iters/thread!).
                        for (int i = tid; i < 1024; i += BLOCK) {
                            hist[i] = 0;
                        }
                        __syncthreads();
                        for (int i = tid; i < n_cand; i += BLOCK) {
                            const uint32_t key = s_cand_key[i];
                            if ((key & pmask) == prefix) {
                                atomicAdd(&hist[key & 0x3ffu], 1);
                            }
                        }
                        __syncthreads();
                        q4p_hist_scan_pick<BLOCK, 1024>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                        prefix |= (*s_digit);
                        rank    = *s_rank;
                        __syncthreads();
                    }
                } else {
                    // Fallback for heavily-tied Pass 0 pivot bucket (> Q4P_CAND_CAP): ballot-skipped register passes.
#pragma unroll 1
                    for (int pass = 1; pass < NUM_PASSES && cnt_bucket > rank; ++pass) {
                        const int      shift = (pass == 1) ? 10 : 0;
                        const uint32_t dmask = (pass == 1) ? 0x7ffu : 0x3ffu;
                        const int      nb    = (pass == 1) ? 2048 : 1024;
                        for (int i = tid; i < nb; i += BLOCK) {
                            hist[i] = 0;
                        }
                        __syncthreads();
#pragma unroll
                        for (int j = 0; j < PER; ++j) {
                            const bool valid = (j < n_mine) && ((keys[j] & pmask) == prefix);
                            const unsigned m = __ballot_sync(0xffffffffu, valid);
                            if (m != 0u) {
                                const uint32_t bin = valid ? ((keys[j] >> shift) & dmask) : 0xffffffffu;
                                if (__popc(m) <= 4) {
                                    if (valid) {
                                        atomicAdd(&hist[bin], 1);
                                    }
                                } else {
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
                        }
                        __syncthreads();
                        if (pass == 1) {
                            q4p_hist_scan_pick<BLOCK, 2048>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                        } else {
                            q4p_hist_scan_pick<BLOCK, 1024>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                        }
                        prefix    |= (*s_digit) << shift;
                        pmask     |= dmask << shift;
                        rank       = *s_rank;
                        cnt_bucket = *s_cnt;
                        __syncthreads();
                    }
                }
            } else {
                // BINS == 256 (ncols <= 1024): remaining 3 passes (16, 8, 0) in registers with ballot skip.
                // Require keys[j] > Q4P_KEY_NINF so Pass 1 separates finite values from -Inf/NaN in bin 0.
#pragma unroll 1
                for (int pass = 1; pass < NUM_PASSES && (cnt_bucket > rank || prefix <= Q4P_KEY_NINF); ++pass) {
                    const int shift = 24 - 8 * pass;
                    for (int i = tid; i < 256; i += BLOCK) {
                        hist[i] = 0;
                    }
                    __syncthreads();
#pragma unroll
                    for (int j = 0; j < PER; ++j) {
                        const bool valid = (j < n_mine) && (keys[j] > Q4P_KEY_NINF) && ((keys[j] & pmask) == prefix);
                        const unsigned m = __ballot_sync(0xffffffffu, valid);
                        if (m != 0u && valid) {
                            atomicAdd(&hist[(keys[j] >> shift) & 0xffu], 1);
                        }
                    }
                    __syncthreads();
                    q4p_hist_scan_pick<BLOCK, 256>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                    prefix    |= (*s_digit) << shift;
                    pmask     |= 0xffu << shift;
                    rank       = *s_rank;
                    cnt_bucket = *s_cnt;
                    __syncthreads();
                }
            }
        }
    }

    // Emit strictly ascending top-k column indices matching topk_ampere_reg_kernel bit-for-bit.
    const unsigned lt = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool in = j < n_mine;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && keys[j] > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && keys[j] == prefix));
    }
    if (lane == 0) {
        s_warp[warp] = n_gt;
        s_eq[warp]   = n_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane] : 0;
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
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool     in      = j < n_mine;
        const bool     is_gt   = in && keys[j] > prefix;
        const bool     is_eq   = in && keys[j] == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = c_base + 32 * j;
        }
        gt_off += __popc(bg);
        eq_off += __popc(be);
    }

    if constexpr (FUSE_GROUP1) {
        __syncthreads();
        q4p_emit_group1_inplace<BLOCK, EMIT_BITS>(p, row_idx, out, row, s_warp, s_flag);
    }
}

// L2-streaming radix Top-K for ncols > 32768 (e.g. 256K QSA pools): 4-bank Pass 0 + SMEM candidate
// compaction (when cnt0 <= Q4P_CAND_CAP, Pass 2 never re-reads global memory).
template <int BLOCK, bool FUSE_GROUP1, bool EMIT_BITS>
static __global__ void __launch_bounds__(BLOCK, 1) q4p_qsa_topk_stream_kernel(
        const float * __restrict__ src,
        int32_t     *              tk_dst,
        const int                  ncols,
        const int                  k_top,
        const q4p_topk_rows_params p) {
    constexpr int W      = BLOCK / 32;
    constexpr int NBANKS = 4;
    constexpr int BINS   = 2048;

    extern __shared__ uint32_t smem[];
    int      * hist    = (int *) smem;
    int      * s_warp  = hist + NBANKS * BINS;
    int      * s_eq    = s_warp + W;
    uint32_t * s_digit = (uint32_t *) (s_eq + W);
    int      * s_rank  = (int *) (s_digit + 1);
    int      * s_cnt   = s_rank + 1;
    int      * s_candn = s_cnt + 1;
    int      * s_flag  = s_candn + 1;

    const int     tid     = threadIdx.x;
    const int     lane    = tid & 31;
    const int     warp    = tid >> 5;
    const int     bank    = warp & (NBANKS - 1);
    const int64_t row_idx = blockIdx.x;
    const float * row     = src + row_idx * ncols;
    int32_t     * out     = tk_dst + row_idx * k_top;

    if (k_top == ncols) {
        for (int i = tid; i < k_top; i += BLOCK) {
            out[i] = i;
        }
        __syncthreads();
        if constexpr (FUSE_GROUP1) {
            q4p_emit_group1_inplace<BLOCK, EMIT_BITS>(p, row_idx, out, row, s_warp, s_flag);
        }
        return;
    }

    const int seg = (((ncols + W - 1) / W) + 31) & ~31;
    const int c0  = min(ncols, warp * seg);
    const int c1  = min(ncols, c0 + seg);

    for (int i = tid; i < NBANKS * BINS; i += BLOCK) {
        hist[i] = 0;
    }
    __syncthreads();

    int * my_hist = hist + bank * BINS;
    uint32_t lmin = 0xffffffffu, lmax = 0u;
    uint32_t vis_min = 0xffffffffu, vis_max = 0u;
    int my_vis = 0, my_ninf = 0;

    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool in = c < c1;
        uint32_t key = 0u;
        bool is_vis = false;
        if (in) {
            key = topk_ampere_ord_key(row[c]);
            lmin = min(lmin, key);
            lmax = max(lmax, key);
            if (key > Q4P_KEY_NINF) {
                is_vis = true;
                ++my_vis;
                vis_min = min(vis_min, key);
                vis_max = max(vis_max, key);
            } else if (key == Q4P_KEY_NINF) {
                ++my_ninf;
            }
        }
        const uint32_t bin = is_vis ? ((key >> 21) & 0x7ffu) : 0xffffffffu;
        const unsigned vm  = __ballot_sync(0xffffffffu, is_vis);
        if (vm != 0u) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            const uint32_t peers = __match_any_sync(0xffffffffu, bin);
            if (is_vis && lane == __ffs((int) peers) - 1) {
                atomicAdd(&my_hist[bin], __popc(peers));
            }
#else
            if (is_vis) {
                atomicAdd(&my_hist[bin], 1);
            }
#endif
        }
    }
    __syncthreads();

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k_top; i += BLOCK) {
            out[i] = i;
        }
        __syncthreads();
        if constexpr (FUSE_GROUP1) {
            q4p_emit_group1_inplace<BLOCK, EMIT_BITS>(p, row_idx, out, row, s_warp, s_flag);
        }
        return;
    }

    const int total_vis = q4p_block_sum<BLOCK>(my_vis, s_warp);

    uint32_t prefix = 0u;
    int      rank   = k_top;

    uint32_t vis_uval = 0u;
    if (total_vis <= k_top) {
        if (total_vis == k_top) {
            prefix = Q4P_KEY_NINF;
            rank   = 0;
        } else {
            const int total_ninf = q4p_block_sum<BLOCK>(my_ninf, s_warp);
            if (total_vis + total_ninf >= k_top) {
                prefix = Q4P_KEY_NINF;
                rank   = k_top - total_vis;
            } else {
                prefix = 0u;
                rank   = k_top - total_vis - total_ninf;
            }
        }
    } else if (q4p_check_uniform_val<BLOCK>(vis_min, vis_max, (uint32_t *) s_warp, (uint32_t *) s_eq, &vis_uval)) {
        prefix = vis_uval;
        rank   = k_top;
    } else {
        for (int b = tid; b < BINS; b += BLOCK) {
            hist[b] = hist[b] + hist[BINS + b] + hist[2 * BINS + b] + hist[3 * BINS + b];
        }
        __syncthreads();

        q4p_hist_scan_pick<BLOCK, BINS>(hist, s_warp, s_digit, s_rank, s_cnt, k_top);
        prefix         = (*s_digit) << 21;
        uint32_t pmask = 0x7ffu << 21;
        rank           = *s_rank;
        int cnt_bucket = *s_cnt;
        __syncthreads();

        if (cnt_bucket > rank) {
            if (cnt_bucket <= Q4P_CAND_CAP) {
                uint32_t * s_cand_key = (uint32_t *) (hist + BINS);
                for (int i = tid; i < BINS; i += BLOCK) {
                    hist[i] = 0;
                }
                if (tid == 0) {
                    *s_candn = 0;
                }
                __syncthreads();
                for (int c = c0 + lane; c - lane < c1; c += 32) {
                    const bool in = c < c1;
                    const uint32_t key = in ? topk_ampere_ord_key(row[c]) : 0u;
                    const bool valid = in && ((key & pmask) == prefix);
                    const unsigned m = __ballot_sync(0xffffffffu, valid);
                    if (m != 0u) {
                        int base_off = 0;
                        if (lane == 0) {
                            base_off = atomicAdd(s_candn, __popc(m));
                        }
                        base_off = __shfl_sync(0xffffffffu, base_off, 0);
                        if (valid) {
                            s_cand_key[base_off + __popc(m & ((1u << lane) - 1u))] = key;
                            atomicAdd(&hist[(key >> 10) & 0x7ffu], 1);
                        }
                    }
                }
                __syncthreads();
                q4p_hist_scan_pick<BLOCK, BINS>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                prefix    |= (*s_digit) << 10;
                pmask     |= 0x7ffu << 10;
                rank       = *s_rank;
                cnt_bucket = *s_cnt;
                const int n_cand = *s_candn;
                __syncthreads();

                if (cnt_bucket > rank) {
                    for (int i = tid; i < 1024; i += BLOCK) {
                        hist[i] = 0;
                    }
                    __syncthreads();
                    for (int i = tid; i < n_cand; i += BLOCK) {
                        const uint32_t key = s_cand_key[i];
                        if ((key & pmask) == prefix) {
                            atomicAdd(&hist[key & 0x3ffu], 1);
                        }
                    }
                    __syncthreads();
                    q4p_hist_scan_pick<BLOCK, 1024>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                    prefix |= (*s_digit);
                    rank    = *s_rank;
                    __syncthreads();
                }
            } else {
                for (int pass = 1; pass < 3 && cnt_bucket > rank; ++pass) {
                    const int      shift = (pass == 1) ? 10 : 0;
                    const uint32_t dmask = (pass == 1) ? 0x7ffu : 0x3ffu;
                    const int      nb    = (pass == 1) ? 2048 : 1024;
                    for (int i = tid; i < nb; i += BLOCK) {
                        hist[i] = 0;
                    }
                    __syncthreads();
                    for (int c = c0 + lane; c - lane < c1; c += 32) {
                        const bool in = c < c1;
                        const uint32_t key = in ? topk_ampere_ord_key(row[c]) : 0u;
                        const bool valid = in && ((key & pmask) == prefix);
                        const unsigned m = __ballot_sync(0xffffffffu, valid);
                        if (m != 0u) {
                            const uint32_t bin = valid ? ((key >> shift) & dmask) : 0xffffffffu;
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
                    if (pass == 1) {
                        q4p_hist_scan_pick<BLOCK, 2048>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                    } else {
                        q4p_hist_scan_pick<BLOCK, 1024>(hist, s_warp, s_digit, s_rank, s_cnt, rank);
                    }
                    prefix    |= (*s_digit) << shift;
                    pmask     |= dmask << shift;
                    rank       = *s_rank;
                    cnt_bucket = *s_cnt;
                    __syncthreads();
                }
            }
        }
    }

    const unsigned lt = (1u << lane) - 1u;
    int n_gt = 0;
    int n_eq = 0;
    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool     in  = c < c1;
        const uint32_t key = in ? topk_ampere_ord_key(row[c]) : 0u;
        n_gt += __popc(__ballot_sync(0xffffffffu, in && key > prefix));
        n_eq += __popc(__ballot_sync(0xffffffffu, in && key == prefix));
    }
    if (lane == 0) {
        s_warp[warp] = n_gt;
        s_eq[warp]   = n_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane] : 0;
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
    for (int c = c0 + lane; c - lane < c1 && (gt_rem > 0 || eq_off < rank); c += 32) {
        const bool     in      = c < c1;
        const uint32_t key     = in ? topk_ampere_ord_key(row[c]) : 0u;
        const bool     is_gt   = in && key > prefix;
        const bool     is_eq   = in && key == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = c;
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }

    if constexpr (FUSE_GROUP1) {
        __syncthreads();
        q4p_emit_group1_inplace<BLOCK, EMIT_BITS>(p, row_idx, out, row, s_warp, s_flag);
    }
}

// Kernel 2 (for n_group in 2..8): pool-level SMEM bitmask union (uint8_t s_vis[n_pick] <= 64 KiB).
// Zero hash table and zero sort on the 99.99% monotonic fast path; exact in-place odd-even sort+dedup
// (packing (cell << 8) | vis into out_rows) if pools or tails are non-monotonic.
template <int BLOCK, bool EMIT_BITS>
static __global__ void __launch_bounds__(BLOCK, 1) q4p_qsa_pool_union_emit_kernel(
        const q4p_topk_rows_params p) {
    constexpr int W = BLOCK / 32;
    constexpr int MAX_TAIL_UNIQ = Q4P_MAX_GROUP * Q4P_MAX_EXTRA; // <= 64

    extern __shared__ uint32_t smem[];
    const int n_vis_words = (p.n_pick + 3) >> 2;
    uint32_t * s_vis_w   = smem;                                       // n_vis_words uint32s
    int      * s_warp    = (int *) (s_vis_w + ((n_vis_words + 3) & ~3));
    int32_t  * s_tcell   = s_warp + W;                                 // MAX_TAIL_UNIQ
    uint32_t * s_tmask   = (uint32_t *) (s_tcell + MAX_TAIL_UNIQ);     // MAX_TAIL_UNIQ
    int32_t  * s_tabs    = (int32_t *) (s_tmask + MAX_TAIL_UNIQ);      // MAX_TAIL_UNIQ
    int32_t  * s_meta    = s_tabs + MAX_TAIL_UNIQ;                     // [0]=ntail, [1]=tmin, [2]=tmax, [3]=non_mono, [4]=raw_cnt

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     warp = tid >> 5;
    const int64_t grp  = blockIdx.x;
    if (grp >= p.n_groups) {
        return;
    }

    const int64_t i3  = grp / ((int64_t) p.ne2 * p.n_grp1);
    const int64_t rem = grp % ((int64_t) p.ne2 * p.n_grp1);
    const int64_t i2  = rem / p.n_grp1;
    const int64_t g1  = rem % p.n_grp1;

    // 1. Clear pool visibility bitmask.
    for (int i = tid; i < n_vis_words; i += BLOCK) {
        s_vis_w[i] = 0u;
    }
    if (tid == 0) {
        s_meta[0] = 0;
        s_meta[1] = INT_MAX;
        s_meta[2] = -1;
        s_meta[3] = 0;
        s_meta[4] = 0;
    }
    __syncthreads();

    // 2. Mark selected live pools across all n_group queries (pool granularity: 4x fewer entries than cells).
    const int64_t total_tk = (int64_t) p.n_group * p.K;
    for (int64_t idx = tid; idx < total_tk; idx += BLOCK) {
        const int32_t g  = (int32_t) (idx / p.K);
        const int32_t ki = (int32_t) (idx - (int64_t) g * p.K);
        const int64_t q1 = g1 * p.n_group + g;
        const int32_t * tk_row = p.top_k + q1 * p.sk1 + i2 * p.sk2 + i3 * p.sk3;
        const int32_t   id     = tk_row[ki];
        if (id < 0 || id >= p.n_pick) {
            continue;
        }
        if (p.score) {
            const float * sc_row = p.score + q1 * p.ss1 + i2 * p.ss2 + i3 * p.ss3;
            if (!(sc_row[id] > -INFINITY)) {
                continue;
            }
        }
        atomicOr(&s_vis_w[id >> 2], (1u << g) << ((id & 3) * 8));
    }

    // 3. Collect and deduplicate extra (tail) cells across the group in thread 0 (at most 24 cells for QSA).
    if (tid == 0 && p.extra && p.n_extra > 0) {
        int nt = 0;
        for (int32_t g = 0; g < p.n_group; ++g) {
            const int64_t q1 = g1 * p.n_group + g;
            const int32_t * ex_row = p.extra + q1 * p.se1 + i2 * p.se2 + i3 * p.se3;
            const uint32_t gbit = 1u << g;
            for (int32_t e = 0; e < p.n_extra; ++e) {
                const int32_t c = ex_row[e];
                if (c < 0 || c >= p.n_kv) {
                    continue;
                }
                int pos = 0;
                while (pos < nt && s_tcell[pos] < c) {
                    ++pos;
                }
                if (pos < nt && s_tcell[pos] == c) {
                    s_tmask[pos] |= gbit;
                } else if (nt < MAX_TAIL_UNIQ) {
                    for (int k = nt; k > pos; --k) {
                        s_tcell[k] = s_tcell[k - 1];
                        s_tmask[k] = s_tmask[k - 1];
                    }
                    s_tcell[pos] = c;
                    s_tmask[pos] = gbit;
                    s_tabs[pos]  = 0;
                    ++nt;
                }
            }
        }
        for (int i = 0; i < nt; ++i) {
            s_tabs[i] = 0;
        }
        s_meta[0] = nt;
        if (nt > 0) {
            s_meta[1] = s_tcell[0];
            s_meta[2] = s_tcell[nt - 1];
        }
    }
    __syncthreads();

    const int     n_tail   = s_meta[0];
    const int32_t tail_min = s_meta[1];
    const int32_t tail_max = s_meta[2];

    // 4. 1-scan expansion over s_vis_w[0..n_vis_words-1]: each thread owns a contiguous run of
    //    4-pool words (~6-8 SMEM loads at 100K-128K), skips all zero words, counts valid cells for
    //    active pools, runs ONE block prefix scan, and emits packed ((uint32_t)cell << 8) | vis.
    uint32_t * dst_p = reinterpret_cast<uint32_t *>(p.out_rows + grp * p.n_res);
    const int wpt = (n_vis_words + BLOCK - 1) / BLOCK;
    const int w0  = min(tid * wpt, n_vis_words);
    const int w1  = min(w0 + wpt, n_vis_words);

    int my_cells = 0;
    for (int w = w0; w < w1; ++w) {
        const uint32_t v4 = s_vis_w[w];
        if (v4 == 0u) {
            continue;
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t vis = (v4 >> (b * 8)) & 0xffu;
            const int32_t  pid = w * 4 + b;
            if (vis != 0u && pid < p.n_pick) {
                for (int m = 0; m < p.kpool; ++m) {
                    const int32_t c = p.blocks ? p.blocks[(int64_t) pid * p.sb1 + m] : pid;
                    if (c >= 0 && c < p.n_kv) {
                        ++my_cells;
                    }
                }
            }
        }
    }
    int write_base = 0;
    int cell_out = topk_ampere_scan_excl<BLOCK>(my_cells, s_warp, &write_base);

    for (int w = w0; w < w1 && cell_out < p.n_res; ++w) {
        const uint32_t v4 = s_vis_w[w];
        if (v4 == 0u) {
            continue;
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t vis = (v4 >> (b * 8)) & 0xffu;
            const int32_t pid = w * 4 + b;
            if (vis != 0u && pid < p.n_pick) {
                for (int m = 0; m < p.kpool && cell_out < p.n_res; ++m) {
                    const int32_t c = p.blocks ? p.blocks[(int64_t) pid * p.sb1 + m] : pid;
                    if (c >= 0 && c < p.n_kv) {
                        uint32_t cvis = vis;
                        if (n_tail > 0 && c >= tail_min && c <= tail_max) {
                            for (int u = 0; u < n_tail; ++u) {
                                if (s_tcell[u] == c) {
                                    cvis |= s_tmask[u];
                                    atomicExch(&s_tabs[u], 1);
                                    break;
                                }
                            }
                        }
                        dst_p[cell_out++] = ((uint32_t) c << 8) | (cvis & 0xffu);
                    }
                }
            }
        }
    }
    __syncthreads();

    // 5. Append unabsorbed tail cells (already sorted ascending).
    int raw_cnt = min(write_base, p.n_res);
    if (n_tail > 0) {
        if (tid == 0) {
            for (int u = 0; u < n_tail && raw_cnt < p.n_res; ++u) {
                if (s_tabs[u] == 0) {
                    dst_p[raw_cnt++] = ((uint32_t) s_tcell[u] << 8) | (s_tmask[u] & 0xffu);
                }
            }
            s_meta[4] = raw_cnt;
        }
        __syncthreads();
        raw_cnt = s_meta[4];
    }

    // 6. Verify strict ascending cell order: fast path (99.99% of runs) skips sort & dedup.
    for (int i = tid + 1; i < raw_cnt; i += BLOCK) {
        if ((dst_p[i] >> 8) <= (dst_p[i - 1] >> 8)) {
            atomicExch(&s_meta[3], 1);
            break;
        }
    }
    __syncthreads();

    int cnt = raw_cnt;
    if (s_meta[3] != 0 && raw_cnt > 1) {
        q4p_oddeven_sort_u32<BLOCK>(dst_p, raw_cnt);
        // Merge duplicate cells (OR their vis masks) and compact in-place.
        int w_out = 0;
        for (int base = 0; base < raw_cnt; base += BLOCK) {
            const int i = base + tid;
            uint32_t merged = 0u;
            bool is_head = false;
            if (i < raw_cnt) {
                const uint32_t cur_v = dst_p[i];
                const uint32_t cur_c = cur_v >> 8;
                is_head = (i == 0) || ((dst_p[i - 1] >> 8) != cur_c);
                if (is_head) {
                    uint32_t m = cur_v & 0xffu;
                    int j = i + 1;
                    while (j < raw_cnt && (dst_p[j] >> 8) == cur_c) {
                        m |= dst_p[j] & 0xffu;
                        ++j;
                    }
                    merged = (cur_c << 8) | m;
                }
            }
            int chunk_total = 0;
            const int excl = topk_ampere_scan_excl<BLOCK>(is_head ? 1 : 0, s_warp, &chunk_total);
            if (is_head) {
                dst_p[w_out + excl] = merged;
            }
            w_out += chunk_total;
            __syncthreads();
        }
        cnt = w_out;
    }

    // 7. Emit per-query 1-bit masks via warp ballot BEFORE unpacking out_rows (reads packed vis bits).
    if constexpr (EMIT_BITS) {
        const int w_row = p.n_res / 32;
        uint32_t * grp_bits = p.out_bits + grp * p.n_group * w_row;
        for (int gw = warp; gw < p.n_group * w_row; gw += W) {
            const int g = gw / w_row;
            const int w = gw - g * w_row;
            const int i = w * 32 + lane;
            bool vis = false;
            if (i < cnt) {
                vis = (((dst_p[i] & 0xffu) >> g) & 1u) != 0u;
            }
            const uint32_t word = __ballot_sync(0xffffffffu, vis);
            if (lane == 0) {
                grp_bits[gw] = word;
            }
        }
        __syncthreads();
    }

    // 8. Unpack out_rows[0..cnt-1] in place, pad [cnt..n_res) with -1, write out_counts[grp].
    int32_t * dst_r = p.out_rows + grp * p.n_res;
    for (int i = tid; i < p.n_res; i += BLOCK) {
        dst_r[i] = (i < cnt) ? (int32_t) (dst_p[i] >> 8) : -1;
    }
    if (tid == 0) {
        p.out_counts[grp] = cnt;
    }
}

template <int BLOCK, int PER, int BINS, bool FUSE_G1>
static void q4p_launch_topk_reg(
        const float * src, int32_t * tk_dst, int nc, int nr, int kt,
        const q4p_topk_rows_params & p, bool emit_bits, cudaStream_t stream) {
    const int W = BLOCK / 32;
    const size_t smem = ((size_t) 4 * BINS + 2 * W + 8) * sizeof(uint32_t);
    if constexpr (FUSE_G1) {
        if (emit_bits) {
            q4p_qsa_topk_reg_kernel<BLOCK, PER, BINS, true, true><<<nr, BLOCK, smem, stream>>>(src, tk_dst, nc, kt, p);
        } else {
            q4p_qsa_topk_reg_kernel<BLOCK, PER, BINS, true, false><<<nr, BLOCK, smem, stream>>>(src, tk_dst, nc, kt, p);
        }
    } else {
        q4p_qsa_topk_reg_kernel<BLOCK, PER, BINS, false, false><<<nr, BLOCK, smem, stream>>>(src, tk_dst, nc, kt, p);
    }
}

template <bool FUSE_G1>
static void q4p_launch_topk_dispatch(
        const float * src, int32_t * tk_dst, int nc, int nr, int kt,
        const q4p_topk_rows_params & p, bool emit_bits, cudaStream_t stream) {
    if (nc <= 1024) {
        q4p_launch_topk_reg<256, 4, 256, FUSE_G1>(src, tk_dst, nc, nr, kt, p, emit_bits, stream);
    } else if (nc <= 4096) {
        q4p_launch_topk_reg<512, 8, 2048, FUSE_G1>(src, tk_dst, nc, nr, kt, p, emit_bits, stream);
    } else if (nc <= 8192) {
        q4p_launch_topk_reg<1024, 8, 2048, FUSE_G1>(src, tk_dst, nc, nr, kt, p, emit_bits, stream);
    } else if (nc <= 16384) {
        q4p_launch_topk_reg<1024, 16, 2048, FUSE_G1>(src, tk_dst, nc, nr, kt, p, emit_bits, stream);
    } else if (nc <= 32768) {
        q4p_launch_topk_reg<1024, 32, 2048, FUSE_G1>(src, tk_dst, nc, nr, kt, p, emit_bits, stream);
    } else {
        constexpr int BLOCK = 1024;
        const size_t smem = ((size_t) 4 * 2048 + 2 * (BLOCK / 32) + 8) * sizeof(uint32_t);
        if constexpr (FUSE_G1) {
            if (emit_bits) {
                q4p_qsa_topk_stream_kernel<BLOCK, true, true><<<nr, BLOCK, smem, stream>>>(src, tk_dst, nc, kt, p);
            } else {
                q4p_qsa_topk_stream_kernel<BLOCK, true, false><<<nr, BLOCK, smem, stream>>>(src, tk_dst, nc, kt, p);
            }
        } else {
            q4p_qsa_topk_stream_kernel<BLOCK, false, false><<<nr, BLOCK, smem, stream>>>(src, tk_dst, nc, kt, p);
        }
    }
}

// ============================================================================
// Part 2: Direct Split-K Pool-Indexed Flash Attention (F16 KV & SJ-KVaRN 4/4)
// ============================================================================

constexpr int Q4P_FA_D          = 256;
constexpr int Q4P_FA_D2         = Q4P_FA_D / 2;   // 128 half2s per row
constexpr int Q4P_FA_NCOLS2     = 8;              // 8 Q heads per tile (GQA-8 on Qwen4)
constexpr int Q4P_FA_NBATCH     = 32;             // 32 KV rows = 8 QSA pools = 1 mask word
constexpr int Q4P_FA_STRIDE_KV  = Q4P_FA_D2;      // 128 half2s, XOR-swizzled
constexpr int Q4P_FA_STRIDE_Q   = Q4P_FA_D2 + 4;  // 132 half2s (padded for bank-free ldmatrix)
constexpr int Q4P_FA_COMB_STRIDE = Q4P_FA_D + 4;  // 260 floats

static __device__ __forceinline__ half q4p_sj_code(
        const char * payload, const int token, const int d, const bool is_v) {
    const uint32_t bit  = ggml_sj_kvarn::code_bit(token, d, is_v, 256, 128, 4);
    const uint32_t word = __ldg((const uint32_t *) payload + (bit >> 5));
    return __float2half_rn(float((word >> (bit & 31)) & 15));
}

template <bool is_v>
static __device__ __forceinline__ half2 q4p_sj_resident_pair(
        const fattn_sj_kvarn_ctx & kv, const int record, const int token, const int pair) {
    const auto & m = *kv.resident_map;
    const int page = record * (m.group / 4) + token / 4;
    const int slot = m.table[page];
    const char * row = (slot >= 0)
            ? m.card + (size_t(slot) * m.heads + kv.resident_head) * GGML_QSA_PAGE_HEAD_BYTES
            : (slot <= -3 && m.stage != nullptr)
                ? m.stage + (size_t(-3 - slot) * m.heads + kv.resident_head) * GGML_QSA_PAGE_HEAD_BYTES
                : nullptr;
    const char * meta = m.meta + (size_t(record) * m.heads + kv.resident_head) * GGML_QSA_META_HEAD_BYTES;
    const int t = token % 4;
    const int d = 2 * pair;
    if (!row) {
        if (!m.host || record < 0 || uint32_t(record) >= m.records || token < 0 || token >= 128) {
            return make_half2(0.0f, 0.0f);
        }
        const char * hsrc = m.host + size_t(record) * m.stride + size_t(kv.resident_head) * (m.stride / m.heads);
        const uint32_t * payload = reinterpret_cast<const uint32_t *>(hsrc + (is_v ? 16384 : 0));
        const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d,     is_v, 256, 128, 4);
        const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, is_v, 256, 128, 4);
        const half2 code = __floats2half2_rn((payload[b0 / 32] >> (b0 % 32)) & 15, (payload[b1 / 32] >> (b1 % 32)) & 15);
        if constexpr (is_v) {
            const half2 scale = __half2half2(reinterpret_cast<const half *>(hsrc + 34560)[token]);
            const half2 zero  = __half2half2(reinterpret_cast<const half *>(hsrc + 34816)[token]);
            const half2 ch    = __halves2half2(
                reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)],
                reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)]);
            return __hmul2(__hfma2(code, scale, zero), ch);
        } else {
            const int kd = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
            const half2 scale = reinterpret_cast<const half2 *>(meta)[kd / 2];
            const half2 zero  = reinterpret_cast<const half2 *>(meta + 512)[kd / 2];
            const half2 tok   = __half2half2(reinterpret_cast<const half *>(hsrc + 33792)[token]);
            return __hmul2(__hfma2(code, scale, zero), tok);
        }
    }
    const uint8_t packed = reinterpret_cast<const uint8_t *>(row)[(is_v ? 512 : 0) + t * 128 + pair];
    const half2 code = __floats2half2_rn(packed & 15, packed >> 4);
    if constexpr (is_v) {
        const half2 scale = __half2half2(reinterpret_cast<const half *>(row + 1032)[t]);
        const half2 zero  = __half2half2(reinterpret_cast<const half *>(row + 1040)[t]);
        const half2 ch    = __halves2half2(
            reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)],
            reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)]);
        return __hmul2(__hfma2(code, scale, zero), ch);
    } else {
        const int kd = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
        const half2 scale = reinterpret_cast<const half2 *>(meta)[kd / 2];
        const half2 zero  = reinterpret_cast<const half2 *>(meta + 512)[kd / 2];
        const half2 tok   = __half2half2(reinterpret_cast<const half *>(row + 1024)[t]);
        return __hmul2(__hfma2(code, scale, zero), tok);
    }
}

static __device__ __forceinline__ void q4p_store_swz_h2(
        half2 * __restrict__ tile_kv, const int row, const int pair, const half2 val) {
    *(half2 *) ((char *) tile_kv + swizzle_bytes<true, half2>(row, pair, Q4P_FA_STRIDE_KV)) = val;
}

// Inline SJ-KVaRN 4/4 quad-amortized SMEM tile decoder (decodes 32 rows = 8 QSA pools straight into
// swizzled tile_K and tile_V with zero global scratch buffer).
template <int NWARPS>
static __device__ __forceinline__ void q4p_sj_decode_tile_smem(
        const char * __restrict__ K_base,
        const char * __restrict__ V_base,
        const fattn_sj_kvarn_ctx & kv,
        const size_t k_row_stride,
        const size_t v_row_stride,
        const int32_t * __restrict__ tile_idx,
        const float tq6_mag,
        half2 * __restrict__ tile_K,
        half2 * __restrict__ tile_V) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    for (int quad = warp; quad < Q4P_FA_NBATCH / 4; quad += NWARPS) {
        const int r0 = quad * 4;
        int32_t p[4];
        int32_t rec_grp = -1;
        bool quad_same_rec = !(kv.resident_map && kv.resident_map->ctl[3]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int32_t pq = tile_idx[r0 + q];
            p[q] = pq;
            if (pq >= 0) {
                if (pq >= kv.S && pq < kv.B) {
                    const int32_t g = (pq - kv.S) / kv.G;
                    if (rec_grp < 0) {
                        rec_grp = g;
                    } else if (rec_grp != g) {
                        quad_same_rec = false;
                    }
                } else {
                    quad_same_rec = false;
                }
            }
        }

        if (quad_same_rec && rec_grp >= 0) {
            const char * rec = fattn_sj_kvarn_rec(kv, rec_grp);
            half2 ktok[4], vs[4], vz[4];
            int tok[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (p[q] >= 0) {
                    tok[q]  = (p[q] - kv.S) % kv.G;
                    ktok[q] = __half2half2(__ldg((const half *) (rec + kv.k_tok)   + tok[q]));
                    vs[q]   = __half2half2(__ldg((const half *) (rec + kv.v_scale) + tok[q]));
                    vz[q]   = __half2half2(__ldg((const half *) (rec + kv.v_zero)  + tok[q]));
                } else {
                    tok[q]  = 0;
                    ktok[q] = make_half2(0.0f, 0.0f);
                    vs[q]   = make_half2(0.0f, 0.0f);
                    vz[q]   = make_half2(0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int pair = lane + iter * 32;
                const int d    = 2 * pair;
                const int kd   = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
                const half2 ks = __ldg((const half2 *) (rec + kv.k_scale) + kd / 2);
                const half2 kz = __ldg((const half2 *) (rec + kv.k_zero)  + kd / 2);
                const half2 vch = __halves2half2(
                    __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)),
                    __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (p[q] >= 0) {
                        const half2 kc = __halves2half2(
                            q4p_sj_code(rec, tok[q], d,     false),
                            q4p_sj_code(rec, tok[q], d + 1, false));
                        q4p_store_swz_h2(tile_K, r0 + q, pair, __hmul2(__hfma2(kc, ks, kz), ktok[q]));

                        const half2 vc = __halves2half2(
                            q4p_sj_code(rec + kv.v_payload, tok[q], d,     true),
                            q4p_sj_code(rec + kv.v_payload, tok[q], d + 1, true));
                        q4p_store_swz_h2(tile_V, r0 + q, pair, __hmul2(__hfma2(vc, vs[q], vz[q]), vch));
                    } else {
                        q4p_store_swz_h2(tile_K, r0 + q, pair, make_half2(0.0f, 0.0f));
                        q4p_store_swz_h2(tile_V, r0 + q, pair, make_half2(0.0f, 0.0f));
                    }
                }
            }
            continue;
        }

        // General per-row decode (sink, ring, resident map, or cross-record quad).
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int32_t pq = p[q];
            const int r = r0 + q;
            if (pq < 0) {
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int pair = lane + iter * 32;
                    q4p_store_swz_h2(tile_K, r, pair, make_half2(0.0f, 0.0f));
                    q4p_store_swz_h2(tile_V, r, pair, make_half2(0.0f, 0.0f));
                }
            } else if (pq >= kv.S && pq < kv.B) {
                const int group = (pq - kv.S) / kv.G;
                const int token = (pq - kv.S) % kv.G;
                const char * rec = fattn_sj_kvarn_rec(kv, group);
                if (kv.resident_map && kv.resident_map->ctl[3]) {
                    const int record = (int) ((rec - kv.body) / kv.rec_stride);
#pragma unroll
                    for (int iter = 0; iter < 4; ++iter) {
                        const int pair = lane + iter * 32;
                        q4p_store_swz_h2(tile_K, r, pair, q4p_sj_resident_pair<false>(kv, record, token, pair));
                        q4p_store_swz_h2(tile_V, r, pair, q4p_sj_resident_pair<true>(kv,  record, token, pair));
                    }
                } else {
                    const half2 ktok = __half2half2(__ldg((const half *) (rec + kv.k_tok)   + token));
                    const half2 vs   = __half2half2(__ldg((const half *) (rec + kv.v_scale) + token));
                    const half2 vz   = __half2half2(__ldg((const half *) (rec + kv.v_zero)  + token));
#pragma unroll
                    for (int iter = 0; iter < 4; ++iter) {
                        const int pair = lane + iter * 32;
                        const int d    = 2 * pair;
                        const int kd   = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
                        const half2 ks = __ldg((const half2 *) (rec + kv.k_scale) + kd / 2);
                        const half2 kz = __ldg((const half2 *) (rec + kv.k_zero)  + kd / 2);
                        const half2 kc = __halves2half2(
                            q4p_sj_code(rec, token, d,     false),
                            q4p_sj_code(rec, token, d + 1, false));
                        q4p_store_swz_h2(tile_K, r, pair, __hmul2(__hfma2(kc, ks, kz), ktok));

                        const half2 vc = __halves2half2(
                            q4p_sj_code(rec + kv.v_payload, token, d,     true),
                            q4p_sj_code(rec + kv.v_payload, token, d + 1, true));
                        const half2 vch = __halves2half2(
                            __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)),
                            __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)));
                        q4p_store_swz_h2(tile_V, r, pair, __hmul2(__hfma2(vc, vs, vz), vch));
                    }
                }
            } else {
                const int  row      = pq < kv.S ? pq : kv.S + (pq - kv.S) % kv.cap;
                const bool f16_sink = pq < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * kr = f16_sink ? fattn_sj_kvarn_sink_row(K_base, kv, k_row_stride, row, false) : K_base + (size_t) row * k_row_stride;
                const char * vr = f16_sink ? fattn_sj_kvarn_sink_row(V_base, kv, v_row_stride, row, true)  : V_base + (size_t) row * v_row_stride;
                const int tk = f16_sink ? GGML_TYPE_F16 : kv.type_k;
                const int tv = f16_sink ? GGML_TYPE_F16 : kv.type_v;
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int pair = lane + iter * 32;
                    q4p_store_swz_h2(tile_K, r, pair, fattn_sj_kvarn_ring_pair_warp(kr, pair, tk, tq6_mag));
                    q4p_store_swz_h2(tile_V, r, pair, fattn_sj_kvarn_ring_pair_warp(vr, pair, tv, tq6_mag));
                }
            }
        }
    }
}

#if defined(AMPERE_MMA_AVAILABLE)

template <int NTHREADS>
static __device__ __forceinline__ void q4p_issue_f16_tile(
        half2        * __restrict__ tile_dst,
        const half2  * __restrict__ src_h2,
        const int64_t               stride_h2,
        const int32_t * __restrict__ idx_arr,
        const bool                  active) {
    if (active) {
        const unsigned int dst32 = ggml_cuda_cvta_generic_to_shared(tile_dst);
        const int tid = threadIdx.y * 32 + threadIdx.x;
        // 32 rows * 32 16-byte chunks/row = 1024 chunks total.
#pragma unroll
        for (int t = tid; t < Q4P_FA_NBATCH * 32; t += NTHREADS) {
            const int r  = t >> 5;
            const int ch = t & 31;
            const int c  = ch * 4;
            const int32_t row_id = idx_arr[r];
            const int smem_off = swizzle_bytes<true, half2>(r, c, Q4P_FA_STRIDE_KV);
            if (row_id >= 0) {
                cp_async_cg_16<128>(dst32 + smem_off, src_h2 + (int64_t) row_id * stride_h2 + c);
            } else {
                *(uint4 *) ((char *) tile_dst + smem_off) = uint4{};
            }
        }
    }
    cp_async_commit_group();
}

// Compute KQ + online softmax + rescale VKQ_C for one 16-row strip, returning P_B for the PV MMA.
static __device__ __forceinline__ void q4p_mma_kq_softmax(
        const half2 * __restrict__ tile_K,
        const tile<8, 8, half2>    Q_B[16],
        tile<16, 8, float>         VKQ_C[16],
        float                      KQ_max[2],
        float                      KQ_rowsum[2],
        tile<8, 8, half2>        & P_B,
        const int                  row0,
        const uint32_t             strip_mask,
        const float                logit_softcap) {
    tile<16, 8, float> KQ_C; // zero-initialized
#pragma unroll
    for (int k_tile = 0; k_tile < 16; ++k_tile) {
        tile<16, 8, half2> K_A;
        load_ldmatrix<true>(K_A, tile_K, row0, k_tile * 8, Q4P_FA_STRIDE_KV);
        mma(KQ_C, K_A, Q_B[k_tile]);
    }

    if (logit_softcap != 0.0f) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            KQ_C.x[l] = logit_softcap * tanhf(KQ_C.x[l]);
        }
    }

    // Apply 16-bit strip visibility mask (covers both per-query mask bit and OOB/sentinel culling).
    const int i_lo = KQ_C.get_i(0); // lane / 4 in [0, 7]
    const int i_hi = KQ_C.get_i(2); // 8 + lane / 4 in [8, 15]
    const bool vis_lo = ((strip_mask >> i_lo) & 1u) != 0u;
    const bool vis_hi = ((strip_mask >> i_hi) & 1u) != 0u;
    if (!vis_lo) {
        KQ_C.x[0] = -INFINITY;
        KQ_C.x[1] = -INFINITY;
    }
    if (!vis_hi) {
        KQ_C.x[2] = -INFINITY;
        KQ_C.x[3] = -INFINITY;
    }

    // Online softmax update for both head columns owned by this lane.
    float KQ_max_new[2];
#pragma unroll
    for (int col = 0; col < 2; ++col) {
        float m = fmaxf(KQ_C.x[0 + col], KQ_C.x[2 + col]);
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        KQ_max_new[col] = fmaxf(KQ_max[col], m);
    }

#pragma unroll
    for (int col = 0; col < 2; ++col) {
        if (KQ_max_new[col] > -FLT_MAX / 2.0f) {
            const float diff  = KQ_max[col] - KQ_max_new[col];
            const float scale = (KQ_max[col] > -FLT_MAX / 2.0f && diff >= SOFTMAX_FTZ_THRESHOLD) ? expf(diff) : 0.0f;
            KQ_rowsum[col] *= scale;
#pragma unroll
            for (int c_tile = 0; c_tile < 16; ++c_tile) {
                VKQ_C[c_tile].x[0 + col] *= scale;
                VKQ_C[c_tile].x[2 + col] *= scale;
            }
            KQ_max[col] = KQ_max_new[col];

            const float p0 = vis_lo ? expf(KQ_C.x[0 + col] - KQ_max[col]) : 0.0f;
            const float p2 = vis_hi ? expf(KQ_C.x[2 + col] - KQ_max[col]) : 0.0f;
            KQ_C.x[0 + col] = p0;
            KQ_C.x[2 + col] = p2;
            KQ_rowsum[col] += p0 + p2;
        } else {
            KQ_C.x[0 + col] = 0.0f;
            KQ_C.x[2 + col] = 0.0f;
        }
    }

    P_B = get_transposed(get_half2(KQ_C));
}

static __device__ __forceinline__ void q4p_mma_pv(
        const half2 * __restrict__ tile_V,
        const tile<8, 8, half2>  & P_B,
        tile<16, 8, float>         VKQ_C[16],
        const int                  row0) {
#pragma unroll
    for (int c_tile = 0; c_tile < 16; ++c_tile) {
        tile<16, 8, half2> V_A;
        load_ldmatrix_trans<true>(V_A, tile_V, row0, c_tile * 8, Q4P_FA_STRIDE_KV);
        mma(VKQ_C[c_tile], V_A, P_B);
    }
}

#endif // AMPERE_MMA_AVAILABLE

template <int NCOLS1, bool IS_SJKVARN, bool ROT_Q>
static __global__ void __launch_bounds__((NCOLS1 == 1 ? 64 : (NCOLS1 <= 4 ? 128 : 256)), 2)
q4p_qsa_fattn_splitk_kernel(
        const char    * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const char    * __restrict__ mask_ptr,
        const int32_t * __restrict__ kv_rows_ptr,
        const int32_t * __restrict__ kv_counts_ptr,
        const char    * __restrict__ sj_body_ptr,
        const int32_t * __restrict__ sj_desc_ptr,
        float         * __restrict__ partial_O,
        float2        * __restrict__ partial_meta,
        const float                  scale,
        const float                  logit_softcap,
        const int                    n_q,
        const int                    n_head,
        const int                    hkv,
        const int                    gqa_ratio,
        const int                    n_kv_cache,
        const int                    n_res,
        const int                    n_splits,
        const int                    ntiles_gqa,
        const size_t                 nb01, const size_t nb02, const size_t nb03,
        const size_t                 nb11, const size_t nb12,
        const size_t                 nb21, const size_t nb22,
        const size_t                 nb31_w, const size_t nb33_w, const int mask_ne3) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int NWARPS   = (NCOLS1 == 1) ? 2 : (NCOLS1 <= 4 ? 4 : 8);
    constexpr int NP       = (NCOLS1 <= 2) ? 2 : 1;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int NCOLS    = NCOLS1 * Q4P_FA_NCOLS2;
    constexpr size_t MAIN_BYTES = (size_t) ((NCOLS * Q4P_FA_STRIDE_Q * sizeof(half2) > 32768)
        ? (NCOLS * Q4P_FA_STRIDE_Q * sizeof(half2))
        : (size_t(4) * Q4P_FA_NCOLS2 * Q4P_FA_COMB_STRIDE * sizeof(float)));

    extern __shared__ __align__(16) char smem_raw[];
    half2   * tile_Q      = (half2 *) smem_raw;
    half2   * tile_K      = (half2 *) smem_raw;
    half2   * tile_V      = tile_K + Q4P_FA_NBATCH * Q4P_FA_STRIDE_KV;
    char    * ctrl_base   = smem_raw + ((MAIN_BYTES + 15) & ~size_t(15));
    int32_t * s_idx       = (int32_t *) ctrl_base;                                    // [2][32] = 256 B
    uint32_t * s_mask     = (uint32_t *) (s_idx + 2 * Q4P_FA_NBATCH);                 // [2][8]  = 64 B
    int      * s_any_live = (int *) (s_mask + 2 * 8);                                 // [2]     = 8 B
    float2   * s_wmeta    = (float2 *) (s_any_live + 4);                              // [NWARPS * 8]

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int split_id = blockIdx.y;
    const int z_flat   = blockIdx.z;
    const int slice    = z_flat / (hkv * ntiles_gqa);
    const int rem_z    = z_flat % (hkv * ntiles_gqa);
    const int z_KV     = rem_z / ntiles_gqa;
    const int zt_gqa   = rem_z % ntiles_gqa;
    const int zt_Q     = z_KV * gqa_ratio + zt_gqa * Q4P_FA_NCOLS2;

    const int cnt         = kv_counts_ptr ? max(0, min(n_res, __ldg(kv_counts_ptr + slice))) : n_res;
    const int iter_k_live = (cnt + Q4P_FA_NBATCH - 1) / Q4P_FA_NBATCH;
    const int kb_start    = (split_id * iter_k_live) / n_splits;
    const int kb_stop     = ((split_id + 1) * iter_k_live) / n_splits;

    // Fast exit for empty splits (marks rowsum == 0.0f so merge skips without reading partial_O).
    if (kb_start >= kb_stop) {
        const int tid = warp * 32 + lane;
        for (int jc = tid; jc < NCOLS; jc += NTHREADS) {
            const int j = jc / Q4P_FA_NCOLS2;
            const int c = jc % Q4P_FA_NCOLS2;
            if (j < n_q && zt_gqa * Q4P_FA_NCOLS2 + c < gqa_ratio) {
                const int head = zt_Q + c;
                const int64_t row_out = ((int64_t) slice * n_q + j) * n_head + head;
                partial_meta[row_out * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    // 1. Load Q into tile_Q (applying optional SJ-KVaRN 256-pt Hadamard rotation in-register),
    //    then load per-warp Q_B[16] into registers.
    const char * Q_slice = Q_ptr + (size_t) slice * nb03;
    for (int jc = warp; jc < NCOLS; jc += NWARPS) {
        const int j = jc / Q4P_FA_NCOLS2;
        const int c = jc % Q4P_FA_NCOLS2;
        if (j < n_q && zt_gqa * Q4P_FA_NCOLS2 + c < gqa_ratio) {
            const float2 * q_row = (const float2 *) (Q_slice + (size_t) j * nb01 + (size_t) (zt_Q + c) * nb02);
            float2 v[4];
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                v[iter] = q_row[lane + iter * 32];
            }
            if constexpr (ROT_Q) {
                sj_kvarn_rot256_f2x4(v, lane);
            }
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                tile_Q[jc * Q4P_FA_STRIDE_Q + lane + iter * 32] = make_half2(v[iter].x * scale, v[iter].y * scale);
            }
        } else {
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                tile_Q[jc * Q4P_FA_STRIDE_Q + lane + iter * 32] = make_half2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    const int my_j    = warp / NP;
    const int my_part = warp % NP;
    tile<8, 8, half2> Q_B[16];
#pragma unroll
    for (int k_tile = 0; k_tile < 16; ++k_tile) {
        load_ldmatrix(Q_B[k_tile], tile_Q + my_j * Q4P_FA_NCOLS2 * Q4P_FA_STRIDE_Q + k_tile * 8, Q4P_FA_STRIDE_Q);
    }
    __syncthreads(); // tile_Q is dead; tile_K / tile_V now own smem_raw.

    tile<16, 8, float> VKQ_C[16]; // zero-initialized
    float KQ_max[2]    = { -FLT_MAX / 2.0f, -FLT_MAX / 2.0f };
    float KQ_rowsum[2] = { 0.0f, 0.0f };

    const int32_t  * rows_s   = kv_rows_ptr + (int64_t) slice * n_res;
    const uint32_t * mask_s   = mask_ptr ? ((const uint32_t *) mask_ptr + (size_t) (slice % mask_ne3) * nb33_w) : nullptr;
    const char     * K_head   = K_ptr + (size_t) z_KV * nb12;
    const char     * V_head   = V_ptr + (size_t) z_KV * nb22;

    fattn_sj_kvarn_ctx kv = {};
    int visible_end = n_kv_cache;
    float tq6_mag = 0.0f;
    if constexpr (IS_SJKVARN) {
        kv          = fattn_sj_kvarn_make_ctx(sj_body_ptr, sj_desc_ptr, z_KV, Q4P_FA_D, 4, 4, nb12, nb22);
        visible_end = max(0, sj_desc_ptr[GGML_SJKVARN_DESC_N]);
        tq6_mag     = TQ6_CENTROIDS[32 + lane];
    }

    auto load_tile_meta = [&](const int stage, const int kb) {
        if (warp == 0) {
            const int pos = kb * Q4P_FA_NBATCH + lane;
            int32_t idx = -1;
            if (pos < cnt) {
                const int32_t raw = __ldg(rows_s + pos);
                if (raw >= 0 && raw < visible_end) {
                    idx = raw;
                }
            }
            s_idx[stage * Q4P_FA_NBATCH + lane] = idx;
            const uint32_t vbits = __ballot_sync(0xffffffffu, idx >= 0);
            uint32_t mw = 0u;
            if (lane < NCOLS1) {
                if (lane < n_q) {
                    mw = mask_s ? (__ldg(mask_s + (size_t) lane * nb31_w + kb) & vbits) : vbits;
                }
                s_mask[stage * 8 + lane] = mw;
            }
            const uint32_t any_w = __ballot_sync(0xffffffffu, mw != 0u);
            if (lane == 0) {
                s_any_live[stage] = (any_w != 0u) ? 1 : 0;
            }
        }
    };

    if constexpr (!IS_SJKVARN) {
        // 2-stage cp.async pipeline for F16 KV (zero gather copy).
        const half2 * K_h2 = (const half2 *) K_head;
        const half2 * V_h2 = (const half2 *) V_head;
        const int64_t stride_K_h2 = (int64_t) (nb11 / sizeof(half2));
        const int64_t stride_V_h2 = (int64_t) (nb21 / sizeof(half2));

        load_tile_meta(0, kb_start);
        __syncthreads();
        q4p_issue_f16_tile<NTHREADS>(tile_K, K_h2, stride_K_h2, s_idx + 0, s_any_live[0] != 0);

        for (int kb = kb_start; kb < kb_stop; ++kb) {
            const int cur = (kb - kb_start) & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (kb + 1 < kb_stop);

            q4p_issue_f16_tile<NTHREADS>(tile_V, V_h2, stride_V_h2, s_idx + cur * Q4P_FA_NBATCH, s_any_live[cur] != 0);
            cp_async_wait_group<1>();
            __syncthreads();

            const uint32_t mw = (my_j < n_q) ? s_mask[cur * 8 + my_j] : 0u;
            tile<8, 8, half2> P_B[2 / NP];
            bool strip_live[2 / NP];
#pragma unroll
            for (int s = 0; s < 2 / NP; ++s) {
                const int strip = (NP == 2) ? my_part : s;
                const uint32_t sm = (mw >> (strip * 16)) & 0xffffu;
                strip_live[s] = (sm != 0u);
                if (strip_live[s]) {
                    q4p_mma_kq_softmax(tile_K, Q_B, VKQ_C, KQ_max, KQ_rowsum, P_B[s], strip * 16, sm, logit_softcap);
                }
            }

            if (has_nxt) {
                load_tile_meta(nxt, kb + 1);
            }
            __syncthreads(); // All warps done reading tile_K and writing s_idx[nxt].

            if (has_nxt) {
                q4p_issue_f16_tile<NTHREADS>(tile_K, K_h2, stride_K_h2, s_idx + nxt * Q4P_FA_NBATCH, s_any_live[nxt] != 0);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads(); // tile_V ready.

#pragma unroll
            for (int s = 0; s < 2 / NP; ++s) {
                if (strip_live[s]) {
                    const int strip = (NP == 2) ? my_part : s;
                    q4p_mma_pv(tile_V, P_B[s], VKQ_C, strip * 16);
                }
            }
            __syncthreads(); // All warps done reading tile_V.
        }
    } else {
        // Inline SJ-KVaRN 4/4 decode straight into swizzled tile_K/tile_V (zero global KV scratch).
        for (int kb = kb_start; kb < kb_stop; ++kb) {
            load_tile_meta(0, kb);
            __syncthreads();
            if (s_any_live[0] == 0) {
                __syncthreads();
                continue;
            }
            q4p_sj_decode_tile_smem<NWARPS>(K_head, V_head, kv, nb11, nb21, s_idx, tq6_mag, tile_K, tile_V);
            __syncthreads();

            const uint32_t mw = (my_j < n_q) ? s_mask[my_j] : 0u;
#pragma unroll
            for (int s = 0; s < 2 / NP; ++s) {
                const int strip = (NP == 2) ? my_part : s;
                const uint32_t sm = (mw >> (strip * 16)) & 0xffffu;
                if (sm != 0u) {
                    tile<8, 8, half2> P_B;
                    q4p_mma_kq_softmax(tile_K, Q_B, VKQ_C, KQ_max, KQ_rowsum, P_B, strip * 16, sm, logit_softcap);
                    q4p_mma_pv(tile_V, P_B, VKQ_C, strip * 16);
                }
            }
            __syncthreads();
        }
    }

    // Reduce partial KQ_rowsum across the 8 lanes sharing each head column (offset 16, 8, 4).
#pragma unroll
    for (int col = 0; col < 2; ++col) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            KQ_rowsum[col] += __shfl_xor_sync(0xffffffffu, KQ_rowsum[col], off);
        }
    }

    // Write partial outputs (combining NP == 2 warps in SMEM if needed, else direct global store).
    if constexpr (NP == 1) {
        if (my_j < n_q) {
            // Store VKQ_C[16] to partial_O directly: each lane owns (d, c) for 16*4 = 64 floats.
            const int c0 = 2 * (lane & 3);
            const int c1 = c0 + 1;
            const int d0 = lane >> 2;
            const bool valid0 = (zt_gqa * Q4P_FA_NCOLS2 + c0 < gqa_ratio);
            const bool valid1 = (zt_gqa * Q4P_FA_NCOLS2 + c1 < gqa_ratio);
            const int64_t row_out0 = ((int64_t) slice * n_q + my_j) * n_head + (zt_Q + c0);
            const int64_t row_out1 = ((int64_t) slice * n_q + my_j) * n_head + (zt_Q + c1);

            if (lane < 4) {
                if (valid0) {
                    partial_meta[row_out0 * n_splits + split_id] = make_float2(KQ_max[0], KQ_rowsum[0]);
                }
                if (valid1) {
                    partial_meta[row_out1 * n_splits + split_id] = make_float2(KQ_max[1], KQ_rowsum[1]);
                }
            }
            if (valid0 && KQ_rowsum[0] > 0.0f) {
                float * o0 = partial_O + (row_out0 * n_splits + split_id) * Q4P_FA_D;
#pragma unroll
                for (int ct = 0; ct < 16; ++ct) {
                    o0[ct * 16 + d0]     = VKQ_C[ct].x[0];
                    o0[ct * 16 + d0 + 8] = VKQ_C[ct].x[2];
                }
            }
            if (valid1 && KQ_rowsum[1] > 0.0f) {
                float * o1 = partial_O + (row_out1 * n_splits + split_id) * Q4P_FA_D;
#pragma unroll
                for (int ct = 0; ct < 16; ++ct) {
                    o1[ct * 16 + d0]     = VKQ_C[ct].x[1];
                    o1[ct * 16 + d0 + 8] = VKQ_C[ct].x[3];
                }
            }
        }
    } else {
        // NP == 2: spill each warp's 8 head columns into smem_raw (reusing tile_K/tile_V), then combine pair.
        float * s_comb = (float *) smem_raw;
        const int c0 = 2 * (lane & 3);
        const int c1 = c0 + 1;
        const int d0 = lane >> 2;
        if (lane < 4) {
            s_wmeta[warp * Q4P_FA_NCOLS2 + c0] = make_float2(KQ_max[0], KQ_rowsum[0]);
            s_wmeta[warp * Q4P_FA_NCOLS2 + c1] = make_float2(KQ_max[1], KQ_rowsum[1]);
        }
        float * my_buf0 = s_comb + (warp * Q4P_FA_NCOLS2 + c0) * Q4P_FA_COMB_STRIDE;
        float * my_buf1 = s_comb + (warp * Q4P_FA_NCOLS2 + c1) * Q4P_FA_COMB_STRIDE;
#pragma unroll
        for (int ct = 0; ct < 16; ++ct) {
            my_buf0[ct * 16 + d0]     = VKQ_C[ct].x[0];
            my_buf0[ct * 16 + d0 + 8] = VKQ_C[ct].x[2];
            my_buf1[ct * 16 + d0]     = VKQ_C[ct].x[1];
            my_buf1[ct * 16 + d0 + 8] = VKQ_C[ct].x[3];
        }
        __syncthreads();

        // Warp with my_part == 0 combines warps (my_j*2) and (my_j*2 + 1) and writes partial_O/meta.
        if (my_part == 0 && my_j < n_q) {
            const int w0 = my_j * 2;
            const int w1 = w0 + 1;
            for (int c = 0; c < Q4P_FA_NCOLS2; ++c) {
                if (zt_gqa * Q4P_FA_NCOLS2 + c >= gqa_ratio) {
                    break;
                }
                const float2 m0 = s_wmeta[w0 * Q4P_FA_NCOLS2 + c];
                const float2 m1 = s_wmeta[w1 * Q4P_FA_NCOLS2 + c];
                const bool has0 = m0.y > 0.0f;
                const bool has1 = m1.y > 0.0f;
                const int64_t row_out = ((int64_t) slice * n_q + my_j) * n_head + (zt_Q + c);
                if (!has0 && !has1) {
                    if (lane == 0) {
                        partial_meta[row_out * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
                    }
                    continue;
                }
                const float mmax = has0 && has1 ? fmaxf(m0.x, m1.x) : (has0 ? m0.x : m1.x);
                const float s0   = has0 ? expf(m0.x - mmax) : 0.0f;
                const float s1   = has1 ? expf(m1.x - mmax) : 0.0f;
                const float rsum = s0 * m0.y + s1 * m1.y;
                if (lane == 0) {
                    partial_meta[row_out * n_splits + split_id] = make_float2(mmax, rsum);
                }
                const float * b0 = s_comb + (w0 * Q4P_FA_NCOLS2 + c) * Q4P_FA_COMB_STRIDE;
                const float * b1 = s_comb + (w1 * Q4P_FA_NCOLS2 + c) * Q4P_FA_COMB_STRIDE;
                float * dst_o = partial_O + (row_out * n_splits + split_id) * Q4P_FA_D;
#pragma unroll
                for (int d = lane; d < Q4P_FA_D; d += 32) {
                    dst_o[d] = s0 * b0[d] + s1 * b1[d];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, kv_rows_ptr, kv_counts_ptr, sj_body_ptr, sj_desc_ptr,
        partial_O, partial_meta, scale, logit_softcap, n_q, n_head, hkv, gqa_ratio, n_kv_cache, n_res,
        n_splits, ntiles_gqa, nb01, nb02, nb03, nb11, nb12, nb21, nb22, nb31_w, nb33_w, mask_ne3);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// Bounded Split-K merge kernel (skips empty splits with rowsum == 0, supports sinks and fused
// SJ-KVaRN 256-pt output Hadamard rotation).
template <bool ROT_OUT>
static __global__ void __launch_bounds__(Q4P_FA_D, 1) q4p_qsa_fattn_merge_kernel(
        const float  * __restrict__ partial_O,
        const float2 * __restrict__ partial_meta,
        const float  * __restrict__ sinks_ptr,
        float        * __restrict__ dst_ptr,
        const int                   n_splits) {
    const int n_q    = gridDim.x;
    const int n_head = gridDim.y;
    const int j      = blockIdx.x;
    const int head   = blockIdx.y;
    const int slice  = blockIdx.z;
    const int tid    = threadIdx.x;

    const int64_t row_out = ((int64_t) slice * n_q + j) * n_head + head;
    const float  * o_row  = partial_O    + row_out * n_splits * Q4P_FA_D;
    const float2 * m_row  = partial_meta + row_out * n_splits;
    float        * dst    = dst_ptr      + row_out * Q4P_FA_D;

    extern __shared__ float2 s_meta[];
    for (int i = tid; i < 2 * n_splits; i += Q4P_FA_D) {
        ((float *) s_meta)[i] = ((const float *) m_row)[i];
    }
    __syncthreads();

    float kqmax = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        if (s_meta[s].y > 0.0f) {
            kqmax = fmaxf(kqmax, s_meta[s].x);
        }
    }
    if (sinks_ptr != nullptr) {
        kqmax = fmaxf(kqmax, sinks_ptr[head]);
    }

    float num = 0.0f;
    float den = 0.0f;
    if (kqmax > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const float2 m = s_meta[s];
            if (m.y > 0.0f) {
                const float w = expf(m.x - kqmax);
                num += w * o_row[(size_t) s * Q4P_FA_D + tid];
                den += w * m.y;
            }
        }
        if (sinks_ptr != nullptr) {
            den += expf(sinks_ptr[head] - kqmax);
        }
    }

    float out_val = (den > 0.0f) ? (num / den) : 0.0f;
    if constexpr (ROT_OUT) {
        __shared__ float rot_buf[Q4P_FA_D];
        out_val = sj_kvarn_rot256_block(out_val, tid, rot_buf);
    }
    dst[tid] = out_val;
}

static int q4p_fattn_choose_splits(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    const int nsm        = ggml_cuda_info().devices[device].nsm;
    const int n_q        = (int) Q->ne[1];
    const int n_head     = (int) Q->ne[2];
    const int n_slices   = (int) Q->ne[3];
    const int hkv        = (int) K->ne[2];
    const int gqa_ratio  = n_head / hkv;
    const int ntiles_gqa = (gqa_ratio + Q4P_FA_NCOLS2 - 1) / Q4P_FA_NCOLS2;
    const int ntiles_out = std::max(1, n_slices * hkv * ntiles_gqa);
    const int ntiles_kv  = std::max(1, (int) ((kv_rows->ne[0] + Q4P_FA_NBATCH - 1) / Q4P_FA_NBATCH));

    // Target 2 CTAs/SM (1 full 2-CTA wave across all SMs, zero tail wave), bounded by 16 MiB partial scratch.
    int n_splits = std::max(1, (nsm * 2) / ntiles_out);
    n_splits = std::min(n_splits, std::min(128, ntiles_kv));
    const size_t per_split_bytes = (size_t) n_slices * n_q * n_head * (Q4P_FA_D * sizeof(float) + sizeof(float2));
    while (n_splits > 1 && (size_t) n_splits * per_split_bytes > (size_t(16) << 20)) {
        n_splits = std::max(1, n_splits / 2);
    }
    return n_splits;
}

static size_t q4p_fattn_partial_bytes(const ggml_tensor * dst, const int n_splits) {
    const ggml_tensor * Q = dst->src[0];
    const size_t n_rows   = (size_t) Q->ne[3] * Q->ne[1] * Q->ne[2];
    const size_t o_bytes  = GGML_PAD(n_rows * (size_t) n_splits * Q4P_FA_D * sizeof(float), 128);
    const size_t m_bytes  = GGML_PAD(n_rows * (size_t) n_splits * sizeof(float2), 128);
    return o_bytes + m_bytes;
}

template <int NCOLS1, bool IS_SJKVARN, bool ROT_Q>
static void q4p_launch_fattn_splitk_case(
        const ggml_tensor * dst,
        float             * partial_O,
        float2            * partial_meta,
        const int           n_splits,
        const float         scale,
        const float         logit_softcap,
        cudaStream_t        stream) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    constexpr int NWARPS = (NCOLS1 == 1) ? 2 : (NCOLS1 <= 4 ? 4 : 8);
    constexpr int NCOLS  = NCOLS1 * Q4P_FA_NCOLS2;
    constexpr size_t MAIN_BYTES = (size_t) ((NCOLS * Q4P_FA_STRIDE_Q * sizeof(half2) > 32768)
        ? (NCOLS * Q4P_FA_STRIDE_Q * sizeof(half2))
        : (size_t(4) * Q4P_FA_NCOLS2 * Q4P_FA_COMB_STRIDE * sizeof(float)));
    const size_t smem_bytes = ((MAIN_BYTES + 15) & ~size_t(15))
        + (2 * Q4P_FA_NBATCH) * sizeof(int32_t)
        + (2 * 8) * sizeof(uint32_t)
        + 4 * sizeof(int)
        + (NWARPS * Q4P_FA_NCOLS2) * sizeof(float2);

    const int n_q        = (int) Q->ne[1];
    const int n_head     = (int) Q->ne[2];
    const int n_slices   = (int) Q->ne[3];
    const int hkv        = (int) K->ne[2];
    const int gqa_ratio  = n_head / hkv;
    const int ntiles_gqa = (gqa_ratio + Q4P_FA_NCOLS2 - 1) / Q4P_FA_NCOLS2;

    const dim3 grid(1, n_splits, n_slices * hkv * ntiles_gqa);
    const dim3 block(32, NWARPS, 1);

    q4p_qsa_fattn_splitk_kernel<NCOLS1, IS_SJKVARN, ROT_Q><<<grid, block, smem_bytes, stream>>>(
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask ? (const char *) mask->data : nullptr,
        (const int32_t *) kv_rows->data,
        counts ? (const int32_t *) counts->data : nullptr,
        IS_SJKVARN ? ggml_cuda_qsa_resident_body(dst->src[5]) : nullptr,
        IS_SJKVARN ? (const int32_t *) dst->src[6]->data : nullptr,
        partial_O,
        partial_meta,
        scale,
        logit_softcap,
        n_q, n_head, hkv, gqa_ratio,
        (int) K->ne[1], (int) kv_rows->ne[0], n_splits, ntiles_gqa,
        Q->nb[1], Q->nb[2], Q->nb[3],
        K->nb[1], K->nb[2],
        V->nb[1], V->nb[2],
        mask ? (mask->nb[1] / sizeof(uint32_t)) : 0,
        mask ? (mask->nb[3] / sizeof(uint32_t)) : 0,
        mask ? (int) mask->ne[3] : 1);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Part 3: Multi-CTA Exact Radix Split Top-K for Wide Rows (ncols > 32768, k <= 64)
// ============================================================================
// Replaces the 1-CTA/row topk_ampere_stream_kernel on 248K verify / 65K draft vocab
// logits. Partitioning into ascending column tiles and emitting each tile's top-k in
// strictly ascending column order keeps the merged candidate stream strictly ascending
// in global column index, so Stage 2 breaks ties by lowest column and emits strictly
// ascending indices bit-for-bit identical to topk_ampere_stream_kernel.

template <int BLOCK, int PER>
static __global__ void __launch_bounds__(BLOCK, 2) q4p_vocab_topk_stage1_kernel(
        const float * __restrict__ src,
        uint32_t    * __restrict__ cand_key,
        int32_t     * __restrict__ cand_col,
        const int                  ncols,
        const int                  n_tiles,
        const int                  k) {
    static_assert(BLOCK == 256, "q4p_vocab_topk_stage1_kernel expects BLOCK=256");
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
static __global__ void __launch_bounds__(BLOCK, 2) q4p_vocab_topk_stage2_kernel(
        const uint32_t * __restrict__ cand_key,
        const int32_t  * __restrict__ cand_col,
        int            * __restrict__ dst,
        const int                     n_cand,
        const int                     k) {
    static_assert(BLOCK == 256, "q4p_vocab_topk_stage2_kernel expects BLOCK=256");
    constexpr int W    = BLOCK / 32;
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

    hist[tid] = 0;
    __syncthreads();

    const int w_i0 = warp * (32 * PER);
    uint32_t keys[PER];
    int32_t  cols[PER];
    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int     idx = w_i0 + 32 * j + lane;
        const int32_t col = idx < n_cand ? in_col[idx] : -1;
        const bool    in  = col >= 0;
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
        // Tile 0 always has tile_cols >= 1024 >= k valid entries in in_col[0..k-1].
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
            hist[tid] = 0;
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
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = cols[j];
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
}

} // namespace

bool ggml_cuda_q4p_qsa_topk_rows_packed_no_glob(const ggml_tensor * dst) {
    if (!ggml_cuda_q4p_qsatopk_enabled()) {
        return false;
    }
    return q4p_topk_rows_packed_node_ok(dst);
}

bool ggml_cuda_try_q4p_qsa_topk_rows_packed(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         node_idx) {
    if (!ggml_cuda_q4p_qsatopk_enabled() || node_idx + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * tk_node = cgraph->nodes[node_idx];
    const ggml_tensor * pk_node = cgraph->nodes[node_idx + 1];
    if (tk_node->op != GGML_OP_TOP_K || pk_node->op != GGML_OP_TOP_K_ROWS_PACKED) {
        return false;
    }
    if (pk_node->src[0] != tk_node || pk_node->src[1] != tk_node->src[0] ||
            pk_node->src[2] == tk_node || pk_node->src[3] == tk_node) {
        return false;
    }
    if (!q4p_topk_rows_packed_node_ok(pk_node)) {
        return false;
    }

    const ggml_tensor * score = tk_node->src[0];
    const int64_t ncols = score->ne[0];
    const int64_t nrows = ggml_nrows(score);
    const int64_t k_top = tk_node->ne[0];
    if (ncols <= 0 || k_top <= 0 || k_top > ncols || ncols > INT_MAX || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }

    const q4p_topk_rows_params p = q4p_make_params(pk_node);
    const bool emit_bits = ggml_get_op_params_i32(pk_node, 3) != 0;
    const float * src = (const float *) score->data;
    int32_t * tk_dst  = (int32_t *) tk_node->data;
    cudaStream_t stream = ctx.stream();

    static std::atomic<bool> logged_topk{false};
    if (!logged_topk.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P_QSATOPK] fused pool radix top-k engaged (ncols=%lld, k=%lld, nrows=%lld, n_group=%d, kpool=%d)\n",
            (long long) ncols, (long long) k_top, (long long) nrows, p.n_group, p.kpool);
    }

    if (p.n_group == 1) {
        q4p_launch_topk_dispatch<true>(src, tk_dst, (int) ncols, (int) nrows, (int) k_top, p, emit_bits, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // n_group in 2..8:
    // Kernel 1: 1 CTA per query row runs fast block-level radix top-k -> writes tk_dst (L2-resident, <= 64 KiB).
    q4p_launch_topk_dispatch<false>(src, tk_dst, (int) ncols, (int) nrows, (int) k_top, p, false, stream);
    CUDA_CHECK(cudaGetLastError());

    // Kernel 2: 1 CTA per group runs pool-level SMEM bitmask union -> emits out_rows, out_bits, out_counts.
    constexpr int UBLOCK = 1024;
    const int n_vis_words = ((p.n_pick + 3) >> 2);
    const size_t u_smem = ((size_t) ((n_vis_words + 3) & ~3) + (UBLOCK / 32)
        + 3 * (size_t) (Q4P_MAX_GROUP * Q4P_MAX_EXTRA) + 8) * sizeof(uint32_t);
    if (u_smem > 48 * 1024) {
        static std::atomic<size_t> max_u_smem[GGML_CUDA_MAX_DEVICES][2];
        const int id = ctx.device;
        const int eb = emit_bits ? 1 : 0;
        if (max_u_smem[id][eb].load(std::memory_order_acquire) < u_smem) {
            if (emit_bits) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(q4p_qsa_pool_union_emit_kernel<UBLOCK, true>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) u_smem));
            } else {
                CUDA_CHECK(cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(q4p_qsa_pool_union_emit_kernel<UBLOCK, false>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) u_smem));
            }
            max_u_smem[id][eb].store(u_smem, std::memory_order_release);
        }
    }
    if (emit_bits) {
        q4p_qsa_pool_union_emit_kernel<UBLOCK, true><<<p.n_groups, UBLOCK, u_smem, stream>>>(p);
    } else {
        q4p_qsa_pool_union_emit_kernel<UBLOCK, false><<<p.n_groups, UBLOCK, u_smem, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_q4p_qsa_fattn_supported(int device, const ggml_tensor * dst) {
    if (!ggml_cuda_q4p_qsatopk_enabled() || !dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * body    = dst->src[5];
    const ggml_tensor * desc    = dst->src[6];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    if (!Q || !K || !V || !kv_rows) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!ampere_mma_available(cc)) {
        return false;
    }
    // Decode/verify widths T = 1..8 only; prefill stays on existing routes.
    if (Q->ne[1] < 1 || Q->ne[1] > 8 || Q->ne[3] < 1 || Q->ne[3] > 32) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            Q->nb[0] != sizeof(float) || (Q->nb[1] % 8) != 0 || (Q->nb[2] % 8) != 0 ||
            (Q->ne[3] > 1 && (Q->nb[3] % 8) != 0) || !ggml_is_contiguous(dst) ||
            Q->ne[0] != Q4P_FA_D || K->ne[0] != Q4P_FA_D || V->ne[0] != Q4P_FA_D || dst->ne[0] != Q4P_FA_D) {
        return false;
    }
    if (K->ne[2] <= 0 || K->ne[2] > 65535 || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
            K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (dst->src[7] != nullptr || (dst->src[8] != nullptr && counts == nullptr) ||
            ggml_flash_attn_ext_get_lsa_block(dst) != 0 ||
            ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
        return false;
    }
    if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[0] <= 0 || kv_rows->ne[0] % Q4P_FA_NBATCH != 0 || kv_rows->ne[1] != Q->ne[3]) {
        return false;
    }
    if (counts && (counts->type != GGML_TYPE_I32 || !ggml_is_contiguous(counts) || ggml_nelements(counts) != Q->ne[3])) {
        return false;
    }
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != Q->ne[2])) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_I32 || mask->ne[2] != 1 ||
                (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
                mask->ne[1] < Q->ne[1] || mask->ne[0] * 32 < kv_rows->ne[0] ||
                (mask->nb[1] & 3) != 0 || (mask->ne[3] > 1 && (mask->nb[3] & 3) != 0)) {
            return false;
        }
    }

    const bool is_sj = (desc != nullptr);
    if (is_sj) {
        if (!body || ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) ||
                ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32 ||
                ggml_get_op_params_i32(dst, 6) <= 0) {
            return false;
        }
        if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) || V->type != K->type) {
            return false;
        }
        if (ggml_cuda_fattn_sj_kvarn_rot(dst) && !ggml_cuda_fattn_sj_kvarn_rot_q_aligned(Q)) {
            return false;
        }
    } else {
        if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
            return false;
        }
        if ((K->nb[1] % 16) != 0 || (V->nb[1] % 16) != 0 ||
                (K->nb[2] % 16) != 0 || (V->nb[2] % 16) != 0) {
            return false;
        }
    }
    return true;
}

size_t ggml_cuda_q4p_qsa_fattn_alloc_size(int device, const ggml_tensor * dst) {
    if (!ggml_cuda_q4p_qsa_fattn_supported(device, dst)) {
        return ggml_nbytes(dst);
    }
    const int n_splits = q4p_fattn_choose_splits(device, dst);
    return GGML_PAD(ggml_nbytes(dst), 128) + q4p_fattn_partial_bytes(dst, n_splits);
}

bool ggml_cuda_q4p_qsa_fattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_q4p_qsa_fattn_supported(ctx.device, dst)) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * sinks   = dst->src[4];
    const bool          is_sj   = (dst->src[6] != nullptr);
    const bool          rot_sj  = is_sj && ggml_cuda_fattn_sj_kvarn_rot(dst);

    if (((uintptr_t) Q->data % 8) != 0) {
        return false;
    }
    if (!is_sj && (((uintptr_t) K->data % 16) != 0 || ((uintptr_t) V->data % 16) != 0)) {
        return false;
    }

    if (is_sj) {
        ggml_cuda_qsa_clock_prepare(ctx, dst);
    }

    const int n_splits = q4p_fattn_choose_splits(ctx.device, dst);
    const size_t n_rows  = (size_t) Q->ne[3] * Q->ne[1] * Q->ne[2];
    const size_t o_bytes = GGML_PAD(n_rows * (size_t) n_splits * Q4P_FA_D * sizeof(float), 128);
    const size_t need    = q4p_fattn_partial_bytes(dst, n_splits);
    const size_t dst_off = GGML_PAD(ggml_nbytes(dst), 128);

    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr &&
                          ((uintptr_t) dst->data % 128) == 0 &&
                          dst_off + need <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<char> scratch_pool(ctx.pool());
    char * scratch = reserved ? ((char *) dst->data + dst_off) : scratch_pool.alloc(need);

    float  * partial_O    = (float *) scratch;
    float2 * partial_meta = (float2 *) (scratch + o_bytes);

    float scale = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    static std::atomic<bool> logged_fa{false};
    if (!logged_fa.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P_QSATOPK] direct Split-K pool attention engaged (sj=%d, rot=%d, n_q=%lld, hkv=%lld, gqa=%lld, n_splits=%d, type=%s)\n",
            is_sj ? 1 : 0, rot_sj ? 1 : 0, (long long) Q->ne[1], (long long) K->ne[2],
            (long long) (Q->ne[2] / K->ne[2]), n_splits, ggml_type_name(K->type));
    }

    cudaStream_t stream = ctx.stream();
    const int n_q = (int) Q->ne[1];

    if (!is_sj) {
        if (n_q == 1) {
            q4p_launch_fattn_splitk_case<1, false, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q == 2) {
            q4p_launch_fattn_splitk_case<2, false, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q <= 4) {
            q4p_launch_fattn_splitk_case<4, false, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else {
            q4p_launch_fattn_splitk_case<8, false, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        }
    } else if (!rot_sj) {
        if (n_q == 1) {
            q4p_launch_fattn_splitk_case<1, true, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q == 2) {
            q4p_launch_fattn_splitk_case<2, true, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q <= 4) {
            q4p_launch_fattn_splitk_case<4, true, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else {
            q4p_launch_fattn_splitk_case<8, true, false>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        }
    } else {
        if (n_q == 1) {
            q4p_launch_fattn_splitk_case<1, true, true>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q == 2) {
            q4p_launch_fattn_splitk_case<2, true, true>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q <= 4) {
            q4p_launch_fattn_splitk_case<4, true, true>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else {
            q4p_launch_fattn_splitk_case<8, true, true>(dst, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        }
    }

    const dim3 merge_grid((unsigned) Q->ne[1], (unsigned) Q->ne[2], (unsigned) Q->ne[3]);
    const size_t merge_smem = (size_t) n_splits * sizeof(float2);
    if (rot_sj) {
        q4p_qsa_fattn_merge_kernel<true><<<merge_grid, Q4P_FA_D, merge_smem, stream>>>(
            partial_O, partial_meta, sinks ? (const float *) sinks->data : nullptr, (float *) dst->data, n_splits);
    } else {
        q4p_qsa_fattn_merge_kernel<false><<<merge_grid, Q4P_FA_D, merge_smem, stream>>>(
            partial_O, partial_meta, sinks ? (const float *) sinks->data : nullptr, (float *) dst->data, n_splits);
    }
    CUDA_CHECK(cudaGetLastError());
    if (is_sj) {
        ggml_cuda_kv_tier_page_ahead(ctx, dst);
    }
    return true;
}

bool ggml_cuda_q4p_top_k_split_try(
        ggml_cuda_pool & pool,
        const float    * src,
        int            * dst,
        int64_t          ncols,
        int64_t          nrows,
        int64_t          k,
        cudaStream_t     stream,
        bool             force) {
    if (!force && !ggml_cuda_q4p_qsatopk_enabled()) {
        return false;
    }
    if (ncols <= 32768 || ncols > INT_MAX || k < 1 || k > 64 || nrows < 1 || nrows > 65535) {
        return false;
    }

    constexpr int BLOCK = 256;
    const int max_tiles = std::min<int>(128, 4096 / (int) k);
    const int64_t min_tile_cols = (ncols + (int64_t) max_tiles - 1) / max_tiles;
    int tile_per = 4; // 1024 cols/tile
    if (min_tile_cols > (int64_t) BLOCK * 8) {
        tile_per = 16; // 4096 cols/tile
    } else if (min_tile_cols > (int64_t) BLOCK * 4) {
        tile_per = 8;  // 2048 cols/tile
    }
    const int64_t tile_cols = (int64_t) BLOCK * tile_per;
    const int64_t n_tiles   = (ncols + tile_cols - 1) / tile_cols;
    const int64_t n_cand    = n_tiles * k;
    if (n_tiles < 2 || n_tiles > 65535 || n_cand > 4096) {
        return false;
    }

    static std::atomic<bool> logged_vocab_topk{false};
    if (!logged_vocab_topk.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P_QSATOPK] multi-CTA split top-k engaged (ncols=%lld, nrows=%lld, k=%lld, n_tiles=%lld, tile_cols=%lld)\n",
            (long long) ncols, (long long) nrows, (long long) k, (long long) n_tiles, (long long) tile_cols);
    }

    ggml_cuda_pool_alloc<uint32_t> cand_key(pool, (size_t) nrows * (size_t) n_cand);
    ggml_cuda_pool_alloc<int32_t>  cand_col(pool, (size_t) nrows * (size_t) n_cand);

    const dim3 grid1((unsigned) n_tiles, (unsigned) nrows, 1);
    if (tile_per == 4) {
        q4p_vocab_topk_stage1_kernel<BLOCK, 4><<<grid1, BLOCK, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), (int) ncols, (int) n_tiles, (int) k);
    } else if (tile_per == 8) {
        q4p_vocab_topk_stage1_kernel<BLOCK, 8><<<grid1, BLOCK, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), (int) ncols, (int) n_tiles, (int) k);
    } else {
        q4p_vocab_topk_stage1_kernel<BLOCK, 16><<<grid1, BLOCK, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), (int) ncols, (int) n_tiles, (int) k);
    }

    if (n_cand <= BLOCK * 4) {
        q4p_vocab_topk_stage2_kernel<BLOCK, 4><<<(unsigned) nrows, BLOCK, 0, stream>>>(
            cand_key.get(), cand_col.get(), dst, (int) n_cand, (int) k);
    } else if (n_cand <= BLOCK * 8) {
        q4p_vocab_topk_stage2_kernel<BLOCK, 8><<<(unsigned) nrows, BLOCK, 0, stream>>>(
            cand_key.get(), cand_col.get(), dst, (int) n_cand, (int) k);
    } else {
        q4p_vocab_topk_stage2_kernel<BLOCK, 16><<<(unsigned) nrows, BLOCK, 0, stream>>>(
            cand_key.get(), cand_col.get(), dst, (int) n_cand, (int) k);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
