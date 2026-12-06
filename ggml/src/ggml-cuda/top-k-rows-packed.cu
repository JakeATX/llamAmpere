#include "top-k-rows-packed.cuh"
#include "top-k-ampere.cuh"
#include "qsa-topk-fattn.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int TOPK_ROWS_SMEM_SMALL_H    = 8192; // n_group <= 8: 41 KiB SMEM (2 CTAs/SM without opt-in)
constexpr int TOPK_ROWS_SMEM_SMALL_CAP  = 6144;
constexpr int TOPK_ROWS_SMEM_WIDE_H     = 4096; // 9..32 groups: 33 KiB SMEM (< 48 KiB default)
constexpr int TOPK_ROWS_SMEM_WIDE_CAP   = 3072;
constexpr int TOPK_ROWS_BLOCK_SIZE      = 256;

struct topk_rows_params {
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

static int64_t topk_rows_max_cells(const ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];
    const int64_t n_kv    = ggml_get_op_params_i32(dst, 0);
    const int64_t n_group = ggml_get_op_params_i32(dst, 2);
    const int64_t kpool   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    return std::min<int64_t>(n_kv, n_group * (top_k->ne[0] * kpool + n_extra));
}

static void topk_rows_glob_plan(
        const int64_t n_groups,
        const int64_t max_cells,
        int64_t     & h_glob,
        int64_t     & n_workers) {
    h_glob = 1024;
    while (h_glob < max_cells * 2) {
        h_glob <<= 1;
    }
    const int64_t slot_bytes = h_glob * 2 * (int64_t) sizeof(uint32_t);
    const int64_t max_w = std::max<int64_t>(1, std::min<int64_t>(64, (16LL << 20) / slot_bytes));
    n_workers = std::min<int64_t>(n_groups, max_w);
}

static __device__ __forceinline__ bool topk_rows_hash_insert(
        uint32_t * __restrict__ keys,
        uint32_t * __restrict__ mwords,
        const int               H,
        const bool              byte_masks,
        const int32_t           c,
        const int32_t           n_kv,
        const uint32_t          gbit,
        int      * __restrict__ s_uniq,
        int      * __restrict__ s_overflow,
        const int               uniq_cap) {
    if (c < 0 || c >= n_kv) {
        return true;
    }
    uint32_t slot = ((uint32_t) c * 2654435761u) & (uint32_t) (H - 1);
    bool found = false;
    for (int step = 0; step < H; ++step) {
        if (s_overflow && *s_overflow) {
            return false;
        }
        uint32_t prev = keys[slot];
        if (prev == (uint32_t) c) {
            found = true;
            break;
        }
        if (prev == 0xFFFFFFFFu) {
            prev = atomicCAS(&keys[slot], 0xFFFFFFFFu, (uint32_t) c);
            if (prev == 0xFFFFFFFFu) {
                const int u = atomicAdd(s_uniq, 1);
                if (s_overflow && u >= uniq_cap) {
                    atomicExch(s_overflow, 1);
                    return false;
                }
                found = true;
                break;
            }
            if (prev == (uint32_t) c) {
                found = true;
                break;
            }
        }
        slot = (slot + 1u) & (uint32_t) (H - 1);
    }
    if (!found) {
        if (s_overflow) {
            atomicExch(s_overflow, 1);
        }
        return false;
    }
    if (byte_masks) {
        atomicOr(&mwords[slot >> 2], gbit << ((slot & 3u) * 8u));
    } else {
        atomicOr(&mwords[slot], gbit);
    }
    return true;
}

template <int BLOCK, bool byte_masks, bool emit_bits>
static __device__ __forceinline__ void topk_rows_populate_and_emit(
        const topk_rows_params  p,
        const int64_t           grp,
        const int               H,
        const int               uniq_cap,
        uint32_t * __restrict__ s_keys,
        uint32_t * __restrict__ s_mwords,
        int      * __restrict__ s_warp,
        int      * __restrict__ s_uniq,
        int      * __restrict__ s_overflow) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint8_t * s_mbytes = reinterpret_cast<uint8_t *>(s_mwords);

    for (int i = tid; i < H; i += BLOCK) {
        s_keys[i] = 0xFFFFFFFFu;
    }
    const int mw_len = byte_masks ? (H >> 2) : H;
    for (int i = tid; i < mw_len; i += BLOCK) {
        s_mwords[i] = 0u;
    }
    if (tid == 0) {
        *s_uniq = 0;
        if (s_overflow) {
            *s_overflow = 0;
        }
    }
    __syncthreads();

    const int64_t i3  = grp / ((int64_t) p.ne2 * p.n_grp1);
    const int64_t rem = grp % ((int64_t) p.ne2 * p.n_grp1);
    const int64_t i2  = rem / p.n_grp1;
    const int64_t g1  = rem % p.n_grp1;

    const int64_t pool_per_row = (int64_t) p.K * p.kpool;
    const int64_t total_pool   = (int64_t) p.n_group * pool_per_row;
    for (int64_t idx = tid; idx < total_pool; idx += BLOCK) {
        if (s_overflow && *s_overflow) {
            break;
        }
        const int32_t g   = (int32_t) (idx / pool_per_row);
        const int64_t r0  = idx - (int64_t) g * pool_per_row;
        const int32_t k   = (int32_t) (r0 / p.kpool);
        const int32_t m   = (int32_t) (r0 - (int64_t) k * p.kpool);
        const int64_t q1  = g1 * p.n_group + g;

        const int32_t * tk_row = p.top_k + q1 * p.sk1 + i2 * p.sk2 + i3 * p.sk3;
        const int32_t   id     = tk_row[k];
        if (id < 0 || id >= p.n_pick) {
            continue;
        }
        if (p.score) {
            const float * sc_row = p.score + q1 * p.ss1 + i2 * p.ss2 + i3 * p.ss3;
            if (!(sc_row[id] > -INFINITY)) {
                continue;
            }
        }
        const int32_t c = p.blocks ? p.blocks[(int64_t) id * p.sb1 + m] : id;
        topk_rows_hash_insert(s_keys, s_mwords, H, byte_masks, c, p.n_kv, 1u << g, s_uniq, s_overflow, uniq_cap);
    }

    if (p.extra && p.n_extra > 0) {
        const int64_t total_extra = (int64_t) p.n_group * p.n_extra;
        for (int64_t idx = tid; idx < total_extra; idx += BLOCK) {
            if (s_overflow && *s_overflow) {
                break;
            }
            const int32_t g  = (int32_t) (idx / p.n_extra);
            const int32_t e  = (int32_t) (idx - (int64_t) g * p.n_extra);
            const int64_t q1 = g1 * p.n_group + g;
            const int32_t * ex_row = p.extra + q1 * p.se1 + i2 * p.se2 + i3 * p.se3;
            topk_rows_hash_insert(s_keys, s_mwords, H, byte_masks, ex_row[e], p.n_kv, 1u << g, s_uniq, s_overflow, uniq_cap);
        }
    }
    __syncthreads();

    if (s_overflow && *s_overflow) {
        if (tid == 0) {
            p.out_counts[grp] = -1;
        }
        return;
    }

    const int n_uniq = *s_uniq;
    int32_t * dst_r  = p.out_rows + grp * p.n_res;

    if (n_uniq == 0) {
        for (int i = tid; i < p.n_res; i += BLOCK) {
            dst_r[i] = -1;
        }
        if (tid == 0) {
            p.out_counts[grp] = 0;
        }
        if constexpr (emit_bits) {
            const int w_row = p.n_res / 32;
            uint32_t * grp_bits = p.out_bits + grp * p.n_group * w_row;
            for (int i = tid; i < p.n_group * w_row; i += BLOCK) {
                grp_bits[i] = 0u;
            }
        }
        return;
    }

    // In-place left-to-right compaction in BLOCK-wide chunks:
    // Every chunk reads [s0, s0+BLOCK) into registers before scanning, then writes strictly to indices <= write_base + BLOCK - 1 < s0 + BLOCK.
    int write_base = 0;
    for (int s0 = 0; s0 < H && write_base < n_uniq; s0 += BLOCK) {
        const int      s     = s0 + tid;
        const uint32_t k_val = s_keys[s];
        const uint32_t m_val = byte_masks ? (uint32_t) s_mbytes[s] : s_mwords[s];
        const bool     occ   = (k_val != 0xFFFFFFFFu);
        int            chunk_total = 0;
        const int      excl  = topk_ampere_scan_excl<BLOCK>(occ ? 1 : 0, s_warp, &chunk_total);
        if (occ) {
            const int w = write_base + excl;
            s_keys[w] = k_val;
            if constexpr (byte_masks) {
                s_mbytes[w] = (uint8_t) m_val;
            } else {
                s_mwords[w] = m_val;
            }
        }
        write_base += chunk_total;
        __syncthreads();
    }

    int p2 = 1;
    while (p2 < n_uniq) {
        p2 <<= 1;
    }
    for (int i = n_uniq + tid; i < p2; i += BLOCK) {
        s_keys[i] = 0xFFFFFFFFu;
        if constexpr (byte_masks) {
            s_mbytes[i] = 0u;
        } else {
            s_mwords[i] = 0u;
        }
    }
    __syncthreads();

    for (int k_sub = 2; k_sub <= p2; k_sub <<= 1) {
        for (int j = k_sub >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < p2; idx += BLOCK) {
                const int partner = idx ^ j;
                if (partner > idx) {
                    const uint32_t ka = s_keys[idx];
                    const uint32_t kb = s_keys[partner];
                    const bool asc = ((idx & k_sub) == 0);
                    if (asc ? (ka > kb) : (ka < kb)) {
                        s_keys[idx]     = kb;
                        s_keys[partner] = ka;
                        if constexpr (byte_masks) {
                            const uint8_t ma = s_mbytes[idx];
                            const uint8_t mb = s_mbytes[partner];
                            s_mbytes[idx]     = mb;
                            s_mbytes[partner] = ma;
                        } else {
                            const uint32_t ma = s_mwords[idx];
                            const uint32_t mb = s_mwords[partner];
                            s_mwords[idx]     = mb;
                            s_mwords[partner] = ma;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const int cnt = min(n_uniq, p.n_res);
    for (int i = tid; i < p.n_res; i += BLOCK) {
        dst_r[i] = (i < cnt) ? (int32_t) s_keys[i] : -1;
    }
    if (tid == 0) {
        p.out_counts[grp] = cnt;
    }

    if constexpr (emit_bits) {
        const int w_row = p.n_res / 32;
        uint32_t * grp_bits = p.out_bits + grp * p.n_group * w_row;
        for (int gw = warp; gw < p.n_group * w_row; gw += BLOCK / 32) {
            const int g = gw / w_row;
            const int w = gw - g * w_row;
            const int i = w * 32 + lane;
            bool vis = false;
            if (i < cnt) {
                const uint32_t m = byte_masks ? (uint32_t) s_mbytes[i] : s_mwords[i];
                vis = ((m >> g) & 1u) != 0u;
            }
            const uint32_t word = __ballot_sync(0xffffffffu, vis);
            if (lane == 0) {
                grp_bits[gw] = word;
            }
        }
    }
}

template <int H, int CAP, bool byte_masks, bool emit_bits>
static __global__ void __launch_bounds__(TOPK_ROWS_BLOCK_SIZE) top_k_rows_packed_smem_kernel(
        const topk_rows_params p) {
    __shared__ uint32_t s_keys[H];
    __shared__ uint32_t s_mwords[byte_masks ? (H / 4) : H];
    __shared__ int      s_warp[TOPK_ROWS_BLOCK_SIZE / 32];
    __shared__ int      s_uniq;
    __shared__ int      s_overflow;

    const int64_t grp = blockIdx.x;
    if (grp >= p.n_groups) {
        return;
    }
    topk_rows_populate_and_emit<TOPK_ROWS_BLOCK_SIZE, byte_masks, emit_bits>(
        p, grp, H, CAP, s_keys, s_mwords, s_warp, &s_uniq, &s_overflow);
}

template <bool emit_bits>
static __global__ void __launch_bounds__(TOPK_ROWS_BLOCK_SIZE, 1) top_k_rows_packed_glob_kernel(
        const topk_rows_params  p,
        uint32_t * __restrict__ glob_buf,
        const int               H_glob) {
    __shared__ int s_warp[TOPK_ROWS_BLOCK_SIZE / 32];
    __shared__ int s_uniq;

    uint32_t * g_keys   = glob_buf + (size_t) blockIdx.x * H_glob * 2;
    uint32_t * g_mwords = g_keys + H_glob;

    for (int64_t grp = blockIdx.x; grp < p.n_groups; grp += gridDim.x) {
        if (p.out_counts[grp] < 0) {
            topk_rows_populate_and_emit<TOPK_ROWS_BLOCK_SIZE, false, emit_bits>(
                p, grp, H_glob, H_glob, g_keys, g_mwords, s_warp, &s_uniq, nullptr);
            __syncthreads();
        }
    }
}

template <int BLOCK, int PER, int BINS, bool emit_bits>
static __global__ void __launch_bounds__(BLOCK, 1) qsa_topk_to_rows_fused_reg_kernel(
        const float * __restrict__ src,
        int32_t     *              tk_dst,
        const int                  ncols,
        const int                  k_top,
        const topk_rows_params     p) {
    constexpr int W          = BLOCK / 32;
    constexpr int BPT        = BINS / BLOCK;
    constexpr int NUM_PASSES = (BINS == 256) ? 4 : 3;
    constexpr int REG_KEYS   = (PER == 64) ? 48 : PER;
    constexpr int SMEM_KEYS  = PER - REG_KEYS;
    static_assert(BPT >= 1 && BINS % BLOCK == 0, "bad block/bins");
    static_assert(BINS == 256 || BINS == 2048, "bad bins");

    extern __shared__ uint32_t smem[];
    int      * hist    = (int *) smem;
    int      * s_warp  = hist + BINS;
    int      * s_eq    = s_warp + W;
    uint32_t * s_digit = (uint32_t *) (s_eq + W);
    int      * s_rank  = (int *) (s_digit + 1);
    uint32_t * s_keys2 = (uint32_t *) (s_rank + 1);

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     warp = tid >> 5;
    const int64_t row_idx = blockIdx.x;
    const float * row  = src + row_idx * ncols;
    int32_t *     out  = tk_dst + row_idx * k_top;

    if (k_top == ncols) {
        for (int i = tid; i < k_top; i += BLOCK) {
            out[i] = i;
        }
        __syncthreads();
    } else {
        const int seg    = (((ncols + W - 1) / W) + 31) & ~31;
        const int c0     = min(ncols, warp * seg);
        const int c1     = min(ncols, c0 + seg);
        const int c_base = c0 + lane;
        const int n_mine = (c1 > c_base) ? ((c1 - c_base + 31) >> 5) : 0;

        uint32_t keys[REG_KEYS];
        uint32_t lmin = 0xffffffffu;
        uint32_t lmax = 0u;
#pragma unroll
        for (int j = 0; j < REG_KEYS; ++j) {
            if (j < n_mine) {
                const uint32_t key = topk_ampere_ord_key(row[c_base + 32 * j]);
                keys[j] = key;
                lmin = min(lmin, key);
                lmax = max(lmax, key);
            } else {
                keys[j] = 0u;
            }
        }
        if constexpr (SMEM_KEYS > 0) {
#pragma unroll 1
            for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                const int j = REG_KEYS + sj;
                uint32_t key = 0u;
                if (j < n_mine) {
                    key = topk_ampere_ord_key(row[c_base + 32 * j]);
                    lmin = min(lmin, key);
                    lmax = max(lmax, key);
                }
                s_keys2[sj * BLOCK + tid] = key;
            }
        }

        if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
            for (int i = tid; i < k_top; i += BLOCK) {
                out[i] = i;
            }
        } else {
            uint32_t prefix = 0u;
            uint32_t pmask  = 0u;
            int      rank   = k_top;

#pragma unroll 1
            for (int pass = 0; pass < NUM_PASSES; ++pass) {
                const int      shift = (BINS == 256) ? (24 - 8 * pass) : (pass == 0 ? 21 : (pass == 1 ? 10 : 0));
                const uint32_t dmask = (BINS == 256) ? 0xffu : (pass == 2 ? 0x3ffu : 0x7ffu);

                for (int i = tid; i < BINS; i += BLOCK) {
                    hist[i] = 0;
                }
                __syncthreads();

#pragma unroll
                for (int j = 0; j < REG_KEYS; ++j) {
                    const bool     valid = (j < n_mine) && ((keys[j] & pmask) == prefix);
                    const uint32_t bin   = valid ? ((keys[j] >> shift) & dmask) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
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
                if constexpr (SMEM_KEYS > 0) {
#pragma unroll 1
                    for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                        const int      j     = REG_KEYS + sj;
                        const uint32_t key   = (j < n_mine) ? s_keys2[sj * BLOCK + tid] : 0u;
                        const bool     valid = (j < n_mine) && ((key & pmask) == prefix);
                        const uint32_t bin   = valid ? ((key >> shift) & dmask) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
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

                int own = 0;
#pragma unroll
                for (int j = 0; j < BPT; ++j) {
                    own += hist[BINS - 1 - BPT * tid - j];
                }
                int total;
                int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
                for (int j = 0; j < BPT; ++j) {
                    const int b = BINS - 1 - BPT * tid - j;
                    const int h = hist[b];
                    if (above < rank && above + h >= rank) {
                        *s_digit = (uint32_t) b;
                        *s_rank  = rank - above;
                    }
                    above += h;
                }
                __syncthreads();
                prefix |= (*s_digit) << shift;
                pmask  |= dmask << shift;
                rank    = *s_rank;
                __syncthreads();
            }

            const unsigned lt = (1u << lane) - 1u;
            int n_gt = 0;
            int n_eq = 0;
#pragma unroll
            for (int j = 0; j < REG_KEYS; ++j) {
                const bool in = j < n_mine;
                n_gt += __popc(__ballot_sync(0xffffffffu, in && keys[j] > prefix));
                n_eq += __popc(__ballot_sync(0xffffffffu, in && keys[j] == prefix));
            }
            if constexpr (SMEM_KEYS > 0) {
#pragma unroll 1
                for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                    const int      j   = REG_KEYS + sj;
                    const bool     in  = j < n_mine;
                    const uint32_t key = in ? s_keys2[sj * BLOCK + tid] : 0u;
                    n_gt += __popc(__ballot_sync(0xffffffffu, in && key > prefix));
                    n_eq += __popc(__ballot_sync(0xffffffffu, in && key == prefix));
                }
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
            for (int j = 0; j < REG_KEYS; ++j) {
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
            if constexpr (SMEM_KEYS > 0) {
#pragma unroll 1
                for (int sj = 0; sj < SMEM_KEYS; ++sj) {
                    const int      j       = REG_KEYS + sj;
                    const bool     in      = j < n_mine;
                    const uint32_t key     = in ? s_keys2[sj * BLOCK + tid] : 0u;
                    const bool     is_gt   = in && key > prefix;
                    const bool     is_eq   = in && key == prefix;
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
            }
        }
        __syncthreads();
    }

    uint32_t * s_keys   = smem;
    uint32_t * s_mwords = s_keys + TOPK_ROWS_SMEM_SMALL_H;
    int      * s_warp2  = (int *) (s_mwords + TOPK_ROWS_SMEM_SMALL_H / 4);
    int      * s_uniq2  = s_warp2 + W;
    topk_rows_populate_and_emit<BLOCK, true, emit_bits>(
        p, row_idx, TOPK_ROWS_SMEM_SMALL_H, TOPK_ROWS_SMEM_SMALL_CAP, s_keys, s_mwords, s_warp2, s_uniq2, nullptr);
}

template <int BLOCK, int BINS, bool emit_bits>
static __global__ void __launch_bounds__(BLOCK) qsa_topk_to_rows_fused_stream_kernel(
        const float * __restrict__ src,
        int32_t     *              tk_dst,
        const int                  ncols,
        const int                  k_top,
        const topk_rows_params     p) {
    constexpr int W   = BLOCK / 32;
    constexpr int BPT = BINS / BLOCK;
    static_assert(BPT >= 1 && BINS % BLOCK == 0 && BINS == 2048, "bad stream bins");

    extern __shared__ uint32_t smem[];
    int      * hist    = (int *) smem;
    int      * s_warp  = hist + BINS;
    int      * s_eq    = s_warp + W;
    uint32_t * s_digit = (uint32_t *) (s_eq + W);
    int      * s_rank  = (int *) (s_digit + 1);

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     warp = tid >> 5;
    const int64_t row_idx = blockIdx.x;
    const float * row  = src + row_idx * ncols;
    int32_t *     out  = tk_dst + row_idx * k_top;
    const int     seg  = (((ncols + W - 1) / W) + 31) & ~31;
    const int     c0   = min(ncols, warp * seg);
    const int     c1   = min(ncols, c0 + seg);

    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
    for (int i = tid; i < BINS; i += BLOCK) {
        hist[i] = 0;
    }
    __syncthreads();

    for (int c = c0 + lane; c - lane < c1; c += 32) {
        const bool     valid = c < c1;
        const uint32_t key   = valid ? topk_ampere_ord_key(row[c]) : 0u;
        if (valid) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
        }
        const uint32_t bin = valid ? ((key >> 21) & 0x7ffu) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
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

    if (topk_ampere_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k_top; i += BLOCK) {
            out[i] = i;
        }
    } else {
        uint32_t prefix = 0u;
        uint32_t pmask  = 0u;
        int      rank   = k_top;

        for (int pass = 0; pass < 3; ++pass) {
            const int      shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
            const uint32_t dmask = pass == 2 ? 0x3ffu : 0x7ffu;

            if (pass > 0) {
                for (int i = tid; i < BINS; i += BLOCK) {
                    hist[i] = 0;
                }
                __syncthreads();
                for (int c = c0 + lane; c - lane < c1; c += 32) {
                    const bool     in    = c < c1;
                    const uint32_t key   = in ? topk_ampere_ord_key(row[c]) : 0u;
                    const bool     valid = in && ((key & pmask) == prefix);
                    const uint32_t bin   = valid ? ((key >> shift) & dmask) : 0xffffffffu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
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
                __syncthreads();
            }

            int own = 0;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                own += hist[BINS - 1 - BPT * tid - j];
            }
            int total;
            int above = topk_ampere_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                const int b = BINS - 1 - BPT * tid - j;
                const int h = hist[b];
                if (above < rank && above + h >= rank) {
                    *s_digit = (uint32_t) b;
                    *s_rank  = rank - above;
                }
                above += h;
            }
            __syncthreads();
            prefix |= (*s_digit) << shift;
            pmask  |= dmask << shift;
            rank    = *s_rank;
            __syncthreads();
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
    }
    __syncthreads();

    uint32_t * s_keys   = smem;
    uint32_t * s_mwords = s_keys + TOPK_ROWS_SMEM_SMALL_H;
    int      * s_warp2  = (int *) (s_mwords + TOPK_ROWS_SMEM_SMALL_H / 4);
    int      * s_uniq2  = s_warp2 + W;
    topk_rows_populate_and_emit<BLOCK, true, emit_bits>(
        p, row_idx, TOPK_ROWS_SMEM_SMALL_H, TOPK_ROWS_SMEM_SMALL_CAP, s_keys, s_mwords, s_warp2, s_uniq2, nullptr);
}

static topk_rows_params make_topk_rows_params(const ggml_tensor * dst) {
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

    int32_t * out_rows   = (int32_t *) dst->data;
    uint32_t * out_bits  = emit_bits ? (uint32_t *) (out_rows + (size_t) n_groups * n_res) : nullptr;
    int32_t * out_counts = out_rows + (size_t) n_groups * n_res + (emit_bits ? (size_t) n_groups * n_group * w_row : 0);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    topk_rows_params p = {};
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

template <int BLOCK, int PER, int BINS>
static void launch_fused_reg(
        const float * src, int32_t * tk_dst, int n_cols, int n_rows, int k_top,
        const topk_rows_params & p, bool emit_bits, size_t smem_bytes, cudaStream_t stream) {
    if (emit_bits) {
        qsa_topk_to_rows_fused_reg_kernel<BLOCK, PER, BINS, true><<<n_rows, BLOCK, smem_bytes, stream>>>(src, tk_dst, n_cols, k_top, p);
    } else {
        qsa_topk_to_rows_fused_reg_kernel<BLOCK, PER, BINS, false><<<n_rows, BLOCK, smem_bytes, stream>>>(src, tk_dst, n_cols, k_top, p);
    }
}

template <int BLOCK, int BINS>
static void launch_fused_stream(
        const float * src, int32_t * tk_dst, int n_cols, int n_rows, int k_top,
        const topk_rows_params & p, bool emit_bits, size_t smem_bytes, cudaStream_t stream) {
    if (emit_bits) {
        qsa_topk_to_rows_fused_stream_kernel<BLOCK, BINS, true><<<n_rows, BLOCK, smem_bytes, stream>>>(src, tk_dst, n_cols, k_top, p);
    } else {
        qsa_topk_to_rows_fused_stream_kernel<BLOCK, BINS, false><<<n_rows, BLOCK, smem_bytes, stream>>>(src, tk_dst, n_cols, k_top, p);
    }
}

} // namespace

bool ggml_cuda_top_k_rows_packed_supported(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_TOP_K_ROWS_PACKED || dst->type != GGML_TYPE_I32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];
    if (!top_k || top_k->type != GGML_TYPE_I32 || top_k->nb[0] != sizeof(int32_t) || !ggml_is_contiguous_rows(top_k)) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || score->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(score))) {
        return false;
    }
    if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->nb[0] != sizeof(int32_t) || !ggml_is_contiguous_rows(blocks))) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || extra->nb[0] != sizeof(int32_t) || !ggml_is_contiguous_rows(extra))) {
        return false;
    }
    const int32_t n_kv    = ggml_get_op_params_i32(dst, 0);
    const int32_t n_res   = ggml_get_op_params_i32(dst, 1);
    const int32_t n_group = ggml_get_op_params_i32(dst, 2);
    return n_kv > 0 && n_res > 0 && n_res % 256 == 0 && n_group >= 1 && n_group <= 32 && top_k->ne[1] % n_group == 0;
}

size_t ggml_cuda_top_k_rows_packed_get_alloc_size(const ggml_tensor * dst) {
    GGML_ASSERT(dst && dst->op == GGML_OP_TOP_K_ROWS_PACKED);
    if (ggml_cuda_q4p_qsa_topk_rows_packed_no_glob(dst)) {
        return ggml_nbytes(dst);
    }
    const size_t base = GGML_PAD(ggml_nbytes(dst), 128);
    const int32_t n_group = ggml_get_op_params_i32(dst, 2);
    const int64_t smem_cap = n_group <= 8 ? TOPK_ROWS_SMEM_SMALL_CAP : TOPK_ROWS_SMEM_WIDE_CAP;
    const int64_t max_cells = topk_rows_max_cells(dst);
    if (max_cells <= smem_cap) {
        return ggml_nbytes(dst);
    }
    const ggml_tensor * top_k = dst->src[0];
    const int64_t n_groups = (top_k->ne[1] / n_group) * top_k->ne[2] * top_k->ne[3];
    if (n_groups <= 0) {
        return ggml_nbytes(dst);
    }
    int64_t h_glob = 0, n_workers = 0;
    topk_rows_glob_plan(n_groups, max_cells, h_glob, n_workers);
    return base + (size_t) n_workers * (size_t) h_glob * 2 * sizeof(uint32_t);
}

void ggml_cuda_op_top_k_rows_packed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_top_k_rows_packed_supported(dst));
    const topk_rows_params p = make_topk_rows_params(dst);
    if (p.n_groups <= 0) {
        return;
    }

    const bool    emit_bits = ggml_get_op_params_i32(dst, 3) != 0;
    const int64_t max_cells = topk_rows_max_cells(dst);
    const int64_t smem_cap  = p.n_group <= 8 ? TOPK_ROWS_SMEM_SMALL_CAP : TOPK_ROWS_SMEM_WIDE_CAP;
    cudaStream_t  stream    = ctx.stream();

    if (p.n_group <= 8) {
        if (emit_bits) {
            top_k_rows_packed_smem_kernel<TOPK_ROWS_SMEM_SMALL_H, TOPK_ROWS_SMEM_SMALL_CAP, true, true>
                <<<p.n_groups, TOPK_ROWS_BLOCK_SIZE, 0, stream>>>(p);
        } else {
            top_k_rows_packed_smem_kernel<TOPK_ROWS_SMEM_SMALL_H, TOPK_ROWS_SMEM_SMALL_CAP, true, false>
                <<<p.n_groups, TOPK_ROWS_BLOCK_SIZE, 0, stream>>>(p);
        }
    } else {
        if (emit_bits) {
            top_k_rows_packed_smem_kernel<TOPK_ROWS_SMEM_WIDE_H, TOPK_ROWS_SMEM_WIDE_CAP, false, true>
                <<<p.n_groups, TOPK_ROWS_BLOCK_SIZE, 0, stream>>>(p);
        } else {
            top_k_rows_packed_smem_kernel<TOPK_ROWS_SMEM_WIDE_H, TOPK_ROWS_SMEM_WIDE_CAP, false, false>
                <<<p.n_groups, TOPK_ROWS_BLOCK_SIZE, 0, stream>>>(p);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (max_cells > smem_cap) {
        int64_t h_glob = 0, n_workers = 0;
        topk_rows_glob_plan(p.n_groups, max_cells, h_glob, n_workers);
        const size_t base = GGML_PAD(ggml_nbytes(dst), 128);
        const size_t need = (size_t) n_workers * (size_t) h_glob * 2;
        ggml_cuda_pool_alloc<uint32_t> glob_pool(ctx.pool());
        uint32_t * glob_ptr = nullptr;
        if (dst->buffer != nullptr && dst->view_src == nullptr &&
                ggml_backend_buffer_get_alloc_size(dst->buffer, dst) >= base + need * sizeof(uint32_t)) {
            glob_ptr = (uint32_t *) ((char *) dst->data + base);
        } else {
            glob_pool.alloc(need);
            glob_ptr = glob_pool.ptr;
        }
        if (emit_bits) {
            top_k_rows_packed_glob_kernel<true><<<n_workers, TOPK_ROWS_BLOCK_SIZE, 0, stream>>>(p, glob_ptr, (int) h_glob);
        } else {
            top_k_rows_packed_glob_kernel<false><<<n_workers, TOPK_ROWS_BLOCK_SIZE, 0, stream>>>(p, glob_ptr, (int) h_glob);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

bool ggml_cuda_try_qsa_topk_rows_packed(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         node_idx) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_QSA_TOPK_ROWS_FUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled || node_idx + 1 >= cgraph->n_nodes) {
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
    if (ggml_get_op_params_i32(pk_node, 2) != 1 || !ggml_cuda_top_k_rows_packed_supported(pk_node)) {
        return false;
    }
    const ggml_tensor * score = tk_node->src[0];
    if (!score || score->type != GGML_TYPE_F32 || !ggml_is_contiguous(score) || !ggml_is_contiguous(tk_node)) {
        return false;
    }
    if (topk_rows_max_cells(pk_node) > TOPK_ROWS_SMEM_SMALL_CAP) {
        return false;
    }

    const int64_t ncols = score->ne[0];
    const int64_t nrows = ggml_nrows(score);
    const int64_t k_top = tk_node->ne[0];
    if (ncols <= 0 || k_top <= 0 || k_top > ncols || ncols > INT_MAX || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }

    const bool emit_bits = ggml_get_op_params_i32(pk_node, 3) != 0;
    const size_t smem_bytes =
        TOPK_ROWS_SMEM_SMALL_H * sizeof(uint32_t) +
        (TOPK_ROWS_SMEM_SMALL_H / 4) * sizeof(uint32_t) +
        16 * sizeof(int) + 2 * sizeof(int);
    const topk_rows_params p = make_topk_rows_params(pk_node);
    const float * src = (const float *) score->data;
    int32_t * tk_dst  = (int32_t *) tk_node->data;
    const int nc = (int) ncols;
    const int nr = (int) nrows;
    const int kt = (int) k_top;
    cudaStream_t stream = ctx.stream();

    if (nc <= 512) {
        launch_fused_reg<128, 4, 256>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    } else if (nc <= 1024) {
        launch_fused_reg<256, 4, 256>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    } else if (nc <= 2048) {
        launch_fused_reg<256, 8, 256>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    } else if (nc <= 4096) {
        launch_fused_reg<256, 16, 256>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    } else if (nc <= 8192) {
        launch_fused_reg<512, 16, 2048>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    } else if (nc <= 16384) {
        launch_fused_reg<512, 32, 2048>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    } else if (nc <= 32768) {
        const size_t smem_per64 = std::max<size_t>(smem_bytes, (2048 + 2 * 16 + 2 + 16 * 512) * sizeof(uint32_t));
        launch_fused_reg<512, 64, 2048>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_per64, stream);
    } else {
        launch_fused_stream<512, 2048>(src, tk_dst, nc, nr, kt, p, emit_bits, smem_bytes, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
