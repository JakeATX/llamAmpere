#pragma once

// Expert-group compaction for small-batch MoE matvec: turns the (token, rank) -> expert table of one
// MUL_MAT_ID into a list of groups, each one expert with up to MOE_GROUP_MAX_ROUTES routes, so one
// warp can read an expert row once and apply it to every route of the group.
//
// Algorithm (one CTA, NT = max(32, next_pow2(n_pairs)) threads, one key per thread, no atomics):
//   key = (sort_expert << 16) | (tok << 8) | rank, sort_expert = expert for 0 <= expert < n_exp,
//         0x80000000 for a masked route (expert < 0 or >= n_exp), and ~0 for padding threads.
//   1. bitonic sort of the keys: stages with partner distance j <= 16 use warp shuffles only, stages with
//      j >= 32 exchange through a double-buffered shared array with one barrier each
//      (0 barriers for NT <= 32, 1 for 64, 3 for 128, 6 for 256).
//   2. a run is a maximal block of equal sort_expert; its start is found by an inclusive max scan over the
//      run-head positions, and the run is cut into chunks of at most 8 routes.
//   3. an exclusive count of chunk starts numbers the groups; each chunk start writes its whole group.
//   4. groups [n_groups, max_groups) are filled with { expert -1, n_routes 0 } sentinels.
// Masked routes form groups with expert -1 and n_routes > 0: the matvec writes zeros for them.
//
// moe_compact_reference() is the host definition of the output (std::sort based); moe_compact_emulate()
// replays the device network step by step on the host so the CPU test covers the kernel's logic.

#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(__CUDACC__)
#define MOE_COMPACT_HD __host__ __device__ __forceinline__
#else
#define MOE_COMPACT_HD inline
#endif

static constexpr int MOE_GROUP_MAX_ROUTES = 8;
static constexpr int MOE_COMPACT_MAX_PAIRS = 256;
static constexpr uint32_t MOE_COMPACT_MASKED = 0x80000000u;
static constexpr uint64_t MOE_COMPACT_PAD    = ~0ull;

struct moe_route_group {
    int32_t expert;                       // -1: masked routes (zero output) or an unused sentinel
    int32_t n_routes;                     // 0 for a sentinel
    uint8_t tok[MOE_GROUP_MAX_ROUTES];    // token (column) of each route
    uint8_t rank[MOE_GROUP_MAX_ROUTES];   // position of the route in the token's expert list
};
static_assert(sizeof(moe_route_group) == 24, "moe_route_group layout");

// Device map buffer: one header int (n_groups), padded to 16 bytes, then max_groups groups.
static constexpr size_t MOE_COMPACT_HDR_BYTES = 16;

MOE_COMPACT_HD size_t moe_compact_map_bytes(int max_groups) {
    return MOE_COMPACT_HDR_BYTES + (size_t) max_groups * sizeof(moe_route_group);
}

MOE_COMPACT_HD int moe_compact_threads(int n_pairs) {
    int p = 32;
    while (p < n_pairs) {
        p <<= 1;
    }
    return p;
}

MOE_COMPACT_HD uint64_t moe_compact_key(int32_t expert, int n_exp, int tok, int rank) {
    const uint32_t se = (expert >= 0 && expert < n_exp) ? (uint32_t) expert : MOE_COMPACT_MASKED;
    return ((uint64_t) se << 16) | ((uint64_t) (tok & 0xFF) << 8) | (uint64_t) (rank & 0xFF);
}

MOE_COMPACT_HD uint32_t moe_compact_key_expert(uint64_t key) {
    return (uint32_t) (key >> 16);
}

// One compare-exchange of the bitonic network for the element at index i (k = merge size, j = distance).
MOE_COMPACT_HD uint64_t moe_bitonic_select(uint64_t mine, uint64_t other, int i, int j, int k) {
    const bool ascending = (i & k) == 0;
    const bool lower     = (i & j) == 0;
    const uint64_t lo = mine < other ? mine : other;
    const uint64_t hi = mine < other ? other : mine;
    return (ascending == lower) ? lo : hi;
}

MOE_COMPACT_HD void moe_compact_fill_group(moe_route_group & g, const uint64_t * sorted, int begin, int n) {
    const uint32_t se = moe_compact_key_expert(sorted[begin]);
    g.expert   = se == MOE_COMPACT_MASKED ? -1 : (int32_t) se;
    g.n_routes = n;
    for (int m = 0; m < MOE_GROUP_MAX_ROUTES; ++m) {
        const uint64_t key = m < n ? sorted[begin + m] : 0;
        g.tok[m]  = (uint8_t) ((key >> 8) & 0xFF);
        g.rank[m] = (uint8_t) (key & 0xFF);
    }
}

MOE_COMPACT_HD void moe_compact_fill_sentinel(moe_route_group & g) {
    g.expert   = -1;
    g.n_routes = 0;
    for (int m = 0; m < MOE_GROUP_MAX_ROUTES; ++m) {
        g.tok[m]  = 0;
        g.rank[m] = 0;
    }
}

MOE_COMPACT_HD bool moe_compact_shape_ok(int n_ids, int n_tok) {
    return n_ids >= 1 && n_tok >= 1 && n_ids <= 256 && n_tok <= 256 && n_ids * n_tok <= MOE_COMPACT_MAX_PAIRS;
}

// Host definition of the device output. ids[t * ids_stride + r], t < n_tok, r < n_ids.
// Returns n_groups; groups[n_groups .. max_groups) are sentinels. max_groups must be >= n_ids * n_tok.
inline int moe_compact_reference(const int32_t * ids, int n_ids, int n_tok, int ids_stride, int n_exp,
                                 moe_route_group * groups, int max_groups) {
    const int n_pairs = n_ids * n_tok;
    uint64_t keys[MOE_COMPACT_MAX_PAIRS];
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < n_ids; ++r) {
            keys[t * n_ids + r] = moe_compact_key(ids[(int64_t) t * ids_stride + r], n_exp, t, r);
        }
    }
    std::sort(keys, keys + n_pairs);
    int n_groups = 0;
    int i = 0;
    while (i < n_pairs) {
        int e = i + 1;
        while (e < n_pairs && moe_compact_key_expert(keys[e]) == moe_compact_key_expert(keys[i])) {
            ++e;
        }
        for (int c = i; c < e; c += MOE_GROUP_MAX_ROUTES) {
            const int n = std::min(MOE_GROUP_MAX_ROUTES, e - c);
            moe_compact_fill_group(groups[n_groups++], keys, c, n);
        }
        i = e;
    }
    for (int g = n_groups; g < max_groups; ++g) {
        moe_compact_fill_sentinel(groups[g]);
    }
    return n_groups;
}

// Host replay of the device network (same NT, same stage order, same scan formulation as the kernel).
inline int moe_compact_emulate(const int32_t * ids, int n_ids, int n_tok, int ids_stride, int n_exp,
                               moe_route_group * groups, int max_groups) {
    const int n_pairs = n_ids * n_tok;
    const int NT = moe_compact_threads(n_pairs);
    uint64_t key[MOE_COMPACT_MAX_PAIRS];
    uint64_t nxt[MOE_COMPACT_MAX_PAIRS];
    for (int i = 0; i < NT; ++i) {
        key[i] = i < n_pairs ? moe_compact_key(ids[(int64_t) (i / n_ids) * ids_stride + i % n_ids], n_exp, i / n_ids, i % n_ids)
                             : MOE_COMPACT_PAD;
    }
    for (int k = 2; k <= NT; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = 0; i < NT; ++i) {
                nxt[i] = moe_bitonic_select(key[i], key[i ^ j], i, j, k);
            }
            std::memcpy(key, nxt, sizeof(uint64_t) * NT);
        }
    }
    int head_pos[MOE_COMPACT_MAX_PAIRS];
    int run_max = 0;
    for (int i = 0; i < NT; ++i) {
        const bool valid = key[i] != MOE_COMPACT_PAD;
        const bool head  = valid && (i == 0 || moe_compact_key_expert(key[i - 1]) != moe_compact_key_expert(key[i]));
        run_max = std::max(run_max, head ? i : 0);
        head_pos[i] = run_max;
    }
    int n_groups = 0;
    for (int i = 0; i < NT; ++i) {
        const bool valid = key[i] != MOE_COMPACT_PAD;
        if (!valid || ((i - head_pos[i]) % MOE_GROUP_MAX_ROUTES) != 0) {
            continue;
        }
        int n = 1;
        while (n < MOE_GROUP_MAX_ROUTES && i + n < NT && key[i + n] != MOE_COMPACT_PAD &&
               moe_compact_key_expert(key[i + n]) == moe_compact_key_expert(key[i])) {
            ++n;
        }
        moe_compact_fill_group(groups[n_groups++], key, i, n);
    }
    for (int g = n_groups; g < max_groups; ++g) {
        moe_compact_fill_sentinel(groups[g]);
    }
    return n_groups;
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Bitonic sort of one key per thread over NT threads (NT a power of two, 32..256).
// sbuf: 2 * NT uint64_t of shared memory (only touched when NT > 32).
template <int NT>
static __device__ __forceinline__ uint64_t moe_compact_sort_block(uint64_t key, uint64_t * sbuf) {
    const int i = (int) threadIdx.x;
    int buf = 0;
#pragma unroll
    for (int k = 2; k <= NT; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint64_t other;
            if (j >= 32) {
                sbuf[buf * NT + i] = key;
                __syncthreads();
                other = sbuf[buf * NT + (i ^ j)];
                buf ^= 1;
            } else {
                other = __shfl_xor_sync(0xffffffffu, key, j);
            }
            key = moe_bitonic_select(key, other, i, j, k);
        }
    }
    return key;
}

// One CTA of NT threads. Writes hdr[0] = n_groups and groups[0 .. max_groups).
template <int NT>
static __global__ void __launch_bounds__(NT)
k_moe_compact_groups(const int32_t * __restrict__ ids, const int n_ids, const int n_tok, const int ids_stride, const int n_exp,
                     int * __restrict__ hdr, moe_route_group * __restrict__ groups, const int max_groups) {
    constexpr int NWARP = NT / 32;
    __shared__ uint64_t s_sort[NT > 32 ? 2 * NT : 1];
    __shared__ uint64_t s_keys[NT + MOE_GROUP_MAX_ROUTES];
    __shared__ int s_wmax[NWARP];
    __shared__ int s_wcnt[NWARP];

    const int i    = (int) threadIdx.x;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int n_pairs = n_ids * n_tok;

    uint64_t key = MOE_COMPACT_PAD;
    if (i < n_pairs) {
        const int t = i / n_ids;
        const int r = i - t * n_ids;
        key = moe_compact_key(__ldg(ids + (int64_t) t * ids_stride + r), n_exp, t, r);
    }
    key = moe_compact_sort_block<NT>(key, s_sort);

    s_keys[i] = key;
    if (i < MOE_GROUP_MAX_ROUTES) {
        s_keys[NT + i] = MOE_COMPACT_PAD;
    }
    __syncthreads();

    const bool valid = key != MOE_COMPACT_PAD;
    const uint32_t se = moe_compact_key_expert(key);
    const bool head = valid && (i == 0 || moe_compact_key_expert(s_keys[i - 1]) != se);

    // inclusive max scan of run-head positions
    int h = head ? i : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, h, d);
        if (lane >= d) {
            h = max(h, o);
        }
    }
    if (NWARP > 1) {
        if (lane == 31) {
            s_wmax[warp] = h;
        }
        __syncthreads();
        for (int w = 0; w < warp; ++w) {
            h = max(h, s_wmax[w]);
        }
    }

    const bool start = valid && ((i - h) % MOE_GROUP_MAX_ROUTES) == 0;
    const uint32_t ball = __ballot_sync(0xffffffffu, start);
    int g = __popc(ball & ((1u << lane) - 1u));
    int total = __popc(ball);
    if (NWARP > 1) {
        if (lane == 0) {
            s_wcnt[warp] = total;
        }
        __syncthreads();
        total = 0;
        for (int w = 0; w < NWARP; ++w) {
            const int c = s_wcnt[w];
            g     += w < warp ? c : 0;
            total += c;
        }
    }

    if (start) {
        int n = 1;
        while (n < MOE_GROUP_MAX_ROUTES && s_keys[i + n] != MOE_COMPACT_PAD && moe_compact_key_expert(s_keys[i + n]) == se) {
            ++n;
        }
        moe_compact_fill_group(groups[g], s_keys, i, n);
    }
    for (int s = total + i; s < max_groups; s += NT) {
        moe_compact_fill_sentinel(groups[s]);
    }
    if (i == 0) {
        hdr[0] = total;
    }
}

#endif // __CUDACC__ && !HIP && !MUSA
