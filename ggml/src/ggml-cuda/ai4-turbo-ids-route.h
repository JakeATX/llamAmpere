#pragma once

// [TURBO-IDS] routing math of the direct-ids turbo expert matvec (ai4-turbo-ids.cu), shared with the CPU test
// tests/test-ai4-turbo-ids-route.cpp. One CTA per (16-row slab, slot u, token tok) reads its expert id itself:
// the same (Xq row, Y column) pair that ai4k::ids_helper would list for that id, with no routing launch.

#include <cstdint>

#if defined(__CUDACC__)
#define AI4_TIDS_HD __host__ __device__ __forceinline__
#else
#define AI4_TIDS_HD inline
#endif

struct ai4_tids_pair {
    int     expert;  // routed expert id as stored in ids
    bool    live;    // 0 <= expert < n_expert; otherwise the pair is skipped (its Y column is zeroed or left alone)
    int64_t xrow;    // quantized activation row: tok*ne11 + u % ne11 (ne11 = 1 broadcast or ne11 = n_used)
    int64_t ycol;    // output column: tok*n_used + u
};

// ids: int32 [n_used, n_tok] with byte strides nb0 / nb1
AI4_TIDS_HD ai4_tids_pair ai4_tids_route(const char * ids, int64_t nb0, int64_t nb1, int u, int tok,
                                         int n_used, int ne11, int n_expert) {
    ai4_tids_pair p;
    p.expert = *(const int32_t *) (ids + (int64_t) u*nb0 + (int64_t) tok*nb1);
    p.live   = p.expert >= 0 && p.expert < n_expert;
    p.xrow   = (int64_t) tok*ne11 + u % ne11;
    p.ycol   = (int64_t) tok*n_used + u;
    return p;
}

AI4_TIDS_HD int ai4_tids_popc32(uint32_t x) {
    int c = 0;
    while (x != 0u) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

// [MOEGROUP] leader and dedupe math of the 2D-grid direct-grouped kernel (ai4-exp-dgroup.cu, n_pairs <= 64).
// Grid = (M / 16 slabs, n_used * n_tok). Block own = blockIdx.y builds a 64-route ballot of routes matching its
// live expert e; the lowest route of each group of group_cap (8, or 4 in the fallback cap) leads and serves up to
// group_cap routes, while non-leaders exit without writing. Skipped ids belong to their own block.
struct ai4_dgroup_cta {
    int     expert;     // routed expert id of route own
    bool    live;       // 0 <= expert < n_expert
    bool    leader;     // true iff live and (before & (group_cap - 1)) == 0
    int     before;     // number of earlier routes (< own) with the same live expert
    int     n_group;    // number of routes served by this leader (0 when !leader)
    int     routes[8];  // served route indices (ycol = routes[i])
    int64_t xrows[8];   // activation row for each served route
};

AI4_TIDS_HD ai4_dgroup_cta ai4_dgroup_route(const char * ids, int64_t nb0, int64_t nb1, int own,
                                            int n_used, int n_tok, int ne11, int n_expert, int group_cap = 8) {
    ai4_dgroup_cta out{};
    const int routes = n_used * n_tok;
    const int own_u  = own % n_used;
    const int own_t  = own / n_used;
    const int e      = *(const int32_t *) (ids + (int64_t) own_u * nb0 + (int64_t) own_t * nb1);
    out.expert = e;
    out.live   = e >= 0 && e < n_expert;
    if (!out.live) {
        return out;
    }

    // Mirror the 2x32-lane CUDA warp ballot in host/device math
    uint32_t m0 = 0u;
    uint32_t m1 = 0u;
    for (int r = 0; r < routes; ++r) {
        const int u = r % n_used;
        const int t = r / n_used;
        const int er = *(const int32_t *) (ids + (int64_t) u * nb0 + (int64_t) t * nb1);
        if (er == e) {
            if (r < 32) {
                m0 |= (1u << r);
            } else {
                m1 |= (1u << (r - 32));
            }
        }
    }

    const uint32_t own_mask = (1u << (own & 31)) - 1u;
    const uint32_t prior0   = (own < 32) ? (m0 & own_mask) : m0;
    const uint32_t prior1   = (own < 32) ? 0u : (m1 & own_mask);
    out.before = ai4_tids_popc32(prior0) + ai4_tids_popc32(prior1);
    out.leader = (out.before & (group_cap - 1)) == 0;
    if (!out.leader) {
        return out;
    }

    const uint32_t f0 = m0 & ~prior0;
    const uint32_t f1 = m1 & ~prior1;
    int n = 0;
    for (int b = 0; b < 32 && n < group_cap; ++b) {
        if (f0 & (1u << b)) {
            const int r = b;
            out.routes[n] = r;
            out.xrows[n]  = (int64_t) (r / n_used) * ne11 + (r % n_used) % ne11;
            ++n;
        }
    }
    for (int b = 0; b < 32 && n < group_cap; ++b) {
        if (f1 & (1u << b)) {
            const int r = 32 + b;
            out.routes[n] = r;
            out.xrows[n]  = (int64_t) (r / n_used) * ne11 + (r % n_used) % ne11;
            ++n;
        }
    }
    out.n_group = n;
    return out;
}
