#pragma once

#include <cstdint>

// Direct Top-K-to-sparse bitmap compaction: the union of the finite-mask top-k picks of one query group is set in a
// bitmap over n_kv, then written in ascending order, cut at n_kv_max and padded with -1. Host reference and predicates.

static constexpr int TOPK_BITMAP_MAX_KV  = 131072;
static constexpr int TOPK_BITMAP_THREADS = 256;
static constexpr int TOPK_BITMAP_WARP    = 32;

static constexpr bool ggml_cuda_topk_bitmap_compact_flag_enabled(const char * flag) {
    return !(flag != nullptr && flag[0] == '0' && flag[1] == '\0');
}

static constexpr bool ggml_cuda_topk_bitmap_compact_eligible(int64_t n_kv, int ncols1) {
    return n_kv >= 1 && n_kv <= TOPK_BITMAP_MAX_KV && (ncols1 == 1 || ncols1 == 2 || ncols1 == 4 || ncols1 == 8);
}

// smallest shared-memory tier holding n_kv columns
static constexpr int ggml_cuda_topk_bitmap_compact_tier(int64_t n_kv) {
    return n_kv <= 36864 ? 36864 : n_kv <= 65536 ? 65536 : TOPK_BITMAP_MAX_KV;
}

static inline int topk_bitmap_popc(uint32_t v) {
    int n = 0;
    for (; v != 0; v &= v - 1) {
        ++n;
    }
    return n;
}

static inline int topk_bitmap_ctz(uint32_t v) {
    int n = 0;
    while ((v & 1u) == 0) {
        v >>= 1;
        ++n;
    }
    return n;
}

// Host model of one kernel block (one output list). orig_mask holds IEEE half bits; strides are in elements.
static inline void topk_bitmap_compact_ref_list(
        const uint16_t * orig_mask,
        const int32_t  * top_k,
        int32_t        * indices,
        int32_t        * counts,
        int n_kv, int n_queries, int n_top, int ncols1, int n_kv_max,
        int m1, int m3, int64_t sm1, int64_t sm3, int64_t sk1, int64_t sk3,
        int group, int seq, int n_groups) {
    uint32_t bitmap[TOPK_BITMAP_MAX_KV / 32];
    const int n_words = (n_kv + 31) / 32;
    for (int w = 0; w < n_words; ++w) {
        bitmap[w] = 0u;
    }

    const int q0 = group * ncols1;
    const int m  = ncols1 < n_queries - q0 ? ncols1 : n_queries - q0;
    for (int ql = 0; ql < m; ++ql) {
        const int q = q0 + ql;
        const uint16_t * mask_row = orig_mask + (q % m1) * sm1 + (seq % m3) * sm3;
        const int32_t  * tk_row   = top_k + (int64_t) q * sk1 + (int64_t) seq * sk3;
        for (int pos = 0; pos < n_top; ++pos) {
            const int32_t col = tk_row[pos];
            if (col >= 0 && col < n_kv && (mask_row[col] & 0x7c00u) != 0x7c00u) {
                bitmap[col >> 5] |= 1u << (col & 31);
            }
        }
    }

    const int per_thread = (n_words + TOPK_BITMAP_THREADS - 1) / TOPK_BITMAP_THREADS;
    int run[TOPK_BITMAP_THREADS];
    int base[TOPK_BITMAP_THREADS];
    int warp_totals[TOPK_BITMAP_THREADS / TOPK_BITMAP_WARP];
    for (int tid = 0; tid < TOPK_BITMAP_THREADS; ++tid) {
        const int w0 = tid * per_thread < n_words ? tid * per_thread : n_words;
        const int w1 = w0 + per_thread < n_words ? w0 + per_thread : n_words;
        run[tid] = 0;
        for (int w = w0; w < w1; ++w) {
            run[tid] += topk_bitmap_popc(bitmap[w]);
        }
    }
    for (int warp = 0; warp < TOPK_BITMAP_THREADS / TOPK_BITMAP_WARP; ++warp) {
        int excl = 0;
        for (int lane = 0; lane < TOPK_BITMAP_WARP; ++lane) {
            base[warp * TOPK_BITMAP_WARP + lane] = excl;
            excl += run[warp * TOPK_BITMAP_WARP + lane];
        }
        warp_totals[warp] = excl;
    }
    int total = 0;
    for (int warp = 0; warp < TOPK_BITMAP_THREADS / TOPK_BITMAP_WARP; ++warp) {
        for (int lane = 0; lane < TOPK_BITMAP_WARP; ++lane) {
            base[warp * TOPK_BITMAP_WARP + lane] += total;
        }
        total += warp_totals[warp];
    }

    const int64_t list_idx = (int64_t) seq * n_groups + group;
    int32_t * out = indices + list_idx * n_kv_max;
    for (int tid = 0; tid < TOPK_BITMAP_THREADS; ++tid) {
        const int w0 = tid * per_thread < n_words ? tid * per_thread : n_words;
        const int w1 = w0 + per_thread < n_words ? w0 + per_thread : n_words;
        int pos = base[tid];
        for (int w = w0; w < w1 && pos < n_kv_max; ++w) {
            for (uint32_t word = bitmap[w]; word != 0 && pos < n_kv_max; word &= word - 1) {
                out[pos++] = (w << 5) + topk_bitmap_ctz(word);
            }
        }
    }

    const int count = total < n_kv_max ? total : n_kv_max;
    for (int i = count; i < n_kv_max; ++i) {
        out[i] = -1;
    }
    counts[list_idx] = count;
}

// All lists of a batch; returns false (nothing written) for an ineligible shape.
static inline bool topk_bitmap_compact_ref(
        const uint16_t * orig_mask,
        const int32_t  * top_k,
        int32_t        * indices,
        int32_t        * counts,
        int n_kv, int n_queries, int n_seqs, int n_top, int ncols1, int n_kv_max,
        int m1, int m3, int64_t sm1, int64_t sm3, int64_t sk1, int64_t sk3) {
    if (!ggml_cuda_topk_bitmap_compact_eligible(n_kv, ncols1)) {
        return false;
    }
    const int n_groups = (n_queries + ncols1 - 1) / ncols1;
    for (int seq = 0; seq < n_seqs; ++seq) {
        for (int group = 0; group < n_groups; ++group) {
            topk_bitmap_compact_ref_list(orig_mask, top_k, indices, counts, n_kv, n_queries, n_top, ncols1, n_kv_max,
                    m1, m3, sm1, sm3, sk1, sk3, group, seq, n_groups);
        }
    }
    return true;
}
