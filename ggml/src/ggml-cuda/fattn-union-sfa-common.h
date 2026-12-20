#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#    define UNION_SFA_HD __host__ __device__ __forceinline__
#else
#    define UNION_SFA_HD inline
#endif

// [UNION-SFA] Union block-list sparse attention across N in [2..4] contiguous same-sequence verify rows.
// Each compact union entry packs a 28-bit KV block/token index and a 4-bit row-visibility mask:
//   entry = (block_id << 4) | row_bitmask
// where bit r in [0..N-1] is set iff verify row r selected block_id.
// Sentinel 0xFFFFFFFFu is reserved for invalid/padding slots, so valid block_id <= 0x0FFFFFFEu (268,435,454).

static constexpr int      UNION_SFA_MIN_ROWS     = 2;
static constexpr int      UNION_SFA_MAX_ROWS     = 4;
static constexpr int      UNION_SFA_MASK_BITS    = 4;
static constexpr uint32_t UNION_SFA_MASK_ALL     = 0xFu;
static constexpr uint32_t UNION_SFA_SENTINEL     = 0xFFFFFFFFu;
static constexpr uint32_t UNION_SFA_MAX_BLOCK_ID = 0x0FFFFFFEu; // leaves 0x0FFFFFFF for sentinel
static constexpr int      UNION_SFA_MAX_TOPK     = 2048;
static constexpr int      UNION_SFA_MAX_UNION    = UNION_SFA_MAX_ROWS * UNION_SFA_MAX_TOPK; // 8192
static constexpr int      UNION_SFA_DKQ          = 256;
static constexpr int      UNION_SFA_DV           = 256;
static constexpr int      UNION_SFA_MAX_GQA      = 16;
static constexpr int      UNION_SFA_BLOCK_N      = 32;
static constexpr int      UNION_SFA_MAX_SPLITS   = 64;
static constexpr int      UNION_SFA_MASK_CHUNK   = 2048; // 256 threads * 8 items per CTA

// Strict opt-in flag parser: GGML_CUDA_UNION_SFA=1 enables; default OFF.
static constexpr bool ggml_cuda_union_sfa_flag_enabled(const char * flag) {
    return flag != nullptr && flag[0] == '1' && flag[1] == '\0';
}

static UNION_SFA_HD uint32_t union_sfa_pack(const uint32_t block_id, const uint32_t row_mask) {
    return (block_id << UNION_SFA_MASK_BITS) | (row_mask & UNION_SFA_MASK_ALL);
}

static UNION_SFA_HD uint32_t union_sfa_block_id(const uint32_t entry) {
    return entry >> UNION_SFA_MASK_BITS;
}

static UNION_SFA_HD uint32_t union_sfa_row_mask(const uint32_t entry) {
    return entry & UNION_SFA_MASK_ALL;
}

static UNION_SFA_HD bool union_sfa_row_selected(const uint32_t entry, const int row) {
    return ((entry >> row) & 1u) != 0u;
}

// Host-only Split-K planner (depends strictly on host-known tensor shapes for CUDA graph safety).
static inline int union_sfa_plan_splits(
        const int     nsm,
        const int     n_stream,
        const int     n_head_kv,
        const int64_t n_kv,
        const int     n_rows,
        const int     n_kv_max) {
    const int64_t base_ctas = (int64_t) std::max(1, n_stream) * (int64_t) std::max(1, n_head_kv);
    const int64_t max_u     = std::min<int64_t>(n_kv, (int64_t) n_rows * (int64_t) n_kv_max);
    const int     max_tiles = (int) std::max<int64_t>(1, (max_u + UNION_SFA_BLOCK_N - 1) / UNION_SFA_BLOCK_N);
    const int     sm_target = (int) std::max<int64_t>(1, (std::max(1, nsm) + base_ctas - 1) / base_ctas);
    return std::max(1, std::min({ UNION_SFA_MAX_SPLITS, max_tiles, sm_target }));
}

#if !defined(__CUDA_ARCH__)

struct union_sfa_build_result {
    std::vector<uint32_t> entries;
    int64_t               sum_row_entries = 0;
};

// CPU reference union builder from per-row (top_k, orig_mask) inputs (matches GPU Path 1A bit-for-bit).
// orig_mask[r * n_kv + pos]: finite <=> visible; non-finite (-inf) <=> masked out.
static inline union_sfa_build_result union_sfa_build_from_topk_cpu(
        const int32_t * top_k,
        const float *   orig_mask,
        const int       n_kv,
        const int       n_rows,
        const int       n_top,
        const int       max_union) {
    union_sfa_build_result res;
    if (n_rows < UNION_SFA_MIN_ROWS || n_rows > UNION_SFA_MAX_ROWS || n_kv <= 0 || n_top <= 0 || max_union <= 0) {
        return res;
    }
    std::vector<uint32_t> keys;
    keys.reserve((size_t) n_rows * (size_t) n_top);
    for (int r = 0; r < n_rows; ++r) {
        for (int j = 0; j < n_top; ++j) {
            const int32_t p = top_k[(size_t) r * (size_t) n_top + (size_t) j];
            if (p >= 0 && p < n_kv && (uint32_t) p <= UNION_SFA_MAX_BLOCK_ID &&
                    std::isfinite(orig_mask[(size_t) r * (size_t) n_kv + (size_t) p])) {
                keys.push_back(union_sfa_pack((uint32_t) p, 1u << r));
            }
        }
    }
    std::sort(keys.begin(), keys.end());
    size_t i = 0;
    while (i < keys.size()) {
        const uint32_t blk = union_sfa_block_id(keys[i]);
        uint32_t rmask = union_sfa_row_mask(keys[i]);
        size_t j = i + 1;
        while (j < keys.size() && union_sfa_block_id(keys[j]) == blk) {
            rmask |= union_sfa_row_mask(keys[j]);
            ++j;
        }
        int pop = 0;
        for (int r = 0; r < n_rows; ++r) {
            pop += (rmask >> r) & 1u;
        }
        res.sum_row_entries += pop;
        if ((int) res.entries.size() < max_union) {
            res.entries.push_back(union_sfa_pack(blk, rmask));
        }
        i = j;
    }
    return res;
}

// CPU reference union builder from materialized sparse mask sel[r * n_kv + pos] (matches GPU Path 1B bit-for-bit).
static inline union_sfa_build_result union_sfa_build_from_mask_cpu(
        const float * sel_mask,
        const int     n_kv,
        const int     n_rows,
        const int     max_union) {
    union_sfa_build_result res;
    if (n_rows < UNION_SFA_MIN_ROWS || n_rows > UNION_SFA_MAX_ROWS || n_kv <= 0 || max_union <= 0) {
        return res;
    }
    const int lim = (int) std::min<int64_t>((int64_t) n_kv, (int64_t) UNION_SFA_MAX_BLOCK_ID + 1);
    for (int p = 0; p < lim; ++p) {
        uint32_t rmask = 0u;
        int pop = 0;
        for (int r = 0; r < n_rows; ++r) {
            if (std::isfinite(sel_mask[(size_t) r * (size_t) n_kv + (size_t) p])) {
                rmask |= (1u << r);
                ++pop;
            }
        }
        if (rmask != 0u) {
            res.sum_row_entries += pop;
            if ((int) res.entries.size() < max_union) {
                res.entries.push_back(union_sfa_pack((uint32_t) p, rmask));
            }
        }
    }
    return res;
}

// CPU reference: tiled online-softmax + Split-K LSE combine over the compact union block list.
// Q: [n_rows, n_head, D], K: [n_kv, D], V: [n_kv, D], out: [n_rows, n_head, D].
static inline void union_sfa_attn_union_cpu(
        const float *                 Q,
        const float *                 K,
        const float *                 V,
        const std::vector<uint32_t> & union_entries,
        const int                     n_rows,
        const int                     n_head,
        const int                     D,
        const float                   scale,
        const int                     n_splits,
        const int                     block_n,
        float *                       out) {
    const int union_len = (int) union_entries.size();
    const int n_tiles   = (union_len + block_n - 1) / block_n;
    const int S         = std::max(1, n_splits);

    std::vector<float> m_part((size_t) S * n_rows * n_head, -std::numeric_limits<float>::infinity());
    std::vector<float> l_part((size_t) S * n_rows * n_head, 0.0f);
    std::vector<float> o_part((size_t) S * n_rows * n_head * D, 0.0f);

    for (int sp = 0; sp < S; ++sp) {
        const int t_start = (sp * n_tiles) / S;
        const int t_end   = ((sp + 1) * n_tiles) / S;
        if (t_start >= t_end) {
            continue;
        }
        for (int r = 0; r < n_rows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                float m_cur = -std::numeric_limits<float>::infinity();
                float l_cur = 0.0f;
                std::vector<float> acc(D, 0.0f);
                const float * q_row = Q + ((size_t) r * n_head + h) * D;

                for (int tile = t_start; tile < t_end; ++tile) {
                    const int base = tile * block_n;
                    std::vector<float> scores(block_n, -std::numeric_limits<float>::infinity());
                    float m_tile = -std::numeric_limits<float>::infinity();

                    for (int j = 0; j < block_n; ++j) {
                        const int idx = base + j;
                        if (idx >= union_len) {
                            break;
                        }
                        const uint32_t e = union_entries[idx];
                        if (!union_sfa_row_selected(e, r)) {
                            scores[j] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const uint32_t pos = union_sfa_block_id(e);
                        const float * k_row = K + (size_t) pos * D;
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += (q_row[d] * scale) * k_row[d];
                        }
                        scores[j] = dot;
                        if (dot > m_tile) {
                            m_tile = dot;
                        }
                    }

                    const float m_new = std::max(m_cur, m_tile);
                    const bool  valid = std::isfinite(m_new) && (m_new > -std::numeric_limits<float>::infinity());
                    const float alpha = (valid && std::isfinite(m_cur) && (m_cur > -std::numeric_limits<float>::infinity()))
                        ? std::exp(m_cur - m_new) : 0.0f;

                    for (int d = 0; d < D; ++d) {
                        acc[d] *= alpha;
                    }
                    float l_add = 0.0f;
                    for (int j = 0; j < block_n; ++j) {
                        const int idx = base + j;
                        if (idx >= union_len) {
                            break;
                        }
                        const float p = (valid && std::isfinite(scores[j])) ? std::exp(scores[j] - m_new) : 0.0f;
                        if (p == 0.0f) {
                            continue;
                        }
                        l_add += p;
                        const uint32_t pos = union_sfa_block_id(union_entries[idx]);
                        const float * v_row = V + (size_t) pos * D;
                        for (int d = 0; d < D; ++d) {
                            acc[d] += p * v_row[d];
                        }
                    }
                    l_cur = alpha * l_cur + l_add;
                    m_cur = m_new;
                }

                const size_t slot = ((size_t) sp * n_rows + r) * n_head + h;
                m_part[slot] = m_cur;
                l_part[slot] = l_cur;
                if (l_cur > 0.0f) {
                    std::memcpy(&o_part[slot * D], acc.data(), (size_t) D * sizeof(float));
                }
            }
        }
    }

    // Split-K LSE combine
    for (int r = 0; r < n_rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            float m_glob = -std::numeric_limits<float>::infinity();
            for (int sp = 0; sp < S; ++sp) {
                const size_t slot = ((size_t) sp * n_rows + r) * n_head + h;
                if (l_part[slot] > 0.0f && m_part[slot] > m_glob) {
                    m_glob = m_part[slot];
                }
            }
            float l_tot = 0.0f;
            float * dst = out + ((size_t) r * n_head + h) * D;
            std::fill(dst, dst + D, 0.0f);
            if (std::isfinite(m_glob)) {
                for (int sp = 0; sp < S; ++sp) {
                    const size_t slot = ((size_t) sp * n_rows + r) * n_head + h;
                    if (l_part[slot] <= 0.0f) {
                        continue;
                    }
                    const float w = std::exp(m_part[slot] - m_glob);
                    l_tot += w * l_part[slot];
                    const float * src = &o_part[slot * D];
                    for (int d = 0; d < D; ++d) {
                        dst[d] += w * src[d];
                    }
                }
            }
            if (l_tot > 0.0f) {
                const float inv_l = 1.0f / l_tot;
                for (int d = 0; d < D; ++d) {
                    dst[d] *= inv_l;
                }
            }
        }
    }
}

// CPU independent per-row attention reference (scans each row's own visible positions independently).
static inline void union_sfa_attn_indep_cpu(
        const float * Q,
        const float * K,
        const float * V,
        const float * sel_mask,
        const int     n_kv,
        const int     n_rows,
        const int     n_head,
        const int     D,
        const float   scale,
        float *       out) {
    for (int r = 0; r < n_rows; ++r) {
        const float * m_row = sel_mask + (size_t) r * n_kv;
        for (int h = 0; h < n_head; ++h) {
            const float * q_row = Q + ((size_t) r * n_head + h) * D;
            std::vector<int>   pos_list;
            std::vector<double> scores;
            double m_max = -std::numeric_limits<double>::infinity();
            for (int p = 0; p < n_kv; ++p) {
                if (!std::isfinite(m_row[p])) {
                    continue;
                }
                const float * k_row = K + (size_t) p * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += (double) (q_row[d] * scale) * (double) k_row[d];
                }
                pos_list.push_back(p);
                scores.push_back(dot);
                if (dot > m_max) {
                    m_max = dot;
                }
            }
            float * dst = out + ((size_t) r * n_head + h) * D;
            if (pos_list.empty() || !std::isfinite(m_max)) {
                std::fill(dst, dst + D, 0.0f);
                continue;
            }
            std::vector<double> acc(D, 0.0);
            double l_sum = 0.0;
            for (size_t i = 0; i < pos_list.size(); ++i) {
                const double w = std::exp(scores[i] - m_max);
                l_sum += w;
                const float * v_row = V + (size_t) pos_list[i] * D;
                for (int d = 0; d < D; ++d) {
                    acc[d] += w * (double) v_row[d];
                }
            }
            for (int d = 0; d < D; ++d) {
                dst[d] = (float) (acc[d] / l_sum);
            }
        }
    }
}

#endif // !defined(__CUDA_ARCH__)
