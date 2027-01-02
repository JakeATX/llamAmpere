#pragma once

// [HILO] within-tensor high/low row split (amp.hilo.version 1)
//
// A weight <base> may be stored as three siblings instead of one tensor:
//   <base>.hi        type_hi [K, M_hi, E]   the rows kept at the higher precision
//   <base>.lo        type_lo [K, M_lo, E]   the other rows (any padding rows last, zero-filled)
//   <base>.row_perm  I32     [M_packed] or [M_packed, E]   packed row -> logical row, -1 = padding (never written)
// with M_hi, M_lo multiples of 16 and M_packed = M_hi + M_lo = ceil16(M_logical). amp.hilo.logical_rows.<base> holds
// M_logical when it is below M_packed. The model keeps a data-less proxy of logical shape [K, M_logical, E] in place
// of <base>; every matmul on the proxy runs as GGML_OP_MUL_MAT_HILO / GGML_OP_MUL_MAT_HILO_ID on the siblings.
//
// The checks below are shared by the loader and the encoder tools, so a file the encoder writes is checked by the
// same code that loads it.

#include "ggml.h"
#include "ggml-ai4-decode.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_hilo_weight {
    ggml_tensor * hi       = nullptr;
    ggml_tensor * lo       = nullptr;
    ggml_tensor * row_perm = nullptr;
    int64_t m_logical = 0;
    bool sorted_within_tiers = false;
};

using llama_hilo_weights = std::unordered_map<const ggml_tensor *, llama_hilo_weight>;

static constexpr int64_t LLAMA_HILO_ROWS = 16;

static inline std::string llama_hilo_name(const std::string & base, const char * part) {
    return base + "." + part;
}

static inline std::string llama_hilo_logical_rows_key(const std::string & base) {
    return "amp.hilo.logical_rows." + base;
}

static inline bool llama_hilo_is_slab_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_AIT5V_U2_512: case GGML_TYPE_AIT4V_U2_512: case GGML_TYPE_AI8H: case GGML_TYPE_AI65NL:
        case GGML_TYPE_AIT2V: case GGML_TYPE_AIT25V: case GGML_TYPE_AIT3V: case GGML_TYPE_AIT35V: case GGML_TYPE_AIT175V:
        case GGML_TYPE_AIT3V2: case GGML_TYPE_AIT35V2: case GGML_TYPE_AIT25V2: case GGML_TYPE_AIT1V_T2B:
        case GGML_TYPE_AIF25_V3: case GGML_TYPE_AIF25_V3_128: case GGML_TYPE_AIF35_V3: case GGML_TYPE_AIF35_V3_128:
        case GGML_TYPE_AIF175_U2: case GGML_TYPE_AIF25_U2: case GGML_TYPE_AIF25_U2_512:
            return true;
        default:
            return ggml_ait_rate(t) != 0 || ggml_ai4_rate(t) != 0;
    }
}

// a tier type can hold rows of length K (slab formats: their K alignment; row formats: whole blocks)
static inline bool llama_hilo_type_fits(ggml_type t, int64_t K) {
    if ((int) t < 0 || t >= GGML_TYPE_COUNT || K <= 0) {
        return false;
    }
    if (llama_hilo_is_slab_type(t)) {
        return ggml_ai4_slab_nbytes(t, K) != 0;
    }
    if (t == GGML_TYPE_I8 || t == GGML_TYPE_I16 || t == GGML_TYPE_I32 || t == GGML_TYPE_I64) {
        return false;
    }
    const int64_t blck = ggml_blck_size(t);
    return ggml_type_size(t) > 0 && blck > 0 && K % blck == 0 && ggml_row_size(t, K) > 0;
}

// invariants 1-5 and 7 of the contract (shapes and types); "" when valid, else the reason
static inline std::string llama_hilo_validate_meta(const std::string & base, bool base_present,
        ggml_type type_hi, const int64_t * ne_hi, ggml_type type_lo, const int64_t * ne_lo,
        ggml_type type_perm, const int64_t * ne_perm, int64_t m_logical) {
    char buf[512];
    auto fail = [&](const char * what) {
        snprintf(buf, sizeof(buf), "HiLo tensor '%s': %s (hi [%lld, %lld, %lld, %lld] %s, lo [%lld, %lld, %lld, %lld] %s, "
                "row_perm [%lld, %lld, %lld, %lld] %s, logical rows %lld)", base.c_str(), what,
                (long long) ne_hi[0], (long long) ne_hi[1], (long long) ne_hi[2], (long long) ne_hi[3],
                (int) type_hi >= 0 && type_hi < GGML_TYPE_COUNT && ggml_type_name(type_hi) ? ggml_type_name(type_hi) : "?",
                (long long) ne_lo[0], (long long) ne_lo[1], (long long) ne_lo[2], (long long) ne_lo[3],
                (int) type_lo >= 0 && type_lo < GGML_TYPE_COUNT && ggml_type_name(type_lo) ? ggml_type_name(type_lo) : "?",
                (long long) ne_perm[0], (long long) ne_perm[1], (long long) ne_perm[2], (long long) ne_perm[3],
                (int) type_perm >= 0 && type_perm < GGML_TYPE_COUNT && ggml_type_name(type_perm) ? ggml_type_name(type_perm) : "?",
                (long long) m_logical);
        return std::string(buf);
    };
    if (base_present) {
        return fail("the monolithic tensor is also present");
    }
    const int64_t K = ne_hi[0];
    const int64_t E = ne_hi[2];
    if (K <= 0 || ne_lo[0] != K || E < 1 || ne_lo[2] != E || ne_hi[3] != 1 || ne_lo[3] != 1) {
        return fail("tiers differ in K or expert count, or are 4D");
    }
    const int64_t m_hi = ne_hi[1];
    const int64_t m_lo = ne_lo[1];
    if (m_hi < LLAMA_HILO_ROWS || m_lo < LLAMA_HILO_ROWS || m_hi % LLAMA_HILO_ROWS != 0 || m_lo % LLAMA_HILO_ROWS != 0) {
        return fail("tier row counts must be positive multiples of 16");
    }
    const int64_t m_packed = m_hi + m_lo;
    if (type_perm != GGML_TYPE_I32 || ne_perm[0] != m_packed || (ne_perm[1] != 1 && ne_perm[1] != E) ||
            ne_perm[2] != 1 || ne_perm[3] != 1) {
        return fail("row_perm must be I32 [M_hi + M_lo] or [M_hi + M_lo, E]");
    }
    if (m_logical <= 0 || m_logical > m_packed || m_packed - m_logical >= LLAMA_HILO_ROWS) {
        return fail("logical rows must be in (M_packed - 16, M_packed]");
    }
    if (type_hi == type_lo) {
        return fail("both tiers have one type (a monolithic tensor is expected)");
    }
    if (!llama_hilo_type_fits(type_hi, K) || !llama_hilo_type_fits(type_lo, K)) {
        return fail("a tier type cannot hold rows of this K");
    }
    return std::string();
}

// invariant 6: each of the n_maps slices of perm ([m_packed] each) is a bijection onto [0, m_logical) plus exactly
// m_packed - m_logical sentinels (-1), which must fill exactly the .lo tail [m_logical, m_packed). sorted (optional): set to whether every tier segment is ascending, sentinels last
static inline std::string llama_hilo_validate_perm(const int32_t * perm, int64_t m_hi, int64_t m_packed, int64_t n_maps,
        int64_t m_logical, bool * sorted = nullptr) {
    char buf[256];
    if (perm == nullptr || m_packed <= 0 || n_maps <= 0 || m_logical <= 0 || m_logical > m_packed || m_hi <= 0 || m_hi >= m_packed) {
        return "HiLo row_perm: invalid sizes";
    }
    std::vector<uint8_t> seen((size_t) m_logical);
    bool srt = true;
    for (int64_t e = 0; e < n_maps; ++e) {
        const int32_t * p = perm + e * m_packed;
        std::fill(seen.begin(), seen.end(), 0);
        int64_t n_pad = 0;
        for (int64_t i = 0; i < m_packed; ++i) {
            const int32_t r = p[i];
            if ((r == -1) != (i >= m_logical)) {
                snprintf(buf, sizeof(buf), "HiLo row_perm: map %lld entry %lld = %d, sentinels must fill exactly the .lo tail [%lld, %lld)",
                        (long long) e, (long long) i, r, (long long) m_logical, (long long) m_packed);
                return buf;
            }
            if (r == -1) {
                ++n_pad;
                continue;
            }
            if (r < 0 || r >= m_logical) {
                snprintf(buf, sizeof(buf), "HiLo row_perm: map %lld entry %lld = %d is outside [0, %lld)",
                        (long long) e, (long long) i, r, (long long) m_logical);
                return buf;
            }
            if (seen[r]) {
                snprintf(buf, sizeof(buf), "HiLo row_perm: map %lld names logical row %d twice", (long long) e, r);
                return buf;
            }
            seen[r] = 1;
            if (i > 0 && i != m_hi && (p[i - 1] == -1 || p[i - 1] > r)) {
                srt = false;
            }
        }
        if (n_pad != m_packed - m_logical) {
            snprintf(buf, sizeof(buf), "HiLo row_perm: map %lld has %lld padding entries, expected %lld",
                    (long long) e, (long long) n_pad, (long long) (m_packed - m_logical));
            return buf;
        }
    }
    if (sorted) {
        *sorted = srt;
    }
    return std::string();
}

// inv[logical row] = packed row (the gather map of a frequency-tiered head); false when perm is not a valid map
static inline bool llama_hilo_invert_perm(const int32_t * row_perm, int64_t m_packed, int64_t m_logical, int32_t * inv) {
    if (row_perm == nullptr || inv == nullptr || m_logical <= 0 || m_logical > m_packed) {
        return false;
    }
    for (int64_t r = 0; r < m_logical; ++r) {
        inv[r] = -1;
    }
    int64_t n = 0;
    for (int64_t p = 0; p < m_packed; ++p) {
        const int32_t r = row_perm[p];
        if (r == -1) {
            continue;
        }
        if (r < 0 || r >= m_logical || inv[r] != -1) {
            return false;
        }
        inv[r] = (int32_t) p;
        ++n;
    }
    return n == m_logical;
}

static inline int32_t llama_hilo_flags(const llama_hilo_weight & hw, bool fp32_acc) {
    return (fp32_acc ? GGML_HILO_FLAG_FP32_ACC : 0) | (hw.sorted_within_tiers ? GGML_HILO_FLAG_SORTED : 0);
}

static inline ggml_tensor * llama_hilo_mul_mat(ggml_context * ctx, const llama_hilo_weight & hw, ggml_tensor * x, bool fp32_acc = false) {
    return ggml_mul_mat_hilo(ctx, hw.hi, hw.lo, x, hw.row_perm, (int32_t) hw.m_logical, llama_hilo_flags(hw, fp32_acc));
}

static inline ggml_tensor * llama_hilo_mul_mat_id(ggml_context * ctx, const llama_hilo_weight & hw, ggml_tensor * x, ggml_tensor * ids,
        bool fp32_acc = false) {
    return ggml_mul_mat_hilo_id(ctx, hw.hi, hw.lo, x, ids, hw.row_perm, (int32_t) hw.m_logical, llama_hilo_flags(hw, fp32_acc));
}

// Turns every MUL_MAT / MUL_MAT_ID node whose weight is a HiLo proxy into the HiLo op in place (same output shape),
// so graph code that multiplies a weight directly needs no HiLo branch of its own. Throws when any other op reads a
// proxy (a proxy has no data). Returns the number of nodes rewritten.
static inline int llama_hilo_rewrite_graph(ggml_cgraph * gf, const std::function<const llama_hilo_weight *(const ggml_tensor *)> & find) {
    if (gf == nullptr) {
        return 0;
    }
    int n = 0;
    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            const llama_hilo_weight * hw = src != nullptr ? find(src) : nullptr;
            if (hw == nullptr) {
                continue;
            }
            const bool mm    = node->op == GGML_OP_MUL_MAT    && s == 0;
            const bool mm_id = node->op == GGML_OP_MUL_MAT_ID && s == 0;
            if (!mm && !mm_id) {
                throw std::runtime_error(std::string("HiLo weight '") + src->name + "' is read by " + ggml_op_desc(node) +
                        " (node '" + node->name + "'); only matrix multiplications can use a row-split weight");
            }
            ggml_tensor * x   = node->src[1];
            ggml_tensor * ids = mm_id ? node->src[2] : nullptr;
            if (x->type != GGML_TYPE_F32) {
                throw std::runtime_error(std::string("HiLo weight '") + src->name + "' is multiplied with a non-F32 activation");
            }
            const bool fp32_acc = node->op_params[0] == GGML_PREC_F32;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                node->src[k] = nullptr;
            }
            memset(node->op_params, 0, sizeof(node->op_params));
            node->src[0] = hw->hi;
            node->src[1] = hw->lo;
            node->src[2] = x;
            if (mm) {
                node->op     = GGML_OP_MUL_MAT_HILO;
                node->src[3] = hw->row_perm;
            } else {
                node->op     = GGML_OP_MUL_MAT_HILO_ID;
                node->src[3] = ids;
                node->src[4] = hw->row_perm;
            }
            node->op_params[0] = (int32_t) hw->m_logical;
            node->op_params[1] = llama_hilo_flags(*hw, fp32_acc);
            ++n;
            break;
        }
    }
    if (n > 0) {
        ggml_graph_rebuild(gf); // the proxies leave the leaf list, the tiers and maps join it
    }
    return n;
}

static inline int llama_hilo_rewrite_graph(ggml_cgraph * gf, const llama_hilo_weights & hilo) {
    if (hilo.empty()) {
        return 0;
    }
    return llama_hilo_rewrite_graph(gf, [&](const ggml_tensor * t) -> const llama_hilo_weight * {
        const auto it = hilo.find(t);
        return it == hilo.end() ? nullptr : &it->second;
    });
}
