#pragma once

// Pure C++17 graph-safety analyzer for skipping redundant FP32 HBM stores in fused
// activation-quantizing producers (RMSNorm+MUL and GLU/SITU) when every downstream
// consumer in the computation graph reads the cached quantized representation directly.

#include "ggml.h"
#include "ggml-impl.h"

#include <cstddef>
#include <cstdint>

struct ai_f32_skip_result {
    bool         can_skip      = false;
    int          matched_uses  = 0;
    int          last_use_idx  = -1;
    const char * reject_reason = nullptr;
};

static inline bool ai_f32_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (!a || !b || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + na;
    const uintptr_t b1 = b0 + nb;
    return a0 < b1 && b0 < a1;
}

static inline bool ai_f32_is_evicting_producer_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_RMS_NORM:
        case GGML_OP_GLU:
        case GGML_OP_ADD:
        case GGML_OP_CUSTOM:
            return true;
        default:
            return false;
    }
}

// Verifies whether `prod_out` (produced at `cgraph->nodes[prod_idx]`) can safely omit
// its FP32 HBM store because:
//   1. `prod_out` owns its own buffer (not a view, not an output/input/param tensor),
//   2. Every subsequent node in `cgraph` reading any byte overlapping `prod_out` before
//      a full buffer reuse overwrite is either a contiguous zero-offset same-size VIEW/RESHAPE
//      or a MUL_MAT / MUL_MAT_ID whose `src[1]` matches `prod_out` and passes `consumer_matches(node)`,
//   3. Exact count of matching consumers equals `expected_uses` (>= 1), and
//   4. Zero potentially cache-evicting producer ops execute between `prod_idx` and `last_use_idx`.
template <typename ConsumerMatchesFn>
static inline ai_f32_skip_result ai_analyze_skip_f32_store(
        const struct ggml_cgraph * cgraph,
        int prod_idx,
        const struct ggml_tensor * prod_out,
        int expected_uses,
        ConsumerMatchesFn && consumer_matches) {
    ai_f32_skip_result res;
    if (!cgraph || prod_idx < 0 || prod_idx >= cgraph->n_nodes || !prod_out || !prod_out->data) {
        res.reject_reason = "invalid_args";
        return res;
    }
    if (expected_uses <= 0) {
        res.reject_reason = "no_expected_uses";
        return res;
    }
    if (prod_out->view_src != nullptr) {
        res.reject_reason = "prod_is_view";
        return res;
    }
    if ((prod_out->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) != 0) {
        res.reject_reason = "prod_flagged";
        return res;
    }
    if (prod_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(prod_out)) {
        res.reject_reason = "prod_not_contig_f32";
        return res;
    }
    const size_t  p_bytes = ggml_nbytes(prod_out);
    const int64_t p_rows  = ggml_nrows(prod_out);
    if (p_bytes == 0 || p_rows <= 0 || p_rows > 65535) {
        res.reject_reason = "prod_bad_shape";
        return res;
    }

    int matched_uses = 0;
    int last_use_idx = -1;

    for (int j = prod_idx + 1; j < cgraph->n_nodes; ++j) {
        const struct ggml_tensor * node = cgraph->nodes[j];
        if (!node) {
            continue;
        }

        // 1. Inspect all inputs of `node` for alias / overlap with `prod_out`.
        bool reads_prod_src1   = false;
        bool reads_prod_other  = false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const struct ggml_tensor * src = node->src[s];
            if (!src || !src->data) {
                continue;
            }
            if (src == prod_out || ai_f32_ranges_overlap(src->data, ggml_nbytes(src), prod_out->data, p_bytes)) {
                if (s == 1 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) {
                    reads_prod_src1 = true;
                } else {
                    reads_prod_other = true;
                }
            }
        }

        if (reads_prod_other) {
            // Pure contiguous zero-offset same-size VIEW / RESHAPE of prod_out is allowed
            // (its own downstream consumers will be checked by the exact same overlap loop).
            const bool trivial_view =
                (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE) &&
                !reads_prod_src1 &&
                node->src[0] != nullptr &&
                node->data == prod_out->data &&
                node->type == prod_out->type &&
                ggml_is_contiguous(node) &&
                ggml_nbytes(node) == p_bytes &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (!trivial_view) {
                res.reject_reason = "non_matching_reader";
                return res;
            }
            continue;
        }

        if (reads_prod_src1) {
            const struct ggml_tensor * src1 = node->src[1];
            if (!src1 || src1->data != prod_out->data || src1->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(src1) || src1->ne[0] != prod_out->ne[0] ||
                    ggml_nrows(src1) != p_rows) {
                res.reject_reason = "src1_shape_mismatch";
                return res;
            }
            if (!consumer_matches(node)) {
                res.reject_reason = "consumer_not_guaranteed";
                return res;
            }
            matched_uses++;
            last_use_idx = j;
        }

        // 2. Check whether `node` overwrites `prod_out`'s buffer (buffer reuse by gallocr).
        if (node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE &&
                node->data != nullptr &&
                ai_f32_ranges_overlap(node->data, ggml_nbytes(node), prod_out->data, p_bytes)) {
            if (matched_uses > 0 && node->data == prod_out->data && ggml_nbytes(node) >= p_bytes) {
                // Full buffer overwrite after all matched consumers; prod_out is now dead.
                break;
            }
            res.reject_reason = "buffer_overwrite_hazard";
            return res;
        }
    }

    if (matched_uses <= 0) {
        res.reject_reason = "zero_matched_uses";
        return res;
    }
    if (matched_uses != expected_uses) {
        res.reject_reason = "use_count_mismatch";
        return res;
    }

    // 3. Guarantee zero cache-evicting producer ops between prod_idx and last_use_idx.
    for (int k = prod_idx + 1; k < last_use_idx; ++k) {
        const struct ggml_tensor * mid = cgraph->nodes[k];
        if (mid && ai_f32_is_evicting_producer_op(mid->op)) {
            res.reject_reason = "intervening_producer";
            return res;
        }
    }

    res.can_skip     = true;
    res.matched_uses = matched_uses;
    res.last_use_idx = last_use_idx;
    return res;
}
