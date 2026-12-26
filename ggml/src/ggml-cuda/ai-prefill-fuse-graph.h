#pragma once

// Pure C++17 graph-safety analyzer for skipping redundant FP32 HBM stores in fused
// activation-quantizing producers (RMSNorm+MUL and GLU/SITU) when every downstream
// consumer in the full computation graph reads the cached quantized representation directly.

#include "ggml.h"
#include "ggml-impl.h"

#include <cstddef>
#include <cstdint>

enum ai_f32_skip_reject_code : int {
    AI_F32_SKIP_OK = 0,
    AI_F32_SKIP_REJ_EVAL_CB,
    AI_F32_SKIP_REJ_INVALID,
    AI_F32_SKIP_REJ_USE_COUNTS,
    AI_F32_SKIP_REJ_PROD_PROPS,
    AI_F32_SKIP_REJ_NON_MATCH_READER,
    AI_F32_SKIP_REJ_CONSUMER_NOT_GUARANTEED,
    AI_F32_SKIP_REJ_BUF_OVERWRITE,
    AI_F32_SKIP_REJ_EXT_SLICE,
    AI_F32_SKIP_REJ_SLICE_END,
    AI_F32_SKIP_REJ_INTERVENING_OP,
    AI_F32_SKIP_REJ_LOOKAHEAD,
    AI_F32_SKIP_REJ_COUNT
};

struct ai_f32_skip_result {
    bool                    can_skip      = false;
    int                     matched_uses  = 0;
    int                     last_use_idx  = -1;
    ai_f32_skip_reject_code reject_code   = AI_F32_SKIP_OK;
    const char *            reject_reason = nullptr;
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

// Verifies whether `prod_out` (produced at `cgraph->nodes[prod_idx]`) can safely omit
// its FP32 HBM store because:
//   1. No eval callback / external observer is active (`!eval_cb_active`),
//   2. `cgraph` has valid `visited_hash_set` + `use_counts` and `prod_out` owns its own
//      buffer (not a view, not flagged OUTPUT/INPUT/PARAM),
//   3. Every reader of `prod_out` (and of any trivial zero-offset VIEW/RESHAPE of `prod_out`)
//      exists inside this `cgraph` slice — verified via exact `ggml_node_get_use_count` matching
//      for both `prod_out` and every trivial view — AND passes `consumer_matches(node)`,
//   4. Once all `use_count` readers of `prod_out` and all tracked views have been accounted for
//      and matched, scanning stops immediately (harmless allocator buffer reuse occurring strictly
//      after the last reader is never rejected),
//   5. Every node strictly between `prod_idx` and `last_use_idx` is either a tracked trivial view
//      of `prod_out` or a matched consumer (zero intervening ops that can evict cache entries),
//   6. `last_use_idx < cgraph->n_nodes - 1` (defense-in-depth against slices ending on a consumer), and
//   7. Exact matched consumer count equals `expected_uses` (>= 1).
// ops_between leaves rule 5 out, for producers whose entry cannot be evicted while it has readers left.
template <typename ConsumerMatchesFn>
static inline ai_f32_skip_result ai_analyze_skip_f32_store(
        const struct ggml_cgraph * cgraph,
        int prod_idx,
        const struct ggml_tensor * prod_out,
        int expected_uses,
        bool eval_cb_active,
        ConsumerMatchesFn && consumer_matches,
        bool ops_between = false) {
    ai_f32_skip_result res;
    auto reject = [&](ai_f32_skip_reject_code code, const char * reason) -> ai_f32_skip_result {
        res.can_skip      = false;
        res.reject_code   = code;
        res.reject_reason = reason;
        return res;
    };

    if (eval_cb_active) {
        return reject(AI_F32_SKIP_REJ_EVAL_CB, "eval_cb_active");
    }
    if (!cgraph || prod_idx < 0 || prod_idx >= cgraph->n_nodes || !prod_out || !prod_out->data) {
        return reject(AI_F32_SKIP_REJ_INVALID, "invalid_args");
    }
    if (cgraph->nodes[prod_idx] != prod_out) {
        return reject(AI_F32_SKIP_REJ_INVALID, "prod_idx_mismatch");
    }
    if (expected_uses <= 0) {
        return reject(AI_F32_SKIP_REJ_INVALID, "no_expected_uses");
    }
    if (cgraph->visited_hash_set.used == nullptr || cgraph->use_counts == nullptr) {
        return reject(AI_F32_SKIP_REJ_USE_COUNTS, "no_use_counts");
    }
    const int32_t expected_prod_uses = ggml_node_get_use_count(cgraph, prod_idx);
    if (expected_prod_uses <= 0) {
        return reject(AI_F32_SKIP_REJ_USE_COUNTS, "zero_graph_uses");
    }
    if (prod_out->view_src != nullptr) {
        return reject(AI_F32_SKIP_REJ_PROD_PROPS, "prod_is_view");
    }
    if ((prod_out->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) != 0) {
        return reject(AI_F32_SKIP_REJ_PROD_PROPS, "prod_flagged");
    }
    if (prod_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(prod_out)) {
        return reject(AI_F32_SKIP_REJ_PROD_PROPS, "prod_not_contig_f32");
    }
    const size_t  p_bytes = ggml_nbytes(prod_out);
    const int64_t p_rows  = ggml_nrows(prod_out);
    if (p_bytes == 0 || p_rows <= 0 || p_rows > 65535) {
        return reject(AI_F32_SKIP_REJ_PROD_PROPS, "prod_bad_shape");
    }

    static constexpr int MAX_VIEWS = 16;
    const struct ggml_tensor * view_nodes[MAX_VIEWS] = {};
    int32_t view_expected_uses[MAX_VIEWS] = {};
    int32_t view_seen_refs[MAX_VIEWS]     = {};
    int     n_views = 0;

    int32_t direct_prod_refs = 0;
    int     matched_uses     = 0;
    int     last_use_idx     = -1;

    auto all_refs_accounted = [&]() -> bool {
        if (direct_prod_refs != expected_prod_uses) {
            return false;
        }
        for (int v = 0; v < n_views; ++v) {
            if (view_seen_refs[v] != view_expected_uses[v]) {
                return false;
            }
        }
        return true;
    };

    for (int j = prod_idx + 1; j < cgraph->n_nodes; ++j) {
        const struct ggml_tensor * node = cgraph->nodes[j];
        if (!node) {
            continue;
        }

        // 1. Inspect all inputs of `node` for exact pointer match or address overlap with `prod_out`.
        bool reads_prod_src1  = false;
        bool reads_prod_other = false;
        bool src0_is_tracked  = false;

        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const struct ggml_tensor * src = node->src[s];
            if (!src) {
                continue;
            }
            bool exact_tracked = false;
            if (src == prod_out) {
                direct_prod_refs++;
                exact_tracked = true;
            } else {
                for (int v = 0; v < n_views; ++v) {
                    if (src == view_nodes[v]) {
                        view_seen_refs[v]++;
                        exact_tracked = true;
                        break;
                    }
                }
            }
            const bool overlaps = exact_tracked ||
                (src->data != nullptr && ai_f32_ranges_overlap(src->data, ggml_nbytes(src), prod_out->data, p_bytes));
            if (overlaps) {
                if (s == 0 && exact_tracked) {
                    src0_is_tracked = true;
                }
                if (s == 1 && exact_tracked && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) {
                    reads_prod_src1 = true;
                } else {
                    reads_prod_other = true;
                }
            }
        }

        if (reads_prod_other) {
            // Pure contiguous zero-offset same-size VIEW / RESHAPE of prod_out (or a tracked view).
            const bool trivial_view =
                (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE) &&
                !reads_prod_src1 &&
                src0_is_tracked &&
                node->view_offs == 0 &&
                node->data == prod_out->data &&
                node->type == prod_out->type &&
                ggml_is_contiguous(node) &&
                ggml_nbytes(node) == p_bytes &&
                (node->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) == 0;
            if (!trivial_view) {
                return reject(AI_F32_SKIP_REJ_NON_MATCH_READER, "non_matching_reader");
            }
            if (n_views >= MAX_VIEWS) {
                return reject(AI_F32_SKIP_REJ_NON_MATCH_READER, "too_many_views");
            }
            const int32_t v_uses = ggml_node_get_use_count(cgraph, j);
            if (v_uses <= 0) {
                return reject(AI_F32_SKIP_REJ_USE_COUNTS, "view_zero_uses");
            }
            view_nodes[n_views]         = node;
            view_expected_uses[n_views] = v_uses;
            view_seen_refs[n_views]     = 0;
            n_views++;
            continue;
        }

        if (reads_prod_src1) {
            const struct ggml_tensor * src1 = node->src[1];
            if (!src1 || src1->data != prod_out->data || src1->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(src1) || src1->ne[0] != prod_out->ne[0] ||
                    ggml_nrows(src1) != p_rows) {
                return reject(AI_F32_SKIP_REJ_NON_MATCH_READER, "src1_shape_mismatch");
            }
            if (!consumer_matches(node)) {
                return reject(AI_F32_SKIP_REJ_CONSUMER_NOT_GUARANTEED, "consumer_not_guaranteed");
            }
            matched_uses++;
            last_use_idx = j;
        }

        // 2. Reject any write overlapping `prod_out`'s buffer while `prod_out` still has live readers
        //    (including an in-place write on a matched consumer itself).
        if (node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE &&
                node->data != nullptr &&
                ai_f32_ranges_overlap(node->data, ggml_nbytes(node), prod_out->data, p_bytes)) {
            return reject(AI_F32_SKIP_REJ_BUF_OVERWRITE, "buffer_overwrite_hazard");
        }

        // 3. Stop scanning immediately once EVERY use_count reader of prod_out (and all tracked views)
        //    in the entire computation graph has been accounted for and matched. Any later write
        //    (full or partial buffer overlap) is harmless gallocr buffer reuse after lifetime end.
        if (matched_uses == expected_uses && all_refs_accounted()) {
            break;
        }
    }

    if (matched_uses <= 0) {
        return reject(AI_F32_SKIP_REJ_EXT_SLICE, "zero_matched_uses");
    }
    if (matched_uses != expected_uses) {
        return reject(AI_F32_SKIP_REJ_EXT_SLICE, "use_count_mismatch");
    }
    if (!all_refs_accounted()) {
        return reject(AI_F32_SKIP_REJ_EXT_SLICE, "external_slice_consumer");
    }
    if (last_use_idx >= cgraph->n_nodes - 1) {
        return reject(AI_F32_SKIP_REJ_SLICE_END, "consumer_at_slice_end");
    }

    // 4. Require EVERY node strictly between prod_idx and last_use_idx to be either a tracked
    //    trivial view of prod_out or a matched consumer of prod_out (zero intervening ops of any
    //    kind that could reserve/evict cache entries or trigger side-stream execution).
    for (int k = prod_idx + 1; !ops_between && k < last_use_idx; ++k) {
        const struct ggml_tensor * mid = cgraph->nodes[k];
        if (!mid) {
            return reject(AI_F32_SKIP_REJ_INTERVENING_OP, "intervening_op");
        }
        bool allowed = false;
        for (int v = 0; v < n_views; ++v) {
            if (mid == view_nodes[v]) {
                allowed = true;
                break;
            }
        }
        if (!allowed && (mid->op == GGML_OP_MUL_MAT || mid->op == GGML_OP_MUL_MAT_ID)) {
            const struct ggml_tensor * s1 = mid->src[1];
            if (s1 == prod_out) {
                allowed = true;
            } else {
                for (int v = 0; v < n_views; ++v) {
                    if (s1 == view_nodes[v]) {
                        allowed = true;
                        break;
                    }
                }
            }
        }
        if (!allowed) {
            return reject(AI_F32_SKIP_REJ_INTERVENING_OP, "intervening_op");
        }
    }

    res.can_skip     = true;
    res.matched_uses = matched_uses;
    res.last_use_idx = last_use_idx;
    res.reject_code  = AI_F32_SKIP_OK;
    return res;
}
