#pragma once

// Static liveness / required-operand table for the reverse-tape backward pass.
//
// Pure, routing-independent mapping from (ggml_op, active_hooks, node_context)
// to the forward operands and auxiliary tensors read by sweep_backward_impl in
// tools/amp-quant/amp_yaqa.cpp.
//
// Safety invariants:
//   - Unknown / unhandled ops conservatively capture all operands, self, and aux.
//   - Linear hooks (AMP_HOOK_LINEAR / AMP_HOOK_MOE_LINEAR) request BOTH x and
//     output y (need_self) by default, because need_linear_y_fn fails if y is
//     missing. Callers that never read y (e.g. YAQA) may opt out explicitly
//     with AMP_HOOK_LINEAR_X_ONLY.
//   - Dynamic MoE routing ops (MUL_MAT_ID, MUL_MAT_HILO_ID) always request their
//     routing-ID operand and aux capture; routing changes tensor contents, never
//     the graph topology or operand dependency set.
//   - Copy-by-default: compute_graph_capture_plan() sets force_copy=1 on every
//     captured node unless the caller explicitly marks it AMP_NODE_PERSISTENT_STORAGE
//     AND no in-place writer (or view alias) touches its storage root.
//     Allocator buffer reuse (ggml-alloc) and leaf KV/state buffers are not
//     visible to the node table, so copy-by-default is required for soundness.
//   - Miss rule: NEVER substitute zeros. On a missing operand during a pruned
//     attempt, report_miss() logs "[amp-tape-live] MISS ..." and returns
//     RetryFullCapture. On a miss when the current attempt is ALREADY full
//     capture (or kill switch is disabled), it returns FailHard to prevent
//     infinite retry loops.
//   - Kill switch: AMP_TAPE_LIVENESS=0 disables static pruning (captures all).
//
// Integration notes for S10:
//   - In polish mode, keep eval_callback(ask=true) returning true (unfused
//     boundaries per amp_yaqa.h:239-242); apply the plan only on ask=false.
//   - Validate captured operands against the plan BEFORE any hook fires so
//     discard-and-rerun does not require rolling back accumulated gradients.
//   - Note: TapeNode::src has 10 entries while GGML_MAX_SRC may be 12; clamp
//     source loops to the tape node array size when wiring into amp_yaqa.cpp.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace amp_tape_live {

static_assert(GGML_MAX_SRC <= 16, "OperandReq::src_mask must be widened if GGML_MAX_SRC > 16");

constexpr uint16_t kAllSrcMask =
    (GGML_MAX_SRC == 16) ? uint16_t(0xFFFFu) : uint16_t((1u << GGML_MAX_SRC) - 1u);

static constexpr inline uint16_t src_bit(int s) {
    return (s >= 0 && s < GGML_MAX_SRC) ? uint16_t(1u << s) : uint16_t(0u);
}

// Matches AmpReverseTape::Impl::CAP_NEED_{VAL,AUX} in tools/amp-quant/amp_yaqa.cpp.
constexpr uint8_t kCapNeedVal = 1u;
constexpr uint8_t kCapNeedAux = 2u;

// Active hook / mode bitmask passed to required_operands().
enum ActiveHooks : uint32_t {
    AMP_HOOK_NONE             = 0u,
    AMP_HOOK_LINEAR           = 1u << 0, // hooks.on_linear (requests x + y unless LINEAR_X_ONLY)
    AMP_HOOK_MOE_LINEAR       = 1u << 1, // hooks.on_moe_linear (requests x + y unless LINEAR_X_ONLY)
    AMP_HOOK_INPUT_SCALE      = 1u << 2, // hooks.on_input_scale_grad (dense MUL_MAT: requests x)
    // Whole-row scale hook mode (need_linear_y_fn): requests output y (+ x).
    // NOTE: NOT hooks.on_row_scale_grad, which is lm_head-only and needs no captured y.
    AMP_HOOK_ROW_SCALE        = 1u << 3,
    AMP_HOOK_BIAS             = 1u << 4, // hooks.on_bias (1D ADD bias; no activation needed)
    AMP_HOOK_NORM_WEIGHT      = 1u << 5, // hooks.on_norm_weight / on_norm_rows (MUL 1D)
    AMP_HOOK_DISABLE_GDN_GRAD = 1u << 6, // opt-out matching enable_gdn_grad == false (default ON)
    AMP_HOOK_LINEAR_X_ONLY    = 1u << 7, // explicit opt-out for callers that never read y (e.g. YAQA)
};

// Optional per-node static metadata. Default-constructed NodeContext is always
// conservative (assumes src[0] may be a dynamic activation, unknown op_param0,
// non-persistent storage requiring a copy).
enum NodeFlags : uint32_t {
    AMP_NODE_NONE               = 0u,
    // Set ONLY when the node takes amp_yaqa.cpp's EXACT weight fast path:
    //   - MUL_MAT:    is_model_weight(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
    //                 nd.src[0]->ne[0] == w->ne[0] && nd.src[0]->ne[1] == w->ne[1]
    //                 (NEVER set for 3D weights such as MLA wk_b or non-allowed weights!)
    //   - MUL_MAT_ID: is_model_weight(w)
    // When unset, both src[0] and src[1] are conservatively captured.
    AMP_NODE_WEIGHT_SRC0        = 1u << 0,
    AMP_NODE_SKIP_LINEAR_HOOK   = 1u << 1, // per-tensor hook filter returned false (frozen layer)
    AMP_NODE_IS_INPLACE         = 1u << 2, // node overwrites an input buffer in place
    AMP_NODE_SRC0_IS_UNARY_RELU = 1u << 3, // SQR fed by UNARY(RELU): also capture self for fusion fallback
    AMP_NODE_IS_FUSED_WITH_PREV = 1u << 4, // node may be fused with prev op: also capture self
    AMP_NODE_GLU_SPLIT          = 1u << 5, // GLU has two distinct operands src[0], src[1]
    AMP_NODE_GLU_FUSED          = 1u << 6, // GLU has single packed operand src[0]
    // Caller guarantees this node's backing storage is persistent (never recycled
    // by ggml-alloc) and may be aliased UNLESS mutated by an in-place writer or
    // backed by an untabled leaf view. Note: any in-place op targeting an untabled
    // leaf MUST set AMP_NODE_IS_INPLACE (since view_src_idx == -1 cannot express it).
    AMP_NODE_PERSISTENT_STORAGE = 1u << 7,
};

struct NodeContext {
    uint32_t flags            = AMP_NODE_NONE;
    int32_t  op_param0        = 0;
    bool     has_op_param0    = false;
    uint16_t aliased_src_mask = 0u; // explicit bitmask of src[s] buffers written in place

    constexpr NodeContext() = default;
    constexpr explicit NodeContext(uint32_t f,
                                   int32_t  p0     = 0,
                                   bool     has_p0 = false,
                                   uint16_t alias  = 0u)
        : flags(f), op_param0(p0), has_op_param0(has_p0), aliased_src_mask(alias) {}
};

// Per-op static operand requirements returned by required_operands().
struct OperandReq {
    uint16_t src_mask            = 0u; // bit s => nd.src[s] forward value is read by backward
    uint16_t force_copy_src_mask = 0u; // bit s => node writes in place into src[s]; force copy if live
    uint8_t  need_self           = 0u; // 1 => nd.ptr forward output value is read by backward
    uint8_t  need_aux            = 0u; // 1 => auxiliary metadata (IDs, mask, RoPE pos, conv kernel)
    uint8_t  is_unknown          = 0u; // 1 => op not in table; conservative capture-all fallback

    constexpr bool need_src(int s) const {
        return (src_mask & src_bit(s)) != 0u;
    }
    constexpr bool force_copy_src(int s) const {
        return (force_copy_src_mask & src_bit(s)) != 0u;
    }
    constexpr bool any_capture() const {
        return src_mask != 0u || need_self != 0u || need_aux != 0u;
    }
    constexpr bool none() const {
        return !any_capture() && force_copy_src_mask == 0u;
    }
    constexpr bool operator==(const OperandReq & o) const {
        return src_mask == o.src_mask &&
               force_copy_src_mask == o.force_copy_src_mask &&
               need_self == o.need_self &&
               need_aux == o.need_aux &&
               is_unknown == o.is_unknown;
    }
    constexpr bool operator!=(const OperandReq & o) const {
        return !(*this == o);
    }
};

constexpr OperandReq full_capture_req(bool is_unknown = true) {
    OperandReq r;
    r.src_mask   = kAllSrcMask;
    r.need_self  = 1u;
    r.need_aux   = 1u;
    r.is_unknown = is_unknown ? 1u : 0u;
    return r;
}

constexpr bool is_view_alias_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

constexpr bool is_inplace_writer_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_SET_ROWS:
        case GGML_OP_CPY:
        case GGML_OP_SET:
        case GGML_OP_ACC:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return true;
        default:
            return false;
    }
}

constexpr uint16_t default_inplace_dst_mask(enum ggml_op op) {
    switch (op) {
        case GGML_OP_SET_ROWS:
            return src_bit(2); // src[2] is destination KV/tensor buffer
        case GGML_OP_CPY:
            return src_bit(1); // src[1] is destination buffer
        case GGML_OP_SET:
        case GGML_OP_ACC:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return src_bit(0);
        default:
            return src_bit(0); // ggml *_inplace ops overwrite src[0]
    }
}

// Pure kill-switch parser (testable without mutating process env).
inline bool is_enabled_from_env_value(const char * val) {
    if (!val || val[0] == '\0') return true; // default ON
    if (std::strcmp(val, "0") == 0 ||
        std::strcmp(val, "false") == 0 ||
        std::strcmp(val, "off") == 0) {
        return false;
    }
    return true;
}

inline bool is_liveness_enabled() {
    static const bool enabled = is_enabled_from_env_value(std::getenv("AMP_TAPE_LIVENESS"));
    return enabled;
}

// Pure static mapping: (op, active_hooks, ctx) -> OperandReq.
// Note: does NOT check AMP_TAPE_LIVENESS; compute_graph_capture_plan() applies
// the kill switch at graph level.
// Passing a default NodeContext is always safe (never drops a needed operand).
constexpr OperandReq required_operands(enum ggml_op op,
                                       uint32_t     active_hooks,
                                       NodeContext  ctx = NodeContext{}) {
    OperandReq r;

    switch (op) {
        // Leaf tensor (not a compute node).
        case GGML_OP_NONE:
            break;

        // Pure linear / shape / routing-free ops: backward reads only g_out (and op_params).
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_SCALE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_REPEAT:
        case GGML_OP_CONCAT:
        case GGML_OP_PAD:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_FILL:
            break;

        // Elementwise binary ops reading both forward operands.
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            r.src_mask = src_bit(0) | src_bit(1);
            break;

        // Norms / clamp / sqrt reading src[0].
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_CLAMP:
        case GGML_OP_SQRT:
            r.src_mask = src_bit(0);
            break;

        // Unary ops: NEG and piecewise-constant ops need no forward value.
        // Unknown unary op or missing op_param0 conservatively captures src[0].
        case GGML_OP_UNARY:
            if (ctx.has_op_param0) {
                switch (ctx.op_param0) {
                    case GGML_UNARY_OP_NEG:
                    case GGML_UNARY_OP_SGN:
                    case GGML_UNARY_OP_STEP:
                    case GGML_UNARY_OP_FLOOR:
                    case GGML_UNARY_OP_CEIL:
                    case GGML_UNARY_OP_ROUND:
                    case GGML_UNARY_OP_TRUNC:
                        break;
                    default:
                        r.src_mask = src_bit(0);
                        break;
                }
            } else {
                r.src_mask = src_bit(0);
            }
            break;

        // SQR normally reads src[0]; if fed by UNARY(RELU) (possible CUDA relu+sqr fusion),
        // also capture self so the fusion-on fallback in amp_yaqa.cpp has nd.val_f32.
        case GGML_OP_SQR:
            r.src_mask = src_bit(0);
            if ((ctx.flags & (AMP_NODE_SRC0_IS_UNARY_RELU | AMP_NODE_IS_FUSED_WITH_PREV)) != 0u) {
                r.need_self = 1u;
            }
            break;

        // GLU: fused single-input reads src[0]; split reads src[0] and src[1].
        case GGML_OP_GLU:
            if ((ctx.flags & AMP_NODE_GLU_FUSED) != 0u &&
                (ctx.flags & AMP_NODE_GLU_SPLIT) == 0u) {
                r.src_mask = src_bit(0);
            } else {
                r.src_mask = src_bit(0) | src_bit(1);
            }
            break;

        // Softmax backward reads its own forward output y.
        case GGML_OP_SOFT_MAX:
            r.need_self = 1u;
            break;

        // RoPE backward reads positions (src[1]) and optional freq_factors (src[2]) via aux.
        case GGML_OP_ROPE:
            r.src_mask = src_bit(1) | src_bit(2);
            r.need_aux = 1u;
            break;

        // Index-driven ops: capture routing/gather/scatter indices via both src_mask
        // (covers computed index tensors) and need_aux (covers OP_NONE leaves).
        case GGML_OP_GET_ROWS:
            r.src_mask = src_bit(1);
            r.need_aux = 1u;
            break;
        case GGML_OP_ADD_ID:
            r.src_mask = src_bit(2);
            r.need_aux = 1u;
            break;
        case GGML_OP_SET_ROWS:
            r.src_mask            = src_bit(1);
            r.need_aux            = 1u;
            r.force_copy_src_mask = src_bit(2); // overwrites destination buffer src[2]
            break;
        case GGML_OP_CPY:
            r.force_copy_src_mask = src_bit(1); // overwrites destination buffer src[1]
            break;

        // Flash attention backward reads Q, K, V, optional sinks (src[4]), and mask (src[3] aux).
        case GGML_OP_FLASH_ATTN_EXT:
            r.src_mask = src_bit(0) | src_bit(1) | src_bit(2) | src_bit(4);
            r.need_aux = 1u;
            break;

        // Dense MUL_MAT:
        //   - When AMP_NODE_WEIGHT_SRC0 is set (exact 2D model weight fast path in amp_yaqa.cpp):
        //       * src[0] is a weight leaf (never captured as activation)
        //       * no hook (or frozen layer with no input-scale hook) => none
        //       * AMP_HOOK_LINEAR => x (src[1]) + y (self), unless AMP_HOOK_LINEAR_X_ONLY
        //       * AMP_HOOK_ROW_SCALE (whole-row scale, not frozen) => x (src[1]) + y (self)
        //       * AMP_HOOK_INPUT_SCALE => x (src[1]) (even on frozen layers)
        //   - When weight-ness is unknown (default NodeContext), 3D weight (e.g. MLA wk_b),
        //     or activation x activation:
        //       * conservatively capture both src[0] and src[1], plus self when linear/row-scale
        //         is active (unless frozen or LINEAR_X_ONLY without ROW_SCALE).
        case GGML_OP_MUL_MAT: {
            const bool is_w0       = (ctx.flags & AMP_NODE_WEIGHT_SRC0) != 0u;
            const bool frozen      = (ctx.flags & AMP_NODE_SKIP_LINEAR_HOOK) != 0u;
            const bool x_only      = (active_hooks & AMP_HOOK_LINEAR_X_ONLY) != 0u;
            const bool want_lin    = !frozen && (active_hooks & AMP_HOOK_LINEAR) != 0u;
            const bool want_rs     = !frozen && (active_hooks & AMP_HOOK_ROW_SCALE) != 0u;
            const bool want_in_sc  = (active_hooks & AMP_HOOK_INPUT_SCALE) != 0u;
            const bool want_self_y = want_rs || (want_lin && !x_only);
            if (is_w0) {
                if (want_lin || want_in_sc || want_rs) {
                    r.src_mask = src_bit(1);
                }
                if (want_self_y) {
                    r.need_self = 1u;
                }
            } else {
                r.src_mask = src_bit(0) | src_bit(1);
                if (want_self_y) {
                    r.need_self = 1u;
                }
            }
            break;
        }

        // Routed MoE MUL_MAT_ID:
        //   - Always capture routing IDs (src[2] + need_aux). Safe across dynamic routing.
        //   - When AMP_NODE_WEIGHT_SRC0 is set (is_model_weight(w)):
        //       * no hook (or frozen layer) => ids only
        //       * AMP_HOOK_MOE_LINEAR => x (src[1]) + y (self, unless LINEAR_X_ONLY) + ids
        //       * AMP_HOOK_ROW_SCALE (not frozen) => x (src[1]) + y (self) + ids
        //   - When weight-ness is unknown / non-weight:
        //       * capture src[0], src[1], ids (+ self if MOE_LINEAR/ROW_SCALE and not frozen).
        case GGML_OP_MUL_MAT_ID: {
            const bool is_w0       = (ctx.flags & AMP_NODE_WEIGHT_SRC0) != 0u;
            const bool frozen      = (ctx.flags & AMP_NODE_SKIP_LINEAR_HOOK) != 0u;
            const bool x_only      = (active_hooks & AMP_HOOK_LINEAR_X_ONLY) != 0u;
            const bool want_moe    = !frozen && (active_hooks & AMP_HOOK_MOE_LINEAR) != 0u;
            const bool want_rs     = !frozen && (active_hooks & AMP_HOOK_ROW_SCALE) != 0u;
            const bool want_self_y = want_rs || (want_moe && !x_only);
            r.src_mask = src_bit(2);
            r.need_aux = 1u;
            if (is_w0) {
                if (want_moe || want_rs) {
                    r.src_mask |= src_bit(1);
                }
                if (want_self_y) {
                    r.need_self = 1u;
                }
            } else {
                r.src_mask |= src_bit(0) | src_bit(1);
                if (want_self_y) {
                    r.need_self = 1u;
                }
            }
            break;
        }

        // Row-split HiLo matmul: perm is src[3]; routed form has ids=src[3], perm=src[4].
        case GGML_OP_MUL_MAT_HILO:
            r.src_mask = src_bit(3);
            r.need_aux = 1u;
            break;
        case GGML_OP_MUL_MAT_HILO_ID:
            r.src_mask = src_bit(3) | src_bit(4);
            r.need_aux = 1u;
            break;

        // Architecture-specific ops implemented in amp_yaqa.cpp.
        case GGML_OP_DEPTH_MIX:
            r.src_mask = src_bit(0) | src_bit(1) | src_bit(2);
            break;
        case GGML_OP_QWEN4_ATTN_GATE_MUL:
            r.src_mask = src_bit(0) | src_bit(1);
            break;
        case GGML_OP_DSV4_HC_PRE:
            r.src_mask = src_bit(0) | src_bit(1);
            break;
        case GGML_OP_DSV4_HC_POST:
            r.src_mask = src_bit(0) | src_bit(1) | src_bit(2) | src_bit(3);
            break;
        case GGML_OP_DSV4_HC_COMB:
            r.src_mask = src_bit(0) | src_bit(1) | src_bit(2);
            r.need_aux = 1u;
            break;
        case GGML_OP_DSV4_HC_DOWN:
            r.src_mask = src_bit(0) | src_bit(1);
            break;
        case GGML_OP_DSV4_HC_UP:
            r.src_mask = src_bit(0) | src_bit(1) | src_bit(2);
            break;

        // Recurrent ops (enabled by default, matching amp_yaqa.cpp enable_gdn_grad = true).
        case GGML_OP_SSM_CONV:
            if ((active_hooks & AMP_HOOK_DISABLE_GDN_GRAD) == 0u) {
                r.need_aux = 1u;
            }
            break;
        case GGML_OP_GATED_DELTA_NET:
            if ((active_hooks & AMP_HOOK_DISABLE_GDN_GRAD) == 0u) {
                r.src_mask = src_bit(0) | src_bit(1) | src_bit(2) |
                             src_bit(3) | src_bit(4) | src_bit(5);
            }
            break;

        // Unknown / unhandled ops: safe capture-all fallback.
        default:
            r = full_capture_req(/*is_unknown=*/true);
            if (is_inplace_writer_op(op)) {
                r.force_copy_src_mask = default_inplace_dst_mask(op);
            }
            break;
    }

    // Apply explicit in-place / aliasing metadata on top of per-op rules.
    if ((ctx.flags & AMP_NODE_IS_FUSED_WITH_PREV) != 0u && op != GGML_OP_NONE) {
        r.need_self = 1u;
    }
    if (ctx.aliased_src_mask != 0u) {
        r.force_copy_src_mask |= ctx.aliased_src_mask;
    } else if ((ctx.flags & AMP_NODE_IS_INPLACE) != 0u) {
        r.force_copy_src_mask |= default_inplace_dst_mask(op);
    }

    return r;
}

// Bounds-checked integer entry point (avoids UB when casting out-of-range ints to ggml_op).
constexpr OperandReq required_operands_int(int         op_val,
                                           uint32_t    active_hooks,
                                           NodeContext ctx = NodeContext{}) {
    if (op_val < 0 || op_val >= (int) GGML_OP_COUNT) {
        OperandReq r = full_capture_req(/*is_unknown=*/true);
        if (ctx.aliased_src_mask != 0u) {
            r.force_copy_src_mask |= ctx.aliased_src_mask;
        } else if ((ctx.flags & AMP_NODE_IS_INPLACE) != 0u) {
            r.force_copy_src_mask |= src_bit(0);
        }
        return r;
    }
    return required_operands(static_cast<enum ggml_op>(op_val), active_hooks, ctx);
}

// Graph node descriptor for compute_graph_capture_plan().
struct GraphNodeDesc {
    enum ggml_op op = GGML_OP_NONE;
    NodeContext  ctx{};
    int32_t      src_idx[GGML_MAX_SRC];
    int32_t      view_src_idx = -1; // -1 if not a view; else producer node index of base tensor

    GraphNodeDesc() {
        for (int s = 0; s < GGML_MAX_SRC; ++s) src_idx[s] = -1;
    }
};

struct GraphCapturePlan {
    std::vector<uint8_t> need_val;
    std::vector<uint8_t> need_aux;
    std::vector<uint8_t> force_copy;
    std::vector<uint8_t> is_unknown;
    bool                 full_capture_used = false;
    size_t               n_captured_nodes  = 0u;

    uint8_t cap_mask(size_t idx) const {
        if (idx >= need_val.size()) return kCapNeedVal | kCapNeedAux;
        return uint8_t((need_val[idx] ? kCapNeedVal : 0u) |
                       (need_aux[idx] ? kCapNeedAux : 0u));
    }

    bool should_capture_any(size_t idx) const {
        return cap_mask(idx) != 0u;
    }
};

// Computes per-node capture masks across a forward graph.
// When force_full_capture is true OR AMP_TAPE_LIVENESS=0, marks all nodes in
// `nodes` for full capture (val + aux + force_copy).
// Every captured node has force_copy=1 by default (safe against ggml-alloc
// buffer reuse and invisible leaf/view mutations); force_copy is cleared only
// when AMP_NODE_PERSISTENT_STORAGE is explicitly set and no in-place writer
// mutates the node or its view root.
inline GraphCapturePlan compute_graph_capture_plan(const std::vector<GraphNodeDesc> & nodes,
                                                   uint32_t                           active_hooks,
                                                   bool                               force_full_capture = false,
                                                   bool                               respect_env_kill_switch = true) {
    const size_t n = nodes.size();
    GraphCapturePlan plan;
    plan.need_val.assign(n, 0u);
    plan.need_aux.assign(n, 0u);
    plan.force_copy.assign(n, 0u);
    plan.is_unknown.assign(n, 0u);

    const bool use_liveness = !force_full_capture && (!respect_env_kill_switch || is_liveness_enabled());
    if (!use_liveness) {
        plan.full_capture_used = true;
        for (size_t i = 0; i < n; ++i) {
            // Strictly a superset of pruned capture (includes any tabled OP_NONE nodes).
            plan.need_val[i]   = 1u;
            plan.need_aux[i]   = 1u;
            plan.force_copy[i] = 1u;
            ++plan.n_captured_nodes;
        }
        return plan;
    }

    // Validate all view_src_idx links upfront; any invalid index triggers full capture.
    for (size_t i = 0; i < n; ++i) {
        const int32_t vs = nodes[i].view_src_idx;
        if (vs < -1 || (vs >= 0 && (size_t) vs >= n)) {
            return compute_graph_capture_plan(nodes, active_hooks, /*force_full_capture=*/true, false);
        }
    }

    auto resolve_view_root = [&](size_t idx) -> size_t {
        size_t cur   = idx;
        size_t steps = 0;
        while (steps < n) {
            const int32_t vs = nodes[cur].view_src_idx;
            if (vs < 0) break;
            cur = (size_t) vs;
            ++steps;
        }
        return cur;
    };

    // Track which root storage buffers are mutated by any in-place writer.
    std::vector<uint8_t> root_written_inplace(n, 0u);
    auto mark_inplace_chain = [&](size_t idx) {
        size_t cur   = idx;
        size_t steps = 0;
        while (steps < n) {
            root_written_inplace[cur] = 1u;
            const int32_t vs = nodes[cur].view_src_idx;
            if (vs < 0) break;
            cur = (size_t) vs;
            ++steps;
        }
    };

    for (size_t i = 0; i < n; ++i) {
        const auto & nd = nodes[i];
        NodeContext ctx = nd.ctx;

        // Detect SQR fed by UNARY(RELU) (or UNARY with unknown op_param0) from graph links.
        if (nd.op == GGML_OP_SQR && nd.src_idx[0] >= 0 && (size_t) nd.src_idx[0] < n) {
            const auto & src0_nd = nodes[(size_t) nd.src_idx[0]];
            if (src0_nd.op == GGML_OP_UNARY &&
                (!src0_nd.ctx.has_op_param0 || src0_nd.ctx.op_param0 == GGML_UNARY_OP_RELU)) {
                ctx.flags |= AMP_NODE_SRC0_IS_UNARY_RELU;
            }
        }

        // If a non-view-alias op carries a view_src_idx, treat it as an in-place write into that base.
        if (!is_view_alias_op(nd.op) && nd.view_src_idx >= 0) {
            mark_inplace_chain((size_t) nd.view_src_idx);
        }

        const OperandReq req = required_operands(nd.op, active_hooks, ctx);
        if (req.is_unknown) {
            plan.is_unknown[i] = 1u;
        }
        if (req.need_self) {
            plan.need_val[i] = 1u;
        }
        if (req.need_aux) {
            plan.need_aux[i] = 1u;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const int32_t si = nd.src_idx[s];
            if (si < -1 || (si >= 0 && (size_t) si >= n)) {
                // Invalid producer index: abort pruning and fall back to full capture.
                return compute_graph_capture_plan(nodes, active_hooks, /*force_full_capture=*/true, false);
            }
            if (req.need_src(s) && si >= 0) {
                plan.need_val[(size_t) si] = 1u;
            }
            if (req.force_copy_src(s) && si >= 0) {
                mark_inplace_chain((size_t) si);
            }
        }

        // For fused UNARY(RELU)+SQR, also retain the pre-ReLU input so the exact branch works.
        if (nd.op == GGML_OP_SQR && (ctx.flags & AMP_NODE_SRC0_IS_UNARY_RELU) != 0u &&
            nd.src_idx[0] >= 0 && (size_t) nd.src_idx[0] < n) {
            const int32_t pre_relu = nodes[(size_t) nd.src_idx[0]].src_idx[0];
            if (pre_relu >= 0 && (size_t) pre_relu < n) {
                plan.need_val[(size_t) pre_relu] = 1u;
            }
        }
    }

    // Copy-by-default: every captured node gets force_copy=1 unless the caller
    // explicitly declared AMP_NODE_PERSISTENT_STORAGE, the resolved root is
    // NOT a view-alias op (whose true base is an untabled leaf that CPY/SET_ROWS
    // may overwrite invisibly), AND no in-place writer mutates the node or its root.
    for (size_t i = 0; i < n; ++i) {
        if (plan.need_val[i]) {
            const size_t root = resolve_view_root(i);
            const bool persistent =
                (nodes[i].ctx.flags & AMP_NODE_PERSISTENT_STORAGE) != 0u &&
                (nodes[root].ctx.flags & AMP_NODE_PERSISTENT_STORAGE) != 0u;
            const auto & rn = nodes[root];
            const bool leaf_backed_view =
                is_view_alias_op(rn.op) ||
                is_inplace_writer_op(rn.op) ||
                (rn.ctx.flags & AMP_NODE_IS_INPLACE) != 0u ||
                rn.ctx.aliased_src_mask != 0u;
            const bool mutated = root_written_inplace[i] || root_written_inplace[root];
            plan.force_copy[i] = (!persistent || leaf_backed_view || mutated) ? 1u : 0u;
        }
        if (plan.need_val[i] || plan.need_aux[i]) {
            ++plan.n_captured_nodes;
        }
    }

    return plan;
}

// Explicit miss policy: never substitute zeros.
enum class MissAction : uint8_t {
    RetryFullCapture = 1u,
    FailHard         = 2u, // already running full capture or kill switch off
};

struct MissEvent {
    size_t       node_idx      = 0u;
    enum ggml_op op            = GGML_OP_NONE;
    int          operand       = -1; // -1 = self, -2 = aux, 0..GGML_MAX_SRC-1 = src[operand]
    char         node_name[64] = {};
};

struct LivenessTracker {
    uint64_t  total_misses                = 0u;
    uint64_t  total_reruns                = 0u;
    bool      attempt_is_full             = false; // true iff the CURRENT attempt ran full capture
    bool      force_full_capture_this_seq = false;
    bool      has_miss_this_seq           = false;
    bool      hard_failed                 = false; // set on FailHard; cleared only by reset()
    bool      sticky_after_miss           = true; // avoid repeated discard+rerun if a shape misses
    MissEvent last_miss{};

    bool using_liveness(bool kill_switch_enabled = is_liveness_enabled()) const {
        return kill_switch_enabled && !force_full_capture_this_seq;
    }

    bool should_discard_and_rerun() const {
        return has_miss_this_seq;
    }

    // Call at the start of every sequence attempt (or rely on begin_retry_full_capture /
    // begin_next_sequence, which update attempt_is_full automatically).
    void begin_attempt(bool full_capture_active) {
        attempt_is_full   = full_capture_active;
        has_miss_this_seq = false;
    }

    [[nodiscard]] MissAction report_miss(size_t       node_idx,
                                         enum ggml_op op,
                                         int          operand,
                                         const char * node_name           = nullptr,
                                         FILE *       log_fp              = stderr,
                                         bool         kill_switch_enabled = is_liveness_enabled()) {
        ++total_misses;
        last_miss.node_idx = node_idx;
        last_miss.op       = op;
        last_miss.operand  = operand;
        if (node_name && node_name[0]) {
            std::snprintf(last_miss.node_name, sizeof(last_miss.node_name), "%s", node_name);
        } else {
            last_miss.node_name[0] = '\0';
        }

        const bool cannot_retry = attempt_is_full || !kill_switch_enabled;
        const MissAction action = cannot_retry ? MissAction::FailHard : MissAction::RetryFullCapture;

        if (action == MissAction::RetryFullCapture) {
            has_miss_this_seq           = true;
            force_full_capture_this_seq = true;
            // NOTE: intentionally do NOT set attempt_is_full here; a second miss
            // in the same pruned pass must still yield RetryFullCapture.
            // attempt_is_full becomes true only inside begin_retry_full_capture().
        } else {
            has_miss_this_seq = false;
            hard_failed       = true;
        }

        if (log_fp) {
            char op_buf[32];
            const char * operand_str = op_buf;
            if (operand == -1) {
                operand_str = "self";
            } else if (operand == -2) {
                operand_str = "aux";
            } else {
                std::snprintf(op_buf, sizeof(op_buf), "src[%d]", operand);
            }
            const char * nm = last_miss.node_name[0] ? last_miss.node_name : "<unnamed>";
            if (action == MissAction::RetryFullCapture) {
                std::fprintf(log_fp,
                             "[amp-tape-live] MISS node=%zu op=%d operand=%s name=%s - "
                             "discarding sequence and rerunning with full capture%s\n",
                             node_idx, (int) op, operand_str, nm,
                             sticky_after_miss ? " (sticky for remaining sequences)" : "");
            } else {
                std::fprintf(log_fp,
                             "[amp-tape-live] MISS node=%zu op=%d operand=%s name=%s - "
                             "hard failure (already under full capture or kill switch disabled)\n",
                             node_idx, (int) op, operand_str, nm);
            }
            std::fflush(log_fp);
        }

        return action;
    }

    void begin_retry_full_capture() {
        ++total_reruns;
        has_miss_this_seq           = false;
        force_full_capture_this_seq = true;
        attempt_is_full             = true;
    }

    // Returns false if a pending miss was never retried or a hard failure occurred.
    [[nodiscard]] bool begin_next_sequence(bool kill_switch_enabled = is_liveness_enabled()) {
        const bool had_unhandled_miss = has_miss_this_seq || hard_failed;
        has_miss_this_seq = false;
        if (!sticky_after_miss) {
            force_full_capture_this_seq = false;
        }
        attempt_is_full = !kill_switch_enabled || force_full_capture_this_seq;
        return !had_unhandled_miss;
    }

    void reset() {
        total_misses                = 0u;
        total_reruns                = 0u;
        attempt_is_full             = false;
        force_full_capture_this_seq = false;
        has_miss_this_seq           = false;
        hard_failed                 = false;
        last_miss                   = MissEvent{};
    }
};

} // namespace amp_tape_live
