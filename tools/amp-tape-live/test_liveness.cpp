#include "amp_tape_liveness.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace amp_tape_live;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

static void test_zero_operand_ops() {
    const enum ggml_op ops[] = {
        GGML_OP_NONE,
        GGML_OP_ADD,
        GGML_OP_SUB,
        GGML_OP_SCALE,
        GGML_OP_VIEW,
        GGML_OP_RESHAPE,
        GGML_OP_PERMUTE,
        GGML_OP_TRANSPOSE,
        GGML_OP_CONT,
        GGML_OP_DUP,
        GGML_OP_REPEAT,
        GGML_OP_CONCAT,
        GGML_OP_PAD,
        GGML_OP_SUM_ROWS,
        GGML_OP_MEAN,
        GGML_OP_TOP_K_MASK,
        GGML_OP_FILL,
    };
    const uint32_t all_hooks =
        AMP_HOOK_LINEAR | AMP_HOOK_MOE_LINEAR | AMP_HOOK_INPUT_SCALE |
        AMP_HOOK_ROW_SCALE | AMP_HOOK_BIAS | AMP_HOOK_NORM_WEIGHT;

    for (enum ggml_op op : ops) {
        const OperandReq r0 = required_operands(op, AMP_HOOK_NONE);
        const OperandReq r1 = required_operands(op, all_hooks);
        CHECK(r0.none());
        CHECK(r1.none());
        CHECK(!r0.is_unknown);
        CHECK(!r1.is_unknown);
    }

    // UNARY with known zero/const-derivative ops needs nothing.
    const int32_t free_uops[] = {
        GGML_UNARY_OP_NEG,   GGML_UNARY_OP_SGN,   GGML_UNARY_OP_STEP,
        GGML_UNARY_OP_FLOOR, GGML_UNARY_OP_CEIL,  GGML_UNARY_OP_ROUND,
        GGML_UNARY_OP_TRUNC,
    };
    for (int32_t uop : free_uops) {
        NodeContext ctx(AMP_NODE_NONE, uop, /*has_p0=*/true);
        const OperandReq r = required_operands(GGML_OP_UNARY, all_hooks, ctx);
        CHECK(r.none());
        CHECK(!r.is_unknown);
    }
}

static void test_elementwise_and_norm_ops() {
    // MUL and DIV need both operands.
    for (enum ggml_op op : { GGML_OP_MUL, GGML_OP_DIV }) {
        const OperandReq r = required_operands(op, AMP_HOOK_NONE);
        CHECK(r.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r.need_self == 0u);
        CHECK(r.need_aux == 0u);
        CHECK(!r.is_unknown);
    }

    // Norms / CLAMP / SQRT need src[0] only.
    for (enum ggml_op op : { GGML_OP_RMS_NORM, GGML_OP_NORM, GGML_OP_L2_NORM,
                             GGML_OP_CLAMP, GGML_OP_SQRT }) {
        const OperandReq r = required_operands(op, AMP_HOOK_NONE);
        CHECK(r.src_mask == src_bit(0));
        CHECK(r.need_self == 0u);
        CHECK(r.need_aux == 0u);
        CHECK(!r.is_unknown);
    }

    // UNARY with missing op_param0 or activation op needs src[0].
    {
        const OperandReq r_unknown_uop = required_operands(GGML_OP_UNARY, AMP_HOOK_NONE);
        CHECK(r_unknown_uop.src_mask == src_bit(0));
        NodeContext silu_ctx(AMP_NODE_NONE, GGML_UNARY_OP_SILU, /*has_p0=*/true);
        const OperandReq r_silu = required_operands(GGML_OP_UNARY, AMP_HOOK_NONE, silu_ctx);
        CHECK(r_silu.src_mask == src_bit(0));
    }

    // SQR: plain needs src[0]; fused RELU+SQR also needs self.
    {
        const OperandReq r_plain = required_operands(GGML_OP_SQR, AMP_HOOK_NONE);
        CHECK(r_plain.src_mask == src_bit(0));
        CHECK(r_plain.need_self == 0u);

        NodeContext relu_ctx(AMP_NODE_SRC0_IS_UNARY_RELU);
        const OperandReq r_fused = required_operands(GGML_OP_SQR, AMP_HOOK_NONE, relu_ctx);
        CHECK(r_fused.src_mask == src_bit(0));
        CHECK(r_fused.need_self == 1u);
    }

    // GLU: default conservative (both), split (both), fused (src[0] only).
    {
        const OperandReq r_def   = required_operands(GGML_OP_GLU, AMP_HOOK_NONE);
        const OperandReq r_split = required_operands(GGML_OP_GLU, AMP_HOOK_NONE, NodeContext(AMP_NODE_GLU_SPLIT));
        const OperandReq r_fused = required_operands(GGML_OP_GLU, AMP_HOOK_NONE, NodeContext(AMP_NODE_GLU_FUSED));
        CHECK(r_def.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r_split.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r_fused.src_mask == src_bit(0));
    }

    // SOFT_MAX reads its own output y (self).
    {
        const OperandReq r = required_operands(GGML_OP_SOFT_MAX, AMP_HOOK_NONE);
        CHECK(r.src_mask == 0u);
        CHECK(r.need_self == 1u);
        CHECK(r.need_aux == 0u);
    }
}

static void test_mul_mat_rules() {
    const NodeContext w0(AMP_NODE_WEIGHT_SRC0);
    const NodeContext w0_frozen(AMP_NODE_WEIGHT_SRC0 | AMP_NODE_SKIP_LINEAR_HOOK);

    // Trainable MUL_MAT with no hooks: needs nothing.
    {
        const OperandReq r = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_NONE, w0);
        CHECK(r.none());
    }
    // Trainable MUL_MAT with LINEAR hook (default): needs x (src[1]) AND y (self).
    {
        const OperandReq r = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR, w0);
        CHECK(r.src_mask == src_bit(1));
        CHECK(!r.need_src(0));
        CHECK(r.need_self == 1u);
    }
    // Trainable MUL_MAT with explicit LINEAR_X_ONLY opt-out (e.g. YAQA): needs x only.
    {
        const OperandReq r = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR | AMP_HOOK_LINEAR_X_ONLY, w0);
        CHECK(r.src_mask == src_bit(1));
        CHECK(!r.need_src(0));
        CHECK(r.need_self == 0u);
    }
    // Trainable MUL_MAT with input-scale hook only: needs x (src[1]).
    {
        const OperandReq r = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_INPUT_SCALE, w0);
        CHECK(r.src_mask == src_bit(1));
        CHECK(r.need_self == 0u);
    }
    // Trainable MUL_MAT with row scale (alone, with linear, or even with LINEAR_X_ONLY): needs x + y.
    {
        const OperandReq r1 = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_ROW_SCALE, w0);
        const OperandReq r2 = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR | AMP_HOOK_ROW_SCALE, w0);
        const OperandReq r3 = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR | AMP_HOOK_LINEAR_X_ONLY | AMP_HOOK_ROW_SCALE, w0);
        CHECK(r1.src_mask == src_bit(1) && r1.need_self == 1u);
        CHECK(r2.src_mask == src_bit(1) && r2.need_self == 1u);
        CHECK(r3.src_mask == src_bit(1) && r3.need_self == 1u);
    }
    // Frozen trainable MUL_MAT: skips y; still captures x iff input-scale hook is active.
    {
        const OperandReq r_f0 = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR | AMP_HOOK_ROW_SCALE, w0_frozen);
        const OperandReq r_f1 = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR | AMP_HOOK_ROW_SCALE | AMP_HOOK_INPUT_SCALE, w0_frozen);
        CHECK(r_f0.none());
        CHECK(r_f1.src_mask == src_bit(1) && r_f1.need_self == 0u);
    }
    // Unknown weight-ness / 3D weight (e.g. MLA wk_b) / activation x activation:
    // captures BOTH src[0] and src[1], AND self for LINEAR / ROW_SCALE.
    {
        const OperandReq r_3d_no_hooks = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_NONE);
        CHECK(r_3d_no_hooks.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r_3d_no_hooks.need_self == 0u);

        const OperandReq r_def_lin = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR);
        CHECK(r_def_lin.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r_def_lin.need_self == 1u);

        const OperandReq r_def_lin_xo = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_LINEAR | AMP_HOOK_LINEAR_X_ONLY);
        CHECK(r_def_lin_xo.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r_def_lin_xo.need_self == 0u);

        const OperandReq r_act_rs = required_operands(GGML_OP_MUL_MAT, AMP_HOOK_ROW_SCALE);
        CHECK(r_act_rs.src_mask == (src_bit(0) | src_bit(1)));
        CHECK(r_act_rs.need_self == 1u);
    }
}

static void test_moe_routing_safety() {
    const NodeContext w0(AMP_NODE_WEIGHT_SRC0);
    const NodeContext w0_frozen(AMP_NODE_WEIGHT_SRC0 | AMP_NODE_SKIP_LINEAR_HOOK);

    // MUL_MAT_ID always requires routing IDs (src[2] + aux), regardless of hooks.
    {
        const OperandReq r0 = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_NONE, w0);
        CHECK(r0.src_mask == src_bit(2));
        CHECK(r0.need_aux == 1u);
        CHECK(r0.need_self == 0u);

        // MOE_LINEAR defaults to capturing x + y + ids.
        const OperandReq r_moe = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_MOE_LINEAR, w0);
        CHECK(r_moe.src_mask == (src_bit(1) | src_bit(2)));
        CHECK(r_moe.need_aux == 1u);
        CHECK(r_moe.need_self == 1u);

        // Explicit LINEAR_X_ONLY opt-out omits y.
        const OperandReq r_moe_xo = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_MOE_LINEAR | AMP_HOOK_LINEAR_X_ONLY, w0);
        CHECK(r_moe_xo.src_mask == (src_bit(1) | src_bit(2)));
        CHECK(r_moe_xo.need_aux == 1u);
        CHECK(r_moe_xo.need_self == 0u);

        const OperandReq r_rs = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_MOE_LINEAR | AMP_HOOK_ROW_SCALE, w0);
        CHECK(r_rs.src_mask == (src_bit(1) | src_bit(2)));
        CHECK(r_rs.need_aux == 1u);
        CHECK(r_rs.need_self == 1u);

        const OperandReq r_frz = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_MOE_LINEAR | AMP_HOOK_ROW_SCALE, w0_frozen);
        CHECK(r_frz.src_mask == src_bit(2));
        CHECK(r_frz.need_aux == 1u);
        CHECK(r_frz.need_self == 0u);

        // Non-weight / default context stays conservative (captures src[0], src[1], ids + self when hooked).
        const OperandReq r_unk = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_NONE);
        CHECK(r_unk.src_mask == (src_bit(0) | src_bit(1) | src_bit(2)));
        CHECK(r_unk.need_aux == 1u);
        CHECK(r_unk.need_self == 0u);

        const OperandReq r_unk_moe = required_operands(GGML_OP_MUL_MAT_ID, AMP_HOOK_MOE_LINEAR);
        CHECK(r_unk_moe.src_mask == (src_bit(0) | src_bit(1) | src_bit(2)));
        CHECK(r_unk_moe.need_aux == 1u);
        CHECK(r_unk_moe.need_self == 1u);
    }

    // HILO / HILO_ID / GET_ROWS / ADD_ID / ROPE / FLASH_ATTN_EXT.
    {
        const OperandReq r_hilo    = required_operands(GGML_OP_MUL_MAT_HILO, AMP_HOOK_NONE);
        const OperandReq r_hilo_id = required_operands(GGML_OP_MUL_MAT_HILO_ID, AMP_HOOK_NONE);
        const OperandReq r_get     = required_operands(GGML_OP_GET_ROWS, AMP_HOOK_NONE);
        const OperandReq r_addid   = required_operands(GGML_OP_ADD_ID, AMP_HOOK_NONE);
        const OperandReq r_rope    = required_operands(GGML_OP_ROPE, AMP_HOOK_NONE);
        const OperandReq r_fa      = required_operands(GGML_OP_FLASH_ATTN_EXT, AMP_HOOK_NONE);

        CHECK(r_hilo.src_mask == src_bit(3) && r_hilo.need_aux == 1u);
        CHECK(r_hilo_id.src_mask == (src_bit(3) | src_bit(4)) && r_hilo_id.need_aux == 1u);
        CHECK(r_get.src_mask == src_bit(1) && r_get.need_aux == 1u);
        CHECK(r_addid.src_mask == src_bit(2) && r_addid.need_aux == 1u);
        CHECK(r_rope.src_mask == (src_bit(1) | src_bit(2)) && r_rope.need_aux == 1u);
        CHECK(r_fa.src_mask == (src_bit(0) | src_bit(1) | src_bit(2) | src_bit(4)) && r_fa.need_aux == 1u);
    }

    // Verify graph plan requests computed routing IDs AND leaf routing IDs safely.
    std::vector<GraphNodeDesc> g_leaf(4);
    g_leaf[0].op = GGML_OP_RMS_NORM;
    g_leaf[1].op = GGML_OP_MUL_MAT_ID;
    g_leaf[1].ctx = NodeContext(AMP_NODE_WEIGHT_SRC0);
    g_leaf[1].src_idx[1] = 0;  // x
    g_leaf[1].src_idx[2] = -1; // leaf routing IDs
    g_leaf[2].op = GGML_OP_ADD;
    g_leaf[2].src_idx[0] = 1;
    g_leaf[3].op = GGML_OP_SOFT_MAX;
    g_leaf[3].src_idx[0] = 2;

    std::vector<GraphNodeDesc> g_comp(5);
    g_comp[0].op = GGML_OP_RMS_NORM;
    g_comp[1].op = GGML_OP_ADD; // stand-in computed routing IDs producer
    g_comp[2].op = GGML_OP_MUL_MAT_ID;
    g_comp[2].ctx = NodeContext(AMP_NODE_WEIGHT_SRC0);
    g_comp[2].src_idx[1] = 0; // x
    g_comp[2].src_idx[2] = 1; // computed routing IDs
    g_comp[3].op = GGML_OP_ADD;
    g_comp[3].src_idx[0] = 2;
    g_comp[4].op = GGML_OP_SOFT_MAX;
    g_comp[4].src_idx[0] = 3;

    const GraphCapturePlan pl = compute_graph_capture_plan(g_leaf, AMP_HOOK_MOE_LINEAR, false, false);
    const GraphCapturePlan pc = compute_graph_capture_plan(g_comp, AMP_HOOK_MOE_LINEAR, false, false);
    CHECK(pl.need_val[0] == 1u && pl.need_val[1] == 1u && pl.need_aux[1] == 1u && pl.need_val[2] == 0u && pl.need_val[3] == 1u);
    CHECK(pc.need_val[0] == 1u && pc.need_val[1] == 1u && pc.need_val[2] == 1u && pc.need_aux[2] == 1u && pc.need_val[3] == 0u && pc.need_val[4] == 1u);
}

static void test_arch_and_recurrent_ops() {
    CHECK(required_operands(GGML_OP_DEPTH_MIX, AMP_HOOK_NONE).src_mask == (src_bit(0) | src_bit(1) | src_bit(2)));
    CHECK(required_operands(GGML_OP_QWEN4_ATTN_GATE_MUL, AMP_HOOK_NONE).src_mask == (src_bit(0) | src_bit(1)));
    CHECK(required_operands(GGML_OP_DSV4_HC_PRE, AMP_HOOK_NONE).src_mask == (src_bit(0) | src_bit(1)));
    CHECK(required_operands(GGML_OP_DSV4_HC_POST, AMP_HOOK_NONE).src_mask == (src_bit(0) | src_bit(1) | src_bit(2) | src_bit(3)));
    {
        const OperandReq r = required_operands(GGML_OP_DSV4_HC_COMB, AMP_HOOK_NONE);
        CHECK(r.src_mask == (src_bit(0) | src_bit(1) | src_bit(2)) && r.need_aux == 1u);
    }
    CHECK(required_operands(GGML_OP_DSV4_HC_DOWN, AMP_HOOK_NONE).src_mask == (src_bit(0) | src_bit(1)));
    CHECK(required_operands(GGML_OP_DSV4_HC_UP, AMP_HOOK_NONE).src_mask == (src_bit(0) | src_bit(1) | src_bit(2)));

    // Recurrent ops default ON (even when active_hooks == AMP_HOOK_NONE).
    {
        const OperandReq r_ssm = required_operands(GGML_OP_SSM_CONV, AMP_HOOK_NONE);
        const OperandReq r_gdn = required_operands(GGML_OP_GATED_DELTA_NET, AMP_HOOK_NONE);
        CHECK(r_ssm.need_aux == 1u);
        CHECK(r_gdn.src_mask == (src_bit(0) | src_bit(1) | src_bit(2) | src_bit(3) | src_bit(4) | src_bit(5)));

        const OperandReq r_ssm_off = required_operands(GGML_OP_SSM_CONV, AMP_HOOK_DISABLE_GDN_GRAD);
        const OperandReq r_gdn_off = required_operands(GGML_OP_GATED_DELTA_NET, AMP_HOOK_DISABLE_GDN_GRAD);
        CHECK(r_ssm_off.none());
        CHECK(r_gdn_off.none());
    }
}

static void test_inplace_writers_and_copy_by_default() {
    // Direct op checks.
    {
        const OperandReq r_sr = required_operands(GGML_OP_SET_ROWS, AMP_HOOK_NONE);
        CHECK(r_sr.src_mask == src_bit(1));
        CHECK(r_sr.need_aux == 1u);
        CHECK(r_sr.force_copy_src(2));

        const OperandReq r_cpy = required_operands(GGML_OP_CPY, AMP_HOOK_NONE);
        CHECK(r_cpy.force_copy_src(1));

        const OperandReq r_ip = required_operands(GGML_OP_ADD, AMP_HOOK_NONE, NodeContext(AMP_NODE_IS_INPLACE));
        CHECK(r_ip.force_copy_src(0));

        const OperandReq r_alias = required_operands(GGML_OP_ADD, AMP_HOOK_NONE, NodeContext(AMP_NODE_NONE, 0, false, src_bit(1)));
        CHECK(r_alias.force_copy_src(1));
    }

    // Copy-by-default: even a plain non-aliased ADD forces a copy (safe vs ggml-alloc reuse).
    {
        std::vector<GraphNodeDesc> g(2);
        g[0].op = GGML_OP_ADD;
        g[1].op = GGML_OP_MUL;
        g[1].src_idx[0] = 0;
        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u && p.force_copy[0] == 1u);
        CHECK(p.need_val[1] == 0u && p.force_copy[1] == 0u);
    }

    // Explicit persistent storage clears force_copy ONLY when unmutated.
    {
        std::vector<GraphNodeDesc> g(2);
        g[0].op = GGML_OP_ADD;
        g[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].op = GGML_OP_MUL;
        g[1].src_idx[0] = 0;
        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u && p.force_copy[0] == 0u);
    }

    // Persistent storage mutated by an unflagged in-place op (non-VIEW with view_src_idx)
    // MUST still force_copy == 1!
    {
        std::vector<GraphNodeDesc> g(3);
        g[0].op = GGML_OP_RMS_NORM;
        g[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].op = GGML_OP_MUL; // ggml_mul_inplace: carries view_src_idx=0
        g[1].src_idx[0]   = 0;
        g[1].view_src_idx = 0;
        g[2].op = GGML_OP_SOFT_MAX;
        g[2].src_idx[0] = 1;
        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u && p.force_copy[0] == 1u);
    }

    // Persistent CPY / SET_ROWS results are themselves views of their destination;
    // when read directly and backed by an untabled leaf (view_src_idx == -1),
    // they MUST force_copy == 1!
    {
        std::vector<GraphNodeDesc> g_cpy(2);
        g_cpy[0].op = GGML_OP_CPY;
        g_cpy[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g_cpy[0].src_idx[1] = -1; // untabled leaf destination
        g_cpy[1].op = GGML_OP_MUL;
        g_cpy[1].src_idx[0] = 0; // reads CPY result directly
        const GraphCapturePlan pc = compute_graph_capture_plan(g_cpy, AMP_HOOK_NONE, false, false);
        CHECK(pc.need_val[0] == 1u && pc.force_copy[0] == 1u);

        std::vector<GraphNodeDesc> g_sr(2);
        g_sr[0].op = GGML_OP_SET_ROWS;
        g_sr[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g_sr[0].src_idx[2] = -1; // untabled leaf destination
        g_sr[1].op = GGML_OP_MUL;
        g_sr[1].src_idx[0] = 0; // reads SET_ROWS result directly
        const GraphCapturePlan ps = compute_graph_capture_plan(g_sr, AMP_HOOK_NONE, false, false);
        CHECK(ps.need_val[0] == 1u && ps.force_copy[0] == 1u);
        CHECK(ps.need_aux[0] == 1u);
    }

    // Non-VIEW alias op (RESHAPE) with view_src_idx pointing to a persistent computed root
    // must NOT falsely mark the root as written in place.
    {
        std::vector<GraphNodeDesc> g(3);
        g[0].op = GGML_OP_RMS_NORM;
        g[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].op = GGML_OP_RESHAPE;
        g[1].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].src_idx[0]   = 0;
        g[1].view_src_idx = 0;
        g[2].op = GGML_OP_MUL;
        g[2].src_idx[0] = 0;
        g[2].src_idx[1] = 1;
        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u && p.force_copy[0] == 0u);
        CHECK(p.need_val[1] == 1u && p.force_copy[1] == 0u);
    }

    // Persistent VIEW/RESHAPE of an untabled leaf buffer (e.g. recurrent/KV state)
    // written later by CPY or SET_ROWS MUST force_copy == 1!
    {
        std::vector<GraphNodeDesc> g_cpy(3);
        g_cpy[0].op = GGML_OP_VIEW;
        g_cpy[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g_cpy[0].view_src_idx = -1; // untabled leaf base!
        g_cpy[1].op = GGML_OP_MUL;
        g_cpy[1].src_idx[0] = 0;
        g_cpy[2].op = GGML_OP_CPY;
        g_cpy[2].src_idx[0] = 1;
        g_cpy[2].src_idx[1] = -1; // writes untabled leaf base!
        const GraphCapturePlan pc = compute_graph_capture_plan(g_cpy, AMP_HOOK_NONE, false, false);
        CHECK(pc.need_val[0] == 1u && pc.force_copy[0] == 1u);

        std::vector<GraphNodeDesc> g_sr(3);
        g_sr[0].op = GGML_OP_RESHAPE;
        g_sr[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g_sr[0].view_src_idx = -1; // untabled leaf base!
        g_sr[1].op = GGML_OP_MUL;
        g_sr[1].src_idx[0] = 0;
        g_sr[2].op = GGML_OP_SET_ROWS;
        g_sr[2].src_idx[0] = 1;
        g_sr[2].src_idx[1] = -1;
        g_sr[2].src_idx[2] = -1; // writes untabled leaf base!
        const GraphCapturePlan ps = compute_graph_capture_plan(g_sr, AMP_HOOK_NONE, false, false);
        CHECK(ps.need_val[0] == 1u && ps.force_copy[0] == 1u);
        CHECK(ps.need_aux[2] == 1u);
    }

    // SET_ROWS writing to a leaf KV buffer (src_idx[2] == -1) stays safe and captures aux.
    {
        std::vector<GraphNodeDesc> g(2);
        g[0].op = GGML_OP_RMS_NORM;
        g[1].op = GGML_OP_SET_ROWS;
        g[1].src_idx[0] = 0;
        g[1].src_idx[1] = -1; // leaf ids
        g[1].src_idx[2] = -1; // leaf KV cache
        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_aux[1] == 1u);
    }

    // Graph-level view aliasing: SET_ROWS overwrites a view of persistent node 0.
    {
        std::vector<GraphNodeDesc> g(4);
        g[0].op = GGML_OP_RMS_NORM;
        g[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].op = GGML_OP_VIEW;
        g[1].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].src_idx[0]   = 0;
        g[1].view_src_idx = 0;
        g[2].op = GGML_OP_SET_ROWS;
        g[2].src_idx[2] = 1;
        g[3].op = GGML_OP_MUL;
        g[3].src_idx[0] = 0;
        g[3].src_idx[1] = 1;

        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u && p.force_copy[0] == 1u);
        CHECK(p.need_val[1] == 1u && p.force_copy[1] == 1u);
        CHECK(p.need_aux[2] == 1u);
    }

    // Sibling view aliasing: SET_ROWS overwrites v1 of persistent base; MUL reads sibling v2.
    {
        std::vector<GraphNodeDesc> g(5);
        g[0].op = GGML_OP_RMS_NORM;
        g[0].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[1].op = GGML_OP_VIEW; g[1].src_idx[0] = 0; g[1].view_src_idx = 0;
        g[2].op = GGML_OP_VIEW; g[2].ctx = NodeContext(AMP_NODE_PERSISTENT_STORAGE);
        g[2].src_idx[0] = 0; g[2].view_src_idx = 0;
        g[3].op = GGML_OP_SET_ROWS; g[3].src_idx[2] = 1;
        g[4].op = GGML_OP_MUL; g[4].src_idx[0] = 2;

        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[2] == 1u && p.force_copy[2] == 1u);
    }
}

static void test_fused_relu_sqr_graph() {
    // Explicit RELU op_param0.
    {
        std::vector<GraphNodeDesc> g(3);
        g[0].op = GGML_OP_RMS_NORM;
        g[1].op = GGML_OP_UNARY;
        g[1].ctx = NodeContext(AMP_NODE_NONE, GGML_UNARY_OP_RELU, /*has_p0=*/true);
        g[1].src_idx[0] = 0;
        g[2].op = GGML_OP_SQR;
        g[2].src_idx[0] = 1;

        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u);
        CHECK(p.need_val[1] == 1u);
        CHECK(p.need_val[2] == 1u);
    }
    // Conservative when UNARY has !has_op_param0.
    {
        std::vector<GraphNodeDesc> g(3);
        g[0].op = GGML_OP_RMS_NORM;
        g[1].op = GGML_OP_UNARY;
        g[1].src_idx[0] = 0;
        g[2].op = GGML_OP_SQR;
        g[2].src_idx[0] = 1;

        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
        CHECK(p.need_val[0] == 1u);
        CHECK(p.need_val[1] == 1u);
        CHECK(p.need_val[2] == 1u);
    }
}

static void test_unknown_ops_safe_fallback() {
    const int unknown_op_vals[] = {
        (int) GGML_OP_CUSTOM,
        (int) GGML_OP_MAP_CUSTOM1,
        (int) GGML_OP_OPT_STEP_ADAMW,
        (int) GGML_OP_SET,
        (int) GGML_OP_ACC,
        (int) GGML_OP_COUNT,
        9999,
        -42,
    };

    for (int op_val : unknown_op_vals) {
        const OperandReq r = required_operands_int(op_val, AMP_HOOK_NONE);
        CHECK(r.is_unknown == 1u);
        CHECK(r.src_mask == kAllSrcMask);
        CHECK(r.need_self == 1u);
        CHECK(r.need_aux == 1u);
        if (op_val == (int) GGML_OP_SET || op_val == (int) GGML_OP_ACC ||
            op_val == (int) GGML_OP_OPT_STEP_ADAMW) {
            CHECK(r.force_copy_src(0));
        }
    }

    // Graph containing an unknown op forces capture of all its sources, self, and aux.
    std::vector<GraphNodeDesc> g(3);
    g[0].op = GGML_OP_ADD;
    g[1].op = GGML_OP_ADD;
    g[2].op = GGML_OP_CUSTOM;
    g[2].src_idx[0] = 0;
    g[2].src_idx[1] = 1;

    const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, false, false);
    CHECK(p.is_unknown[2] == 1u);
    CHECK(p.need_val[0] == 1u && p.force_copy[0] == 1u);
    CHECK(p.need_val[1] == 1u && p.force_copy[1] == 1u);
    CHECK(p.need_val[2] == 1u && p.need_aux[2] == 1u && p.force_copy[2] == 1u);

    // Out-of-bounds src_idx triggers safe full capture fallback.
    {
        std::vector<GraphNodeDesc> bad(2);
        bad[0].op = GGML_OP_ADD;
        bad[1].op = GGML_OP_MUL;
        bad[1].src_idx[0] = 99;
        const GraphCapturePlan bp = compute_graph_capture_plan(bad, AMP_HOOK_NONE, false, false);
        CHECK(bp.full_capture_used);
        CHECK(bp.need_val[0] == 1u && bp.need_aux[0] == 1u && bp.force_copy[0] == 1u);
        CHECK(bp.need_val[1] == 1u && bp.need_aux[1] == 1u && bp.force_copy[1] == 1u);
    }

    // Out-of-bounds view_src_idx triggers safe full capture fallback.
    {
        std::vector<GraphNodeDesc> badv(2);
        badv[0].op = GGML_OP_ADD;
        badv[1].op = GGML_OP_VIEW;
        badv[1].view_src_idx = 77;
        const GraphCapturePlan bp = compute_graph_capture_plan(badv, AMP_HOOK_NONE, false, false);
        CHECK(bp.full_capture_used);
    }
}

static void test_miss_rule_and_kill_switch() {
    // Kill switch parsing.
    CHECK(is_enabled_from_env_value(nullptr));
    CHECK(is_enabled_from_env_value(""));
    CHECK(is_enabled_from_env_value("1"));
    CHECK(!is_enabled_from_env_value("0"));
    CHECK(!is_enabled_from_env_value("false"));
    CHECK(!is_enabled_from_env_value("off"));

    // force_full_capture overrides pruning (strict superset, including tabled OP_NONE).
    {
        std::vector<GraphNodeDesc> g(3);
        g[0].op = GGML_OP_ADD;
        g[1].op = GGML_OP_SCALE;
        g[2].op = GGML_OP_NONE;
        const GraphCapturePlan p = compute_graph_capture_plan(g, AMP_HOOK_NONE, /*force_full_capture=*/true, false);
        CHECK(p.full_capture_used);
        CHECK(p.n_captured_nodes == 3u);
        CHECK(p.cap_mask(0) == (kCapNeedVal | kCapNeedAux));
        CHECK(p.cap_mask(1) == (kCapNeedVal | kCapNeedAux));
        CHECK(p.cap_mask(2) == (kCapNeedVal | kCapNeedAux));
        CHECK(p.force_copy[0] == 1u && p.force_copy[1] == 1u && p.force_copy[2] == 1u);
    }

    // Explicit miss rule:
    //   1. Two misses in the SAME pruned attempt both return RetryFullCapture.
    //   2. After begin_retry_full_capture(), a miss returns FailHard (no endless loop).
    //   3. A miss when kill switch is disabled also returns FailHard.
    {
        FILE * tmp = std::tmpfile();
        CHECK(tmp != nullptr);

        LivenessTracker tr;
        CHECK(tr.using_liveness(true));
        CHECK(!tr.using_liveness(false));
        CHECK(!tr.should_discard_and_rerun());

        tr.begin_attempt(/*full_capture_active=*/false);
        std::string transient_name = "ffn_gate_mul";
        const MissAction a1 = tr.report_miss(42, GGML_OP_MUL, 1, transient_name.c_str(), tmp, true);
        transient_name = "OVERWRITTEN_BUFFER"; // verify MissEvent copied the name by value
        const MissAction a2 = tr.report_miss(43, GGML_OP_DIV, 0, "second_in_same_pass", tmp, true);
        CHECK(a1 == MissAction::RetryFullCapture);
        CHECK(a2 == MissAction::RetryFullCapture);
        CHECK(tr.total_misses == 2u);
        CHECK(tr.should_discard_and_rerun());
        CHECK(!tr.using_liveness(true));

        tr.begin_retry_full_capture();
        CHECK(tr.total_reruns == 1u);
        CHECK(!tr.should_discard_and_rerun());
        CHECK(!tr.using_liveness(true));
        CHECK(tr.attempt_is_full);

        // Missing AGAIN under full capture MUST FailHard and latch hard_failed!
        const MissAction a3 = tr.report_miss(42, GGML_OP_MUL, 1, "ffn_gate_mul", tmp, true);
        CHECK(a3 == MissAction::FailHard);
        CHECK(tr.total_misses == 3u);
        CHECK(!tr.should_discard_and_rerun());
        CHECK(tr.hard_failed);

        // begin_next_sequence() reports false while hard_failed is latched.
        CHECK(!tr.begin_next_sequence(true));
        CHECK(!tr.using_liveness(true));

        // Reset clears hard_failed; verify non-sticky resume on a fresh tracker.
        tr.reset();
        CHECK(!tr.hard_failed);
        tr.sticky_after_miss = false;
        CHECK(tr.begin_next_sequence(true));
        CHECK(tr.using_liveness(true));

        // Unhandled miss warning via begin_next_sequence() returning false.
        const MissAction a4 = tr.report_miss(7, GGML_OP_ADD, -1, "pending", tmp, true);
        CHECK(a4 == MissAction::RetryFullCapture);
        CHECK(!tr.begin_next_sequence(true));

        // Kill switch OFF -> FailHard immediately.
        tr.reset();
        CHECK(tr.total_misses == 0u && tr.total_reruns == 0u);
        CHECK(tr.using_liveness(true));
        const MissAction a5 = tr.report_miss(10, GGML_OP_MUL, 0, "ks_off", tmp, /*kill_switch_enabled=*/false);
        CHECK(a5 == MissAction::FailHard);

        std::fflush(tmp);
        std::fseek(tmp, 0, SEEK_SET);
        char buf[1024] = {};
        const size_t nread = std::fread(buf, 1, sizeof(buf) - 1, tmp);
        std::fclose(tmp);
        CHECK(nread > 0u);
        CHECK(std::strstr(buf, "[amp-tape-live] MISS") != nullptr);
        CHECK(std::strstr(buf, "node=42") != nullptr);
        CHECK(std::strstr(buf, "operand=src[1]") != nullptr);
        CHECK(std::strstr(buf, "ffn_gate_mul") != nullptr);
        CHECK(std::strstr(buf, "hard failure") != nullptr);
        CHECK(std::strstr(buf, "sticky") != nullptr);
    }
}

static void test_exhaustive_enum_sweep() {
    int n_known = 0, n_unknown = 0;
    for (int i = 0; i < (int) GGML_OP_COUNT; ++i) {
        const enum ggml_op op = static_cast<enum ggml_op>(i);
        const OperandReq r = required_operands(op, AMP_HOOK_NONE);
        if (r.is_unknown) {
            CHECK(r.src_mask == kAllSrcMask);
            CHECK(r.need_self == 1u);
            CHECK(r.need_aux == 1u);
            ++n_unknown;
        } else {
            ++n_known;
        }
    }
    std::printf("[amp-tape-live] enum sweep: total=%d known=%d unknown_safe_fallback=%d\n",
                (int) GGML_OP_COUNT, n_known, n_unknown);
    CHECK(n_known >= 38);
    CHECK(n_unknown > 0);
}

int main() {
    test_zero_operand_ops();
    test_elementwise_and_norm_ops();
    test_mul_mat_rules();
    test_moe_routing_safety();
    test_arch_and_recurrent_ops();
    test_inplace_writers_and_copy_by_default();
    test_fused_relu_sqr_graph();
    test_unknown_ops_safe_fallback();
    test_miss_rule_and_kill_switch();
    test_exhaustive_enum_sweep();

    if (g_failures == 0) {
        std::printf("[amp-tape-live] ALL TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[amp-tape-live] %d CHECK(S) FAILED\n", g_failures);
    return 1;
}
