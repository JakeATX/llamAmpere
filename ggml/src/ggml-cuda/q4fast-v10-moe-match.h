#pragma once

// Pure C++ structural graph matchers for [Q4_V10_FAST] CUDA fusions.
// Zero CUDA dependencies so CPU-only unit tests exercise the exact production matchers.

#include "ggml.h"
#include "../ggml-impl.h"

#include <climits>
#include <cmath>
#include <cstdint>

struct q4_v10_aif_moeglu_match {
    const ggml_tensor * w_gate   = nullptr;
    const ggml_tensor * w_up     = nullptr;
    const ggml_tensor * x        = nullptr;
    const ggml_tensor * ids      = nullptr;
    ggml_tensor       * glu      = nullptr;
    int64_t             K        = 0;
    int64_t             M        = 0;
    int64_t             n_expert = 0;
    int64_t             n_used   = 0;
    int64_t             n_tok    = 0;
    int64_t             ne11     = 0;
    int                 ids_s1   = 0;
};

static inline bool q4_v10_match_aif_moeglu(
        const ggml_cgraph      * cgraph,
        int                      i,
        q4_v10_aif_moeglu_match & out) {
    if (cgraph == nullptr || i < 0 || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * n0  = cgraph->nodes[i];
    ggml_tensor * n1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (!n0 || !n1 || !glu) {
        return false;
    }
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[0] == nullptr || glu->src[1] == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    ggml_tensor * gate_n = glu->src[0];
    ggml_tensor * up_n   = glu->src[1];
    if (!((gate_n == n0 && up_n == n1) || (gate_n == n1 && up_n == n0))) {
        return false;
    }
    const ggml_tensor * w_gate = gate_n->src[0];
    const ggml_tensor * w_up   = up_n->src[0];
    const ggml_tensor * x      = gate_n->src[1];
    const ggml_tensor * ids    = gate_n->src[2];
    if (!w_gate || !w_up || !x || !ids || up_n->src[1] != x || up_n->src[2] != ids) {
        return false;
    }
    if (gate_n->src[3] != nullptr || up_n->src[3] != nullptr) {
        return false;
    }
    const ggml_type wt = w_gate->type;
    if ((wt != GGML_TYPE_AIF35_V3 && wt != GGML_TYPE_AIF25_V3) || w_up->type != wt) {
        return false;
    }
    if (!ggml_are_same_shape(w_gate, w_up) || !ggml_are_same_stride(w_gate, w_up) ||
            !ggml_is_contiguous(w_gate) || !ggml_is_contiguous(w_up) ||
            w_gate->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t K        = w_gate->ne[0];
    const int64_t M        = w_gate->ne[1];
    const int64_t n_expert = w_gate->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t ne11     = x->ne[1];
    const bool pow2_used   = n_used > 0 && ((n_used & (n_used - 1)) == 0);
    if (K <= 0 || (K % 256) != 0 || K > INT32_MAX ||
            M <= 0 || (M % 16) != 0 || M > INT32_MAX || n_expert <= 0 || n_expert > INT32_MAX ||
            !pow2_used || n_used > 32 || n_tok < 1 || n_tok > 32 || n_used * n_tok > 256) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != K || x->ne[2] != n_tok ||
            (ne11 != 1 && ne11 != n_used)) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            (ids->nb[1] % sizeof(int32_t)) != 0 || (ids->nb[1] / sizeof(int32_t)) > (size_t) INT32_MAX) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] != M || glu->ne[1] != n_used || glu->ne[2] != n_tok || glu->ne[3] != 1) {
        return false;
    }
    if ((n0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (n1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }
    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] == n0 || nd->src[s] == n1) {
                return false;
            }
        }
    }

    out.w_gate   = w_gate;
    out.w_up     = w_up;
    out.x        = x;
    out.ids      = ids;
    out.glu      = glu;
    out.K        = K;
    out.M        = M;
    out.n_expert = n_expert;
    out.n_used   = n_used;
    out.n_tok    = n_tok;
    out.ne11     = ne11;
    out.ids_s1   = (int) (ids->nb[1] / sizeof(int32_t));
    return true;
}

struct q4_v10_b2_remap_info {
    const ggml_tensor * ids_in     = nullptr; // I32 [n_used, n_tok] (contiguous or strided nb1) or [n_routes, 1]
    const ggml_tensor * map_f32    = nullptr; // F32 [1, map_len] (reshaped map_f32)
    ggml_tensor       * dst        = nullptr; // I32 contiguous [n_used, n_tok]
    int64_t             n_expert   = 0;       // valid expert range [0, n_expert)
    int                 n_used     = 0;       // ne[0] of ids_in when strided
    int                 ids_s1     = 0;       // stride in int32 elements along ne[1] (0 = contiguous linear)
    int                 node_count = 0;       // total consecutive nodes matched (13, 11, 5, or 3)
};

// Match llama_moe_bucket_remap_ids subgraph:
//   Form A-strided (13 consecutive nodes): CONT(sel) -> RESHAPE -> Form A (11 nodes)
//   Form A (11 consecutive nodes, map_len == n_expert + 1):
//     [0] CPY(F32)  <- flat (I32 contiguous)
//     [1] SCALE(1.0, 0.5)
//     [2] UNARY(STEP)
//     [3] MUL(n0, n2)
//     [4] SCALE(-1.0, 1.0)
//     [5] SCALE((float)n_expert, 0.0)
//     [6] ADD(n3, n5)
//     [7] CPY(I32)
//     [8] GET_ROWS(reshape(map_f32), n7)
//     [9] RESHAPE(n8)
//     [10] CPY(I32)
//   Form B-strided (5 consecutive nodes): CONT(sel) -> RESHAPE -> Form B (3 nodes)
//   Form B (3 consecutive nodes, fast/legacy non-sentinel remap):
//     [0] GET_ROWS(reshape(map_f32), flat)
//     [1] RESHAPE(n0)
//     [2] CPY(I32)
static inline bool q4_v10_match_b2_remap_graph(
        const ggml_cgraph    * cgraph,
        int                    i,
        q4_v10_b2_remap_info & out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes || cgraph->nodes[i] == nullptr) {
        return false;
    }

    auto has_external_use = [&](int start, int count) -> bool {
        for (int j = start + count; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * nd = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nd->src[s] == nullptr) {
                    continue;
                }
                for (int k = 0; k < count - 1; ++k) {
                    if (nd->src[s] == cgraph->nodes[start + k]) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    // Check optional strided CONT(sel) -> RESHAPE prefix before Form A or Form B
    if (cgraph->nodes[i]->op == GGML_OP_CONT && i + 4 < cgraph->n_nodes) {
        ggml_tensor * c0 = cgraph->nodes[i + 0];
        ggml_tensor * r1 = cgraph->nodes[i + 1];
        if (c0 && r1 && c0->op == GGML_OP_CONT && c0->type == GGML_TYPE_I32 &&
                r1->op == GGML_OP_RESHAPE && r1->src[0] == c0 &&
                (c0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (r1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_node_get_use_count(cgraph, i + 0) == 1 && ggml_node_get_use_count(cgraph, i + 1) == 1) {
            const ggml_tensor * sel = c0->src[0];
            if (sel && sel->type == GGML_TYPE_I32 && sel->ne[2] == 1 && sel->ne[3] == 1 &&
                    sel->ne[0] > 0 && sel->ne[0] <= INT32_MAX && sel->ne[1] > 0 &&
                    sel->nb[0] == sizeof(int32_t) && (sel->nb[1] % sizeof(int32_t)) == 0 &&
                    (sel->nb[1] != 0 || sel->ne[1] == 1) &&   // [ASTRA 4] a zero row stride is the kernel's flat-input sentinel, never a broadcast view
                    (sel->nb[1] / sizeof(int32_t)) <= (size_t) INT32_MAX) {
                q4_v10_b2_remap_info inner{};
                if (q4_v10_match_b2_remap_graph(cgraph, i + 2, inner) && inner.ids_in == r1 &&
                        !has_external_use(i, inner.node_count + 2)) {
                    out            = inner;
                    out.ids_in     = sel;
                    out.n_used     = (int) sel->ne[0];
                    out.ids_s1     = (int) (sel->nb[1] / sizeof(int32_t));
                    out.node_count = inner.node_count + 2;
                    return true;
                }
            }
        }
        return false;
    }

    // Form A: 11-node sentinel-clamped remap (ggml_cast emits GGML_OP_CPY with src[1] == self)
    if (cgraph->nodes[i]->op == GGML_OP_CPY && i + 10 < cgraph->n_nodes) {
        ggml_tensor * n0  = cgraph->nodes[i + 0];
        ggml_tensor * n1  = cgraph->nodes[i + 1];
        ggml_tensor * n2  = cgraph->nodes[i + 2];
        ggml_tensor * n3  = cgraph->nodes[i + 3];
        ggml_tensor * n4  = cgraph->nodes[i + 4];
        ggml_tensor * n5  = cgraph->nodes[i + 5];
        ggml_tensor * n6  = cgraph->nodes[i + 6];
        ggml_tensor * n7  = cgraph->nodes[i + 7];
        ggml_tensor * n8  = cgraph->nodes[i + 8];
        ggml_tensor * n9  = cgraph->nodes[i + 9];
        ggml_tensor * n10 = cgraph->nodes[i + 10];
        if (!n0 || !n1 || !n2 || !n3 || !n4 || !n5 || !n6 || !n7 || !n8 || !n9 || !n10) {
            return false;
        }
        if (n0->op != GGML_OP_CPY || n0->src[1] != n0 || n0->type != GGML_TYPE_F32 ||
                n1->op != GGML_OP_SCALE || n1->src[0] != n0 ||
                n2->op != GGML_OP_UNARY || ggml_get_unary_op(n2) != GGML_UNARY_OP_STEP || n2->src[0] != n1 ||
                n3->op != GGML_OP_MUL || !((n3->src[0] == n0 && n3->src[1] == n2) || (n3->src[0] == n2 && n3->src[1] == n0)) ||
                n4->op != GGML_OP_SCALE || n4->src[0] != n2 ||
                n5->op != GGML_OP_SCALE || n5->src[0] != n4 ||
                n6->op != GGML_OP_ADD || !((n6->src[0] == n3 && n6->src[1] == n5) || (n6->src[0] == n5 && n6->src[1] == n3)) ||
                n7->op != GGML_OP_CPY || n7->src[1] != n7 || n7->type != GGML_TYPE_I32 || n7->src[0] != n6 ||
                n8->op != GGML_OP_GET_ROWS || n8->src[1] != n7 || n8->src[0] == nullptr ||
                n9->op != GGML_OP_RESHAPE || n9->src[0] != n8 ||
                n10->op != GGML_OP_CPY || n10->src[1] != n10 || n10->type != GGML_TYPE_I32 || n10->src[0] != n9) {
            return false;
        }
        if (ggml_get_op_params_f32(n1, 0) != 1.0f || ggml_get_op_params_f32(n1, 1) != 0.5f ||
                ggml_get_op_params_f32(n4, 0) != -1.0f || ggml_get_op_params_f32(n4, 1) != 1.0f ||
                ggml_get_op_params_f32(n5, 1) != 0.0f) {
            return false;
        }
        const float n_exp_f = ggml_get_op_params_f32(n5, 0);
        if (!std::isfinite(n_exp_f) || n_exp_f < 1.0f || n_exp_f > 32767.0f || std::floor(n_exp_f) != n_exp_f) {
            return false;
        }
        const int64_t n_expert = (int64_t) n_exp_f;
        const ggml_tensor * ids_in  = n0->src[0];
        const ggml_tensor * map_rsh = n8->src[0];
        if (!ids_in || ids_in->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids_in) ||
                ids_in->ne[2] != 1 || ids_in->ne[3] != 1) {
            return false;
        }
        if (map_rsh->type != GGML_TYPE_F32 || !ggml_is_contiguous(map_rsh) ||
                map_rsh->ne[0] != 1 || map_rsh->ne[1] != n_expert + 1 ||
                map_rsh->ne[2] != 1 || map_rsh->ne[3] != 1) {
            return false;
        }
        if (!ggml_is_contiguous(n10) || ggml_nelements(n10) != ggml_nelements(ids_in) ||
                ggml_nelements(ids_in) <= 0 || ggml_nelements(ids_in) > INT32_MAX) {
            return false;
        }
        for (int k = 0; k < 10; ++k) {
            if ((cgraph->nodes[i + k]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return false;
            }
        }
        // Exact internal use counts: ggml_cast (CPY) counts self-ref src[1]==self (+1 on n0 and n7).
        if (ggml_node_get_use_count(cgraph, i + 0) != 3 ||
                ggml_node_get_use_count(cgraph, i + 1) != 1 ||
                ggml_node_get_use_count(cgraph, i + 2) != 2 ||
                ggml_node_get_use_count(cgraph, i + 3) != 1 ||
                ggml_node_get_use_count(cgraph, i + 4) != 1 ||
                ggml_node_get_use_count(cgraph, i + 5) != 1 ||
                ggml_node_get_use_count(cgraph, i + 6) != 1 ||
                ggml_node_get_use_count(cgraph, i + 7) != 2 ||
                ggml_node_get_use_count(cgraph, i + 8) != 1 ||
                ggml_node_get_use_count(cgraph, i + 9) != 1) {
            return false;
        }
        if (has_external_use(i, 11)) {
            return false;
        }
        out.ids_in     = ids_in;
        out.map_f32    = map_rsh;
        out.dst        = n10;
        out.n_expert   = n_expert;
        out.n_used     = 0;
        out.ids_s1     = 0;
        out.node_count = 11;
        return true;
    }

    // Form B: 3-node fast remap GET_ROWS(reshape(map_f32), flat) -> RESHAPE -> CAST(I32)
    if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && i + 2 < cgraph->n_nodes) {
        ggml_tensor * n0 = cgraph->nodes[i + 0];
        ggml_tensor * n1 = cgraph->nodes[i + 1];
        ggml_tensor * n2 = cgraph->nodes[i + 2];
        if (!n0 || !n1 || !n2) {
            return false;
        }
        if (n0->op != GGML_OP_GET_ROWS || n0->src[0] == nullptr || n0->src[1] == nullptr ||
                n1->op != GGML_OP_RESHAPE || n1->src[0] != n0 ||
                n2->op != GGML_OP_CPY || n2->src[1] != n2 || n2->type != GGML_TYPE_I32 || n2->src[0] != n1) {
            return false;
        }
        const ggml_tensor * map_rsh = n0->src[0];
        const ggml_tensor * ids_in  = n0->src[1];
        if (map_rsh->type != GGML_TYPE_F32 || !ggml_is_contiguous(map_rsh) ||
                map_rsh->ne[0] != 1 || map_rsh->ne[1] <= 0 || map_rsh->ne[1] > 32768 ||
                map_rsh->ne[2] != 1 || map_rsh->ne[3] != 1) {
            return false;
        }
        if (ids_in->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids_in) ||
                ids_in->ne[2] != 1 || ids_in->ne[3] != 1) {
            return false;
        }
        if (!ggml_is_contiguous(n2) || ggml_nelements(n2) != ggml_nelements(ids_in) ||
                ggml_nelements(ids_in) <= 0 || ggml_nelements(ids_in) > INT32_MAX) {
            return false;
        }
        if ((n0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (n1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (ggml_node_get_use_count(cgraph, i + 0) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
            return false;
        }
        if (has_external_use(i, 3)) {
            return false;
        }
        out.ids_in     = ids_in;
        out.map_f32    = map_rsh;
        out.dst        = n2;
        out.n_expert   = map_rsh->ne[1];
        out.n_used     = 0;
        out.ids_s1     = 0;
        out.node_count = 3;
        return true;
    }

    return false;
}

// [ASTRA FIX7] The AIF / U2 device bodies exist only in images compiled from compute_80 or newer PTX/SASS (below that the bodies are empty).
// cudaFuncAttributes::ptxVersion is the virtual architecture of the image the runtime actually selected for the device: native sm_80 SASS on an
// A100/3090 reports 80/86, an sm_80 cubin cannot run on sm_90 so a 75-virtual build is JIT-compiled from 75 and reports 75 there.
inline bool q4_v10_image_ptx_ok(int ptx_version) { return ptx_version >= 80; }
