#pragma once

// [ROUTER_EPILOGUE_FUSE] Default ON (GGML_CUDA_ROUTER_EPILOGUE_FUSE=0 or LLAMA_DEFAULTS=legacy disables):
// Single-launch fused sigmoid-MoE router epilogue for T=1..8, n_expert<=512, n_used<=16.
// Fuses SIGMOID -> RESHAPE -> [ADD exp_probs_b (score or logit space)] ->
// [MUL(prior_b, prior_scale) -> ADD cache_prior] ->
//   (a) ARGSORT(DESC) -> VIEW(topk), or
//   (b) static protect_top (1..K-1 unbiased top-R + masked biased tail K-R), or
//   (c) dynamic coding-mode protect_top (fixed-topology blend of R_low and R_high via prot_sel/prot_inv)
// -> GET_ROWS(unbiased sigmoid probs) -> [RESHAPE -> SUM_ROWS -> (CLAMP | SCALE(1,eps)) -> DIV -> RESHAPE] ->
// [SCALE(w_scale, 0)] into one single-block CUDA kernel (1 warp per token row).
// Keeps exact Step 1 selection (with lower-expert-id tie-breaking and strict deduplication) vs
// Step 2 untouched unbiased sigmoid mixing weights.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-defaults.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

struct ggml_backend_cuda_context;

#define GGML_CUDA_ROUTER_EPILOGUE_MAX_ROWS    8
#define GGML_CUDA_ROUTER_EPILOGUE_MAX_EXPERTS 512
#define GGML_CUDA_ROUTER_EPILOGUE_MAX_USED    16
#define GGML_CUDA_ROUTER_EPILOGUE_MAX_NODES   64

static inline bool ggml_cuda_router_epilogue_fuse_parse_env(const char * e, bool legacy) {
    if (e != nullptr && e[0] != '\0') {
        return atoi(e) != 0;
    }
    return !legacy;
}

static inline bool ggml_cuda_router_epilogue_fuse_enabled() {
    static const bool on = ggml_cuda_router_epilogue_fuse_parse_env(
        getenv("GGML_CUDA_ROUTER_EPILOGUE_FUSE"), ggml_defaults_legacy());
    return on;
}

struct ggml_cuda_router_epilogue_match {
    const ggml_tensor * logits      = nullptr; // [E, T] F32 contiguous
    const ggml_tensor * bias        = nullptr; // optional exp_probs_b [E] F32 contiguous
    const ggml_tensor * prior_b     = nullptr; // optional cache_prior_bias [E] F32 contiguous
    const ggml_tensor * prior_scale = nullptr; // optional device scalar [1] F32 contiguous
    const ggml_tensor * prot_sel    = nullptr; // optional device scalar [1] F32 contiguous (1 -> R_high, 0 -> R_low)
    const ggml_tensor * prot_inv    = nullptr; // optional device scalar [1] F32 contiguous (1 - prot_sel)
    ggml_tensor *       ids         = nullptr; // [K, T] I32, nb[0]=4, nb[1]=E*4 (view) or K*4 (contiguous)
    ggml_tensor *       weights     = nullptr; // final weights [1, K, T] F32 contiguous
    int   out_nodes[2]     = { -1, -1 };       // indices of ids and weights in cgraph
    int   n_nodes          = 0;
    int   protect_top_low  = 0;                // static R when prot_sel==nullptr, else R_low
    int   protect_top_high = 0;                // R_high when prot_sel!=nullptr, else protect_top_low
    bool  bias_on_logits   = false;
    bool  with_norm        = false;
    bool  norm_eps         = false;
    bool  has_scale        = false;
    float clamp_min        = 0.0f;
    float clamp_max        = INFINITY;
    float scale_val        = 1.0f;
};

static inline bool ggml_cuda_router_epilogue_f32_contig(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static inline bool ggml_cuda_router_epilogue_i32_contig(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_I32 && ggml_is_contiguous(t);
}

static inline bool ggml_cuda_router_epilogue_scalar_f32(const ggml_tensor * t) {
    return ggml_cuda_router_epilogue_f32_contig(t) && ggml_nelements(t) == 1;
}

static inline bool ggml_cuda_router_epilogue_vec_e(const ggml_tensor * t, int64_t E) {
    return ggml_cuda_router_epilogue_f32_contig(t) &&
           t->ne[0] == E && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
}

static inline bool ggml_cuda_router_epilogue_is_cast(const ggml_tensor * t, const ggml_tensor * src, ggml_type dst_type) {
    return t != nullptr && t->op == GGML_OP_CPY && t->view_src == nullptr &&
           t->src[0] == src && t->src[1] == t &&
           t->type == dst_type && ggml_is_contiguous(t) &&
           ggml_are_same_shape(t, src);
}

// Subgraph fusability check supporting up to GGML_CUDA_ROUTER_EPILOGUE_MAX_NODES nodes and
// accurately accounting for ggml_cast's self-reference (op == GGML_OP_CPY && src[1] == node).
static inline bool ggml_cuda_router_epilogue_can_fuse_subgraph(
        const ggml_cgraph *  cgraph,
        const int            node_idx,
        const int            count,
        const ggml_op *      ops,
        const int *          outputs,
        const int            num_outputs) {
    if (cgraph == nullptr || outputs == nullptr || num_outputs <= 0 ||
            node_idx < 0 || count <= 0 || count > GGML_CUDA_ROUTER_EPILOGUE_MAX_NODES ||
            node_idx + count > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < count; ++k) {
        const int idx = node_idx + k;
        const ggml_tensor * node = cgraph->nodes[idx];
        if (node == nullptr || node->op != ops[k] || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        bool is_out = false;
        for (int oi = 0; oi < num_outputs; ++oi) {
            if (outputs[oi] == idx) {
                is_out = true;
                break;
            }
        }
        if (is_out) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int internal_uses = 0;
        if (node->op == GGML_OP_CPY && node->src[1] == node) {
            ++internal_uses;
        }
        for (int j = k + 1; j < count; ++j) {
            const ggml_tensor * other = cgraph->nodes[node_idx + j];
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (other->src[si] == node) {
                    ++internal_uses;
                }
            }
        }
        if (internal_uses != ggml_node_get_use_count(cgraph, idx)) {
            return false;
        }
        const ggml_tensor * vs = node->view_src;
        while (vs != nullptr) {
            bool in_sub = false;
            for (int j = 0; j < count; ++j) {
                if (cgraph->nodes[node_idx + j] == vs) {
                    in_sub = true;
                    break;
                }
            }
            const bool is_const = vs->buffer != nullptr &&
                                  ggml_backend_buffer_get_usage(vs->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                                  (vs->flags & GGML_TENSOR_FLAG_PARAM) == 0;
            if (!in_sub && !is_const) {
                return false;
            }
            vs = vs->view_src;
        }
    }
    return true;
}

// Helper state threaded while matching optional bias, cache_prior, and protect_top branches.
struct ggml_cuda_router_epilogue_parse_state {
    const ggml_cgraph * cgraph   = nullptr;
    const ggml_tensor * logits   = nullptr;
    const ggml_tensor * probs    = nullptr;
    const ggml_tensor * sel      = nullptr; // unbiased selection tensor (probs or logits/probs + exp_probs_b)
    const ggml_tensor * bias     = nullptr;
    const ggml_tensor * prior_b  = nullptr;
    const ggml_tensor * prior_s  = nullptr;
    const ggml_tensor * biased   = nullptr; // sel + prior_b * prior_s
    int64_t E = 0;
    int64_t T = 0;
    bool bias_on_logits = false;
    bool has_bias_node  = false;
    bool has_prior_node = false;
    int  p     = 0;
    int  n_ops = 0;
    ggml_op ops[GGML_CUDA_ROUTER_EPILOGUE_MAX_NODES];
};

static inline bool ggml_cuda_router_epilogue_push_op(ggml_cuda_router_epilogue_parse_state & st, ggml_op op) {
    if (st.n_ops >= GGML_CUDA_ROUTER_EPILOGUE_MAX_NODES) {
        return false;
    }
    st.ops[st.n_ops++] = op;
    return true;
}

static inline bool ggml_cuda_router_epilogue_try_bias(ggml_cuda_router_epilogue_parse_state & st) {
    if (st.has_bias_node || st.p >= st.cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * b_add = st.cgraph->nodes[st.p];
    if (b_add->op != GGML_OP_ADD || b_add->view_src != nullptr ||
            (b_add->src[0] != st.probs && b_add->src[0] != st.logits)) {
        return false;
    }
    const ggml_tensor * b = b_add->src[1];
    if (!ggml_cuda_router_epilogue_f32_contig(b_add) ||
            !ggml_are_same_shape(b_add, st.logits) ||
            !ggml_cuda_router_epilogue_vec_e(b, st.E)) {
        return false;
    }
    st.bias           = b;
    st.bias_on_logits = (b_add->src[0] == st.logits);
    st.sel            = b_add;
    st.has_bias_node  = true;
    ++st.p;
    return ggml_cuda_router_epilogue_push_op(st, GGML_OP_ADD);
}

static inline bool ggml_cuda_router_epilogue_try_prior(ggml_cuda_router_epilogue_parse_state & st) {
    if (st.has_prior_node || st.p + 1 >= st.cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * pmul = st.cgraph->nodes[st.p];
    const ggml_tensor * padd = st.cgraph->nodes[st.p + 1];
    if (pmul->op != GGML_OP_MUL || padd->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * pb = pmul->src[0];
    const ggml_tensor * ps = pmul->src[1];
    if (pmul->view_src != nullptr || padd->view_src != nullptr ||
            !ggml_cuda_router_epilogue_vec_e(pmul, st.E) ||
            !ggml_cuda_router_epilogue_vec_e(pb, st.E) ||
            !ggml_cuda_router_epilogue_scalar_f32(ps) ||
            padd->src[0] != st.sel || padd->src[1] != pmul ||
            !ggml_cuda_router_epilogue_f32_contig(padd) ||
            !ggml_are_same_shape(padd, st.logits)) {
        return false;
    }
    st.prior_b        = pb;
    st.prior_s        = ps;
    st.biased         = padd;
    st.has_prior_node = true;
    st.p += 2;
    return ggml_cuda_router_epilogue_push_op(st, GGML_OP_MUL) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_ADD);
}

static inline bool ggml_cuda_router_epilogue_match_argsort_view(
        const ggml_cgraph * cgraph, int p, const ggml_tensor * src,
        int64_t E, int64_t T, ggml_tensor *& out_view, int64_t & out_k) {
    if (p + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * argsort = cgraph->nodes[p];
    ggml_tensor *       view    = cgraph->nodes[p + 1];
    if (argsort->op != GGML_OP_ARGSORT || argsort->view_src != nullptr ||
            argsort->src[0] != src || argsort->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(argsort) ||
            argsort->ne[0] != E || argsort->ne[1] != T || argsort->ne[2] != 1 || argsort->ne[3] != 1 ||
            ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    if (view->op != GGML_OP_VIEW || view->src[0] != argsort ||
            view->view_src != argsort || view->view_offs != 0 ||
            view->type != GGML_TYPE_I32 ||
            view->ne[1] != T || view->ne[2] != 1 || view->ne[3] != 1 ||
            view->nb[0] != sizeof(int32_t) || view->nb[1] != (size_t) E * sizeof(int32_t)) {
        return false;
    }
    const int64_t k = view->ne[0];
    if (k < 1 || k > GGML_CUDA_ROUTER_EPILOGUE_MAX_USED || k > E) {
        return false;
    }
    out_view = view;
    out_k    = k;
    return true;
}

// Match one llama_moe_cache_prior_protect_top_from_biased() branch starting at st.p.
// Handles both R == 0 (ARGSORT(biased) -> VIEW(K) -> CONT) and R > 0 (top-R unbiased + masked biased tail + CONCAT).
static inline bool ggml_cuda_router_epilogue_match_protect_branch(
        ggml_cuda_router_epilogue_parse_state & st,
        ggml_tensor *& out_sel,
        int64_t &      out_k,
        int &          out_r) {
    const ggml_cgraph * cg = st.cgraph;
    if (st.p >= cg->n_nodes) {
        return false;
    }

    // R == 0 branch: [optional prior MUL+ADD] -> ARGSORT(biased) -> VIEW(K) -> CONT
    if (st.biased != nullptr && cg->nodes[st.p]->op == GGML_OP_ARGSORT && cg->nodes[st.p]->src[0] == st.biased) {
        ggml_tensor * v = nullptr;
        int64_t k = 0;
        if (!ggml_cuda_router_epilogue_match_argsort_view(cg, st.p, st.biased, st.E, st.T, v, k)) {
            return false;
        }
        if (st.p + 2 >= cg->n_nodes) {
            return false;
        }
        ggml_tensor * vc = cg->nodes[st.p + 2];
        if (vc->op != GGML_OP_CONT || vc->view_src != nullptr || vc->src[0] != v ||
                !ggml_cuda_router_epilogue_i32_contig(vc) || !ggml_are_same_shape(vc, v)) {
            return false;
        }
        st.p += 3;
        out_sel = vc;
        out_k   = k;
        out_r   = 0;
        return ggml_cuda_router_epilogue_push_op(st, GGML_OP_ARGSORT) &&
               ggml_cuda_router_epilogue_push_op(st, GGML_OP_VIEW) &&
               ggml_cuda_router_epilogue_push_op(st, GGML_OP_CONT);
    }

    // R > 0 branch: ARGSORT(unbiased) -> VIEW(R) -> CONT ->
    // CPY(top_r,F32) -> RESHAPE([1,R,T]) -> FILL(-inf) -> [optional prior MUL+ADD] ->
    // RESHAPE(biased,[1,E,T]) -> SET_ROWS -> RESHAPE([E,T]) -> ARGSORT -> VIEW(K-R) -> CONT -> CONCAT(dim=0)
    // (ggml_visit_parents visits SET_ROWS's src[1]=neg_inf before src[0]=biased_3d.)
    ggml_tensor * top_r_view = nullptr;
    int64_t r = 0;
    if (!ggml_cuda_router_epilogue_match_argsort_view(cg, st.p, st.sel, st.E, st.T, top_r_view, r)) {
        return false;
    }
    if (st.p + 2 >= cg->n_nodes) {
        return false;
    }
    ggml_tensor * top_r_c = cg->nodes[st.p + 2];
    if (top_r_c->op != GGML_OP_CONT || top_r_c->view_src != nullptr || top_r_c->src[0] != top_r_view ||
            !ggml_cuda_router_epilogue_i32_contig(top_r_c) || !ggml_are_same_shape(top_r_c, top_r_view)) {
        return false;
    }
    st.p += 3;
    if (!ggml_cuda_router_epilogue_push_op(st, GGML_OP_ARGSORT) ||
        !ggml_cuda_router_epilogue_push_op(st, GGML_OP_VIEW) ||
        !ggml_cuda_router_epilogue_push_op(st, GGML_OP_CONT)) {
        return false;
    }

    if (st.p + 2 >= cg->n_nodes) {
        return false;
    }
    const ggml_tensor * top_r_f32 = cg->nodes[st.p + 0];
    const ggml_tensor * top_r_f3d = cg->nodes[st.p + 1];
    const ggml_tensor * neg_inf   = cg->nodes[st.p + 2];
    if (!ggml_cuda_router_epilogue_is_cast(top_r_f32, top_r_c, GGML_TYPE_F32)) {
        return false;
    }
    if (top_r_f3d->op != GGML_OP_RESHAPE || top_r_f3d->src[0] != top_r_f32 ||
            top_r_f3d->view_src != top_r_f32 || top_r_f3d->view_offs != 0 ||
            !ggml_cuda_router_epilogue_f32_contig(top_r_f3d) ||
            top_r_f3d->ne[0] != 1 || top_r_f3d->ne[1] != r || top_r_f3d->ne[2] != st.T || top_r_f3d->ne[3] != 1) {
        return false;
    }
    const float fill_val = ggml_get_op_params_f32(neg_inf, 0);
    if (neg_inf->op != GGML_OP_FILL || neg_inf->view_src != nullptr || neg_inf->src[0] != top_r_f3d ||
            !ggml_cuda_router_epilogue_f32_contig(neg_inf) || !ggml_are_same_shape(neg_inf, top_r_f3d) ||
            !std::isinf(fill_val) || fill_val >= 0.0f) {
        return false;
    }
    st.p += 3;
    if (!ggml_cuda_router_epilogue_push_op(st, GGML_OP_CPY) ||
        !ggml_cuda_router_epilogue_push_op(st, GGML_OP_RESHAPE) ||
        !ggml_cuda_router_epilogue_push_op(st, GGML_OP_FILL)) {
        return false;
    }

    if (!st.has_prior_node) {
        if (!ggml_cuda_router_epilogue_try_prior(st)) {
            return false;
        }
    }
    if (st.biased == nullptr || st.p + 6 >= cg->n_nodes) {
        return false;
    }

    const ggml_tensor * biased_3d = cg->nodes[st.p + 0];
    const ggml_tensor * masked_3d = cg->nodes[st.p + 1];
    const ggml_tensor * masked_2d = cg->nodes[st.p + 2];

    if (biased_3d->op != GGML_OP_RESHAPE || biased_3d->src[0] != st.biased ||
            biased_3d->view_src != st.biased || biased_3d->view_offs != 0 ||
            !ggml_cuda_router_epilogue_f32_contig(biased_3d) ||
            biased_3d->ne[0] != 1 || biased_3d->ne[1] != st.E || biased_3d->ne[2] != st.T || biased_3d->ne[3] != 1) {
        return false;
    }
    if (masked_3d->op != GGML_OP_SET_ROWS ||
            masked_3d->view_src != st.biased || masked_3d->view_offs != 0 ||
            masked_3d->src[0] != neg_inf || masked_3d->src[1] != top_r_c || masked_3d->src[2] != biased_3d ||
            ggml_get_op_params_i32(masked_3d, 1) != 0 ||
            !ggml_cuda_router_epilogue_f32_contig(masked_3d) || !ggml_are_same_shape(masked_3d, biased_3d)) {
        return false;
    }
    if (masked_2d->op != GGML_OP_RESHAPE || masked_2d->src[0] != masked_3d ||
            masked_2d->view_src != st.biased || masked_2d->view_offs != 0 ||
            !ggml_cuda_router_epilogue_f32_contig(masked_2d) ||
            masked_2d->ne[0] != st.E || masked_2d->ne[1] != st.T || masked_2d->ne[2] != 1 || masked_2d->ne[3] != 1) {
        return false;
    }

    ggml_tensor * tail_view = nullptr;
    int64_t tail_k = 0;
    if (!ggml_cuda_router_epilogue_match_argsort_view(cg, st.p + 3, masked_2d, st.E, st.T, tail_view, tail_k)) {
        return false;
    }
    ggml_tensor * tail_c = cg->nodes[st.p + 5];
    ggml_tensor * cat    = cg->nodes[st.p + 6];
    if (tail_c->op != GGML_OP_CONT || tail_c->view_src != nullptr || tail_c->src[0] != tail_view ||
            !ggml_cuda_router_epilogue_i32_contig(tail_c) || !ggml_are_same_shape(tail_c, tail_view)) {
        return false;
    }
    const int64_t k = r + tail_k;
    if (k < 2 || k > GGML_CUDA_ROUTER_EPILOGUE_MAX_USED || k > st.E) {
        return false;
    }
    if (cat->op != GGML_OP_CONCAT || cat->view_src != nullptr ||
            cat->src[0] != top_r_c || cat->src[1] != tail_c ||
            ggml_get_op_params_i32(cat, 0) != 0 ||
            !ggml_cuda_router_epilogue_i32_contig(cat) ||
            cat->ne[0] != k || cat->ne[1] != st.T || cat->ne[2] != 1 || cat->ne[3] != 1) {
        return false;
    }

    st.p += 7;
    out_sel = cat;
    out_k   = k;
    out_r   = (int) r;
    return ggml_cuda_router_epilogue_push_op(st, GGML_OP_RESHAPE) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_SET_ROWS) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_RESHAPE) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_ARGSORT) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_VIEW) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_CONT) &&
           ggml_cuda_router_epilogue_push_op(st, GGML_OP_CONCAT);
}

// Structural matcher for the sigmoid-MoE router epilogue subgraph starting at cgraph->nodes[i].
// Returns matched node count (> 0) on success, or 0 if the subgraph does not match.
static inline int ggml_cuda_match_router_epilogue(
        const ggml_cgraph *               cgraph,
        const int                         i,
        ggml_cuda_router_epilogue_match & m) {
    m = {};
    if (cgraph == nullptr || i < 0 || i + 4 >= cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor * const * nodes = cgraph->nodes;
    const int n_nodes = cgraph->n_nodes;

    const ggml_tensor * probs = nodes[i];
    if (probs == nullptr || probs->op != GGML_OP_UNARY || probs->view_src != nullptr ||
            ggml_get_unary_op(probs) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const ggml_tensor * logits = probs->src[0];
    if (!ggml_cuda_router_epilogue_f32_contig(logits) ||
            !ggml_cuda_router_epilogue_f32_contig(probs) ||
            !ggml_are_same_shape(probs, logits) ||
            logits->ne[2] != 1 || logits->ne[3] != 1) {
        return 0;
    }
    const int64_t E = logits->ne[0];
    const int64_t T = logits->ne[1];
    if (E < 1 || E > GGML_CUDA_ROUTER_EPILOGUE_MAX_EXPERTS ||
            T < 1 || T > GGML_CUDA_ROUTER_EPILOGUE_MAX_ROWS) {
        return 0;
    }

    ggml_cuda_router_epilogue_parse_state st;
    st.cgraph = cgraph;
    st.logits = logits;
    st.probs  = probs;
    st.sel    = probs;
    st.E      = E;
    st.T      = T;
    st.p      = i + 1;
    ggml_cuda_router_epilogue_push_op(st, GGML_OP_UNARY);

    // RESHAPE(probs) -> [1, E, T]
    const ggml_tensor * probs_r = nodes[st.p];
    if (probs_r == nullptr || probs_r->op != GGML_OP_RESHAPE ||
            probs_r->src[0] != probs || probs_r->view_src != probs || probs_r->view_offs != 0 ||
            !ggml_cuda_router_epilogue_f32_contig(probs_r) ||
            probs_r->ne[0] != 1 || probs_r->ne[1] != E || probs_r->ne[2] != T || probs_r->ne[3] != 1) {
        return 0;
    }
    ggml_cuda_router_epilogue_push_op(st, GGML_OP_RESHAPE);
    ++st.p;

    // Optional exp_probs_b ADD (in score space on probs, or logit space on logits).
    if (st.p < n_nodes && nodes[st.p]->op == GGML_OP_ADD &&
            (nodes[st.p]->src[0] == probs || nodes[st.p]->src[0] == logits)) {
        if (!ggml_cuda_router_epilogue_try_bias(st)) {
            return 0;
        }
    }

    // Optional cache_prior MUL+ADD (present here for plain path and dynamic R_low==0 path).
    if (st.p + 1 < n_nodes && nodes[st.p]->op == GGML_OP_MUL && nodes[st.p + 1]->op == GGML_OP_ADD) {
        if (!ggml_cuda_router_epilogue_try_prior(st)) {
            return 0;
        }
    }

    ggml_tensor * ids      = nullptr;
    int           ids_idx  = -1;
    int64_t       K        = 0;
    int           prot_lo  = 0;
    int           prot_hi  = 0;
    const ggml_tensor * prot_sel = nullptr;
    const ggml_tensor * prot_inv = nullptr;

    // Selection branch: plain (ARGSORT -> VIEW), static protect_top, or dynamic protect_top blend.
    const ggml_tensor * plain_src = st.biased ? st.biased : st.sel;
    if (st.p + 2 < n_nodes &&
            nodes[st.p]->op == GGML_OP_ARGSORT &&
            nodes[st.p + 1]->op == GGML_OP_VIEW &&
            nodes[st.p + 2]->op == GGML_OP_GET_ROWS) {
        if (!ggml_cuda_router_epilogue_match_argsort_view(cgraph, st.p, plain_src, E, T, ids, K)) {
            return 0;
        }
        ids_idx = st.p + 1;
        ggml_cuda_router_epilogue_push_op(st, GGML_OP_ARGSORT);
        ggml_cuda_router_epilogue_push_op(st, GGML_OP_VIEW);
        st.p += 2;
    } else {
        ggml_tensor * first_sel = nullptr;
        int64_t first_k = 0;
        int first_r = 0;
        if (!ggml_cuda_router_epilogue_match_protect_branch(st, first_sel, first_k, first_r)) {
            return 0;
        }

        if (st.p < n_nodes && nodes[st.p]->op == GGML_OP_GET_ROWS) {
            // Static protect_top (1 <= first_r < first_k).
            if (first_r < 1 || first_r >= first_k || st.prior_b == nullptr) {
                return 0;
            }
            ids     = first_sel;
            ids_idx = st.p - 1;
            K       = first_k;
            prot_lo = first_r;
            prot_hi = first_r;
        } else {
            // Dynamic protect_top blend:
            //   low_f = CPY(first_sel, F32), low_m = MUL(low_f, prot_inv),
            //   second_sel (protect_high),
            //   high_f = CPY(second_sel, F32), high_m = MUL(high_f, prot_sel),
            //   blend_f = ADD(low_m, high_m), ids = CPY(blend_f, I32)
            if (st.prior_b == nullptr || st.p + 1 >= n_nodes) {
                return 0;
            }
            const ggml_tensor * low_f = nodes[st.p + 0];
            const ggml_tensor * low_m = nodes[st.p + 1];
            if (!ggml_cuda_router_epilogue_is_cast(low_f, first_sel, GGML_TYPE_F32)) {
                return 0;
            }
            if (low_m->op != GGML_OP_MUL || low_m->view_src != nullptr || low_m->src[0] != low_f ||
                    !ggml_cuda_router_epilogue_scalar_f32(low_m->src[1]) ||
                    !ggml_cuda_router_epilogue_f32_contig(low_m) || !ggml_are_same_shape(low_m, low_f)) {
                return 0;
            }
            prot_inv = low_m->src[1];
            ggml_cuda_router_epilogue_push_op(st, GGML_OP_CPY);
            ggml_cuda_router_epilogue_push_op(st, GGML_OP_MUL);
            st.p += 2;

            ggml_tensor * second_sel = nullptr;
            int64_t second_k = 0;
            int second_r = 0;
            if (!ggml_cuda_router_epilogue_match_protect_branch(st, second_sel, second_k, second_r)) {
                return 0;
            }
            if (second_k != first_k || first_r < 0 || second_r <= first_r || second_r >= second_k) {
                return 0;
            }
            if (st.p + 3 >= n_nodes) {
                return 0;
            }
            const ggml_tensor * high_f  = nodes[st.p + 0];
            const ggml_tensor * high_m  = nodes[st.p + 1];
            const ggml_tensor * blend_f = nodes[st.p + 2];
            ggml_tensor *       ids_out = nodes[st.p + 3];
            if (!ggml_cuda_router_epilogue_is_cast(high_f, second_sel, GGML_TYPE_F32)) {
                return 0;
            }
            if (high_m->op != GGML_OP_MUL || high_m->view_src != nullptr || high_m->src[0] != high_f ||
                    !ggml_cuda_router_epilogue_scalar_f32(high_m->src[1]) ||
                    high_m->src[1] == prot_inv ||
                    !ggml_cuda_router_epilogue_f32_contig(high_m) || !ggml_are_same_shape(high_m, high_f)) {
                return 0;
            }
            if (blend_f->op != GGML_OP_ADD || blend_f->view_src != nullptr ||
                    blend_f->src[0] != low_m || blend_f->src[1] != high_m ||
                    !ggml_cuda_router_epilogue_f32_contig(blend_f) || !ggml_are_same_shape(blend_f, low_m)) {
                return 0;
            }
            if (!ggml_cuda_router_epilogue_is_cast(ids_out, blend_f, GGML_TYPE_I32)) {
                return 0;
            }
            prot_sel = high_m->src[1];
            ids      = ids_out;
            ids_idx  = st.p + 3;
            K        = first_k;
            prot_lo  = first_r;
            prot_hi  = second_r;
            ggml_cuda_router_epilogue_push_op(st, GGML_OP_CPY);
            ggml_cuda_router_epilogue_push_op(st, GGML_OP_MUL);
            ggml_cuda_router_epilogue_push_op(st, GGML_OP_ADD);
            ggml_cuda_router_epilogue_push_op(st, GGML_OP_CPY);
            st.p += 4;
        }
    }

    if (st.p >= n_nodes || ids == nullptr || ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0) {
        return 0;
    }

    // Mandatory GET_ROWS(probs_r, ids)
    ggml_tensor * get_rows = nodes[st.p];
    if (get_rows->op != GGML_OP_GET_ROWS || get_rows->view_src != nullptr ||
            get_rows->src[0] != probs_r || get_rows->src[1] != ids ||
            !ggml_cuda_router_epilogue_f32_contig(get_rows) ||
            get_rows->ne[0] != 1 || get_rows->ne[1] != K || get_rows->ne[2] != T || get_rows->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cuda_router_epilogue_push_op(st, GGML_OP_GET_ROWS)) {
        return 0;
    }
    ++st.p;

    const int     base_n_ops  = st.n_ops;
    ggml_tensor * cur_weights = get_rows;
    bool          with_norm   = false;
    bool          norm_eps    = false;
    float         clamp_min   = 0.0f;
    float         clamp_max   = INFINITY;

    // Optional norm: RESHAPE -> SUM_ROWS -> (CLAMP | SCALE(1, eps)) -> DIV -> RESHAPE
    if (st.p + 4 < n_nodes && nodes[st.p]->op == GGML_OP_RESHAPE) {
        const ggml_tensor * r2d = nodes[st.p];
        const ggml_tensor * sum = nodes[st.p + 1];
        const ggml_tensor * den = nodes[st.p + 2];
        const ggml_tensor * div = nodes[st.p + 3];
        ggml_tensor *       r3d = nodes[st.p + 4];
        const bool r2d_ok = r2d->src[0] == cur_weights && r2d->view_src == cur_weights && r2d->view_offs == 0 &&
                            ggml_cuda_router_epilogue_f32_contig(r2d) &&
                            r2d->ne[0] == K && r2d->ne[1] == T && r2d->ne[2] == 1 && r2d->ne[3] == 1;
        const bool sum_ok = sum->op == GGML_OP_SUM_ROWS && sum->view_src == nullptr && sum->src[0] == r2d &&
                            ggml_cuda_router_epilogue_f32_contig(sum) &&
                            sum->ne[0] == 1 && sum->ne[1] == T && sum->ne[2] == 1 && sum->ne[3] == 1;
        const bool den_base = den->view_src == nullptr && den->src[0] == sum &&
                              ggml_cuda_router_epilogue_f32_contig(den) && ggml_are_same_shape(den, sum);
        const bool is_clamp = den_base && den->op == GGML_OP_CLAMP;
        const bool is_eps   = den_base && den->op == GGML_OP_SCALE && ggml_get_op_params_f32(den, 0) == 1.0f;
        const bool div_ok   = div->op == GGML_OP_DIV && div->view_src == nullptr &&
                              div->src[0] == r2d && div->src[1] == den &&
                              ggml_cuda_router_epilogue_f32_contig(div) && ggml_are_same_shape(div, r2d);
        const bool r3d_ok   = r3d->op == GGML_OP_RESHAPE && r3d->src[0] == div &&
                              r3d->view_src == div && r3d->view_offs == 0 &&
                              ggml_cuda_router_epilogue_f32_contig(r3d) &&
                              r3d->ne[0] == 1 && r3d->ne[1] == K && r3d->ne[2] == T && r3d->ne[3] == 1;
        if (r2d_ok && sum_ok && (is_clamp || is_eps) && div_ok && r3d_ok) {
            with_norm = true;
            norm_eps  = is_eps;
            clamp_min = is_eps ? ggml_get_op_params_f32(den, 1) : ggml_get_op_params_f32(den, 0);
            clamp_max = is_eps ? INFINITY : ggml_get_op_params_f32(den, 1);
            if (!ggml_cuda_router_epilogue_push_op(st, GGML_OP_RESHAPE) ||
                !ggml_cuda_router_epilogue_push_op(st, GGML_OP_SUM_ROWS) ||
                !ggml_cuda_router_epilogue_push_op(st, is_eps ? GGML_OP_SCALE : GGML_OP_CLAMP) ||
                !ggml_cuda_router_epilogue_push_op(st, GGML_OP_DIV) ||
                !ggml_cuda_router_epilogue_push_op(st, GGML_OP_RESHAPE)) {
                return 0;
            }
            cur_weights = r3d;
            st.p += 5;
        }
    }

    const int     pre_scale_n_ops = st.n_ops;
    ggml_tensor * pre_scale_w     = cur_weights;
    bool          has_scale       = false;
    float         scale_val       = 1.0f;

    // Optional post-norm SCALE(w_scale, 0.0f)
    if (st.p < n_nodes && nodes[st.p]->op == GGML_OP_SCALE && nodes[st.p]->src[0] == cur_weights &&
            nodes[st.p]->view_src == nullptr &&
            ggml_cuda_router_epilogue_f32_contig(nodes[st.p]) &&
            ggml_are_same_shape(nodes[st.p], cur_weights) &&
            ggml_get_op_params_f32(nodes[st.p], 1) == 0.0f) {
        has_scale = true;
        scale_val = ggml_get_op_params_f32(nodes[st.p], 0);
        if (!ggml_cuda_router_epilogue_push_op(st, GGML_OP_SCALE)) {
            return 0;
        }
        cur_weights = nodes[st.p];
        ++st.p;
    }

    auto try_finalize = [&](int count, ggml_tensor * w_out, bool wn, bool ne, float cmin, float cmax, bool hs, float sv) -> bool {
        const int out_nodes[2] = { ids_idx, i + count - 1 };
        if (!ggml_cuda_router_epilogue_can_fuse_subgraph(cgraph, i, count, st.ops, out_nodes, 2)) {
            return false;
        }
        m.logits           = logits;
        m.bias             = st.bias;
        m.prior_b          = st.prior_b;
        m.prior_scale      = st.prior_s;
        m.prot_sel         = prot_sel;
        m.prot_inv         = prot_inv;
        m.ids              = ids;
        m.weights          = w_out;
        m.out_nodes[0]     = out_nodes[0];
        m.out_nodes[1]     = out_nodes[1];
        m.n_nodes          = count;
        m.protect_top_low  = prot_lo;
        m.protect_top_high = prot_hi;
        m.bias_on_logits   = st.bias_on_logits;
        m.with_norm        = wn;
        m.norm_eps         = ne;
        m.has_scale        = hs;
        m.clamp_min        = cmin;
        m.clamp_max        = cmax;
        m.scale_val        = sv;
        return true;
    };

    if (try_finalize(st.n_ops, cur_weights, with_norm, norm_eps, clamp_min, clamp_max, has_scale, scale_val)) {
        return m.n_nodes;
    }
    if (has_scale && try_finalize(pre_scale_n_ops, pre_scale_w, with_norm, norm_eps, clamp_min, clamp_max, false, 1.0f)) {
        return m.n_nodes;
    }
    if (with_norm && try_finalize(base_n_ops, get_rows, false, false, 0.0f, INFINITY, false, 1.0f)) {
        return m.n_nodes;
    }
    return 0;
}

void ggml_cuda_op_router_epilogue(ggml_backend_cuda_context & ctx, const ggml_cuda_router_epilogue_match & m);
