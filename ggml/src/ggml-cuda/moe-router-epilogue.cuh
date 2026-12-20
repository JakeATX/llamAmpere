#pragma once

// [ROUTER_EPILOGUE_FUSE] Default ON (GGML_CUDA_ROUTER_EPILOGUE_FUSE=0 or LLAMA_DEFAULTS=legacy disables):
// Single-launch fused sigmoid-MoE router epilogue for T=1..8, n_expert<=512, n_used<=16.
// Fuses SIGMOID -> RESHAPE -> [ADD exp_probs_b (score or logit space)] ->
// [MUL(prior_b, prior_scale) -> ADD cache_prior] -> ARGSORT(DESC) -> VIEW(topk) ->
// GET_ROWS(unbiased sigmoid probs) -> [RESHAPE -> SUM_ROWS -> (CLAMP | SCALE(1,eps)) -> DIV -> RESHAPE] ->
// [SCALE(w_scale, 0)] into one single-block CUDA kernel (1 warp per token row).
// Keeps exact Step 1 biased selection vs Step 2 unbiased sigmoid mixing weights and lower-expert-id tie-breaking.

#include "ggml.h"
#include "ggml-defaults.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

struct ggml_backend_cuda_context;

#define GGML_CUDA_ROUTER_EPILOGUE_MAX_ROWS    8
#define GGML_CUDA_ROUTER_EPILOGUE_MAX_EXPERTS 512
#define GGML_CUDA_ROUTER_EPILOGUE_MAX_USED    16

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
    ggml_tensor *       ids         = nullptr; // VIEW(ARGSORT) [K, T] I32, nb[1] = E * sizeof(int32_t)
    ggml_tensor *       weights     = nullptr; // final weights [1, K, T] F32 contiguous
    int   out_nodes[2]   = { -1, -1 };         // indices of ids and weights in cgraph
    int   n_nodes        = 0;
    bool  bias_on_logits = false;
    bool  with_norm      = false;
    bool  norm_eps       = false;
    bool  has_scale      = false;
    float clamp_min      = 0.0f;
    float clamp_max      = INFINITY;
    float scale_val      = 1.0f;
};

static inline bool ggml_cuda_router_epilogue_f32_contig(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static inline bool ggml_cuda_router_epilogue_vec_e(const ggml_tensor * t, int64_t E) {
    return ggml_cuda_router_epilogue_f32_contig(t) &&
           t->ne[0] == E && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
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

    ggml_op ops[16];
    int     n_ops = 0;
    ops[n_ops++] = GGML_OP_UNARY;

    int p = i + 1;
    // RESHAPE(probs) -> [1, E, T]
    const ggml_tensor * probs_r = nodes[p];
    if (probs_r == nullptr || probs_r->op != GGML_OP_RESHAPE ||
            probs_r->src[0] != probs || probs_r->view_src != probs || probs_r->view_offs != 0 ||
            !ggml_cuda_router_epilogue_f32_contig(probs_r) ||
            probs_r->ne[0] != 1 || probs_r->ne[1] != E || probs_r->ne[2] != T || probs_r->ne[3] != 1) {
        return 0;
    }
    ops[n_ops++] = GGML_OP_RESHAPE;
    ++p;

    const ggml_tensor * selection = probs;
    const ggml_tensor * bias = nullptr;
    bool bias_on_logits = false;

    // Optional exp_probs_b ADD (in score space on probs, or logit space on logits)
    if (p < n_nodes && nodes[p]->op == GGML_OP_ADD &&
            (nodes[p]->src[0] == probs || nodes[p]->src[0] == logits)) {
        const ggml_tensor * b_add = nodes[p];
        const ggml_tensor * b     = b_add->src[1];
        if (b_add->view_src != nullptr || !ggml_cuda_router_epilogue_f32_contig(b_add) ||
                !ggml_are_same_shape(b_add, logits) || !ggml_cuda_router_epilogue_vec_e(b, E)) {
            return 0;
        }
        bias           = b;
        bias_on_logits = (b_add->src[0] == logits);
        selection      = b_add;
        ops[n_ops++]   = GGML_OP_ADD;
        ++p;
    }

    // Optional cache_prior: MUL(prior_b, prior_scale) -> ADD(selection, mul)
    const ggml_tensor * prior_b     = nullptr;
    const ggml_tensor * prior_scale = nullptr;
    if (p + 1 < n_nodes && nodes[p]->op == GGML_OP_MUL && nodes[p + 1]->op == GGML_OP_ADD) {
        const ggml_tensor * pmul = nodes[p];
        const ggml_tensor * padd = nodes[p + 1];
        const ggml_tensor * pb   = pmul->src[0];
        const ggml_tensor * ps   = pmul->src[1];
        if (pmul->view_src != nullptr || padd->view_src != nullptr ||
                !ggml_cuda_router_epilogue_vec_e(pmul, E) ||
                !ggml_cuda_router_epilogue_vec_e(pb, E) ||
                !ggml_cuda_router_epilogue_f32_contig(ps) || ggml_nelements(ps) != 1 ||
                padd->src[0] != selection || padd->src[1] != pmul ||
                !ggml_cuda_router_epilogue_f32_contig(padd) || !ggml_are_same_shape(padd, logits)) {
            return 0;
        }
        prior_b      = pb;
        prior_scale  = ps;
        selection    = padd;
        ops[n_ops++] = GGML_OP_MUL;
        ops[n_ops++] = GGML_OP_ADD;
        p += 2;
    }

    // Mandatory ARGSORT(DESC) -> VIEW(topk) -> GET_ROWS(probs_r, ids)
    if (p + 2 >= n_nodes) {
        return 0;
    }
    const ggml_tensor * argsort  = nodes[p];
    ggml_tensor *       ids      = nodes[p + 1];
    ggml_tensor *       get_rows = nodes[p + 2];
    if (argsort->op != GGML_OP_ARGSORT || argsort->view_src != nullptr ||
            argsort->src[0] != selection ||
            argsort->type != GGML_TYPE_I32 || !ggml_are_same_shape(argsort, logits) ||
            !ggml_is_contiguous(argsort) ||
            ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC) {
        return 0;
    }
    if (ids->op != GGML_OP_VIEW || ids->src[0] != argsort ||
            ids->view_src != argsort || ids->view_offs != 0 ||
            ids->type != GGML_TYPE_I32 ||
            ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] != (size_t) E * sizeof(int32_t)) {
        return 0;
    }
    const int64_t K = ids->ne[0];
    if (K < 1 || K > GGML_CUDA_ROUTER_EPILOGUE_MAX_USED || K > E) {
        return 0;
    }
    if (get_rows->op != GGML_OP_GET_ROWS || get_rows->view_src != nullptr ||
            get_rows->src[0] != probs_r || get_rows->src[1] != ids ||
            !ggml_cuda_router_epilogue_f32_contig(get_rows) ||
            get_rows->ne[0] != 1 || get_rows->ne[1] != K || get_rows->ne[2] != T || get_rows->ne[3] != 1) {
        return 0;
    }
    const int ids_idx = p + 1;
    ops[n_ops++] = GGML_OP_ARGSORT;
    ops[n_ops++] = GGML_OP_VIEW;
    ops[n_ops++] = GGML_OP_GET_ROWS;
    p += 3;

    const int     base_n_ops   = n_ops;
    ggml_tensor * cur_weights  = get_rows;
    bool          with_norm    = false;
    bool          norm_eps     = false;
    float         clamp_min    = 0.0f;
    float         clamp_max    = INFINITY;

    // Optional norm: RESHAPE -> SUM_ROWS -> (CLAMP | SCALE(1, eps)) -> DIV -> RESHAPE
    if (p + 4 < n_nodes && nodes[p]->op == GGML_OP_RESHAPE) {
        const ggml_tensor * r2d = nodes[p];
        const ggml_tensor * sum = nodes[p + 1];
        const ggml_tensor * den = nodes[p + 2];
        const ggml_tensor * div = nodes[p + 3];
        ggml_tensor *       r3d = nodes[p + 4];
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
            ops[n_ops++] = GGML_OP_RESHAPE;
            ops[n_ops++] = GGML_OP_SUM_ROWS;
            ops[n_ops++] = is_eps ? GGML_OP_SCALE : GGML_OP_CLAMP;
            ops[n_ops++] = GGML_OP_DIV;
            ops[n_ops++] = GGML_OP_RESHAPE;
            cur_weights = r3d;
            p += 5;
        }
    }

    const int     pre_scale_n_ops = n_ops;
    ggml_tensor * pre_scale_w     = cur_weights;
    bool          has_scale       = false;
    float         scale_val       = 1.0f;

    // Optional post-norm SCALE(w_scale, 0.0f)
    if (p < n_nodes && nodes[p]->op == GGML_OP_SCALE && nodes[p]->src[0] == cur_weights &&
            nodes[p]->view_src == nullptr &&
            ggml_cuda_router_epilogue_f32_contig(nodes[p]) &&
            ggml_are_same_shape(nodes[p], cur_weights) &&
            ggml_get_op_params_f32(nodes[p], 1) == 0.0f) {
        has_scale    = true;
        scale_val    = ggml_get_op_params_f32(nodes[p], 0);
        ops[n_ops++] = GGML_OP_SCALE;
        cur_weights  = nodes[p];
        ++p;
    }

    auto try_finalize = [&](int count, ggml_tensor * w_out, bool wn, bool ne, float cmin, float cmax, bool hs, float sv) -> bool {
        const int out_nodes[2] = { ids_idx, i + count - 1 };
        if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, out_nodes, 2)) {
            return false;
        }
        m.logits         = logits;
        m.bias           = bias;
        m.prior_b        = prior_b;
        m.prior_scale    = prior_scale;
        m.ids            = ids;
        m.weights        = w_out;
        m.out_nodes[0]   = out_nodes[0];
        m.out_nodes[1]   = out_nodes[1];
        m.n_nodes        = count;
        m.bias_on_logits = bias_on_logits;
        m.with_norm      = wn;
        m.norm_eps       = ne;
        m.has_scale      = hs;
        m.clamp_min      = cmin;
        m.clamp_max      = cmax;
        m.scale_val      = sv;
        return true;
    };

    if (try_finalize(n_ops, cur_weights, with_norm, norm_eps, clamp_min, clamp_max, has_scale, scale_val)) {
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
