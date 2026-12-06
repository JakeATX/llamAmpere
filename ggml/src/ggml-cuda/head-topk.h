#pragma once

// [HEADTOPK] host-only graph matcher (no CUDA types, unit-tested on the CPU by tests/test-head-topk-match.cpp).
//
// Pattern (llama-graph build_sampling with LLAMA_HEADTOPK=1, every output row on a top-k truncation chain):
//
//   P    = MUL_MAT(W_head, h)                         [n_head_rows, n_rows]
//   L    = P [-> SCALE(1/c) -> TANH -> SCALE(c)] [-> CONT(VIEW cols 0..n_vocab)]   [n_vocab, n_rows]  NOT a graph output
//          (the head tail: final-logit softcap and the padded-vocabulary trim, each node read only by the next)
//   R_s  = GET_ROWS(L, rows_s) | VIEW(L) [+ RESHAPE]  per sequence s (its output rows)
//   T_s  = TOP_K(R_s, K_s)                            [K_s, n_rows_s] I32
//   V_s  = GET_ROWS(RESHAPE(R_s), T_s) [+ RESHAPE]    [K_s, n_rows_s] F32 (the kept logits)
//
// The match succeeds only when every consumer of L is part of such a chain, so a fused LM-head + top-k kernel that never
// writes L (only each row's K ids and K logits) leaves every reader of the graph with the same values. Anything else that
// reads L (an argmax, a bias add, a softmax, a copy, L marked as an output) makes the graph not fusable.

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_set>

struct ggml_head_topk_scan {
    const ggml_tensor * head   = nullptr;   // the MUL_MAT P
    const ggml_tensor * logits = nullptr;   // L (the tensor the top-k chains read)
    float               softcap = 0.0f;     // c of the tail, 0 = none
    int64_t             n_cols  = 0;        // columns of L (<= rows of the head weight)
    int                 n_topk = 0;         // TOP_K nodes reading L through the chain
    int                 n_vals = 0;         // value gathers (GET_ROWS of the chain by a TOP_K)
    int64_t             k_max  = 0;
    int64_t             n_vocab = 0;
    int64_t             n_rows  = 0;        // rows of L
    bool                fusable = false;
    const char *        why     = "no top_k";
};

static inline float ggml_head_topk_param_f32(const ggml_tensor * t, int i) {
    float v;
    std::memcpy(&v, (const char *) t->op_params + i * sizeof(float), sizeof(float));
    return v;
}

static inline const ggml_tensor * ggml_head_topk_strip(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
        t = t->src[0];
    }
    return t;
}

// k_limit = largest K a fused kernel takes; min_cols = narrowest row taken as a vocabulary (default 8,192)
// Scope: only the nodes of this graph are seen. A reader of L in another backend split is invisible here, so the fused
// wiring must also check that L is not an input of another split (ggml_backend_sched) before it skips writing L.
static inline ggml_head_topk_scan ggml_head_topk_scan_graph(const ggml_cgraph * cgraph, int64_t k_limit, int64_t min_cols = 8192) {
    ggml_head_topk_scan r;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(cgraph));

    // 1. L = the tensor the LAST TOP_K of the graph reads (through views / reshapes / one GET_ROWS): the sampler chains come
    //    after the head; earlier TOP_K nodes (MoE routing, sparse-attention block picks) read other tensors and are ignored
    auto topk_src = [](const ggml_tensor * t) {
        const ggml_tensor * s = ggml_head_topk_strip(t->src[0]);
        return s && s->op == GGML_OP_GET_ROWS ? ggml_head_topk_strip(s->src[0]) : s;
    };
    // Guards against picking a router / drafter top-k: L must be head-sized (>= min_cols columns: router, expert and block-pick
    // rows are far narrower), every head-sized TOP_K source must be the same L, and no TOP_K after the first one on L may read
    // another tensor (a drafter or MTP block in the same graph after the head).
    const ggml_tensor * L = nullptr;
    int first_on_l = -1;
    for (int i = n - 1; i >= 0; --i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), i);
        if (t->op != GGML_OP_TOP_K) {
            continue;
        }
        const ggml_tensor * s = topk_src(t);
        if (!s || s->ne[0] < min_cols) {
            continue;
        }
        if (L && s != L) {
            r.why = "several head-sized top_k sources";
            return r;
        }
        L = s;
        first_on_l = i;
    }
    std::unordered_set<const ggml_tensor *> topks; // the TOP_K nodes on L (their value gathers are paired below)
    for (int i = 0; L && i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), i);
        if (t->op != GGML_OP_TOP_K) {
            continue;
        }
        if (topk_src(t) == L) {
            topks.insert(t);
            r.n_topk++;
            r.k_max = t->ne[0] > r.k_max ? t->ne[0] : r.k_max;
        } else if (i > first_on_l) {
            r.why = "a top_k after the head reads another tensor";
            return r;
        }
    }
    if (!L) {
        return r;
    }
    r.logits  = L;
    r.n_cols  = L->ne[0];
    r.n_vocab = L->ne[0];
    r.n_rows  = L->ne[1];
    if (L->flags & GGML_TENSOR_FLAG_OUTPUT) {
        r.why = "logits are a graph output";
        return r;
    }
    if (L->type != GGML_TYPE_F32 || L->ne[2] != 1 || L->ne[3] != 1) {
        r.why = "logits are not a 2-D f32 matrix";
        return r;
    }

    // walk the head tail down to the matmul: trim (CONT of a column VIEW at offset 0), softcap (SCALE c, TANH, SCALE 1/c)
    std::vector<const ggml_tensor *> tail;   // L and every node between it and P (each must have one reader)
    const ggml_tensor * p = L;
    if (p->op == GGML_OP_CONT && p->src[0]->op == GGML_OP_VIEW && p->src[0]->view_offs == 0 && p->src[0]->ne[1] == p->ne[1]) {
        tail.push_back(p);
        p = p->src[0];
        tail.push_back(p);
        p = p->src[0];
    }
    if (p->op == GGML_OP_SCALE && p->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(p->src[0]) == GGML_UNARY_OP_TANH &&
            p->src[0]->src[0]->op == GGML_OP_SCALE) {
        const ggml_tensor * th = p->src[0];
        const ggml_tensor * s1 = th->src[0];
        const float c = ggml_head_topk_param_f32(p, 0), inv = ggml_head_topk_param_f32(s1, 0);
        if (!(c > 0.0f) || ggml_head_topk_param_f32(p, 1) != 0.0f || ggml_head_topk_param_f32(s1, 1) != 0.0f ||
                std::fabs(c * inv - 1.0f) > 1e-5f) {
            r.why = "head tail scale is not a softcap";
            return r;
        }
        r.softcap = c;
        tail.push_back(p);
        tail.push_back(th);
        tail.push_back(s1);
        p = s1->src[0];
    }
    if (p->op != GGML_OP_MUL_MAT || p->ne[1] != L->ne[1] || p->ne[0] < L->ne[0]) {
        r.why = "top_k input is not the head matmul";
        return r;
    }
    r.head = p;
    tail.push_back(p);
    for (const ggml_tensor * t : tail) {
        if (t != L && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            r.why = "a head tail tensor is a graph output";
            return r;
        }
    }
    if (r.k_max > k_limit) {
        r.why = "K above the fused limit";
        return r;
    }
    // every tail node below L has exactly one reader (the next node up the tail)
    for (size_t j = 1; j < tail.size(); ++j) {
        int readers = 0;
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), i);
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                readers += t->src[k] == tail[j];
            }
        }
        if (readers != 1) {
            r.why = "a head tail tensor has another reader";
            return r;
        }
    }

    // 2. every reader of L or of a row view of it must be a view, a row select, a TOP_K or a value gather
    std::unordered_set<const ggml_tensor *> chain{ L };
    std::unordered_set<const ggml_tensor *> vals_seen;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), i);
        bool reads = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            reads = reads || (t->src[k] && chain.count(t->src[k]));
        }
        if (!reads || t == L) {
            continue;
        }
        if (t->op == GGML_OP_TOP_K && topks.count(t) && t->src[0]->ne[0] == L->ne[0]) {
            continue;   // counted above
        }
        if (t->op == GGML_OP_GET_ROWS && t->src[1] && topks.count(t->src[1]) && chain.count(t->src[0]) &&
                t->src[0]->ne[0] == 1 && t->src[0]->ne[1] == L->ne[0] && t->src[0]->ne[2] == t->src[1]->ne[1]) {
            r.n_vals++;   // the kept logits: the fused kernel writes them directly
            vals_seen.insert(t->src[1]);
            continue;
        }
        if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) && chain.count(t->src[0])) {
            if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
                r.why = "a view of the logits is a graph output";
                return r;
            }
            if (t->op == GGML_OP_VIEW &&
                    (t->ne[0] != L->ne[0] || L->nb[1] == 0 || (t->view_offs % L->nb[1]) != 0 ||
                     (t->ne[1] > 1 && t->nb[1] != L->nb[1]))) {
                r.why = "a view slices the vocab axis";
                return r;
            }
            chain.insert(t);
            continue;
        }
        if (t->op == GGML_OP_GET_ROWS && t->src[1] && chain.count(t->src[0]) && !chain.count(t->src[1]) &&
                t->src[0]->ne[0] == L->ne[0] && t->src[1]->type == GGML_TYPE_I32 &&
                !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            chain.insert(t);   // a sequence's output rows
            continue;
        }
        r.why = ggml_op_name(t->op);   // any other reader (argmax, add, soft_max, cpy, ...) needs the full rows
        return r;
    }
    if ((int) vals_seen.size() != r.n_topk || r.n_vals != r.n_topk) {
        r.why = "a top_k without its value gather";
        return r;
    }
    r.fusable = true;
    r.why     = "fusable";
    return r;
}
