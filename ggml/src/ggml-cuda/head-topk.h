#pragma once

// [HEADTOPK] host-only graph matcher (no CUDA types, unit-tested on the CPU by tests/test-head-topk-match.cpp).
//
// Pattern (llama-graph build_sampling with LLAMA_HEADTOPK=1, every output row on a top-k truncation chain):
//
//   L    = MUL_MAT(W_head, h)                         [n_vocab, n_rows]  NOT a graph output
//   R_s  = GET_ROWS(L, rows_s) | VIEW(L) [+ RESHAPE]  per sequence s (its output rows)
//   T_s  = TOP_K(R_s, K_s)                            [K_s, n_rows_s] I32
//   V_s  = GET_ROWS(RESHAPE(R_s), T_s) [+ RESHAPE]    [K_s, n_rows_s] F32 (the kept logits)
//
// The match succeeds only when every consumer of L is part of such a chain, so a fused LM-head + top-k kernel that never
// writes L (only each row's K ids and K logits) leaves every reader of the graph with the same values. Anything else that
// reads L (an argmax, a bias add, a softmax, a copy, L marked as an output) makes the graph not fusable.

#include "ggml.h"

#include <cstdint>
#include <unordered_set>

struct ggml_head_topk_scan {
    const ggml_tensor * head   = nullptr;   // the MUL_MAT producing L
    int                 n_topk = 0;         // TOP_K nodes reading L through the chain
    int                 n_vals = 0;         // value gathers (GET_ROWS of the chain by a TOP_K)
    int64_t             k_max  = 0;
    int64_t             n_vocab = 0;
    int64_t             n_rows  = 0;        // rows of L
    bool                fusable = false;
    const char *        why     = "no top_k";
};

static inline const ggml_tensor * ggml_head_topk_strip(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
        t = t->src[0];
    }
    return t;
}

// one pass over the graph; k_limit = largest K a fused kernel takes
static inline ggml_head_topk_scan ggml_head_topk_scan_graph(const ggml_cgraph * cgraph, int64_t k_limit) {
    ggml_head_topk_scan r;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(cgraph));

    // 1. the one MUL_MAT every TOP_K reads (through views / reshapes / one GET_ROWS)
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), i);
        if (t->op != GGML_OP_TOP_K) {
            continue;
        }
        const ggml_tensor * s = ggml_head_topk_strip(t->src[0]);
        if (s && s->op == GGML_OP_GET_ROWS) {
            s = ggml_head_topk_strip(s->src[0]);
        }
        if (!s || s->op != GGML_OP_MUL_MAT) {
            r.why = "top_k input is not the head matmul";
            return r;
        }
        if (r.head && r.head != s) {
            r.why = "top_k nodes read different matmuls";
            return r;
        }
        r.head = s;
        r.n_topk++;
        r.k_max = t->ne[0] > r.k_max ? t->ne[0] : r.k_max;
    }
    if (!r.head) {
        return r;
    }
    const ggml_tensor * L = r.head;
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
    if (r.k_max > k_limit) {
        r.why = "K above the fused limit";
        return r;
    }

    // 2. every reader of L or of a row view of it must be a view, a row select, a TOP_K or a value gather
    std::unordered_set<const ggml_tensor *> chain{ L };
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), i);
        bool reads = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            reads = reads || (t->src[k] && chain.count(t->src[k]));
        }
        if (!reads || t == L) {
            continue;
        }
        if (t->op == GGML_OP_TOP_K) {
            continue;   // counted above
        }
        if (t->op == GGML_OP_GET_ROWS && t->src[1] && t->src[1]->op == GGML_OP_TOP_K && chain.count(t->src[0])) {
            r.n_vals++;   // the kept logits: the fused kernel writes them directly
            continue;
        }
        if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) && chain.count(t->src[0])) {
            if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
                r.why = "a view of the logits is a graph output";
                return r;
            }
            chain.insert(t);
            continue;
        }
        if (t->op == GGML_OP_GET_ROWS && chain.count(t->src[0]) && !chain.count(t->src[1]) &&
                t->src[1]->type == GGML_TYPE_I32 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            chain.insert(t);   // a sequence's output rows
            continue;
        }
        r.why = ggml_op_name(t->op);   // any other reader (argmax, add, soft_max, cpy, ...) needs the full rows
        return r;
    }
    if (r.n_vals != r.n_topk) {
        r.why = "a top_k without its value gather";
        return r;
    }
    r.fusable = true;
    r.why     = "fusable";
    return r;
}
