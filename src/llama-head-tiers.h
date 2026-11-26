#pragma once

// [HEADTIERS] frequency-tiered output head (LLAMA_HEAD_TIERS=1, default off).
//
// A tiered file has no output.weight. Its head rows (one per real token, the padded rows dropped) are split by token
// frequency into 1-3 tensors output_tier0..2, each in its own existing type (e.g. hot rows Q8_0, cold rows Q4_0), plus
// output_tier_map (I32 [n_vocab]): the row of each token in the tiers laid end to end. The splitter is
// scripts/head_tiers_split.py. No new tensor type: the head is metadata (tensor names, map) + this graph.
//
// Graph: one matmul per tier, the outputs concatenated along the rows, then every token's logit gathered from its row:
//   y  = concat(W_0 h, W_1 h, W_2 h)            [n_cat, n_tok]
//   L  = transpose(get_rows(transpose(y), map)) [n_vocab, n_tok]
// Each logit is the dot product of the token's row with h, so with every tier in the head's own type and rows copied
// byte for byte, L equals the single-head logits bit for bit when the matmul kernel computes rows independently (CPU:
// tests/test-head-tiers.cpp). A file with tiers refuses to load while the flag is off.

#include "ggml.h"

#include <cstdlib>

static inline bool llama_head_tiers_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_HEAD_TIERS");
        return e != nullptr && atoi(e) == 1;
    }();
    return on;
}

// tiers: n_tiers weights [n_embd, rows_t]; map: I32 [n_vocab]; h: f32 [n_embd, n_tok]. Returns f32 [n_vocab, n_tok].
static inline ggml_tensor * llama_head_tiers_logits(ggml_context * ctx, ggml_tensor * const * tiers, int n_tiers,
                                                    ggml_tensor * map, ggml_tensor * h) {
    ggml_tensor * y = nullptr;
    for (int t = 0; t < n_tiers; ++t) {
        ggml_tensor * m = ggml_mul_mat(ctx, tiers[t], h);
        ggml_prec_set_acc(m, GGML_PREC_F32);   // as the single head (inkling2 build_output)
        y = y ? ggml_concat(ctx, y, m, 0) : m;
    }
    ggml_tensor * yt = ggml_cont(ctx, ggml_transpose(ctx, y));   // [n_tok, n_cat]: one row per head row
    ggml_tensor * g  = ggml_get_rows(ctx, yt, map);              // [n_tok, n_vocab]
    return ggml_cont(ctx, ggml_transpose(ctx, g));               // [n_vocab, n_tok]
}

// [HEADTIERS] for a drafter that borrows the target head (DFlash / DSpark): the tiered logits zero-padded to the
// single head's padded row count n_padded, so the drafter graph and the fused DSpark head see the shapes they had.
// Columns [0, n_vocab) equal the single head's; the padded columns are 0 (the single head's padded rows are never read:
// every reader takes the first n_vocab_unpadded columns).
static inline ggml_tensor * llama_head_tiers_logits_padded(ggml_context * ctx, ggml_tensor * const * tiers, int n_tiers,
                                                           ggml_tensor * map, ggml_tensor * h, int64_t n_padded) {
    ggml_tensor * l = llama_head_tiers_logits(ctx, tiers, n_tiers, map, h);
    return n_padded > l->ne[0] ? ggml_pad(ctx, l, (int) (n_padded - l->ne[0]), 0, 0, 0) : l;
}
