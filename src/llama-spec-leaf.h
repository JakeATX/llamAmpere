#pragma once

// TREELITE-b: a tree leaf inside a single-sequence verify ubatch (llama_spec_leaf_set, include/llama.h).
//
// The LAST row of the ubatch is a leaf: a token whose context is the cache plus the ubatch rows [0, parent], while
// the n_skip rows between its parent and itself are another branch that it must not see. The leaf is stored like any
// other row, at the position after the ubatch's other rows, so the caches, the recurrent snapshots and the rollback
// see a plain chain whose last token is always removed again by the caller. Only what the leaf's own row READS is
// changed, and only for a tagged ubatch:
//   - positions: every graph input is filled from a copy of the ubatch in which the leaf sits at parent + 1, so the
//     causal mask, the relative distances, the far / near split and the log-scaled position are the leaf's own;
//   - two kinds of cells are then patched in the leaf's mask row: its own cell (stored after the skipped rows, so
//     the position rule hides it) becomes visible at distance 0, and the skipped rows' cells are hidden;
//   - the short convolutions take the leaf's window from its parent chain (llama_model_inkling2::graph::convolve).
// No other row of the ubatch changes: the rows before the leaf never see it (its stored position is the largest).
//
// Header-only layout arithmetic, unit tested without a model (tests/test-spec-tree-light.cpp).

#include <cstdint>

struct llama_spec_leaf_layout {
    int32_t n_tokens = 0; // rows of the ubatch, the leaf is the last one
    int32_t n_skip   = 0; // rows between the parent and the leaf (the branch the leaf does not belong to), >= 1

    static bool valid(int32_t n_tokens, int32_t n_skip) {
        return n_skip >= 1 && n_tokens - 2 - n_skip >= 0;
    }

    int32_t leaf()   const { return n_tokens - 1; }
    int32_t parent() const { return n_tokens - 2 - n_skip; }

    // a row the leaf must not see
    bool skipped(int32_t row) const { return row > parent() && row < leaf(); }

    // The conv input the leaf reads `back` steps before itself (1 = its parent), as an index into the time axis
    // [n_keep history entries | n_tokens rows]. Never negative: the parent is a row of the ubatch.
    int32_t conv_src(int32_t n_keep, int32_t back) const { return n_keep + parent() + 1 - back; }

    // of the n_keep entries before the leaf: how many come from the history, and the first row of the rest
    int32_t conv_n_hist(int32_t n_keep) const { return n_keep > parent() + 1 ? n_keep - (parent() + 1) : 0; }
    int32_t conv_row0(int32_t n_keep)   const { return parent() + 1 - (n_keep - conv_n_hist(n_keep)); }
};
