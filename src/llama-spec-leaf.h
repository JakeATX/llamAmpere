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
// Header-only layout arithmetic and conv window builder, unit tested without a model (tests/test-spec-tree-light.cpp).

#include "ggml.h"

#include <cmath>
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

// op_params[0] value on GGML_OP_SSM_CONV: 0 = chain, > 0 = parent + 1
inline int32_t llama_spec_leaf_conv_param(const llama_spec_leaf_layout & lay) {
    return lay.parent() + 1;
}

// Guard parity with the CUDA conv ring (d_conv 4, T <= 8, C % 128 == 0, F32, no dynamic taps).
// Dynamic-tap convs decline because the ring matcher refuses extra CONCAT views.
inline bool llama_spec_leaf_conv_ring_eligible(
        int64_t n_conv, int64_t n_channels, int64_t n_tokens, int64_t n_seqs,
        int32_t leaf_skip, bool has_dynamic,
        ggml_type cur_type, ggml_type hist_type, ggml_type weight_type) {
    return leaf_skip > 0 && !has_dynamic && n_seqs == 1 && n_conv == 4 &&
           n_tokens >= 3 && n_tokens <= 8 && n_channels > 0 && n_channels % 128 == 0 &&
           cur_type == GGML_TYPE_F32 && hist_type == GGML_TYPE_F32 && weight_type == GGML_TYPE_F32 &&
           llama_spec_leaf_layout::valid((int32_t) n_tokens, leaf_skip);
}

// The leaf's conv window as graph nodes, shared by models/inkling2.cpp (convolve_leaf) and the CPU test.
//   cur [n_channels, n_tokens], weight [n_conv, n_channels], dynamic = [n_conv, n_heads, n_tokens] taps or null,
//   history [n_conv - 1, n_channels_all, 1] with this conv's channels at `offset`, res = the chain conv's result.
// Returns res with its last column replaced by the leaf's own value. The window is read from the history and `cur`,
// never from the chain conv's concat (the conv ring does not materialize it).
inline ggml_tensor * llama_spec_leaf_conv(ggml_context * ctx0, ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
                                          ggml_tensor * history, int64_t offset, ggml_tensor * res, int64_t n_conv,
                                          const llama_spec_leaf_layout & lay) {
    const int64_t n_keep     = n_conv - 1;
    const int64_t n_channels = cur->ne[0];
    const int64_t n_tokens   = lay.n_tokens;

    // the window [n_conv, n_channels]: the n_keep inputs before the leaf (history entries, then rows up to the
    // parent) and the leaf itself
    const int64_t n_hist = lay.conv_n_hist((int32_t) n_keep);
    const int64_t row0   = lay.conv_row0((int32_t) n_keep);
    const int64_t n_rows = n_keep - n_hist;
    ggml_tensor * xl = nullptr;
    if (n_hist > 0) {
        xl = ggml_cont(ctx0, ggml_view_3d(ctx0, history, n_hist, n_channels, 1, history->nb[1], history->nb[2],
                offset*history->nb[1] + (n_keep - n_hist)*history->nb[0]));
    }
    if (n_rows > 0) {
        ggml_tensor * rows = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_2d(ctx0, cur, n_channels, n_rows, cur->nb[1], row0*cur->nb[1])));
        xl = xl ? ggml_concat(ctx0, xl, rows, 0) : rows;
    }
    ggml_tensor * cur_leaf = ggml_view_2d(ctx0, cur, n_channels, 1, cur->nb[1], lay.leaf()*cur->nb[1]);
    xl = ggml_concat(ctx0, xl, ggml_cont(ctx0, ggml_transpose(ctx0, cur_leaf)), 0);
    xl = ggml_reshape_2d(ctx0, xl, n_conv, n_channels);

    ggml_tensor * w = weight->type == GGML_TYPE_F32 ? weight : ggml_cast(ctx0, weight, GGML_TYPE_F32);
    ggml_tensor * out = ggml_sum_rows(ctx0, ggml_mul(ctx0, xl, ggml_reshape_2d(ctx0, w, n_conv, n_channels))); // [1, n_channels]
    out = ggml_reshape_2d(ctx0, out, n_channels, 1);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[1];
        ggml_tensor * taps = ggml_view_3d(ctx0, dynamic, n_conv, n_heads, 1, dynamic->nb[1], dynamic->nb[2], lay.leaf()*dynamic->nb[2]);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, taps, 1, n_heads, 1, taps->nb[1], taps->nb[2], lag*taps->nb[0]);
            ggml_tensor * window = ggml_view_2d(ctx0, xl, 1, n_channels, xl->nb[1], (n_conv - 1 - lag)*xl->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, 1);

            out = ggml_add(ctx0, out, ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, 1));
        }
    }

    ggml_tensor * leaf = ggml_scale(ctx0, ggml_add(ctx0, cur_leaf, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_tensor * head = ggml_view_2d(ctx0, res, n_channels, n_tokens - 1, res->nb[1], 0);
    return ggml_concat(ctx0, head, leaf, 1);
}
