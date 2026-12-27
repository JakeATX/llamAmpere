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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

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

// [HEADTIERS] host side of the draft vocabulary shortlist over a tiered head: the compact head rows of tokens ids[i],
// read from the tiers through the map. The compact type is the tiers' type when they all share one (rows copied byte
// for byte: the compact rows equal the single head's), else the hottest tier's type when it can be quantized from f32
// (Q8_0 in the T2/T3 recipes: hot rows copied, the colder rows decoded and requantized), else Q8_0.
static inline ggml_type llama_head_tiers_compact_type(const ggml_type * types, int n_tiers) {
    bool same = true;
    for (int t = 1; t < n_tiers; ++t) {
        same = same && types[t] == types[0];
    }
    if (same) {
        return types[0];
    }
    switch (types[0]) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
            return types[0];
        default:
            return GGML_TYPE_Q8_0;
    }
}

// rows_t[t]: row count of tier t; get_row(t, r, out): the raw bytes of row r of tier t (ggml_row_size(types[t], K)).
// map: [n_vocab] token -> row in the tiers laid end to end. Writes n_sel rows of type ct into dst. False on a bad id or
// map entry, or a tier type without a row decoder.
static inline bool llama_head_tiers_gather_rows(const ggml_type * types, const int64_t * rows_t, int n_tiers,
                                                const int32_t * map, int64_t n_vocab, const int32_t * ids, int64_t n_sel,
                                                int64_t K, ggml_type ct, uint8_t * dst,
                                                const std::function<void(int, int64_t, void *)> & get_row) {
    if (ggml_type_is_exl3_nt(ct) || (ct != GGML_TYPE_F32 && ggml_get_type_traits(ct)->to_float == nullptr)) {
        return false; // slab-layout types cannot be gathered row-by-row
    }
    const size_t out_row = ggml_row_size(ct, K);
    std::vector<uint8_t> raw;
    std::vector<float>   f((size_t) K);
    for (int64_t i = 0; i < n_sel; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab) {
            return false;
        }
        int64_t r = map[ids[i]];
        int t = 0;
        while (t < n_tiers && r >= rows_t[t]) {
            r -= rows_t[t++];
        }
        if (r < 0 || t == n_tiers) {
            return false;
        }
        uint8_t * d = dst + (size_t) i * out_row;
        if (types[t] == ct) {
            get_row(t, r, d);
            continue;
        }
        if (ggml_type_is_exl3_nt(types[t]) || ggml_get_type_traits(types[t])->to_float == nullptr) {
            return false;
        }
        raw.resize(ggml_row_size(types[t], K));
        get_row(t, r, raw.data());
        ggml_get_type_traits(types[t])->to_float(raw.data(), f.data(), K);
        if (ct == GGML_TYPE_F32) {
            memcpy(d, f.data(), (size_t) K * sizeof(float));
        } else {
            ggml_quantize_chunk(ct, f.data(), d, 0, 1, K, nullptr);
        }
    }
    return true;
}
