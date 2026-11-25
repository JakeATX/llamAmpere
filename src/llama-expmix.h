#pragma once

// fork (EXPMIX): the experts of a MoE layer stored as two banks, hot and cold, each an ordinary expert tensor of its
// own (existing) type, plus the expert remap: a map per bank, F32 [n_expert], the expert's slot in that bank or -1
// (blk.N.ffn_exps_hot_map, blk.N.ffn_exps_cold_slot).
// Every expert is in exactly one bank. The layer runs one MUL_MAT_ID chain per bank on all n_expert_used routes (the
// routes of the other bank get distinct unused filler slots), then takes each route's output from its own bank:
// e = e_hot*mask + e_cold*(1 - mask), mask = 1 for hot routes. With finite filler outputs that select is exact, so
// a split whose banks hold the same bytes as the one-bank tensor gives the same bits.
// LLAMA_INK_EXPMIX=1 runs a split file (default off: a split file refuses to load without it).
// LLAMA_INK_EXPMIX_SELFTEST=N (identity gate, no file change): the banks are views of the one-bank tensors,
// hot = experts [0, N), cold = [N, n_expert), and the slots come from arithmetic instead of maps.

#include "ggml.h"

#include <cstdlib>

struct llama_expmix_bank {
    ggml_tensor * gate_up[2]   = {}; // [n_embd, 2*n_ff, n_bank] (0 = hot, 1 = cold)
    ggml_tensor * down[2]      = {}; // [n_ff, n_embd, n_bank]
    ggml_tensor * gate_up_s[2] = {}; // optional per-expert scales [n_bank]
    ggml_tensor * down_s[2]    = {};
    ggml_tensor * map[2]       = {}; // F32 [n_expert]: slot in the bank or -1 (null with n_self)
    int64_t       n_self       = 0;  // > 0: selftest views, hot = experts [0, n_self)

    bool on() const { return gate_up[0] != nullptr; }
};

inline bool llama_expmix_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_INK_EXPMIX"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

inline int64_t llama_expmix_selftest() {
    static const int64_t n = [] { const char * e = getenv("LLAMA_INK_EXPMIX_SELFTEST"); return e ? (int64_t) atoll(e) : 0; }();
    return n;
}

// experts [first, first + n) of an expert tensor (dim 2) or of a per-expert vector (dim 0)
inline ggml_tensor * llama_expmix_range(ggml_context * ctx, ggml_tensor * t, int64_t first, int64_t n) {
    if (t == nullptr) {
        return nullptr;
    }
    if (ggml_n_dims(t) <= 1) {
        return ggml_view_1d(ctx, t, n, (size_t) first*t->nb[0]);
    }
    return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], (size_t) first*t->nb[2]);
}

// the selftest bank of one-bank tensors: hot = [0, n_hot), cold = the rest
inline llama_expmix_bank llama_expmix_self_bank(ggml_context * ctx, ggml_tensor * gate_up, ggml_tensor * down,
        ggml_tensor * gate_up_s, ggml_tensor * down_s, int64_t n_hot) {
    llama_expmix_bank b;
    const int64_t n_expert = down->ne[2];
    GGML_ASSERT(n_hot > 0 && n_hot < n_expert);
    const int64_t first[2] = { 0, n_hot };
    const int64_t count[2] = { n_hot, n_expert - n_hot };
    for (int s = 0; s < 2; ++s) {
        b.gate_up[s]   = llama_expmix_range(ctx, gate_up,   first[s], count[s]);
        b.down[s]      = llama_expmix_range(ctx, down,      first[s], count[s]);
        b.gate_up_s[s] = llama_expmix_range(ctx, gate_up_s, first[s], count[s]);
        b.down_s[s]    = llama_expmix_range(ctx, down_s,    first[s], count[s]);
    }
    b.n_self = n_hot;
    return b;
}

// the bank slots of the routed experts sel [n_used, n_tokens] (I32), F32 [1, n_used, n_tokens] each, -1 = other bank
inline void llama_expmix_slots(ggml_context * ctx, const llama_expmix_bank & b, ggml_tensor * sel, int64_t n_expert,
        ggml_tensor ** hot, ggml_tensor ** cold) {
    const int64_t n_used = sel->ne[0], n_tokens = sel->ne[1];
    ggml_tensor * flat = ggml_reshape_2d(ctx, ggml_is_contiguous(sel) ? sel : ggml_cont(ctx, sel), n_used*n_tokens, 1);
    if (b.n_self > 0) {
        ggml_tensor * e = ggml_reshape_3d(ctx, ggml_cast(ctx, flat, GGML_TYPE_F32), 1, n_used, n_tokens);
        ggml_tensor * m = ggml_step(ctx, ggml_scale_bias(ctx, e, -1.0f, (float) b.n_self - 0.5f));            // 1 = hot
        ggml_tensor * mc = ggml_scale_bias(ctx, m, -1.0f, 1.0f);                                                 // 1 = cold
        *hot  = ggml_add(ctx, ggml_mul(ctx, e, m), ggml_scale_bias(ctx, m, 1.0f, -1.0f));                       // e or -1
        *cold = ggml_sub(ctx, ggml_mul(ctx, ggml_scale_bias(ctx, e, 1.0f, -(float) b.n_self), mc), m);         // e - n or -1
        return;
    }
    for (int s = 0; s < 2; ++s) {
        ggml_tensor * r = ggml_get_rows(ctx, ggml_reshape_2d(ctx, b.map[s], 1, n_expert), flat);
        (s == 0 ? *hot : *cold) = ggml_reshape_3d(ctx, r, 1, n_used, n_tokens);
    }
}

// the MUL_MAT_ID ids of one bank of n_bank experts, [n_used, n_tokens] I32: the route's slot where mask is 1, else a
// distinct slot the token does not use there (the n_used least used bank slots; needs n_bank >= 2*n_used)
inline ggml_tensor * llama_expmix_bank_ids(ggml_context * ctx, ggml_tensor * slot, ggml_tensor * mask, int64_t n_bank) {
    const int64_t n_used = slot->ne[1], n_tokens = slot->ne[2];
    GGML_ASSERT(n_bank >= 2*n_used);
    ggml_tensor * pos    = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, ggml_arange(ctx, 0.0f, (float) n_bank, 1.0f), n_bank, 1, 1),
            n_bank, n_used, n_tokens, 1);
    ggml_tensor * onehot = ggml_step(ctx, ggml_scale_bias(ctx, ggml_abs(ctx, ggml_sub(ctx, pos, slot)), -1.0f, 0.5f)); // [n_bank, n_used, n_tokens]
    ggml_tensor * used   = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, onehot, 1, 0, 2, 3)));               // [1, n_bank, n_tokens]
    ggml_tensor * filler = ggml_argsort_top_k(ctx, ggml_scale(ctx, ggml_reshape_2d(ctx, used, n_bank, n_tokens), -1.0f), n_used);
    ggml_tensor * fill_f = ggml_reshape_3d(ctx, ggml_cast(ctx, ggml_cont(ctx, filler), GGML_TYPE_F32), 1, n_used, n_tokens);
    ggml_tensor * ids_f  = ggml_add(ctx, ggml_mul(ctx, slot, mask), ggml_sub(ctx, fill_f, ggml_mul(ctx, fill_f, mask)));
    return ggml_cast(ctx, ggml_reshape_2d(ctx, ids_f, n_used, n_tokens), GGML_TYPE_I32);
}

// the hot mask of the hot slots, F32 [1, n_used, n_tokens]: 1 = hot route
inline ggml_tensor * llama_expmix_hot_mask(ggml_context * ctx, ggml_tensor * hot_slot) {
    return ggml_step(ctx, ggml_scale_bias(ctx, hot_slot, 1.0f, 0.5f));
}

// each route's output from its own bank: e_hot*mask + e_cold*(1 - mask), [m, n_used, n_tokens]
inline ggml_tensor * llama_expmix_merge(ggml_context * ctx, ggml_tensor * e_hot, ggml_tensor * e_cold, ggml_tensor * mask) {
    return ggml_add(ctx, ggml_mul(ctx, e_hot, mask), ggml_mul(ctx, e_cold, ggml_scale_bias(ctx, mask, -1.0f, 1.0f)));
}
