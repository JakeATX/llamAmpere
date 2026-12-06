#pragma once

// fork (LOOPSCALE): optional per-loop-pass expert output row scales of a looped layer (inkling2_loop core layers).
// A scale tensor is [m, n_expert, n_passes], F32 or F16, m = the output rows of one expert of its weight
// (2*n_ff_exp for ffn_gate_up_exps, n_embd for ffn_down_exps). Visit pass p of the layer multiplies the
// [m, n_expert_used, n_tokens] product of the selected experts by row ids[j, t] of plane p, before the
// activation (gate_up) or the router weights (down). LLAMA_INKLING2_PASS_SCALE=1 loads and applies them (default off:
// tensors in a file are skipped); absent tensors = the graph of today, node for node.

#include "ggml.h"

#include <cstdlib>

inline bool llama_pass_scale_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_INKLING2_PASS_SCALE"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// plane `pass` of a [m, n_expert, n_passes] scale tensor, [m, n_expert]
inline ggml_tensor * llama_pass_scale_plane(ggml_context * ctx, ggml_tensor * scale, int pass) {
    if (scale == nullptr) {
        return nullptr;
    }
    GGML_ASSERT(pass >= 0 && pass < scale->ne[2] && scale->ne[3] == 1);
    return ggml_view_2d(ctx, scale, scale->ne[0], scale->ne[1], scale->nb[1], (size_t) pass*scale->nb[2]);
}

// x [m, n_used, n_tokens] times plane [m, n_expert] gathered by ids [n_used, n_tokens] (I32); x itself when plane is null
inline ggml_tensor * llama_pass_scale_apply(ggml_context * ctx, ggml_tensor * x, ggml_tensor * plane, ggml_tensor * ids) {
    if (plane == nullptr) {
        return x;
    }
    GGML_ASSERT(plane->ne[0] == x->ne[0] && ids->ne[0] == x->ne[1] && ids->ne[1] == x->ne[2] && ids->type == GGML_TYPE_I32);
    ggml_tensor * flat = ggml_reshape_1d(ctx, ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids), ids->ne[0]*ids->ne[1]);
    ggml_tensor * rows = ggml_get_rows(ctx, plane, flat);                                  // [m, n_used*n_tokens] F32
    return ggml_mul(ctx, x, ggml_reshape_3d(ctx, rows, x->ne[0], x->ne[1], x->ne[2]));
}
