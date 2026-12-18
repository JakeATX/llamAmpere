#pragma once
// [M5-RES] Graph helper for the fused Mistral 5 Nano three-stream residual (GGML_OP_M5_RES). Header-only, ggml calls only, so
// the NemoChonk graph (lane M5-PORT) can use it without a dependency on llm_graph_context.
//
// Off by default: llama_m5_res_fused_enabled() is true only when LLAMA_M5_RES_FUSED is set to a non-zero value (unset or 0 =
// the plain-op graph exactly as written from the reference, refs/pr/35028 src/models/nemochonk.cpp lines 212-256). The
// ENGAGED line is printed by the CUDA backend after its first accepted launch ("[M5-RES] ENGAGED fused residual ...").
//
// Usage in build_trunk (fused branch):
//   llama_m5_res_fused res(ctx0, x /* [n_embd, n_tokens] f32 */, hparams.f_norm_rms_eps);
//   // first step: read only. Block 0's attention read, plus its shortcut read when block 0 has a MoE FFN
//   res.read({l0.hc_attn_read, l0.attn_norm}, l0.hc_moe_read ? &sc0 : nullptr, &xa, &xs);
//   for each block il:   cur = xa, shortcut = xs                                     (xs only for MoE blocks)
//       u = attention(cur)
//       if block has an FFN:
//           res.write_read(l.hc_attn_mix, l.hc_attn_write, u, {l.hc_ffn_read, l.ffn_norm}, nullptr, &xf, nullptr);
//           f = moe(xf, shortcut) or dense_ffn(xf)
//           res.write_read(l.hc_ffn_mix, l.hc_ffn_write, f, <next block's attention read>, <next shortcut read or nullptr>, &xa, &xs)
//       else:
//           res.write_read(l.hc_attn_mix, l.hc_attn_write, u, <next block's attention read>, <next shortcut read or nullptr>, &xa, &xs)
//   The last write reads {model.hc_head_read, model.output_norm} (x0 = the head input, the plain graph's final read()).
// Needs F32 stream weights, norms and mix (the GGUF stores them F32; any other type must take the plain graph).

#include "ggml.h"

#include <cstdlib>

static inline bool llama_m5_res_fused_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_M5_RES_FUSED");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

// A read of a multi-token batch is a view into the op result (row stride = (3 + n_read) * n_embd floats). Consumers that reshape it
// or copy it row after row (NextN hidden states, device extraction) need contiguous rows: one copy, only when the view is strided.
static inline ggml_tensor * llama_m5_res_rows(ggml_context * ctx, ggml_tensor * t) {
    return t == nullptr || ggml_is_contiguous(t) ? t : ggml_cont(ctx, t);
}

struct llama_m5_read {
    ggml_tensor * weights; // [3] f32: sigmoid(read_logit)
    ggml_tensor * norm;    // [n_embd] f32
};

// true if every tensor the fused op needs is present, F32 and of the documented shape (callers fall back to the plain graph otherwise):
// mix ne {3,3}, write scale ne {3} (a [1,3] view is not accepted: pass the stored 1-D tensor), read weights ne {3}, norm ne {n_embd},
// n_embd <= GGML_M5_RES_MAX_EMBD
static inline bool llama_m5_res_tensors_ok(const ggml_tensor * mix, const ggml_tensor * wscale, const llama_m5_read & r, int64_t n_embd) {
    auto shape = [](const ggml_tensor * t, int64_t n0, int64_t n1) {
        return t != nullptr && t->type == GGML_TYPE_F32 && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 &&
               ggml_is_contiguous(t);
    };
    const bool wr = mix == nullptr || (shape(mix, 3, 3) && shape(wscale, 3, 1));
    return n_embd >= 1 && n_embd <= GGML_M5_RES_MAX_EMBD && wr && shape(r.weights, 3, 1) && shape(r.norm, n_embd, 1);
}

struct llama_m5_res_fused {
    ggml_context * ctx;
    float          eps;
    ggml_tensor *  streams; // [n_embd, 3, n_tokens]

    // x: the token embeddings [n_embd, n_tokens]; every stream starts as a copy of it (wide_embedding = false)
    llama_m5_res_fused(ggml_context * ctx, ggml_tensor * x, float eps) : ctx(ctx), eps(eps) {
        streams = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, x->ne[0], 1, x->ne[1]), x->ne[0], 3, x->ne[1], 1);
    }

    // read only (the model's first read); out[0] = read a, out[1] = read b if b != nullptr
    void read(const llama_m5_read & a, const llama_m5_read * b, ggml_tensor ** x0, ggml_tensor ** x1) {
        ggml_tensor * r = ggml_m5_res(ctx, streams, nullptr, nullptr, nullptr, a.weights, a.norm,
                b ? b->weights : nullptr, b ? b->norm : nullptr, eps);
        *x0 = ggml_m5_res_read(ctx, r, 0);
        if (x1) { *x1 = b ? ggml_m5_res_read(ctx, r, 1) : nullptr; }
    }

    // the write of one sublayer (update [n_embd, n_tokens]) and the read(s) of the next one, in one op
    void write_read(ggml_tensor * mix, ggml_tensor * wscale, ggml_tensor * update,
                    const llama_m5_read & a, const llama_m5_read * b, ggml_tensor ** x0, ggml_tensor ** x1) {
        ggml_tensor * r = ggml_m5_res(ctx, streams, update, mix, wscale, a.weights, a.norm,
                b ? b->weights : nullptr, b ? b->norm : nullptr, eps);
        streams = ggml_m5_res_streams(ctx, r);
        *x0 = ggml_m5_res_read(ctx, r, 0);
        if (x1) { *x1 = b ? ggml_m5_res_read(ctx, r, 1) : nullptr; }
    }
};
