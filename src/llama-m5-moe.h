#pragma once

// [M5-MOE] Graph-side switch and builder for the Mistral 5 Nano routed experts (GGML_OP_M5_MOE, ggml-cuda/m5-moe.cu).
//
// Header only, ggml only: lane M5-PORT calls it from nemochonk.cpp where build_moe now calls build_moe_ffn. OFF by default:
//   LLAMA_M5_MOE_FUSED=1   master switch; 0 / unset = the plain graph, op for op (the caller keeps its build_moe_ffn path)
//   LLAMA_M5_MOE_NVFP4=1   let the fused decode kernel take NVFP4 groups (own switch: other activation rounding than the
//                          fork's NVFP4 kernels); default NVFP4 groups use mul_mat_id + ACT + REDUCE
//   LLAMA_M5_MOE_SPLIT=1   run the fused decode kernel as two launches (debug, same arithmetic)
// The "ENGAGED" line is printed by the CUDA op itself the first time it runs (m5-moe.cu), so it only appears when the
// fused path really executed.
//
// What the caller keeps: the router (logits, sigmoid, biased top-k, weight normalisation and the 3.16 scale = the
// `weights` input here), latent_down (x), latent_up and the shared expert, the residual. What this builds, from latent x
// [768, T], the per-group expert tensors and the routing weights:
//     out [768, T] = rms_norm(sum_r w[r, t] * y_r) * norm_w          (norm_w == nullptr: no norm, for a partial pass)
// A pass the caller adds to this output (CPU cache-miss share, peer card) needs norm_w == nullptr here and its own
// norm after the sum: the norm is not linear.
//
// Per group (hot / cold bucket, or the cache bank + slots), either
//   - `ids` = bucket-local expert ids or cache slots, -1 for a route another group owns, `map` = nullptr; or
//   - `ids` = the router's LOGICAL ids (the same tensor for both groups) and `map` = the F32 [n_expert + 1] bucket map of
//     llama-moe-bucket.h (logical id -> slot, -1 for the other bucket, sentinel last). The fused node resolves it in the
//     kernel (no remap nodes: about 9 elementwise nodes per bucket in the graph otherwise); a group that takes the plain
//     path gets llama_moe_bucket_remap_ids here.
// `up` [768, 4096, E], `down` [4096, 768, E] in any format the plain mul_mat_id supports on the card, `rs` optional F32
// [R, T, 2] per-route scales (up then down) gathered by the caller from per-expert scale tensors (ggml_get_rows on the
// LOGICAL ids).
//
// Dispatch: groups the fused decode kernel takes (MXFP4 weights, T <= 8, device buffers, shapes in m5-moe.cu) share ONE
// ggml_m5_moe_experts node; every other group (AIF25_V3, the 2-bit AI+ types, NVFP4 by default, any prefill batch) runs
// as mul_mat_id -> ggml_m5_moe_act -> mul_mat_id, the proven grouped kernels of its format. ggml_m5_moe_reduce adds the
// route outputs of all groups, applies the weights and the norm in one node.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdlib>
#include <vector>

#include "llama-moe-bucket.h"

static inline bool llama_m5_moe_env_on(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' && atoi(e) != 0;
}

static inline bool llama_m5_moe_fused_enabled() {
    static const bool on = llama_m5_moe_env_on("LLAMA_M5_MOE_FUSED");
    return on;
}

struct llama_m5_moe_group {
    ggml_tensor * ids  = nullptr; // I32 [R, T]
    ggml_tensor * map  = nullptr; // optional F32 [n_expert + 1]
    ggml_tensor * up   = nullptr; // [K1, F, E]
    ggml_tensor * down = nullptr; // [F, K1, E]
    ggml_tensor * rs   = nullptr; // F32 [R, T, 2] or nullptr
};

// same conditions as ggml_cuda_m5_moe_supported for one group (the backend stays the final judge for the node, so this is
// conservative: a group this refuses is built from plain ops, never left to the scheduler)
static inline bool llama_m5_moe_group_fusable(const llama_m5_moe_group & g, int64_t n_tokens) {
    static const bool nvfp4 = llama_m5_moe_env_on("LLAMA_M5_MOE_NVFP4");
    auto type_ok = [&](ggml_type t) { return t == GGML_TYPE_MXFP4 || (nvfp4 && t == GGML_TYPE_NVFP4); };
    auto on_device = [](const ggml_tensor * w) { return w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer); };
    if (g.ids == nullptr || g.up == nullptr || g.down == nullptr || n_tokens > 8) {
        return false;
    }
    const int64_t K1 = g.up->ne[0];
    const int64_t F  = g.up->ne[1];
    return type_ok(g.up->type) && type_ok(g.down->type) && on_device(g.up) && on_device(g.down) &&
           K1 % 64 == 0 && K1 <= 1536 && F % 64 == 0 && F <= 4096;
}

// x: F32 [K1, T] contiguous. weights: F32 with R * T elements, contiguous (the [1, R, T] tensor of build_moe_ffn).
// Returns F32 [K1, T], or nullptr when the switch is off (the caller then builds the plain path).
static inline ggml_tensor * llama_m5_moe_build(
        ggml_context * ctx, ggml_tensor * x, const llama_m5_moe_group * groups, int n_groups,
        ggml_tensor * weights, ggml_tensor * norm_w, float eps, float limit) {
    if (!llama_m5_moe_fused_enabled() || n_groups < 1 || n_groups > 2) {
        return nullptr;
    }
    const int64_t K1 = x->ne[0];
    const int64_t T  = x->ne[1];
    const int64_t R  = groups[0].ids->ne[0];

    std::vector<const llama_m5_moe_group *> fused, plain;
    for (int i = 0; i < n_groups; ++i) {
        (llama_m5_moe_group_fusable(groups[i], T) ? fused : plain).push_back(&groups[i]);
    }

    std::vector<ggml_tensor *> ys;
    if (!fused.empty()) {
        const llama_m5_moe_group * a = fused[0];
        const llama_m5_moe_group * b = fused.size() > 1 ? fused[1] : nullptr;
        const ggml_m5_moe_group ga = { a->ids, a->map, a->up, a->down, a->rs };
        const ggml_m5_moe_group gb = b ? ggml_m5_moe_group{ b->ids, b->map, b->up, b->down, b->rs } : ggml_m5_moe_group{};
        ys.push_back(ggml_m5_moe_experts(ctx, x, &ga, b ? &gb : nullptr, limit));
    }
    for (const llama_m5_moe_group * g : plain) {
        ggml_tensor * x3 = ggml_reshape_3d(ctx, x, K1, 1, T);
        ggml_tensor * ids = g->map ? llama_moe_bucket_remap_ids(ctx, g->map, g->ids, g->map->ne[0] - 1) : g->ids;
        ggml_tensor * u = ggml_mul_mat_id(ctx, g->up, x3, ids);                    // [F, R, T]
        if (g->up->type == GGML_TYPE_NVFP4) {
            ggml_prec_set_acc(u, GGML_PREC_BF16);                                  // as build_lora_mm_id does for NVFP4
        }
        if (g->rs) {
            u = ggml_mul(ctx, u, ggml_view_3d(ctx, g->rs, 1, R, T, g->rs->nb[0], g->rs->nb[1], 0));
        }
        ggml_tensor * a = ggml_m5_moe_act(ctx, u, limit);
        ggml_tensor * d = ggml_mul_mat_id(ctx, g->down, a, ids);                   // [K1, R, T]
        if (g->down->type == GGML_TYPE_NVFP4) {
            ggml_prec_set_acc(d, GGML_PREC_BF16);
        }
        if (g->rs) {
            d = ggml_mul(ctx, d, ggml_view_3d(ctx, g->rs, 1, R, T, g->rs->nb[0], g->rs->nb[1], g->rs->nb[2]));
        }
        ys.push_back(d);
    }
    GGML_ASSERT(ys.size() == 1 || ys.size() == 2);
    return ggml_m5_moe_reduce(ctx, ys[0], ys.size() > 1 ? ys[1] : nullptr, weights, norm_w, eps);
}

// B2 hot/cold layers: the split of llama-moe-bucket.h (gate-less: up[2] / down[2] / map[2]) and the router's selected experts
// I32 [R, T] (logical ids).
static inline ggml_tensor * llama_m5_moe_build_split(
        ggml_context * ctx, ggml_tensor * x, const llama_moe_bucket_split & split, ggml_tensor * selected_experts,
        int64_t n_expert, ggml_tensor * weights, ggml_tensor * norm_w, float eps, float limit) {
    if (!llama_m5_moe_fused_enabled() || !split.on() || split.up[0] == nullptr || split.up[1] == nullptr) {
        return nullptr;
    }
    GGML_UNUSED(n_expert); // the maps carry it (n_expert + 1 entries)
    llama_m5_moe_group g[2];
    for (int i = 0; i < 2; ++i) {
        g[i].ids  = selected_experts;   // logical ids; the map is resolved inside the fused node (or by the plain path's remap)
        g[i].map  = split.map[i];
        g[i].up   = split.up[i];
        g[i].down = split.down[i];
    }
    return llama_m5_moe_build(ctx, x, g, 2, weights, norm_w, eps, limit);
}
