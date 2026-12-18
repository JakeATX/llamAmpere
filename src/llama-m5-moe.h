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

#include <cmath>
#include <cstdlib>
#include <cstring>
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
    // false only when the caller KNOWS no id is negative (one group, router ids, no cache slots, no CPU share): then a group on
    // the plain path may use any format. Default true: ids may be -1 (the other bucket's routes, cache misses), and only the
    // formats whose mul_mat_id kernels implement skipped routes (zero output, no weight read) may be built by this header.
    bool          masked = true;
};

// formats whose CUDA mul_mat_id path was read and handles id < 0 (MMVQ: mul_mat_vec_q_body channel_x < 0; MMQ: mm_ids helper;
// AIF25_V3: all paths; AI+ unit types: ai4 zeroes skipped pairs). NOT these: native TQ (mmvq-tq.cu indexes the expert stack
// with the id), AI8H, AI65NL, AIF rows, DSPARK F16 rows, the wstable / INKNVFP4K fusions (they carry a skip guard instead).
static inline bool llama_m5_moe_neg_id_ok(ggml_type t) {
    return t == GGML_TYPE_MXFP4 || t == GGML_TYPE_AIF25_V3 || t == GGML_TYPE_AIF25_V3_128 ||
           t == GGML_TYPE_AIT2_U || t == GGML_TYPE_AIT3_U || t == GGML_TYPE_AIT4_U;
}

// the REDUCE node needs an F32 contiguous norm of exactly n elements; the plain build_norm casts any other type, so a layer whose
// norm is F16/BF16 (or a view) must keep the plain graph
static inline bool llama_m5_moe_norm_ok(const ggml_tensor * norm_w, int64_t n) {
    return norm_w != nullptr && norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && ggml_nelements(norm_w) == n &&
           norm_w->ne[0] == n;
}

// RMS epsilon of the fused ops: the constructors assert finite and non-negative (the plain build_norm does not)
static inline bool llama_m5_eps_ok(float eps) {
    return std::isfinite(eps) && eps >= 0.0f;
}

// every expert tensor of a fused group sits in a CUDA buffer type and all of them in the same one (one device): the CUDA op
// rejects sources of another device, and a CPU fallback would copy whole expert stacks
static inline bool llama_m5_moe_same_cuda_buft(const ggml_tensor * const * w, int n) {
    ggml_backend_buffer_type_t b0 = nullptr;
    for (int i = 0; i < n; ++i) {
        if (w[i] == nullptr || w[i]->buffer == nullptr) {
            return false;
        }
        ggml_backend_buffer_type_t b = ggml_backend_buffer_get_type(w[i]->buffer);
        const char * nm = b ? ggml_backend_buft_name(b) : nullptr;
        if (b == nullptr || nm == nullptr || strncmp(nm, "CUDA", 4) != 0 || (b0 != nullptr && b != b0)) {
            return false;
        }
        b0 = b;
    }
    return n > 0;
}

static constexpr int64_t LLAMA_M5_MOE_MAX_ROUTES = 1024; // = M5_MAX_ROUTES in m5-moe-kern.cuh

static inline bool llama_m5_moe_mat_ok(const ggml_tensor * w) {
    return w != nullptr && w->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type) && w->nb[1] == ggml_row_size(w->type, w->ne[0]) &&
           w->nb[2] >= w->nb[1] * (size_t) w->ne[1] && w->nb[2] % 4 == 0 &&
           (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer));
}

// same conditions as ggml_cuda_m5_moe_supported for one group (the backend stays the final judge for the node, so this is
// conservative: a group this refuses is built from plain ops, never left to the scheduler)
static inline bool llama_m5_moe_group_fusable(const llama_m5_moe_group & g, int64_t n_tokens) {
    static const bool nvfp4 = llama_m5_moe_env_on("LLAMA_M5_MOE_NVFP4");
    auto type_ok = [&](ggml_type t) { return t == GGML_TYPE_MXFP4 || (nvfp4 && t == GGML_TYPE_NVFP4); };
    if (g.ids == nullptr || g.up == nullptr || g.down == nullptr || n_tokens > 8) {
        return false;
    }
    if (g.ids->type != GGML_TYPE_I32 || g.ids->nb[0] != sizeof(int32_t) || g.ids->nb[1] % sizeof(int32_t) != 0 ||
            g.ids->ne[0] * g.ids->ne[1] > LLAMA_M5_MOE_MAX_ROUTES) {
        return false;
    }
    if (g.map != nullptr && (g.map->type != GGML_TYPE_F32 || !ggml_is_contiguous(g.map) || g.map->ne[1] != 1 || g.map->ne[2] != 1)) {
        return false;
    }
    if (g.rs != nullptr && (g.rs->type != GGML_TYPE_F32 || !ggml_is_contiguous(g.rs))) {
        return false;
    }
    const int64_t K1 = g.up->ne[0];
    const int64_t F  = g.up->ne[1];
    return K1 > 0 && F > 0 && g.up->ne[2] > 0 && g.ids->ne[0] > 0 && g.ids->ne[1] > 0 && // zero-size: nothing to launch
           type_ok(g.up->type) && type_ok(g.down->type) && llama_m5_moe_mat_ok(g.up) && llama_m5_moe_mat_ok(g.down) &&
           g.down->ne[0] == F && g.down->ne[1] == K1 && g.down->ne[2] == g.up->ne[2] &&
           K1 % 64 == 0 && K1 <= 1536 && F % 64 == 0 && F <= 4096;
}

// x: F32 [K1, T] contiguous. weights: F32 with R * T elements, contiguous (the [1, R, T] tensor of build_moe_ffn).
// Returns F32 [K1, T], or nullptr when the switch is off or a group cannot be built safely (the caller then builds the plain path).
static inline ggml_tensor * llama_m5_moe_build(
        ggml_context * ctx, ggml_tensor * x, const llama_m5_moe_group * groups, int n_groups,
        ggml_tensor * weights, ggml_tensor * norm_w, float eps, float limit) {
    if (!llama_m5_moe_fused_enabled() || n_groups < 1 || n_groups > 2) {
        return nullptr;
    }
    // nothing is dereferenced before it is known to exist: a missing piece means "not built", the caller keeps its plain path
    if (x == nullptr || groups == nullptr || weights == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < n_groups; ++i) {
        if (groups[i].ids == nullptr || groups[i].up == nullptr || groups[i].down == nullptr) {
            return nullptr;
        }
    }
    const int64_t K1 = x->ne[0];
    const int64_t T  = x->ne[1];
    const int64_t R  = groups[0].ids->ne[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] != 1 || weights->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(weights) || ggml_nelements(weights) != R * T) {
        return nullptr;
    }
    for (int i = 0; i < n_groups; ++i) {
        const llama_m5_moe_group & g = groups[i];
        if (g.ids == nullptr || g.up == nullptr || g.down == nullptr || g.ids->ne[0] != R || g.ids->ne[1] != T ||
                g.up->ne[0] != K1 || g.down->ne[1] != K1 || g.down->ne[0] != g.up->ne[1] || g.up->ne[2] != g.down->ne[2]) {
            return nullptr;
        }
    }

    std::vector<const llama_m5_moe_group *> fused, plain;
    for (int i = 0; i < n_groups; ++i) {
        // two fused groups share one node: same F and ids shape (the node asserts it)
        const bool fits = llama_m5_moe_group_fusable(groups[i], T) &&
                (fused.empty() || fused[0]->up->ne[1] == groups[i].up->ne[1]);
        (fits ? fused : plain).push_back(&groups[i]);
    }
    // a masked group on the plain path must use a format with verified id < 0 support, else the caller keeps its own path
    for (const llama_m5_moe_group * g : plain) {
        if (g->masked && (!llama_m5_moe_neg_id_ok(g->up->type) || !llama_m5_moe_neg_id_ok(g->down->type))) {
            return nullptr;
        }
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
