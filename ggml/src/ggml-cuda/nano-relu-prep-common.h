#pragma once

#include "ggml.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstring>

// [NANO-RELU-PREP] Opt-in fused clamped squared-ReLU (SCALE(1/L) -> TANH -> SCALE(L) -> RELU -> SQR)
// with inline AI65 S128_256 activation prep into ctx.ai_prep_cache when consumed by an AI65NL matmul.
// Controlled by GGML_CUDA_NANO_RELU_SQR_PREP=1 (default OFF).
//
// Bit-exact vs unfused 5-op chain + k_act_s128_rot256 (for positive inv_cap, cap).

struct ggml_cuda_nano_relu_prep_match {
    int     n_nodes = 0; // always 5 when matched
    float   inv_cap = 0.0f;
    float   cap     = 0.0f;
    int64_t ne0     = 0; // row width K
    int64_t n_rows  = 0; // total rows T = ne1 * ne2 * ne3
    int64_t n_elems = 0;

    const ggml_tensor * src = nullptr;
    ggml_tensor       * dst = nullptr;
};

static inline bool ggml_cuda_nano_relu_prep_parse_env(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    return strcmp(e, "1") == 0;
}

static inline const ggml_tensor * ggml_cuda_nano_relu_prep_view_root(const ggml_tensor * t) {
    int depth = 0;
    while (t != nullptr && t->view_src != nullptr && depth < 64) {
        t = t->view_src;
        ++depth;
    }
    return depth < 64 ? t : nullptr;
}

// Pure topology + shape matcher (safe during both graph_optimize when data==nullptr and eval).
// Matches: SCALE(src, inv_cap, 0) -> TANH -> SCALE(cap, 0) -> RELU -> SQR (5 contiguous F32 nodes).
static inline int ggml_cuda_match_nano_relu_prep(
        const ggml_cgraph * cgraph, int i, ggml_cuda_nano_relu_prep_match & m) {
    m = {};
    if (cgraph == nullptr || i < 0 || i + 5 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * s0 = cgraph->nodes[i + 0];
    const ggml_tensor * th = cgraph->nodes[i + 1];
    const ggml_tensor * s1 = cgraph->nodes[i + 2];
    const ggml_tensor * rl = cgraph->nodes[i + 3];
    ggml_tensor       * sq = cgraph->nodes[i + 4];

    if (s0 == nullptr || th == nullptr || s1 == nullptr || rl == nullptr || sq == nullptr) {
        return 0;
    }
    if (s0->op != GGML_OP_SCALE || th->op != GGML_OP_UNARY || s1->op != GGML_OP_SCALE ||
            rl->op != GGML_OP_UNARY || sq->op != GGML_OP_UNARY) {
        return 0;
    }
    if (ggml_get_unary_op(th) != GGML_UNARY_OP_TANH ||
            ggml_get_unary_op(rl) != GGML_UNARY_OP_RELU ||
            ggml_get_unary_op(sq) != GGML_UNARY_OP_SQR) {
        return 0;
    }
    const ggml_tensor * src = s0->src[0];
    if (src == nullptr || th->src[0] != s0 || s1->src[0] != th || rl->src[0] != s1 || sq->src[0] != rl) {
        return 0;
    }
    if (s0->view_src != nullptr || th->view_src != nullptr || s1->view_src != nullptr ||
            rl->view_src != nullptr || sq->view_src != nullptr) {
        return 0;
    }
    if (src->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 || th->type != GGML_TYPE_F32 ||
            s1->type != GGML_TYPE_F32 || rl->type != GGML_TYPE_F32 || sq->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(s0) || !ggml_is_contiguous(th) ||
            !ggml_is_contiguous(s1) || !ggml_is_contiguous(rl) || !ggml_is_contiguous(sq)) {
        return 0;
    }
    if (!ggml_are_same_shape(src, s0) || !ggml_are_same_shape(src, th) ||
            !ggml_are_same_shape(src, s1) || !ggml_are_same_shape(src, rl) ||
            !ggml_are_same_shape(src, sq)) {
        return 0;
    }

    float inv_cap = 0.0f, b0 = 0.0f;
    float cap     = 0.0f, b1 = 0.0f;
    memcpy(&inv_cap, (const float *) s0->op_params + 0, sizeof(float));
    memcpy(&b0,      (const float *) s0->op_params + 1, sizeof(float));
    memcpy(&cap,     (const float *) s1->op_params + 0, sizeof(float));
    memcpy(&b1,      (const float *) s1->op_params + 1, sizeof(float));
    if (b0 != 0.0f || b1 != 0.0f || !std::isfinite(inv_cap) || !std::isfinite(cap) ||
            inv_cap <= 0.0f || cap <= 0.0f) {
        return 0;
    }

    const enum ggml_op ops[5] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_UNARY
    };
    const int out_idx[1] = { i + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops, out_idx, 1)) {
        return 0;
    }

    const int64_t n_elems = ggml_nelements(sq);
    if (n_elems <= 0) {
        return 0;
    }

    m.n_nodes = 5;
    m.inv_cap = inv_cap;
    m.cap     = cap;
    m.ne0     = sq->ne[0];
    m.n_rows  = sq->ne[1] * sq->ne[2] * sq->ne[3];
    m.n_elems = n_elems;
    m.src     = src;
    m.dst     = sq;
    return 5;
}

static inline float ggml_cuda_nano_relu_prep_host_scalar(float x, float inv_cap, float cap) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    const float t = std::tanh(x * inv_cap) * cap;
    return t * t;
}
