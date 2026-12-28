#pragma once

// TREE1SEQ (N1/N2): op-parameter and source attachments for parent-indexed
// GDN tree recurrence (N1) and short-conv taps (N2).
// Header-only so ggml.h stays untouched.

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_TREE1SEQ_MAX_COLS        64
#define GGML_TREE1SEQ_MAX_DEPTH       8
#define GGML_TREE1SEQ_MAX_DEPTH_KV    15
#define GGML_TREE1SEQ_MAX_LIVE        10

// GATED_DELTA_NET tree recurrence attachment (N1):
//   src[0..5] = q, k, v, g, beta, state
//   src[6..7] = optional prefix ring, w (ggml_gated_delta_net_set_prefix)
//   src[8]    = tree_parent: contiguous 1D I32 [n_cols], 1 <= n_cols <= 64, n_cols <= n_tokens
//   op_params[0..3] = K, emit_mode, n_prefix, pmode
//   op_params[4]    = GGML_TREE1SEQ_GDN_MAGIC when tree_parent is attached
#define GGML_TREE1SEQ_GDN_SRC         8
#define GGML_TREE1SEQ_GDN_OP_PARAM    4
#define GGML_TREE1SEQ_GDN_MAGIC       0x54524531 /* "TRE1" */

// SSM_CONV tree short-conv attachment (N2):
//   src[0..1] = sx, c
//   src[2]    = tree_parent: contiguous 1D I32 [n_cols], 1 <= n_cols <= 64, n_cols <= n_t
//   op_params[0] = GGML_TREE1SEQ_CONV_MAGIC when tree_parent is attached
//   op_params[1] = dilation (0 or 1 = standard undilated conv; 2..16 = dilated PLE conv)
#define GGML_TREE1SEQ_CONV_SRC        2
#define GGML_TREE1SEQ_CONV_OP_PARAM   0
#define GGML_TREE1SEQ_CONV_DIL_PARAM  1
#define GGML_TREE1SEQ_CONV_MAGIC      0x54524532 /* "TRE2" */
#define GGML_TREE1SEQ_MAX_DIL         16

static inline void ggml_gated_delta_net_set_tree_parent(
        struct ggml_tensor * gdn,
        struct ggml_tensor * parent) {
    GGML_ASSERT(gdn != NULL && gdn->op == GGML_OP_GATED_DELTA_NET);
    GGML_ASSERT(parent != NULL && parent->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(parent));
    GGML_ASSERT(parent->ne[0] >= 1 && parent->ne[0] <= GGML_TREE1SEQ_MAX_COLS);
    GGML_ASSERT(parent->ne[1] == 1 && parent->ne[2] == 1 && parent->ne[3] == 1);
    GGML_ASSERT(gdn->src[2] != NULL && parent->ne[0] <= gdn->src[2]->ne[2]);
    gdn->src[GGML_TREE1SEQ_GDN_SRC] = parent;
    gdn->op_params[GGML_TREE1SEQ_GDN_OP_PARAM] = GGML_TREE1SEQ_GDN_MAGIC;
}

static inline struct ggml_tensor * ggml_gated_delta_net_get_tree_parent(
        const struct ggml_tensor * gdn) {
    if (gdn == NULL || gdn->op != GGML_OP_GATED_DELTA_NET) {
        return NULL;
    }
    if (gdn->op_params[GGML_TREE1SEQ_GDN_OP_PARAM] != GGML_TREE1SEQ_GDN_MAGIC) {
        return NULL;
    }
    return gdn->src[GGML_TREE1SEQ_GDN_SRC];
}

static inline bool ggml_gated_delta_net_tree_parent_valid(
        const struct ggml_tensor * gdn) {
    const struct ggml_tensor * p = ggml_gated_delta_net_get_tree_parent(gdn);
    if (p == NULL) {
        return true;
    }
    if (p->type != GGML_TYPE_I32 || !ggml_is_contiguous(p)) {
        return false;
    }
    if (p->ne[0] < 1 || p->ne[0] > GGML_TREE1SEQ_MAX_COLS ||
        p->ne[1] != 1 || p->ne[2] != 1 || p->ne[3] != 1) {
        return false;
    }
    return gdn->src[2] != NULL && p->ne[0] <= gdn->src[2]->ne[2];
}

static inline void ggml_ssm_conv_set_tree_parent(
        struct ggml_tensor * conv,
        struct ggml_tensor * parent) {
    GGML_ASSERT(conv != NULL && conv->op == GGML_OP_SSM_CONV);
    GGML_ASSERT(parent != NULL && parent->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(parent));
    GGML_ASSERT(parent->ne[0] >= 1 && parent->ne[0] <= GGML_TREE1SEQ_MAX_COLS);
    GGML_ASSERT(parent->ne[1] == 1 && parent->ne[2] == 1 && parent->ne[3] == 1);
    GGML_ASSERT(parent->ne[0] <= conv->ne[1]);
    conv->src[GGML_TREE1SEQ_CONV_SRC] = parent;
    conv->op_params[GGML_TREE1SEQ_CONV_OP_PARAM]  = GGML_TREE1SEQ_CONV_MAGIC;
    conv->op_params[GGML_TREE1SEQ_CONV_DIL_PARAM] = 1;
}

static inline struct ggml_tensor * ggml_ssm_conv_get_tree_parent(
        const struct ggml_tensor * conv) {
    if (conv == NULL || conv->op != GGML_OP_SSM_CONV) {
        return NULL;
    }
    if (conv->op_params[GGML_TREE1SEQ_CONV_OP_PARAM] != GGML_TREE1SEQ_CONV_MAGIC) {
        return NULL;
    }
    return conv->src[GGML_TREE1SEQ_CONV_SRC];
}

static inline int32_t ggml_ssm_conv_get_tree_dilation(
        const struct ggml_tensor * conv) {
    if (ggml_ssm_conv_get_tree_parent(conv) == NULL) {
        return 1;
    }
    const int32_t d = conv->op_params[GGML_TREE1SEQ_CONV_DIL_PARAM];
    return d > 1 ? d : 1;
}

// Parent-indexed dilated causal depthwise 1D conv on GGML_OP_SSM_CONV (used by qwen4exp PLE):
//   sx     [hist + n_t, d_inner, n_s] F32, where hist = (d_conv - 1) * dilation
//   c      [d_conv, d_inner]          F32
//   parent [n_cols]                   I32, parent[0] == -1, 0 <= parent[col] < col
//   result [d_inner, n_t, n_s]        F32
static inline struct ggml_tensor * ggml_ssm_conv_tree_dilated(
        struct ggml_context * ctx,
        struct ggml_tensor  * sx,
        struct ggml_tensor  * c,
        struct ggml_tensor  * parent,
        int32_t               dilation) {
    GGML_ASSERT(ctx != NULL && sx != NULL && c != NULL && parent != NULL);
    GGML_ASSERT(ggml_is_3d(sx));
    GGML_ASSERT(ggml_is_matrix(c));
    GGML_ASSERT(dilation >= 1 && dilation <= GGML_TREE1SEQ_MAX_DIL);
    GGML_ASSERT(parent->type == GGML_TYPE_I32 && ggml_is_contiguous(parent));
    GGML_ASSERT(parent->ne[0] >= 1 && parent->ne[0] <= GGML_TREE1SEQ_MAX_COLS);
    GGML_ASSERT(parent->ne[1] == 1 && parent->ne[2] == 1 && parent->ne[3] == 1);

    const int64_t d_conv  = c->ne[0];
    const int64_t d_inner = c->ne[1];
    const int64_t hist    = (d_conv - 1) * (int64_t) dilation;
    const int64_t n_t     = sx->ne[0] - hist;
    const int64_t n_s     = sx->ne[2];

    GGML_ASSERT(d_conv >= 1);
    GGML_ASSERT(sx->ne[1] == d_inner);
    GGML_ASSERT(n_t >= parent->ne[0]);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_inner, n_t, n_s);

    result->op     = GGML_OP_SSM_CONV;
    result->src[0] = sx;
    result->src[1] = c;
    result->src[GGML_TREE1SEQ_CONV_SRC]             = parent;
    result->op_params[GGML_TREE1SEQ_CONV_OP_PARAM]  = GGML_TREE1SEQ_CONV_MAGIC;
    result->op_params[GGML_TREE1SEQ_CONV_DIL_PARAM] = dilation;

    return result;
}

static inline bool ggml_ssm_conv_tree_parent_valid(
        const struct ggml_tensor * conv) {
    const struct ggml_tensor * p = ggml_ssm_conv_get_tree_parent(conv);
    if (p == NULL) {
        return true;
    }
    if (p->type != GGML_TYPE_I32 || !ggml_is_contiguous(p)) {
        return false;
    }
    if (p->ne[0] < 1 || p->ne[0] > GGML_TREE1SEQ_MAX_COLS ||
        p->ne[1] != 1 || p->ne[2] != 1 || p->ne[3] != 1) {
        return false;
    }
    const int32_t dil_raw = conv->op_params[GGML_TREE1SEQ_CONV_DIL_PARAM];
    if (dil_raw < 0 || dil_raw > GGML_TREE1SEQ_MAX_DIL) {
        return false;
    }
    const int64_t dil = dil_raw > 1 ? (int64_t) dil_raw : 1;
    if (conv->src[0] == NULL || conv->src[1] == NULL || conv->src[1]->ne[0] < 1) {
        return false;
    }
    const int64_t hist = (conv->src[1]->ne[0] - 1) * dil;
    if (conv->src[0]->ne[0] != hist + conv->ne[1]) {
        return false;
    }
    return p->ne[0] <= conv->ne[1];
}

// Compute per-column state save/load slot plan for any topological tree order
// (parent[0] == -1, 0 <= parent[c] < c). DFS pre-order of depth <= D needs at most D slots.
static inline bool ggml_tree1seq_plan_slots(
        const int32_t * parent,
        int32_t n_cols,
        int32_t max_slots,
        int8_t * save_slot,
        int8_t * load_slot) {
    if (parent == NULL || n_cols < 1 || n_cols > GGML_TREE1SEQ_MAX_COLS ||
        max_slots < 1 || max_slots > GGML_TREE1SEQ_MAX_COLS || parent[0] != -1) {
        return false;
    }
    int32_t rem[GGML_TREE1SEQ_MAX_COLS];
    int32_t slot_col[GGML_TREE1SEQ_MAX_COLS];
    for (int32_t c = 0; c < n_cols; ++c) {
        rem[c] = 0;
    }
    for (int32_t k = 0; k < max_slots; ++k) {
        slot_col[k] = -1;
    }
    for (int32_t c = 1; c < n_cols; ++c) {
        const int32_t p = parent[c];
        if (p < 0 || p >= c) {
            return false;
        }
        rem[p]++;
    }
    int32_t prev_col = -1;
    for (int32_t c = 0; c < n_cols; ++c) {
        const int32_t p = parent[c];
        int8_t sv = -1;
        int8_t ld = -1;
        if (p == prev_col) {
            if (prev_col >= 0) {
                rem[prev_col]--;
                if (rem[prev_col] > 0) {
                    for (int32_t k = 0; k < max_slots; ++k) {
                        if (slot_col[k] < 0) {
                            slot_col[k] = prev_col;
                            sv = (int8_t) k;
                            break;
                        }
                    }
                    if (sv < 0) {
                        return false;
                    }
                }
            }
        } else {
            if (prev_col >= 0 && rem[prev_col] > 0) {
                for (int32_t k = 0; k < max_slots; ++k) {
                    if (slot_col[k] < 0) {
                        slot_col[k] = prev_col;
                        sv = (int8_t) k;
                        break;
                    }
                }
                if (sv < 0) {
                    return false;
                }
            }
            for (int32_t k = 0; k < max_slots; ++k) {
                if (slot_col[k] == p) {
                    ld = (int8_t) k;
                    rem[p]--;
                    if (rem[p] == 0) {
                        slot_col[k] = -1;
                    }
                    break;
                }
            }
            if (ld < 0) {
                return false;
            }
        }
        if (save_slot != NULL) {
            save_slot[c] = sv;
        }
        if (load_slot != NULL) {
            load_slot[c] = ld;
        }
        prev_col = c;
    }
    return true;
}

#ifdef __cplusplus
}
#endif
