#pragma once

#include "ggml.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstring>

// [NANO-BUCKET-REMAP] Opt-in fused B2 hot/cold MoE bucket ID remap
// (matches llama_moe_bucket_remap_ids() in src/llama-moe-bucket.h).
// Collapses the 8-9 kernel launch chain (CONT -> CAST F32 -> SCALE_BIAS -> STEP -> MUL ->
// SCALE_BIAS -> SCALE -> ADD -> CAST I32 -> GET_ROWS -> CAST I32) into a single bit-exact
// CUDA kernel launch.
// Controlled by GGML_CUDA_NANO_BUCKET_REMAP=1 (default OFF).

static constexpr int64_t GGML_CUDA_NANO_BUCKET_REMAP_MAX_EXPERT = 32767;
static constexpr int64_t GGML_CUDA_NANO_BUCKET_REMAP_MAX_ELEMS  = 1048576;

struct ggml_cuda_nano_bucket_remap_match {
    int     n_nodes  = 0;
    int64_t n_used   = 0;
    int64_t n_tokens = 0;
    int64_t n_elems  = 0;
    int64_t n_expert = 0;
    int64_t src_s1   = 0; // row stride of src_ids in int32 elements

    const ggml_tensor * src_ids = nullptr; // I32 [n_used, n_tokens] (possibly strided in dim 1)
    const ggml_tensor * map_f32 = nullptr; // F32 [1, n_expert + 1] contiguous
    ggml_tensor       * dst     = nullptr; // I32 [n_used, n_tokens] contiguous
};

static inline bool ggml_cuda_nano_bucket_remap_parse_env(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    return strcmp(e, "1") == 0;
}

static inline const ggml_tensor * ggml_cuda_nano_bucket_remap_view_root(const ggml_tensor * t) {
    int depth = 0;
    while (t != nullptr && t->view_src != nullptr && depth < 64) {
        t = t->view_src;
        ++depth;
    }
    return depth < 64 ? t : nullptr;
}

static inline bool ggml_cuda_nano_bucket_remap_is_scale(
        const ggml_tensor * t, const ggml_tensor * src, float s_exp, float b_exp) {
    if (t == nullptr || t->op != GGML_OP_SCALE || t->src[0] != src ||
            t->view_src != nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return false;
    }
    float s = 0.0f, b = 0.0f;
    memcpy(&s, (const float *) t->op_params + 0, sizeof(float));
    memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    return s == s_exp && b == b_exp;
}

static inline bool ggml_cuda_nano_bucket_remap_is_cast(
        const ggml_tensor * t, const ggml_tensor * src, enum ggml_type dst_type) {
    return t != nullptr && t->op == GGML_OP_CPY &&
           t->src[0] == src && t->src[1] == t &&
           t->view_src == nullptr && t->type == dst_type && ggml_is_contiguous(t);
}

static inline bool ggml_cuda_nano_bucket_remap_check_subgraph(
        const ggml_cgraph * cgraph, int start_idx, int count, int out_idx, int opt_map_idx) {
    if (start_idx < 0 || count <= 0 || start_idx + count > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < count; ++k) {
        const int idx = start_idx + k;
        const ggml_tensor * node = cgraph->nodes[idx];
        if (node == nullptr || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (idx == out_idx) {
            continue;
        }
        // Optional leaf reshape of map_f32 may be shared or unused outside; allow if it is a pure constant view.
        if (idx == opt_map_idx) {
            const ggml_tensor * root = ggml_cuda_nano_bucket_remap_view_root(node);
            if (root == nullptr || root->op != GGML_OP_NONE) {
                return false;
            }
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        int sub_uses = 0;
        // ggml_cast sets src[1] = result, which increments cgraph->use_counts[result] by 1.
        if (node->op == GGML_OP_CPY && node->src[1] == node) {
            sub_uses++;
        }
        for (int j = k + 1; j < count; ++j) {
            const ggml_tensor * other = cgraph->nodes[start_idx + j];
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (other->src[si] == node) {
                    sub_uses++;
                }
            }
        }
        if (sub_uses != ggml_node_get_use_count(cgraph, idx)) {
            return false;
        }
        // Any intermediate view must point inside the subgraph or to a constant leaf.
        const ggml_tensor * vs = node->view_src;
        while (vs != nullptr) {
            bool in_sub = false;
            for (int j = 0; j < count; ++j) {
                if (cgraph->nodes[start_idx + j] == vs) {
                    in_sub = true;
                    break;
                }
            }
            if (!in_sub && vs->op != GGML_OP_NONE) {
                return false;
            }
            vs = vs->view_src;
        }
    }
    return true;
}

// Pure topology + shape matcher (safe during both graph_optimize when data==nullptr and eval).
// Matches llama_moe_bucket_remap_ids() starting at either:
//   - CONT(selected_experts) -> RESHAPE(flat) -> CAST(F32) -> ... -> CAST(I32) (13-14 nodes)
//   - CAST(flat -> F32) -> ... -> CAST(I32) when selected_experts is already contiguous (11-12 nodes)
static inline int ggml_cuda_match_nano_bucket_remap(
        const ggml_cgraph * cgraph, int i, ggml_cuda_nano_bucket_remap_match & m) {
    m = {};
    if (cgraph == nullptr || i < 0 || i + 11 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * n0 = cgraph->nodes[i];
    if (n0 == nullptr) {
        return 0;
    }

    int cur = i;
    const ggml_tensor * src_ids = nullptr;
    const ggml_tensor * flat    = nullptr;
    int64_t n_used   = 0;
    int64_t n_tokens = 0;
    int64_t src_s1   = 0;

    if (n0->op == GGML_OP_CONT) {
        if (i + 13 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * c0 = n0;
        const ggml_tensor * rs = cgraph->nodes[i + 1];
        if (c0->view_src != nullptr || c0->type != GGML_TYPE_I32 || !ggml_is_contiguous(c0) ||
                c0->src[0] == nullptr || c0->ne[2] != 1 || c0->ne[3] != 1) {
            return 0;
        }
        src_ids = c0->src[0];
        if (src_ids->type != GGML_TYPE_I32 ||
                src_ids->ne[0] != c0->ne[0] || src_ids->ne[1] != c0->ne[1] ||
                src_ids->ne[2] != 1 || src_ids->ne[3] != 1 ||
                src_ids->nb[0] != sizeof(int32_t) ||
                (src_ids->nb[1] % sizeof(int32_t)) != 0 ||
                src_ids->nb[1] < (size_t) src_ids->ne[0] * sizeof(int32_t)) {
            return 0;
        }
        n_used   = src_ids->ne[0];
        n_tokens = src_ids->ne[1];
        src_s1   = (int64_t) (src_ids->nb[1] / sizeof(int32_t));
        if (rs == nullptr || rs->op != GGML_OP_RESHAPE || rs->src[0] != c0 ||
                rs->view_src != c0 || rs->view_offs != 0 ||
                rs->type != GGML_TYPE_I32 || !ggml_is_contiguous(rs) ||
                rs->ne[0] != n_used * n_tokens || rs->ne[1] != 1 || rs->ne[2] != 1 || rs->ne[3] != 1) {
            return 0;
        }
        flat = rs;
        cur  = i + 2;
    } else if (n0->op == GGML_OP_CPY) {
        if (n0->src[0] == nullptr || n0->src[1] != n0 ||
                n0->type != GGML_TYPE_F32 || !ggml_is_contiguous(n0) || n0->view_src != nullptr) {
            return 0;
        }
        flat = n0->src[0];
        if (flat->type != GGML_TYPE_I32 || !ggml_is_contiguous(flat) ||
                flat->ne[1] != 1 || flat->ne[2] != 1 || flat->ne[3] != 1) {
            return 0;
        }
        if (flat->op == GGML_OP_RESHAPE && flat->view_src != nullptr &&
                flat->view_offs == 0 && flat->src[0] == flat->view_src &&
                flat->view_src->type == GGML_TYPE_I32 && ggml_is_contiguous(flat->view_src) &&
                flat->view_src->ne[2] == 1 && flat->view_src->ne[3] == 1) {
            src_ids  = flat->view_src;
            n_used   = src_ids->ne[0];
            n_tokens = src_ids->ne[1];
        } else {
            src_ids  = flat;
            n_used   = flat->ne[0];
            n_tokens = 1;
        }
        if (n_used * n_tokens != flat->ne[0]) {
            return 0;
        }
        src_s1 = n_used;
        cur    = i;
    } else {
        return 0;
    }

    const int64_t n_elems = n_used * n_tokens;
    if (n_used <= 0 || n_tokens <= 0 || n_elems <= 0 || n_elems > GGML_CUDA_NANO_BUCKET_REMAP_MAX_ELEMS) {
        return 0;
    }
    if (cur + 11 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * id_f      = cgraph->nodes[cur + 0];
    const ggml_tensor * sb        = cgraph->nodes[cur + 1];
    const ggml_tensor * valid     = cgraph->nodes[cur + 2];
    const ggml_tensor * p0        = cgraph->nodes[cur + 3];
    const ggml_tensor * inv_v     = cgraph->nodes[cur + 4];
    const ggml_tensor * p1        = cgraph->nodes[cur + 5];
    const ggml_tensor * safe_f    = cgraph->nodes[cur + 6];
    const ggml_tensor * safe_flat = cgraph->nodes[cur + 7];

    if (!ggml_cuda_nano_bucket_remap_is_cast(id_f, flat, GGML_TYPE_F32)) {
        return 0;
    }
    if (id_f->ne[0] != n_elems || id_f->ne[1] != 1 || id_f->ne[2] != 1 || id_f->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cuda_nano_bucket_remap_is_scale(sb, id_f, 1.0f, 0.5f)) {
        return 0;
    }
    if (valid == nullptr || valid->op != GGML_OP_UNARY ||
            ggml_get_unary_op(valid) != GGML_UNARY_OP_STEP ||
            valid->src[0] != sb || valid->view_src != nullptr ||
            valid->type != GGML_TYPE_F32 || !ggml_is_contiguous(valid)) {
        return 0;
    }
    if (p0 == nullptr || p0->op != GGML_OP_MUL || p0->view_src != nullptr ||
            p0->type != GGML_TYPE_F32 || !ggml_is_contiguous(p0) ||
            !((p0->src[0] == id_f && p0->src[1] == valid) || (p0->src[0] == valid && p0->src[1] == id_f))) {
        return 0;
    }
    if (!ggml_cuda_nano_bucket_remap_is_scale(inv_v, valid, -1.0f, 1.0f)) {
        return 0;
    }
    if (p1 == nullptr || p1->op != GGML_OP_SCALE || p1->src[0] != inv_v ||
            p1->view_src != nullptr || p1->type != GGML_TYPE_F32 || !ggml_is_contiguous(p1)) {
        return 0;
    }
    float p1_s = 0.0f, p1_b = 0.0f;
    memcpy(&p1_s, (const float *) p1->op_params + 0, sizeof(float));
    memcpy(&p1_b, (const float *) p1->op_params + 1, sizeof(float));
    if (p1_b != 0.0f || !std::isfinite(p1_s) || p1_s < 1.0f ||
            p1_s > (float) GGML_CUDA_NANO_BUCKET_REMAP_MAX_EXPERT) {
        return 0;
    }
    const int64_t n_expert = (int64_t) p1_s;
    if ((float) n_expert != p1_s) {
        return 0;
    }
    if (safe_f == nullptr || safe_f->op != GGML_OP_ADD || safe_f->view_src != nullptr ||
            safe_f->type != GGML_TYPE_F32 || !ggml_is_contiguous(safe_f) ||
            !((safe_f->src[0] == p0 && safe_f->src[1] == p1) || (safe_f->src[0] == p1 && safe_f->src[1] == p0))) {
        return 0;
    }
    if (!ggml_cuda_nano_bucket_remap_is_cast(safe_flat, safe_f, GGML_TYPE_I32)) {
        return 0;
    }

    int gr_idx      = cur + 8;
    int opt_map_idx = -1;
    if (gr_idx < cgraph->n_nodes && cgraph->nodes[gr_idx] != nullptr &&
            cgraph->nodes[gr_idx]->op == GGML_OP_RESHAPE) {
        opt_map_idx = gr_idx;
        gr_idx++;
    }
    if (gr_idx + 3 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * mapped    = cgraph->nodes[gr_idx + 0];
    const ggml_tensor * mapped_2d = cgraph->nodes[gr_idx + 1];
    ggml_tensor       * out       = cgraph->nodes[gr_idx + 2];

    if (mapped == nullptr || mapped->op != GGML_OP_GET_ROWS || mapped->view_src != nullptr ||
            mapped->src[1] != safe_flat || mapped->src[0] == nullptr ||
            mapped->type != GGML_TYPE_F32 || !ggml_is_contiguous(mapped) ||
            mapped->ne[0] != 1 || mapped->ne[1] != n_elems || mapped->ne[2] != 1 || mapped->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * map_2d = mapped->src[0];
    if (opt_map_idx >= 0 && map_2d != cgraph->nodes[opt_map_idx]) {
        return 0;
    }
    if (map_2d->type != GGML_TYPE_F32 || !ggml_is_contiguous(map_2d) ||
            map_2d->ne[0] != 1 || map_2d->ne[1] != n_expert + 1 || map_2d->ne[2] != 1 || map_2d->ne[3] != 1) {
        return 0;
    }
    if (mapped_2d == nullptr || mapped_2d->op != GGML_OP_RESHAPE ||
            mapped_2d->src[0] != mapped || mapped_2d->view_src != mapped || mapped_2d->view_offs != 0 ||
            mapped_2d->type != GGML_TYPE_F32 || !ggml_is_contiguous(mapped_2d) ||
            mapped_2d->ne[0] != n_used || mapped_2d->ne[1] != n_tokens ||
            mapped_2d->ne[2] != 1 || mapped_2d->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cuda_nano_bucket_remap_is_cast(out, mapped_2d, GGML_TYPE_I32)) {
        return 0;
    }
    if (out->ne[0] != n_used || out->ne[1] != n_tokens || out->ne[2] != 1 || out->ne[3] != 1) {
        return 0;
    }

    const int n_nodes = (gr_idx + 3) - i;
    if (!ggml_cuda_nano_bucket_remap_check_subgraph(cgraph, i, n_nodes, gr_idx + 2, opt_map_idx)) {
        return 0;
    }

    m.n_nodes  = n_nodes;
    m.n_used   = n_used;
    m.n_tokens = n_tokens;
    m.n_elems  = n_elems;
    m.n_expert = n_expert;
    m.src_s1   = src_s1;
    m.src_ids  = src_ids;
    m.map_f32  = map_2d;
    m.dst      = out;
    return n_nodes;
}

// Host reference matching k_nano_bucket_remap bit-for-bit.
static inline void ggml_cuda_nano_bucket_remap_host_emu(
        const int32_t * src_ids,
        const float   * map_f32,
        int32_t       * dst,
        int64_t         n_used,
        int64_t         n_tokens,
        int64_t         src_s1,
        int64_t         n_expert) {
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const int32_t id      = src_ids[t * src_s1 + u];
            const int32_t safe_id = (id >= 0 && id < n_expert) ? id : (int32_t) n_expert;
            dst[t * n_used + u]   = (int32_t) map_f32[safe_id];
        }
    }
}
