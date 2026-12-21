#pragma once

#include "ggml.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstring>

// [NANO-HC-FUSE] Multi-token (decode T=1..8 and prefill T<=65536) hyper-connection residual + RMSNorm fusion
// for 3-stream hyper-connection graphs (e.g., Mistral 5 NemoChonk Nano: E = 3072, 3 streams).
// Controlled by GGML_CUDA_NANO_HC_FUSE=1 (and GGML_CUDA_NANO_HC_FUSE_PREFILL=0 to cap at T<=8).

static constexpr int     GGML_CUDA_HC_FUSE_STREAMS         = 3;
static constexpr int64_t GGML_CUDA_HC_FUSE_MIN_EMBD        = 64;
static constexpr int64_t GGML_CUDA_HC_FUSE_MAX_EMBD        = 8192;
static constexpr int64_t GGML_CUDA_HC_FUSE_MAX_TOK         = 8;
static constexpr int64_t GGML_CUDA_HC_FUSE_PREFILL_MAX_TOK = 65536;
static constexpr int     GGML_CUDA_HC_FUSE_BLOCK_DIM       = 1024;
static constexpr int     GGML_CUDA_HC_FUSE_PF_BLOCK_DIM    = 512;

enum ggml_cuda_hc_fuse_kind {
    GGML_CUDA_HC_FUSE_NONE = 0,
    GGML_CUDA_HC_FUSE_WMRN = 1, // p_wu + dst(ADD) + p_mix_next + [opt_view] + sum + rs + rn + out
    GGML_CUDA_HC_FUSE_WRN  = 2, // p_wu + dst(ADD) + [opt_view] + sum + rs + rn + out
    GGML_CUDA_HC_FUSE_RN   = 3, // sum + rs + rn + out
    GGML_CUDA_HC_FUSE_WA   = 4, // p_wu + dst(ADD)
    GGML_CUDA_HC_FUSE_MIX  = 5, // standalone p_mix = MUL_MAT(mix[3,3], streams[3,N])
};

struct ggml_cuda_hc_fuse_match {
    ggml_cuda_hc_fuse_kind kind = GGML_CUDA_HC_FUSE_NONE;
    int     n_nodes    = 0;
    int     n_out_idxs = 0;
    int     out_idxs[4] = { 0, 0, 0, 0 };
    int64_t n_embd     = 0; // E (for WMRN/WRN/RN)
    int64_t n_tokens   = 0; // T (for WMRN/WRN/RN)
    int64_t n_cols     = 0; // N = E * T
    float   eps        = 0.0f;

    const ggml_tensor * p_mix      = nullptr;
    const ggml_tensor * w          = nullptr;
    const ggml_tensor * u          = nullptr;
    const ggml_tensor * streams    = nullptr;
    const ggml_tensor * mix        = nullptr; // for MIX or next_mix for WMRN
    const ggml_tensor * read_w     = nullptr;
    const ggml_tensor * norm_w     = nullptr;

    ggml_tensor * dst        = nullptr; // streams_new (WMRN/WRN/WA) or p_mix (MIX)
    ggml_tensor * p_mix_next = nullptr; // WMRN only
    ggml_tensor * out        = nullptr; // WMRN/WRN/RN
};

static inline bool ggml_cuda_hc_fuse_parse_env(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    return strcmp(e, "1") == 0;
}

static inline bool ggml_cuda_hc_fuse_is_f32_contig(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static inline bool ggml_cuda_hc_fuse_mm_no_hint(const ggml_tensor * mm) {
    return mm != nullptr && mm->op == GGML_OP_MUL_MAT &&
           ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE;
}

static inline const ggml_tensor * ggml_cuda_hc_fuse_view_root(const ggml_tensor * t) {
    int depth = 0;
    while (t != nullptr && t->view_src != nullptr && depth < 64) {
        t = t->view_src;
        ++depth;
    }
    return depth < 64 ? t : nullptr;
}

static inline bool ggml_cuda_hc_fuse_is_opt_leaf_reshape(const ggml_tensor * t,
                                                         const ggml_tensor * forbid0,
                                                         const ggml_tensor * forbid1,
                                                         const ggml_tensor * forbid2) {
    if (t == nullptr || t->op != GGML_OP_RESHAPE || t->view_src == nullptr ||
            t->src[0] != t->view_src || t->view_offs != 0) {
        return false;
    }
    const ggml_tensor * root = ggml_cuda_hc_fuse_view_root(t);
    if (root == nullptr || root == forbid0 || root == forbid1 || root == forbid2) {
        return false;
    }
    // Only allow pure reshape views of leaf/constant weights (e.g., w_next = reshape(hc_ffn_write)).
    return root->op == GGML_OP_NONE;
}

static inline bool ggml_cuda_hc_fuse_match_read_tail(const ggml_cgraph * cgraph,
                                                     int r0,
                                                     const ggml_tensor * expected_streams,
                                                     int64_t expected_cols,
                                                     const ggml_tensor *& out_streams,
                                                     const ggml_tensor *& out_read_w,
                                                     const ggml_tensor *& out_norm_w,
                                                     ggml_tensor *& out_dst,
                                                     int64_t & out_E,
                                                     int64_t & out_T,
                                                     float & out_eps,
                                                     int64_t max_tok = GGML_CUDA_HC_FUSE_MAX_TOK) {
    if (r0 + 4 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * sum = cgraph->nodes[r0 + 0];
    const ggml_tensor * rs  = cgraph->nodes[r0 + 1];
    const ggml_tensor * rn  = cgraph->nodes[r0 + 2];
    ggml_tensor       * mul = cgraph->nodes[r0 + 3];

    if (!ggml_cuda_hc_fuse_mm_no_hint(sum) || rs->op != GGML_OP_RESHAPE ||
            rn->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return false;
    }
    if (mul->view_src != nullptr || sum->view_src != nullptr || rn->view_src != nullptr) {
        return false;
    }

    const ggml_tensor * read_w  = sum->src[0];
    const ggml_tensor * streams = sum->src[1];
    if (expected_streams != nullptr && streams != expected_streams) {
        return false;
    }
    if (!ggml_cuda_hc_fuse_is_f32_contig(read_w) || !ggml_cuda_hc_fuse_is_f32_contig(streams) ||
            !ggml_cuda_hc_fuse_is_f32_contig(sum) || !ggml_cuda_hc_fuse_is_f32_contig(rs) ||
            !ggml_cuda_hc_fuse_is_f32_contig(rn) || !ggml_cuda_hc_fuse_is_f32_contig(mul)) {
        return false;
    }
    if (read_w->ne[0] != GGML_CUDA_HC_FUSE_STREAMS || read_w->ne[1] != 1 ||
            read_w->ne[2] != 1 || read_w->ne[3] != 1) {
        return false;
    }
    const int64_t N = streams->ne[1];
    if (streams->ne[0] != GGML_CUDA_HC_FUSE_STREAMS || streams->ne[2] != 1 || streams->ne[3] != 1) {
        return false;
    }
    if (expected_cols > 0 && N != expected_cols) {
        return false;
    }
    if (sum->ne[0] != 1 || sum->ne[1] != N || sum->ne[2] != 1 || sum->ne[3] != 1) {
        return false;
    }
    if (rs->src[0] != sum || rs->view_src != sum || rs->view_offs != 0 ||
            rs->ne[2] != 1 || rs->ne[3] != 1) {
        return false;
    }
    const int64_t E = rs->ne[0];
    const int64_t T = rs->ne[1];
    if (E < GGML_CUDA_HC_FUSE_MIN_EMBD || E > GGML_CUDA_HC_FUSE_MAX_EMBD || (E % 4) != 0 ||
            T < 1 || T > max_tok || E * T != N) {
        return false;
    }
    if (rn->src[0] != rs || rn->ne[0] != E || rn->ne[1] != T || rn->ne[2] != 1 || rn->ne[3] != 1) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rn->op_params, sizeof(float));
    if (!std::isfinite(eps) || eps < 0.0f) {
        return false;
    }

    const ggml_tensor * norm_w = nullptr;
    if (mul->src[0] == rn && mul->src[1] != rn) {
        norm_w = mul->src[1];
    } else if (mul->src[1] == rn && mul->src[0] != rn) {
        norm_w = mul->src[0];
    } else {
        return false;
    }
    if (!ggml_cuda_hc_fuse_is_f32_contig(norm_w) ||
            norm_w->ne[0] != E || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }
    if (mul->ne[0] != E || mul->ne[1] != T || mul->ne[2] != 1 || mul->ne[3] != 1) {
        return false;
    }

    out_streams = streams;
    out_read_w  = read_w;
    out_norm_w  = norm_w;
    out_dst     = mul;
    out_E       = E;
    out_T       = T;
    out_eps     = eps;
    return true;
}

static inline bool ggml_cuda_match_hc_mix_node(const ggml_tensor * node, ggml_cuda_hc_fuse_match & m,
                                               int64_t max_tok = GGML_CUDA_HC_FUSE_MAX_TOK) {
    m = {};
    if (!ggml_cuda_hc_fuse_mm_no_hint(node) || node->view_src != nullptr) {
        return false;
    }
    const ggml_tensor * mix     = node->src[0];
    const ggml_tensor * streams = node->src[1];
    if (!ggml_cuda_hc_fuse_is_f32_contig(node) || !ggml_cuda_hc_fuse_is_f32_contig(mix) ||
            !ggml_cuda_hc_fuse_is_f32_contig(streams)) {
        return false;
    }
    if (mix->ne[0] != GGML_CUDA_HC_FUSE_STREAMS || mix->ne[1] != GGML_CUDA_HC_FUSE_STREAMS ||
            mix->ne[2] != 1 || mix->ne[3] != 1) {
        return false;
    }
    const int64_t N = streams->ne[1];
    if (streams->ne[0] != GGML_CUDA_HC_FUSE_STREAMS || streams->ne[2] != 1 || streams->ne[3] != 1 ||
            N < GGML_CUDA_HC_FUSE_MIN_EMBD || N > GGML_CUDA_HC_FUSE_MAX_EMBD * max_tok ||
            (N % 4) != 0) {
        return false;
    }
    if (node->ne[0] != GGML_CUDA_HC_FUSE_STREAMS || node->ne[1] != N || node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    m.kind    = GGML_CUDA_HC_FUSE_MIX;
    m.n_nodes = 1;
    m.n_cols  = N;
    m.mix     = mix;
    m.streams = streams;
    m.dst     = const_cast<ggml_tensor *>(node);
    return true;
}

// Pure topology + shape matcher (safe during both graph_optimize when data==nullptr and eval).
// Tries patterns longest-first: WMRN (7-8 nodes) -> WRN (6-7 nodes) -> WA (2 nodes) -> RN (4 nodes).
// Returns total matched node count (0 if no multi-node match).
static inline int ggml_cuda_match_hc_fuse_graph(const ggml_cgraph * cgraph, int i, ggml_cuda_hc_fuse_match & m,
                                                int64_t max_tok = GGML_CUDA_HC_FUSE_MAX_TOK) {
    m = {};
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * n0 = cgraph->nodes[i];
    if (!ggml_cuda_hc_fuse_mm_no_hint(n0) || n0->view_src != nullptr) {
        return 0;
    }

    // --- Family A: starts with p_wu = MUL_MAT(w[1,3], u[1,N]) + dst = ADD(p_mix, p_wu) ---
    if (i + 2 <= cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_ADD) {
        const ggml_tensor * p_wu = n0;
        ggml_tensor       * dst  = cgraph->nodes[i + 1];
        const ggml_tensor * w    = p_wu->src[0];
        const ggml_tensor * u    = p_wu->src[1];
        if (dst->view_src == nullptr &&
                ggml_cuda_hc_fuse_is_f32_contig(p_wu) && ggml_cuda_hc_fuse_is_f32_contig(dst) &&
                ggml_cuda_hc_fuse_is_f32_contig(w) && ggml_cuda_hc_fuse_is_f32_contig(u) &&
                w->ne[0] == 1 && w->ne[1] == GGML_CUDA_HC_FUSE_STREAMS && w->ne[2] == 1 && w->ne[3] == 1 &&
                u->ne[0] == 1 && u->ne[2] == 1 && u->ne[3] == 1 &&
                p_wu->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && p_wu->ne[1] == u->ne[1] &&
                p_wu->ne[2] == 1 && p_wu->ne[3] == 1 &&
                dst->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && dst->ne[1] == u->ne[1] &&
                dst->ne[2] == 1 && dst->ne[3] == 1) {
            const int64_t N = u->ne[1];
            const ggml_tensor * p_mix = nullptr;
            if (dst->src[0] == p_wu && dst->src[1] != p_wu) {
                p_mix = dst->src[1];
            } else if (dst->src[1] == p_wu && dst->src[0] != p_wu) {
                p_mix = dst->src[0];
            }
            if (p_mix != nullptr && ggml_cuda_hc_fuse_is_f32_contig(p_mix) &&
                    p_mix->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && p_mix->ne[1] == N &&
                    p_mix->ne[2] == 1 && p_mix->ne[3] == 1 &&
                    N >= GGML_CUDA_HC_FUSE_MIN_EMBD &&
                    N <= GGML_CUDA_HC_FUSE_MAX_EMBD * max_tok &&
                    (N % 4) == 0) {

                // 1) Try WMRN: p_wu, dst, p_mix_next, [opt_view], sum, rs, rn, out
                if (i + 7 <= cgraph->n_nodes) {
                    ggml_tensor * p_mix_next = cgraph->nodes[i + 2];
                    if (ggml_cuda_hc_fuse_mm_no_hint(p_mix_next) && p_mix_next->view_src == nullptr &&
                            p_mix_next->src[1] == dst &&
                            ggml_cuda_hc_fuse_is_f32_contig(p_mix_next) &&
                            ggml_cuda_hc_fuse_is_f32_contig(p_mix_next->src[0]) &&
                            p_mix_next->src[0]->ne[0] == GGML_CUDA_HC_FUSE_STREAMS &&
                            p_mix_next->src[0]->ne[1] == GGML_CUDA_HC_FUSE_STREAMS &&
                            p_mix_next->src[0]->ne[2] == 1 && p_mix_next->src[0]->ne[3] == 1 &&
                            p_mix_next->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && p_mix_next->ne[1] == N &&
                            p_mix_next->ne[2] == 1 && p_mix_next->ne[3] == 1) {
                        for (int has_opt = 0; has_opt <= 1; ++has_opt) {
                            const int r0 = i + 3 + has_opt;
                            if (has_opt && (r0 > cgraph->n_nodes ||
                                    !ggml_cuda_hc_fuse_is_opt_leaf_reshape(cgraph->nodes[i + 3], p_wu, dst, p_mix_next))) {
                                continue;
                            }
                            const ggml_tensor * s_chk = nullptr, * read_w = nullptr, * norm_w = nullptr;
                            ggml_tensor * out_t = nullptr;
                            int64_t E = 0, T = 0;
                            float eps = 0.0f;
                            if (!ggml_cuda_hc_fuse_match_read_tail(cgraph, r0, dst, N, s_chk, read_w, norm_w, out_t, E, T, eps, max_tok)) {
                                continue;
                            }
                            const int n_nodes = 7 + has_opt;
                            enum ggml_op ops[8];
                            int outs[4];
                            int n_outs = 0;
                            ops[0] = GGML_OP_MUL_MAT;
                            ops[1] = GGML_OP_ADD;
                            ops[2] = GGML_OP_MUL_MAT;
                            outs[n_outs++] = i + 1;
                            outs[n_outs++] = i + 2;
                            int k = 3;
                            if (has_opt) {
                                ops[k++] = GGML_OP_RESHAPE;
                                outs[n_outs++] = i + 3;
                            }
                            ops[k++] = GGML_OP_MUL_MAT;
                            ops[k++] = GGML_OP_RESHAPE;
                            ops[k++] = GGML_OP_RMS_NORM;
                            ops[k++] = GGML_OP_MUL;
                            outs[n_outs++] = r0 + 3;
                            if (ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops, outs, n_outs)) {
                                m.kind       = GGML_CUDA_HC_FUSE_WMRN;
                                m.n_nodes    = n_nodes;
                                m.n_out_idxs = n_outs;
                                for (int o = 0; o < n_outs; ++o) {
                                    m.out_idxs[o] = outs[o];
                                }
                                m.n_embd     = E;
                                m.n_tokens   = T;
                                m.n_cols     = N;
                                m.eps        = eps;
                                m.p_mix      = p_mix;
                                m.w          = w;
                                m.u          = u;
                                m.mix        = p_mix_next->src[0];
                                m.read_w     = read_w;
                                m.norm_w     = norm_w;
                                m.dst        = dst;
                                m.p_mix_next = p_mix_next;
                                m.out        = out_t;
                                return n_nodes;
                            }
                        }
                    }
                }

                // 2) Try WRN: p_wu, dst, [opt_view], sum, rs, rn, out
                if (i + 6 <= cgraph->n_nodes) {
                    for (int has_opt = 0; has_opt <= 1; ++has_opt) {
                        const int r0 = i + 2 + has_opt;
                        if (has_opt && (r0 > cgraph->n_nodes ||
                                !ggml_cuda_hc_fuse_is_opt_leaf_reshape(cgraph->nodes[i + 2], p_wu, dst, nullptr))) {
                            continue;
                        }
                        const ggml_tensor * s_chk = nullptr, * read_w = nullptr, * norm_w = nullptr;
                        ggml_tensor * out_t = nullptr;
                        int64_t E = 0, T = 0;
                        float eps = 0.0f;
                        if (!ggml_cuda_hc_fuse_match_read_tail(cgraph, r0, dst, N, s_chk, read_w, norm_w, out_t, E, T, eps, max_tok)) {
                            continue;
                        }
                        const int n_nodes = 6 + has_opt;
                        enum ggml_op ops[7];
                        int outs[3];
                        int n_outs = 0;
                        ops[0] = GGML_OP_MUL_MAT;
                        ops[1] = GGML_OP_ADD;
                        outs[n_outs++] = i + 1;
                        int k = 2;
                        if (has_opt) {
                            ops[k++] = GGML_OP_RESHAPE;
                            outs[n_outs++] = i + 2;
                        }
                        ops[k++] = GGML_OP_MUL_MAT;
                        ops[k++] = GGML_OP_RESHAPE;
                        ops[k++] = GGML_OP_RMS_NORM;
                        ops[k++] = GGML_OP_MUL;
                        outs[n_outs++] = r0 + 3;
                        if (ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops, outs, n_outs)) {
                            m.kind       = GGML_CUDA_HC_FUSE_WRN;
                            m.n_nodes    = n_nodes;
                            m.n_out_idxs = n_outs;
                            for (int o = 0; o < n_outs; ++o) {
                                m.out_idxs[o] = outs[o];
                            }
                            m.n_embd     = E;
                            m.n_tokens   = T;
                            m.n_cols     = N;
                            m.eps        = eps;
                            m.p_mix      = p_mix;
                            m.w          = w;
                            m.u          = u;
                            m.read_w     = read_w;
                            m.norm_w     = norm_w;
                            m.dst        = dst;
                            m.out        = out_t;
                            return n_nodes;
                        }
                    }
                }

                // 3) Fallback WA: p_wu, dst
                {
                    const enum ggml_op ops[2] = { GGML_OP_MUL_MAT, GGML_OP_ADD };
                    const int outs[1] = { i + 1 };
                    if (ggml_can_fuse_subgraph(cgraph, i, 2, ops, outs, 1)) {
                        m.kind        = GGML_CUDA_HC_FUSE_WA;
                        m.n_nodes     = 2;
                        m.n_out_idxs  = 1;
                        m.out_idxs[0] = i + 1;
                        m.n_cols      = N;
                        m.p_mix       = p_mix;
                        m.w           = w;
                        m.u           = u;
                        m.dst         = dst;
                        return 2;
                    }
                }
            }
        }
    }

    // --- Family B: standalone RN: sum, rs, rn, out ---
    if (i + 4 <= cgraph->n_nodes) {
        const ggml_tensor * streams = nullptr, * read_w = nullptr, * norm_w = nullptr;
        ggml_tensor * out_t = nullptr;
        int64_t E = 0, T = 0;
        float eps = 0.0f;
        if (ggml_cuda_hc_fuse_match_read_tail(cgraph, i, nullptr, 0, streams, read_w, norm_w, out_t, E, T, eps, max_tok)) {
            const enum ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int outs[1] = { i + 3 };
            if (ggml_can_fuse_subgraph(cgraph, i, 4, ops, outs, 1)) {
                m.kind        = GGML_CUDA_HC_FUSE_RN;
                m.n_nodes     = 4;
                m.n_out_idxs  = 1;
                m.out_idxs[0] = i + 3;
                m.n_embd      = E;
                m.n_tokens    = T;
                m.n_cols      = E * T;
                m.eps         = eps;
                m.streams     = streams;
                m.read_w      = read_w;
                m.norm_w      = norm_w;
                m.out         = out_t;
                return 4;
            }
        }
    }

    return 0;
}
