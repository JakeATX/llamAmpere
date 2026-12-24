#pragma once

#include "ggml.h"
#include "ggml-impl.h"
#include "hc-fuse-common.h"

#include <cmath>
#include <cstdint>
#include <cstring>

// [NANO-HC-EXT] Opt-in extended 3-stream hyper-connection residual + dual-RMSNorm +
// pre-add + post-mix + inline AI65 S128 activation prep fusion for decode/verify (T = 1..8).
// Controlled by GGML_CUDA_NANO_HC_FUSE_EXT=1 (default OFF).
//
// Extends hc-fuse.cu without modifying it, adding:
//   1. Pre-Add fusion: ADD(u_a, u_b) + RESHAPE -> p_wu + ADD(p_mix) (catches shared + latent_up)
//   2. Dual ReadNorm fusion: read_norm_0 + read_norm_1 on the same streams (catches attn_norm + shortcut)
//   3. Post-Read Mix fusion: MUL_MAT(mix[3,3], dst) immediately after read_norm_0/1 (catches WRNM/RNM)
//   4. Inline AI65 S128_256 activation prep on out0 directly from shared memory (E <= 3072, E % 256 == 0)
//
// Bit-exact vs GGML_CUDA_NANO_HC_FUSE=1 + unfused ADD + k_act_s128_rot256.

static constexpr int64_t GGML_CUDA_NANO_HC_EXT_S128_MAX_EMBD = 3072;

struct ggml_cuda_nano_hc_ext_match {
    int     n_nodes    = 0;
    int     last_out_i = 0; // node index of last output tensor (for add_alloc_dep)
    int64_t n_embd     = 0; // E
    int64_t n_tokens   = 0; // T
    int64_t n_cols     = 0; // N = E * T
    float   eps0       = 0.0f;
    float   eps1       = 0.0f;

    bool has_write   = false;
    bool has_preadd  = false;
    bool has_read1   = false;
    bool has_mix     = false;
    bool mix_is_post = false; // true when p_mix_next appears after read_norm (WRNM/RNM)

    const ggml_tensor * u_a      = nullptr; // pre-add LHS [E, T]
    const ggml_tensor * u_b      = nullptr; // pre-add RHS [E, T]
    const ggml_tensor * u        = nullptr; // direct update [1, N] when !has_preadd
    const ggml_tensor * p_mix    = nullptr; // [3, N]
    const ggml_tensor * w        = nullptr; // [1, 3]
    const ggml_tensor * streams  = nullptr; // [3, N] when !has_write
    const ggml_tensor * mix      = nullptr; // [3, 3] when has_mix
    const ggml_tensor * read_w0  = nullptr; // [3, 1]
    const ggml_tensor * norm_w0  = nullptr; // [E]
    const ggml_tensor * read_w1  = nullptr; // [3, 1] when has_read1
    const ggml_tensor * norm_w1  = nullptr; // [E] when has_read1

    ggml_tensor * dst        = nullptr; // [3, N] when has_write
    ggml_tensor * p_mix_next = nullptr; // [3, N] when has_mix
    ggml_tensor * out0       = nullptr; // [E, T]
    ggml_tensor * out1       = nullptr; // [E, T] when has_read1
};

static inline bool ggml_cuda_nano_hc_ext_parse_env(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    return strcmp(e, "1") == 0;
}

static inline bool ggml_cuda_nano_hc_ext_is_mix_of(
        const ggml_tensor * node, const ggml_tensor * streams_t, int64_t N) {
    if (!ggml_cuda_hc_fuse_mm_no_hint(node) || node->view_src != nullptr) {
        return false;
    }
    if (node->src[1] != streams_t || node->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * mix = node->src[0];
    if (!ggml_cuda_hc_fuse_is_f32_contig(node) || !ggml_cuda_hc_fuse_is_f32_contig(mix)) {
        return false;
    }
    return mix->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && mix->ne[1] == GGML_CUDA_HC_FUSE_STREAMS &&
           mix->ne[2] == 1 && mix->ne[3] == 1 &&
           node->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && node->ne[1] == N &&
           node->ne[2] == 1 && node->ne[3] == 1;
}

// Pure topology + shape matcher (safe during both graph_optimize when data==nullptr and eval).
// Matches extended HC patterns starting at ADD (pre-add) or MUL_MAT (p_wu or sum0).
// Returns total matched node count (0 if no match).
static inline int ggml_cuda_match_nano_hc_ext(
        const ggml_cgraph * cgraph, int i, ggml_cuda_nano_hc_ext_match & m) {
    m = {};
    if (cgraph == nullptr || i < 0 || i + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * n0 = cgraph->nodes[i];
    if (n0 == nullptr || n0->view_src != nullptr) {
        return 0;
    }

    enum ggml_op ops[24];
    int outs[8];
    int n_ops  = 0;
    int n_outs = 0;
    int cur    = i;

    auto push_op = [&](enum ggml_op op) -> bool {
        if (n_ops >= 24) {
            return false;
        }
        ops[n_ops++] = op;
        return true;
    };
    auto push_out = [&](int idx) -> bool {
        if (n_outs >= 8) {
            return false;
        }
        outs[n_outs++] = idx;
        return true;
    };

    const ggml_tensor * read_streams = nullptr;
    int64_t expected_cols = 0;

    // --- Optional Pre-Add: ADD(u_a, u_b) + RESHAPE(u) [+ opt leaf RESHAPE(w)] ---
    const ggml_tensor * preadd_u_rs = nullptr;
    const ggml_tensor * u_a = nullptr;
    const ggml_tensor * u_b = nullptr;
    bool has_preadd = false;

    if (n0->op == GGML_OP_ADD) {
        if (i + 8 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * u_add = n0;
        const ggml_tensor * u_rs  = cgraph->nodes[i + 1];
        if (!ggml_cuda_hc_fuse_is_f32_contig(u_add) ||
                u_add->src[0] == nullptr || u_add->src[1] == nullptr ||
                !ggml_cuda_hc_fuse_is_f32_contig(u_add->src[0]) ||
                !ggml_cuda_hc_fuse_is_f32_contig(u_add->src[1]) ||
                !ggml_are_same_shape(u_add, u_add->src[0]) ||
                !ggml_are_same_shape(u_add, u_add->src[1]) ||
                u_add->ne[2] != 1 || u_add->ne[3] != 1) {
            return 0;
        }
        const int64_t E_a = u_add->ne[0];
        const int64_t T_a = u_add->ne[1];
        if (E_a < GGML_CUDA_HC_FUSE_MIN_EMBD || E_a > GGML_CUDA_HC_FUSE_MAX_EMBD || (E_a % 4) != 0 ||
                T_a < 1 || T_a > GGML_CUDA_HC_FUSE_MAX_TOK) {
            return 0;
        }
        if (u_rs == nullptr || u_rs->op != GGML_OP_RESHAPE ||
                u_rs->src[0] != u_add || u_rs->view_src != u_add || u_rs->view_offs != 0 ||
                !ggml_cuda_hc_fuse_is_f32_contig(u_rs) ||
                u_rs->ne[0] != 1 || u_rs->ne[1] != E_a * T_a || u_rs->ne[2] != 1 || u_rs->ne[3] != 1) {
            return 0;
        }
        if (!push_op(GGML_OP_ADD) || !push_op(GGML_OP_RESHAPE)) {
            return 0;
        }
        cur = i + 2;
        if (cur < cgraph->n_nodes &&
                ggml_cuda_hc_fuse_is_opt_leaf_reshape(cgraph->nodes[cur], u_add, u_rs, nullptr)) {
            if (!push_op(GGML_OP_RESHAPE) || !push_out(cur)) {
                return 0;
            }
            cur++;
        }
        has_preadd  = true;
        preadd_u_rs = u_rs;
        u_a         = u_add->src[0];
        u_b         = u_add->src[1];
    } else if (n0->op != GGML_OP_MUL_MAT) {
        return 0;
    }

    // --- Check Write-Add: p_wu = MUL_MAT(w[1,3], u[1,N]) + dst = ADD(p_mix, p_wu) ---
    bool has_write = false;
    const ggml_tensor * p_mix = nullptr;
    const ggml_tensor * w     = nullptr;
    const ggml_tensor * u     = nullptr;
    ggml_tensor       * dst   = nullptr;
    const ggml_tensor * p_wu_node = nullptr;

    if (cur + 2 <= cgraph->n_nodes &&
            ggml_cuda_hc_fuse_mm_no_hint(cgraph->nodes[cur]) &&
            cgraph->nodes[cur]->view_src == nullptr &&
            cgraph->nodes[cur + 1]->op == GGML_OP_ADD) {
        const ggml_tensor * p_wu = cgraph->nodes[cur];
        ggml_tensor       * d    = cgraph->nodes[cur + 1];
        const ggml_tensor * wt   = p_wu->src[0];
        const ggml_tensor * ut   = p_wu->src[1];
        if (d->view_src == nullptr &&
                ggml_cuda_hc_fuse_is_f32_contig(p_wu) && ggml_cuda_hc_fuse_is_f32_contig(d) &&
                ggml_cuda_hc_fuse_is_f32_contig(wt) && ggml_cuda_hc_fuse_is_f32_contig(ut) &&
                wt->ne[0] == 1 && wt->ne[1] == GGML_CUDA_HC_FUSE_STREAMS && wt->ne[2] == 1 && wt->ne[3] == 1 &&
                ut->ne[0] == 1 && ut->ne[2] == 1 && ut->ne[3] == 1 &&
                (!has_preadd || ut == preadd_u_rs) &&
                p_wu->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && p_wu->ne[1] == ut->ne[1] &&
                p_wu->ne[2] == 1 && p_wu->ne[3] == 1 &&
                d->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && d->ne[1] == ut->ne[1] &&
                d->ne[2] == 1 && d->ne[3] == 1) {
            const int64_t N = ut->ne[1];
            const ggml_tensor * pm = nullptr;
            if (d->src[0] == p_wu && d->src[1] != p_wu) {
                pm = d->src[1];
            } else if (d->src[1] == p_wu && d->src[0] != p_wu) {
                pm = d->src[0];
            }
            if (pm != nullptr && ggml_cuda_hc_fuse_is_f32_contig(pm) &&
                    pm->ne[0] == GGML_CUDA_HC_FUSE_STREAMS && pm->ne[1] == N &&
                    pm->ne[2] == 1 && pm->ne[3] == 1 &&
                    N >= GGML_CUDA_HC_FUSE_MIN_EMBD &&
                    N <= GGML_CUDA_HC_FUSE_MAX_EMBD * GGML_CUDA_HC_FUSE_MAX_TOK &&
                    (N % 4) == 0) {
                has_write     = true;
                p_mix         = pm;
                w             = wt;
                u             = has_preadd ? nullptr : ut;
                dst           = d;
                p_wu_node     = p_wu;
                read_streams  = d;
                expected_cols = N;
                if (!push_op(GGML_OP_MUL_MAT) || !push_op(GGML_OP_ADD) || !push_out(cur + 1)) {
                    return 0;
                }
                cur += 2;
            }
        }
    }

    if (has_preadd && !has_write) {
        return 0;
    }

    // --- Optional Pre-Read Mix (WMRN style): p_mix_next = MUL_MAT(mix[3,3], dst) ---
    bool has_mix     = false;
    bool mix_is_post = false;
    const ggml_tensor * mix_w      = nullptr;
    ggml_tensor       * p_mix_next = nullptr;
    int                 last_out_i = has_write ? (cur - 1) : -1;

    if (has_write && cur < cgraph->n_nodes &&
            ggml_cuda_nano_hc_ext_is_mix_of(cgraph->nodes[cur], dst, expected_cols)) {
        has_mix     = true;
        mix_is_post = false;
        p_mix_next  = cgraph->nodes[cur];
        mix_w       = p_mix_next->src[0];
        if (!push_op(GGML_OP_MUL_MAT) || !push_out(cur)) {
            return 0;
        }
        last_out_i = cur;
        cur++;
    }

    // --- Mandatory Read-Norm 0 ---
    if (has_write && cur < cgraph->n_nodes &&
            ggml_cuda_hc_fuse_is_opt_leaf_reshape(cgraph->nodes[cur], p_wu_node, dst, p_mix_next)) {
        if (!push_op(GGML_OP_RESHAPE) || !push_out(cur)) {
            return 0;
        }
        cur++;
    }
    const ggml_tensor * streams0 = nullptr;
    const ggml_tensor * read_w0  = nullptr;
    const ggml_tensor * norm_w0  = nullptr;
    ggml_tensor       * out0     = nullptr;
    int64_t E = 0, T = 0;
    float eps0 = 0.0f;
    if (!ggml_cuda_hc_fuse_match_read_tail(
            cgraph, cur, read_streams, expected_cols, streams0, read_w0, norm_w0, out0, E, T, eps0)) {
        return 0;
    }
    if (!push_op(GGML_OP_MUL_MAT) || !push_op(GGML_OP_RESHAPE) ||
            !push_op(GGML_OP_RMS_NORM) || !push_op(GGML_OP_MUL) || !push_out(cur + 3)) {
        return 0;
    }
    last_out_i    = cur + 3;
    read_streams  = streams0;
    expected_cols = E * T;
    cur += 4;

    // Helper to validate the current match state with ggml_can_fuse_subgraph
    auto can_commit = [&](int n_op_cnt, int n_out_cnt) -> bool {
        return ggml_can_fuse_subgraph(cgraph, i, n_op_cnt, ops, outs, n_out_cnt);
    };

    // Save baseline (Write+RN0 or RN0) before greedily trying RN1 and/or Post-Mix
    if (!can_commit(n_ops, n_outs)) {
        return 0;
    }

    // --- Optional Read-Norm 1 (same streams, e.g., attn_norm + shortcut) ---
    bool has_read1 = false;
    const ggml_tensor * read_w1 = nullptr;
    const ggml_tensor * norm_w1 = nullptr;
    ggml_tensor       * out1    = nullptr;
    float eps1 = 0.0f;
    {
        int try_cur   = cur;
        int try_n_ops = n_ops;
        int try_n_out = n_outs;
        bool opt_ok   = true;
        if (try_cur < cgraph->n_nodes &&
                ggml_cuda_hc_fuse_is_opt_leaf_reshape(cgraph->nodes[try_cur], p_wu_node, dst, out0)) {
            if (try_n_ops < 24 && try_n_out < 8) {
                ops[try_n_ops++]  = GGML_OP_RESHAPE;
                outs[try_n_out++] = try_cur;
                try_cur++;
            } else {
                opt_ok = false;
            }
        }
        const ggml_tensor * s1 = nullptr, * rw1 = nullptr, * nw1 = nullptr;
        ggml_tensor * o1 = nullptr;
        int64_t E1 = 0, T1 = 0;
        float e1 = 0.0f;
        if (opt_ok && try_n_ops + 4 <= 24 && try_n_out + 1 <= 8 &&
                ggml_cuda_hc_fuse_match_read_tail(
                    cgraph, try_cur, read_streams, expected_cols, s1, rw1, nw1, o1, E1, T1, e1) &&
                E1 == E && T1 == T) {
            ops[try_n_ops++]  = GGML_OP_MUL_MAT;
            ops[try_n_ops++]  = GGML_OP_RESHAPE;
            ops[try_n_ops++]  = GGML_OP_RMS_NORM;
            ops[try_n_ops++]  = GGML_OP_MUL;
            outs[try_n_out++] = try_cur + 3;
            if (can_commit(try_n_ops, try_n_out)) {
                has_read1  = true;
                read_w1    = rw1;
                norm_w1    = nw1;
                out1       = o1;
                eps1       = e1;
                n_ops      = try_n_ops;
                n_outs     = try_n_out;
                last_out_i = try_cur + 3;
                cur        = try_cur + 4;
            }
        }
    }

    // --- Optional Post-Read Mix (WRNM / RNM): p_mix_next = MUL_MAT(mix[3,3], read_streams) ---
    if (!has_mix && cur < cgraph->n_nodes && n_ops + 1 <= 24 && n_outs + 1 <= 8 &&
            ggml_cuda_nano_hc_ext_is_mix_of(cgraph->nodes[cur], read_streams, expected_cols)) {
        ops[n_ops]   = GGML_OP_MUL_MAT;
        outs[n_outs] = cur;
        if (can_commit(n_ops + 1, n_outs + 1)) {
            has_mix     = true;
            mix_is_post = true;
            p_mix_next  = cgraph->nodes[cur];
            mix_w       = p_mix_next->src[0];
            n_ops++;
            n_outs++;
            last_out_i = cur;
            cur++;
        }
    }

    m.n_nodes     = n_ops;
    m.last_out_i  = last_out_i;
    m.n_embd      = E;
    m.n_tokens    = T;
    m.n_cols      = expected_cols;
    m.eps0        = eps0;
    m.eps1        = eps1;
    m.has_write   = has_write;
    m.has_preadd  = has_preadd;
    m.has_read1   = has_read1;
    m.has_mix     = has_mix;
    m.mix_is_post = mix_is_post;
    m.u_a         = u_a;
    m.u_b         = u_b;
    m.u           = u;
    m.p_mix       = p_mix;
    m.w           = w;
    m.streams     = has_write ? nullptr : read_streams;
    m.mix         = mix_w;
    m.read_w0     = read_w0;
    m.norm_w0     = norm_w0;
    m.read_w1     = read_w1;
    m.norm_w1     = norm_w1;
    m.dst         = dst;
    m.p_mix_next  = p_mix_next;
    m.out0        = out0;
    m.out1        = out1;
    return n_ops;
}

// Host reference matching k_nano_hc_ext bit-for-bit (modulo IEEE float reduction tree order).
static inline void ggml_cuda_nano_hc_ext_host_emu(
        const float * u_a,
        const float * u_b,
        const float * u,
        const float * p_mix,
        const float * w,
        const float * streams_in,
        const float * mix,
        const float * read_w0,
        const float * norm_w0,
        const float * read_w1,
        const float * norm_w1,
        float       * dst,
        float       * p_mix_next,
        float       * out0,
        float       * out1,
        int           E,
        int           T,
        float         eps0,
        float         eps1,
        bool          has_write,
        bool          has_preadd,
        bool          has_read1,
        bool          has_mix) {
    constexpr int S = GGML_CUDA_HC_FUSE_STREAMS;
    for (int tok = 0; tok < T; ++tok) {
        const int base_col = tok * E;
        double sum_sq0 = 0.0;
        double sum_sq1 = 0.0;
        for (int e = 0; e < E; ++e) {
            const int col = base_col + e;
            const int off = col * S;
            float d0, d1, d2;
            if (has_write) {
                const float ue = has_preadd ? (u_a[col] + u_b[col]) : u[col];
                d0 = p_mix[off + 0] + w[0] * ue;
                d1 = p_mix[off + 1] + w[1] * ue;
                d2 = p_mix[off + 2] + w[2] * ue;
                dst[off + 0] = d0;
                dst[off + 1] = d1;
                dst[off + 2] = d2;
            } else {
                d0 = streams_in[off + 0];
                d1 = streams_in[off + 1];
                d2 = streams_in[off + 2];
            }
            if (has_mix) {
                p_mix_next[off + 0] = mix[0] * d0 + mix[1] * d1 + mix[2] * d2;
                p_mix_next[off + 1] = mix[3] * d0 + mix[4] * d1 + mix[5] * d2;
                p_mix_next[off + 2] = mix[6] * d0 + mix[7] * d1 + mix[8] * d2;
            }
            const float y0 = read_w0[0] * d0 + read_w0[1] * d1 + read_w0[2] * d2;
            out0[col] = y0;
            sum_sq0 += (double) y0 * (double) y0;
            if (has_read1) {
                const float y1 = read_w1[0] * d0 + read_w1[1] * d1 + read_w1[2] * d2;
                out1[col] = y1;
                sum_sq1 += (double) y1 * (double) y1;
            }
        }
        const float scale0 = 1.0f / std::sqrt((float) (sum_sq0 / (double) E) + eps0);
        const float scale1 = has_read1 ? (1.0f / std::sqrt((float) (sum_sq1 / (double) E) + eps1)) : 0.0f;
        for (int e = 0; e < E; ++e) {
            const int col = base_col + e;
            out0[col] = (scale0 * out0[col]) * norm_w0[e];
            if (has_read1) {
                out1[col] = (scale1 * out1[col]) * norm_w1[e];
            }
        }
    }
}
