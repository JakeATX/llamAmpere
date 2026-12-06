// [MTP-DRAFT-FAST] Opt-in fast MTP draft-step fusion kernels (GGML_CUDA_MTP_DRAFT_FAST=1, default OFF).
//
// 1. Fused Q4_0 Shortlist LM Head GEMV + Top-K + Device-Side Sampling:
//    - Stage 1 (G <= 256 CTAs x 256 thr): cooperates to quantize x[0..K-1] to q8_1 in shared memory
//      (bit-identical to quantize_row_q8_1_cuda), computes Q4_0 x Q8_1 dot products via vec_dot_q4_0_q8_1
//      (1-warp per-row reduction order differs from mmvq's multi-warp split), and reduces each CTA's
//      rows to exact top-k (k <= 64) via shared-memory bitonic sort.
//    - Stage 2 (1 CTA x 256 thr): threshold-pruned wave-batched reduction of G * k L2-resident partial
//      candidates to global top-k in descending value order (smaller-index tie-break via
//      topk_ampere_ord_key, normalizing NaNs below -Inf and collapsing -0.0f to +0.0f), then emits:
//        * Mode A (chained MTP): llama_mtp_chain_sample_graph sampling epilogue -> id_dst [+ row_dst]
//        * Mode B (sequential MTP): top_k [+ mapped candidates] + gathered logits in descending order
//    - Zero global atomic-arrival synchronization (100% CUDA-graph capture/replay safe across any stream).
//
// 2. Fused mtp_chain pool_cells Live-Masking (range-mask 16->1, F16-mask 9->1, 0 ULP).
//
// 3. Fused QSA Store (FILL(0) + CONCAT(k_raw, pzero) + SET_ROWS -> 1 launch, 0 ULP).

#include "mtp-draft-fast.cuh"
#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "top-k-ampere.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static bool mtp_draft_fast_env_on(const char * v) {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
        strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 || strcmp(v, "no") == 0 || strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

static std::atomic<uint64_t> g_mtp_draft_fast_fires{0};

uint64_t ggml_cuda_mtp_draft_fast_fire_count() {
    return g_mtp_draft_fast_fires.load(std::memory_order_relaxed);
}

bool ggml_cuda_mtp_draft_fast_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return mtp_draft_fast_env_on(getenv("GGML_CUDA_MTP_DRAFT_FAST"));
#else
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int MTP_HEAD_K_MAX        = 64;
constexpr int MTP_HEAD_MAX_DIM_K    = 8192;
constexpr int MTP_HEAD_MAX_GRID     = 256;
constexpr int MTP_HEAD_BLOCK        = 256;

static bool is_view_or_reshape_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool is_reshape_of(const ggml_tensor * t, const ggml_tensor * base) {
    return t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] == base;
}

static bool is_view_of(const ggml_tensor * t, const ggml_tensor * base, size_t offs) {
    return t != nullptr && t->op == GGML_OP_VIEW && t->src[0] == base && t->view_offs == offs;
}

static bool is_unary_op(const ggml_tensor * t, ggml_unary_op uop) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == uop;
}

static bool is_cast_of(const ggml_tensor * t, const ggml_tensor * src, ggml_type dst_type) {
    return t != nullptr && t->op == GGML_OP_CPY && t->type == dst_type && t->src[0] == src;
}

static bool is_plain_softmax(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_SOFT_MAX || t->src[1] != nullptr || t->src[2] != nullptr) {
        return false;
    }
    float scale = 0.0f;
    float max_bias = 0.0f;
    std::memcpy(&scale,    (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&max_bias, (const float *) t->op_params + 1, sizeof(float));
    return scale == 1.0f && max_bias == 0.0f;
}

static bool is_scale_bias(const ggml_tensor * t, float want_s, float want_b) {
    if (t == nullptr || t->op != GGML_OP_SCALE) {
        return false;
    }
    float s = 0.0f;
    float b = 0.0f;
    std::memcpy(&s, (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    return s == want_s && b == want_b;
}

static bool is_clamp_01(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_CLAMP) {
        return false;
    }
    float lo = 0.0f;
    float hi = 0.0f;
    std::memcpy(&lo, (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&hi, (const float *) t->op_params + 1, sizeof(float));
    return lo == 0.0f && hi == 1.0f;
}

static bool is_fill_val(const ggml_tensor * t, float want) {
    if (t == nullptr || t->op != GGML_OP_FILL) {
        return false;
    }
    float v = 0.0f;
    std::memcpy(&v, (const float *) t->op_params + 0, sizeof(float));
    return v == want;
}

static bool is_contiguous_1d_or_2d(const ggml_tensor * t) {
    return t != nullptr && ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1;
}

static const ggml_tensor * base_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return pa < pb + nb && pb < pa + na;
}

using mtp_is_local_fn = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);

static bool check_cuda_local(const ggml_backend_cuda_context * ctx, mtp_is_local_fn is_local, const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    if (ctx == nullptr || is_local == nullptr) {
        return true;
    }
    return is_local(*ctx, t);
}

// Verify contiguity of owned_compute within [i, end_idx] and that no non-exposed owned compute node
// (or view of one) is marked OUTPUT or consumed outside [i, end_idx].
static bool verify_subgraph_closed(
        const ggml_cgraph *                       cgraph,
        int                                       i,
        int                                       end_idx,
        const std::unordered_set<const ggml_tensor *> & owned_compute,
        const std::unordered_set<const ggml_tensor *> & exposed_outputs) {
    size_t n_owned_seen = 0;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr || is_view_or_reshape_op(t->op)) {
            continue;
        }
        if (owned_compute.count(t) == 0) {
            return false;
        }
        ++n_owned_seen;
    }
    if (n_owned_seen != owned_compute.size()) {
        return false;
    }

    std::unordered_map<const ggml_tensor *, int> internal_uses;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr) {
                ++internal_uses[t->src[s]];
            }
        }
    }

    const bool has_use_counts = (cgraph->use_counts != nullptr && cgraph->visited_hash_set.size > 0);
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr || t->op == GGML_OP_NONE) {
            continue;
        }
        const ggml_tensor * base = base_tensor(t);
        if (owned_compute.count(base) == 0 || exposed_outputs.count(base) != 0) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        if (has_use_counts) {
            const size_t pos_h = ggml_hash_find(&cgraph->visited_hash_set, t);
            if (pos_h == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos_h)) {
                return false;
            }
            const int total = cgraph->use_counts[pos_h];
            const auto it = internal_uses.find(t);
            const int intern = (it != internal_uses.end()) ? it->second : 0;
            if (total != intern) {
                return false;
            }
        }
    }
    // Always run base_tensor forward scan as a backstop (catches op-less ggml_view_tensor leaves).
    for (int m = end_idx + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * base = base_tensor(src);
            if (owned_compute.count(base) != 0 && exposed_outputs.count(base) == 0) {
                return false;
            }
        }
    }
    return true;
}

// Check if a tensor (or any view of it within [i, end_idx]) has any use outside [i, end_idx] or OUTPUT flag.
static bool tensor_is_exposed_outside(
        const ggml_cgraph * cgraph,
        int                 i,
        int                 end_idx,
        const ggml_tensor * target) {
    if (target == nullptr) {
        return false;
    }
    if (target->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return true;
    }
    std::unordered_map<const ggml_tensor *, int> internal_uses;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) {
                ++internal_uses[t->src[s]];
            }
        }
    }
    const bool has_use_counts = (cgraph->use_counts != nullptr && cgraph->visited_hash_set.size > 0);
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t || base_tensor(t) != target) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return true;
        }
        if (has_use_counts) {
            const size_t pos_h = ggml_hash_find(&cgraph->visited_hash_set, t);
            if (pos_h == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos_h)) {
                return true;
            }
            const int total = cgraph->use_counts[pos_h];
            const auto it = internal_uses.find(t);
            const int intern = (it != internal_uses.end()) ? it->second : 0;
            if (total != intern) {
                return true;
            }
        }
    }
    // Always run base_tensor forward scan as a backstop (catches op-less ggml_view_tensor leaves).
    for (int m = end_idx + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && base_tensor(t->src[s]) == target) {
                return true;
            }
        }
    }
    return false;
}

// =================================================================================================
// 1. Fused Q4_0 Shortlist LM Head GEMV + Top-K + Chain Sample / Sequential Gather
// =================================================================================================

struct mtp_head_topk_match {
    int     end_idx        = -1;
    int32_t k              = 0;
    bool    is_chain       = false; // true = Mode A (chain_sample), false = Mode B (sequential top_k + gather)
    bool    has_row        = false; // Mode A: row_dst present
    bool    raw_candidates = false; // Mode A: matched raw_candidates=true graph variant in row_dst

    const ggml_tensor * w      = nullptr; // Q4_0 [K, N]
    const ggml_tensor * x      = nullptr; // F32  [K, 1]
    const ggml_tensor * samp   = nullptr; // Mode A: F32 [>=3]
    const ggml_tensor * u      = nullptr; // Mode A: F32 [1]
    const ggml_tensor * id_map = nullptr; // optional I32 [N]

    // Exposed outputs:
    ggml_tensor * id_dst     = nullptr; // Mode A: I32 [1, 1]
    ggml_tensor * row_dst    = nullptr; // Mode A: optional F32 [2 + 2*k, 1]
    ggml_tensor * topk_dst   = nullptr; // Mode B: optional I32 [k, 1] (when cand itself is exposed)
    ggml_tensor * cands_dst  = nullptr; // Mode B: optional I32 [1, k] or [k, 1] mapped via id_map
    ggml_tensor * logits_dst = nullptr; // Mode B: F32 [1, k] or [k, 1] gathered logits
};

static bool match_mtp_head_topk(
        const ggml_backend_cuda_context * ctx,
        mtp_is_local_fn                   is_local,
        const ggml_cgraph *               cgraph,
        int                               i,
        bool                              check_ptrs,
        mtp_head_topk_match &             out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * logits = cgraph->nodes[i];
    if (logits == nullptr || logits->op != GGML_OP_MUL_MAT || logits->type != GGML_TYPE_F32 ||
            logits->view_src != nullptr || (logits->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            logits->src[0] == nullptr || logits->src[1] == nullptr ||
            logits->src[2] != nullptr || logits->src[3] != nullptr ||
            !ggml_is_contiguous(logits) ||
            logits->ne[1] != 1 || logits->ne[2] != 1 || logits->ne[3] != 1) {
        return false;
    }
    // Decline Hadamard-hinted or non-default precision matmuls.
    if (ggml_get_op_params_i32(logits, 1) != 0) {
        return false;
    }

    const ggml_tensor * w = logits->src[0];
    const ggml_tensor * x = logits->src[1];
    if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
            w->ne[2] != 1 || w->ne[3] != 1 ||
            x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[0] != x->ne[0] || logits->ne[0] != w->ne[1]) {
        return false;
    }

    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    if (K < 256 || K > MTP_HEAD_MAX_DIM_K || (K % QK4_0) != 0 || N < 4096 || N > 262144) {
        return false;
    }
    if (check_ptrs && (!check_cuda_local(ctx, is_local, w) || !check_cuda_local(ctx, is_local, x) || !w->data || !x->data)) {
        return false;
    }

    // Find immediately following TOP_K(logits, k) (allowing only view/reshape wrappers of logits).
    int tk_idx = -1;
    ggml_tensor * cand = nullptr;
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 8); ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t == nullptr) {
            return false;
        }
        if (is_view_or_reshape_op(t->op)) {
            continue;
        }
        if (t->op == GGML_OP_TOP_K && t->type == GGML_TYPE_I32 && t->view_src == nullptr &&
                ggml_is_contiguous(t) && t->ne[0] >= 1 && t->ne[0] <= MTP_HEAD_K_MAX &&
                t->ne[0] <= N && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
                t->src[0] != nullptr && base_tensor(t->src[0]) == logits &&
                ggml_is_contiguous(t->src[0]) && t->src[0]->ne[0] == N && t->src[0]->ne[1] == 1) {
            tk_idx = j;
            cand   = t;
        }
        break;
    }
    if (tk_idx < 0 || cand == nullptr) {
        return false;
    }
    const int32_t k = (int32_t) cand->ne[0];

    // Next compute node after TOP_K: distinguish Mode A (chain_sample) vs Mode B (sequential gather).
    int next_idx = -1;
    for (int j = tk_idx + 1; j < std::min(cgraph->n_nodes, tk_idx + 8); ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == nullptr) {
            break;
        }
        if (is_view_or_reshape_op(t->op)) {
            continue;
        }
        next_idx = j;
        break;
    }
    if (next_idx < 0) {
        return false;
    }

    // --- Try Mode A: llama_mtp_chain_sample_graph starting at lk_0 = GET_ROWS(reshape(logits), cand) ---
    {
        const ggml_tensor * lk_0 = cgraph->nodes[next_idx];
        if (lk_0 != nullptr && lk_0->op == GGML_OP_GET_ROWS && lk_0->type == GGML_TYPE_F32 &&
                lk_0->ne[0] == 1 && lk_0->ne[1] == k && lk_0->ne[2] == 1 && lk_0->ne[3] == 1 &&
                ggml_is_contiguous(lk_0) && lk_0->src[1] == cand &&
                is_reshape_of(lk_0->src[0], logits) &&
                lk_0->src[0]->ne[0] == 1 && lk_0->src[0]->ne[1] == N) {
            const int max_scan = std::min(cgraph->n_nodes, next_idx + 72);

            int id_idx = -1;
            ggml_tensor * id_node = nullptr;
            const ggml_tensor * lk     = nullptr;
            const ggml_tensor * ls     = nullptr;
            const ggml_tensor * ids    = nullptr;
            const ggml_tensor * pick   = nullptr;
            const ggml_tensor * samp   = nullptr;
            const ggml_tensor * u_node = nullptr;
            const ggml_tensor * id_map = nullptr;
            std::unordered_set<const ggml_tensor *> owned_compute;

            for (int j = next_idx + 1; j < max_scan; ++j) {
                ggml_tensor * cand_id = cgraph->nodes[j];
                if (cand_id == nullptr || cand_id->op != GGML_OP_GET_ROWS || cand_id->type != GGML_TYPE_I32 ||
                        cand_id->ne[0] != 1 || cand_id->ne[1] != 1 || cand_id->ne[2] != 1 || cand_id->ne[3] != 1 ||
                        !ggml_is_contiguous(cand_id)) {
                    continue;
                }
                const ggml_tensor * c_ids  = cand_id->src[0];
                const ggml_tensor * pick_i = cand_id->src[1];
                if (c_ids == nullptr || pick_i == nullptr || pick_i->op != GGML_OP_RESHAPE) { continue; }
                const ggml_tensor * pick_i32 = pick_i->src[0];
                if (pick_i32 == nullptr || pick_i32->op != GGML_OP_CPY || pick_i32->type != GGML_TYPE_I32) { continue; }
                const ggml_tensor * c_pick = pick_i32->src[0];
                if (c_pick == nullptr || c_pick->op != GGML_OP_SUM_ROWS || c_pick->type != GGML_TYPE_F32 ||
                        c_pick->ne[0] != 1 || c_pick->ne[1] != 1) { continue; }
                const ggml_tensor * below = c_pick->src[0];
                if (!is_unary_op(below, GGML_UNARY_OP_STEP)) { continue; }
                const ggml_tensor * cdf_n = below->src[0];
                if (!is_unary_op(cdf_n, GGML_UNARY_OP_NEG)) { continue; }
                const ggml_tensor * cdf_m = cdf_n->src[0];
                if (cdf_m == nullptr || cdf_m->op != GGML_OP_SUB) { continue; }
                const ggml_tensor * cdf = cdf_m->src[0];
                const ggml_tensor * thr = cdf_m->src[1];
                if (cdf == nullptr || cdf->op != GGML_OP_CUMSUM || thr == nullptr || thr->op != GGML_OP_MUL) { continue; }
                const ggml_tensor * u_2d = thr->src[0];
                const ggml_tensor * tot  = thr->src[1];
                if (u_2d == nullptr || u_2d->op != GGML_OP_RESHAPE || u_2d->src[0] == nullptr ||
                        !is_view_of(tot, cdf, (size_t) (k - 1) * sizeof(float)) ||
                        tot->ne[0] != 1 || tot->ne[1] != 1) { continue; }
                const ggml_tensor * c_u = u_2d->src[0];
                if (c_u->type != GGML_TYPE_F32 || c_u->ne[0] != 1 || c_u->ne[1] != 1 || !is_contiguous_1d_or_2d(c_u)) { continue; }

                const ggml_tensor * pt = cdf->src[0];
                if (!is_plain_softmax(pt)) { continue; }
                const ggml_tensor * lt = pt->src[0];
                if (lt == nullptr || lt->op != GGML_OP_ADD) { continue; }
                const ggml_tensor * ls_t   = lt->src[0];
                const ggml_tensor * mask_v = lt->src[1];
                if (ls_t == nullptr || ls_t->op != GGML_OP_MUL || !is_scale_bias(mask_v, 1e30f, -1e30f)) { continue; }
                const ggml_tensor * c_ls  = ls_t->src[0];
                const ggml_tensor * inv_t = ls_t->src[1];
                const ggml_tensor * keep  = mask_v->src[0];
                if (c_ls == nullptr || keep == nullptr || keep->op != GGML_OP_MUL) { continue; }

                const ggml_tensor * keep_p = keep->src[0];
                const ggml_tensor * keep_m = keep->src[1];
                if (!is_unary_op(keep_p, GGML_UNARY_OP_STEP) || !is_unary_op(keep_m, GGML_UNARY_OP_STEP)) { continue; }
                const ggml_tensor * excl_n = keep_p->src[0];
                if (!is_unary_op(excl_n, GGML_UNARY_OP_NEG)) { continue; }
                const ggml_tensor * excl_m = excl_n->src[0];
                if (excl_m == nullptr || excl_m->op != GGML_OP_SUB) { continue; }
                const ggml_tensor * excl  = excl_m->src[0];
                const ggml_tensor * top_p = excl_m->src[1];
                if (excl == nullptr || excl->op != GGML_OP_SUB) { continue; }
                const ggml_tensor * c1 = excl->src[0];
                const ggml_tensor * p1 = excl->src[1];
                if (c1 == nullptr || c1->op != GGML_OP_CUMSUM || c1->src[0] != p1 ||
                        !is_plain_softmax(p1) || p1->src[0] != c_ls) { continue; }

                const ggml_tensor * d1 = keep_m->src[0];
                if (d1 == nullptr || d1->op != GGML_OP_SUB) { continue; }
                const ggml_tensor * d0    = d1->src[0];
                const ggml_tensor * lminp = d1->src[1];
                if (d0 == nullptr || d0->op != GGML_OP_SUB || d0->src[0] != c_ls) { continue; }
                const ggml_tensor * l0 = d0->src[1];
                if (!is_view_of(l0, c_ls, 0) || l0->ne[0] != 1 || l0->ne[1] != 1) { continue; }

                if (inv_t == nullptr || inv_t->op != GGML_OP_VIEW || inv_t->view_offs != 0 || inv_t->ne[0] != 1) { continue; }
                const ggml_tensor * c_samp = inv_t->src[0];
                if (c_samp == nullptr || c_samp->type != GGML_TYPE_F32 || c_samp->ne[0] < 3 ||
                        !is_contiguous_1d_or_2d(c_samp) ||
                        !is_view_of(top_p, c_samp, 1 * sizeof(float)) || top_p->ne[0] != 1 ||
                        !is_view_of(lminp, c_samp, 2 * sizeof(float)) || lminp->ne[0] != 1) { continue; }

                if (c_ls->op != GGML_OP_RESHAPE || c_ls->ne[0] != k || c_ls->ne[1] != 1) { continue; }
                const ggml_tensor * ls_0 = c_ls->src[0];
                if (ls_0 == nullptr || ls_0->op != GGML_OP_GET_ROWS || ls_0->ne[0] != 1 || ls_0->ne[1] != k) { continue; }
                const ggml_tensor * lk_r = ls_0->src[0];
                const ggml_tensor * ord  = ls_0->src[1];
                if (lk_r == nullptr || lk_r->op != GGML_OP_RESHAPE || ord == nullptr ||
                        ord->op != GGML_OP_ARGSORT || ord->op_params[0] != GGML_SORT_ORDER_DESC) { continue; }
                const ggml_tensor * c_lk = lk_r->src[0];
                if (!is_reshape_of(c_lk, lk_0) || ord->src[0] != c_lk || c_lk->ne[0] != k || c_lk->ne[1] != 1) { continue; }

                const ggml_tensor * pos = nullptr;
                const ggml_tensor * c_id_map = nullptr;
                if (c_ids->op == GGML_OP_GET_ROWS && c_ids->src[1] == ord && is_reshape_of(c_ids->src[0], cand)) {
                    pos = c_ids;
                } else if (c_ids->op == GGML_OP_GET_ROWS && c_ids->type == GGML_TYPE_I32 &&
                        c_ids->ne[0] == 1 && c_ids->ne[1] == k &&
                        c_ids->src[0] != nullptr && c_ids->src[0]->op == GGML_OP_RESHAPE &&
                        c_ids->src[1] != nullptr && c_ids->src[1]->op == GGML_OP_RESHAPE) {
                    c_id_map = c_ids->src[0]->src[0];
                    pos = c_ids->src[1]->src[0];
                    if (c_id_map == nullptr || c_id_map->type != GGML_TYPE_I32 ||
                            c_id_map->ne[0] != N || c_id_map->ne[1] != 1 || !is_contiguous_1d_or_2d(c_id_map) ||
                            pos == nullptr || pos->op != GGML_OP_GET_ROWS || pos->src[1] != ord ||
                            !is_reshape_of(pos->src[0], cand)) {
                        continue;
                    }
                } else {
                    continue;
                }

                id_idx  = j;
                id_node = cand_id;
                lk      = c_lk;
                ls      = c_ls;
                ids     = c_ids;
                pick    = c_pick;
                samp    = c_samp;
                u_node  = c_u;
                id_map  = c_id_map;

                owned_compute = {
                    logits, cand,
                    lk_0, ord, ls_0, pos, c_ids,
                    p1, c1, excl, excl_m, excl_n, keep_p,
                    d0, d1, keep_m, keep, ls_t, mask_v, lt,
                    pt, cdf, thr, cdf_m, cdf_n, below, c_pick, pick_i32, cand_id
                };
                break;
            }

            if (id_idx >= 0) {
                int end_idx = id_idx;
                ggml_tensor * row_node = nullptr;
                bool raw_candidates = false;
                for (int j = id_idx + 1; j < max_scan; ++j) {
                    ggml_tensor * cand_row = cgraph->nodes[j];
                    if (cand_row == nullptr || cand_row->op != GGML_OP_CONCAT || cand_row->type != GGML_TYPE_F32 ||
                            cand_row->op_params[0] != 0 || cand_row->ne[0] != 2 + 2 * k || cand_row->ne[1] != 1 ||
                            cand_row->ne[2] != 1 || cand_row->ne[3] != 1 || !ggml_is_contiguous(cand_row)) {
                        continue;
                    }
                    const ggml_tensor * head = cand_row->src[0];
                    const ggml_tensor * tail = cand_row->src[1];
                    if (head == nullptr || head->op != GGML_OP_CONCAT || head->op_params[0] != 0 ||
                            !is_cast_of(head->src[0], id_node, GGML_TYPE_F32) || head->src[1] != pick ||
                            tail == nullptr || tail->op != GGML_OP_CONCAT || tail->op_params[0] != 0) {
                        continue;
                    }
                    const ggml_tensor * idsf   = tail->src[0];
                    const ggml_tensor * lg_pay = tail->src[1];
                    bool c_raw = false;
                    if (lg_pay == lk) {
                        c_raw = true;
                    } else if (lg_pay == ls) {
                        c_raw = false;
                    } else {
                        continue;
                    }
                    if (idsf == nullptr || idsf->op != GGML_OP_RESHAPE || idsf->ne[0] != k || idsf->ne[1] != 1) {
                        continue;
                    }
                    const ggml_tensor * idsf_0 = idsf->src[0];
                    if (idsf_0 == nullptr || idsf_0->op != GGML_OP_CPY || idsf_0->type != GGML_TYPE_F32) {
                        continue;
                    }
                    const ggml_tensor * payload_ids = idsf_0->src[0];
                    bool payload_ok = false;
                    const ggml_tensor * extra_payload_op = nullptr;
                    if (c_raw) {
                        if (id_map == nullptr) {
                            payload_ok = (payload_ids == cand);
                        } else if (payload_ids != nullptr && payload_ids->op == GGML_OP_GET_ROWS &&
                                payload_ids->type == GGML_TYPE_I32 && payload_ids->ne[0] == 1 && payload_ids->ne[1] == k &&
                                is_reshape_of(payload_ids->src[0], id_map) && is_reshape_of(payload_ids->src[1], cand)) {
                            payload_ok = true;
                            extra_payload_op = payload_ids;
                        }
                    } else {
                        payload_ok = (payload_ids == ids);
                    }
                    if (!payload_ok) {
                        continue;
                    }

                    end_idx = j;
                    row_node = cand_row;
                    raw_candidates = c_raw;
                    owned_compute.insert(head->src[0]);
                    owned_compute.insert(head);
                    owned_compute.insert(idsf_0);
                    owned_compute.insert(tail);
                    owned_compute.insert(cand_row);
                    if (extra_payload_op != nullptr) {
                        owned_compute.insert(extra_payload_op);
                    }
                    break;
                }

                std::unordered_set<const ggml_tensor *> exposed;
                exposed.insert(id_node);
                if (row_node != nullptr) {
                    exposed.insert(row_node);
                }
                if (verify_subgraph_closed(cgraph, i, end_idx, owned_compute, exposed)) {
                    if (check_ptrs) {
                        if (!samp->data || !u_node->data || !id_node->data ||
                                (id_map && (!id_map->data || !check_cuda_local(ctx, is_local, id_map))) ||
                                (row_node && (!row_node->data || !check_cuda_local(ctx, is_local, row_node))) ||
                                !check_cuda_local(ctx, is_local, samp) || !check_cuda_local(ctx, is_local, u_node) || !check_cuda_local(ctx, is_local, id_node)) {
                            return false;
                        }
                        struct pr { const void * p; size_t n; };
                        const pr ins[] = {
                            { w->data, ggml_nbytes(w) },
                            { x->data, ggml_nbytes(x) },
                            { samp->data, ggml_nbytes(samp) },
                            { u_node->data, ggml_nbytes(u_node) },
                            { id_map ? id_map->data : nullptr, id_map ? ggml_nbytes(id_map) : 0 },
                        };
                        const size_t id_b  = ggml_nbytes(id_node);
                        const size_t row_b = row_node ? ggml_nbytes(row_node) : 0;
                        for (const auto & in : ins) {
                            if (ranges_overlap(in.p, in.n, id_node->data, id_b)) { return false; }
                            if (row_node && ranges_overlap(in.p, in.n, row_node->data, row_b)) { return false; }
                        }
                        if (row_node && ranges_overlap(id_node->data, id_b, row_node->data, row_b)) { return false; }
                    }
                    out = mtp_head_topk_match{};
                    out.end_idx        = end_idx;
                    out.k              = k;
                    out.is_chain       = true;
                    out.has_row        = (row_node != nullptr);
                    out.raw_candidates = raw_candidates;
                    out.w              = w;
                    out.x              = x;
                    out.samp           = samp;
                    out.u              = u_node;
                    out.id_map         = id_map;
                    out.id_dst         = id_node;
                    out.row_dst        = row_node;
                    return true;
                }
            }
        }
    }

    // --- Try Mode B: Sequential backend top-k sampler ---
    // Matches:
    //   MUL_MAT(w, x) -> TOP_K(k) -> [GET_ROWS(id_map, cand)] + GET_ROWS(logits, cand)  (in either order)
    {
        auto is_gather_from_cand = [&](const ggml_tensor * gr) -> bool {
            if (gr == nullptr || gr->op != GGML_OP_GET_ROWS || !ggml_is_contiguous(gr) ||
                    gr->ne[0] != 1 || gr->ne[1] != k || gr->ne[2] != 1 || gr->ne[3] != 1) {
                return false;
            }
            const ggml_tensor * idx_in = gr->src[1];
            return idx_in != nullptr && base_tensor(idx_in) == cand &&
                   ggml_is_contiguous(idx_in) && ggml_nelements(idx_in) == k;
        };

        ggml_tensor * logits_dst = nullptr;
        ggml_tensor * cands_dst  = nullptr;
        const ggml_tensor * id_map = nullptr;
        int end_idx = -1;
        std::unordered_set<const ggml_tensor *> owned_compute = { logits, cand };

        const int scan_lim = std::min(cgraph->n_nodes, tk_idx + 12);
        for (int j = tk_idx + 1; j < scan_lim; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t == nullptr) {
                break;
            }
            if (is_view_or_reshape_op(t->op)) {
                continue;
            }
            if (!is_gather_from_cand(t)) {
                break;
            }
            const ggml_tensor * tbl = t->src[0];
            if (tbl == nullptr || !ggml_is_contiguous(tbl) || tbl->ne[0] != 1 || tbl->ne[1] != N ||
                    tbl->ne[2] != 1 || tbl->ne[3] != 1) {
                break;
            }
            if (t->type == GGML_TYPE_F32 && base_tensor(tbl) == logits && logits_dst == nullptr) {
                logits_dst = t;
                owned_compute.insert(t);
                end_idx = j;
                continue;
            }
            if (t->type == GGML_TYPE_I32 && tbl->type == GGML_TYPE_I32 && base_tensor(tbl) != logits && cands_dst == nullptr) {
                const ggml_tensor * map_base = base_tensor(tbl);
                if (map_base != nullptr && map_base->type == GGML_TYPE_I32 &&
                        ggml_is_contiguous(map_base) && ggml_nelements(map_base) == N &&
                        tbl->view_offs == 0) {
                    cands_dst = t;
                    id_map    = map_base;
                    owned_compute.insert(t);
                    end_idx = j;
                    continue;
                }
            }
            break;
        }

        if (logits_dst == nullptr || end_idx < 0) {
            return false;
        }

        const bool cand_exposed = tensor_is_exposed_outside(cgraph, i, end_idx, cand);
        std::unordered_set<const ggml_tensor *> exposed = { logits_dst };
        if (cands_dst != nullptr) {
            exposed.insert(cands_dst);
        }
        if (cand_exposed) {
            exposed.insert(cand);
        }
        if (!verify_subgraph_closed(cgraph, i, end_idx, owned_compute, exposed)) {
            return false;
        }

        if (check_ptrs) {
            if (!logits_dst->data || !check_cuda_local(ctx, is_local, logits_dst)) { return false; }
            if (cands_dst && (!cands_dst->data || !check_cuda_local(ctx, is_local, cands_dst))) { return false; }
            if (id_map && (!id_map->data || !check_cuda_local(ctx, is_local, id_map))) { return false; }
            if (cand_exposed && (!cand->data || !check_cuda_local(ctx, is_local, cand))) { return false; }

            struct pr { const void * p; size_t n; };
            const pr ins[] = {
                { w->data, ggml_nbytes(w) },
                { x->data, ggml_nbytes(x) },
                { id_map ? id_map->data : nullptr, id_map ? ggml_nbytes(id_map) : 0 },
            };
            std::vector<pr> outs;
            outs.push_back({ logits_dst->data, ggml_nbytes(logits_dst) });
            if (cands_dst)    { outs.push_back({ cands_dst->data, ggml_nbytes(cands_dst) }); }
            if (cand_exposed) { outs.push_back({ cand->data,      ggml_nbytes(cand) }); }
            for (size_t a = 0; a < outs.size(); ++a) {
                for (const auto & in : ins) {
                    if (ranges_overlap(in.p, in.n, outs[a].p, outs[a].n)) { return false; }
                }
                for (size_t b = a + 1; b < outs.size(); ++b) {
                    if (ranges_overlap(outs[a].p, outs[a].n, outs[b].p, outs[b].n)) { return false; }
                }
            }
        }

        out = mtp_head_topk_match{};
        out.end_idx    = end_idx;
        out.k          = k;
        out.is_chain   = false;
        out.w          = w;
        out.x          = x;
        out.id_map     = id_map;
        out.topk_dst   = cand_exposed ? cand : nullptr;
        out.cands_dst  = cands_dst;
        out.logits_dst = logits_dst;
        return true;
    }
}

// =================================================================================================
// Shared-memory bitonic sorters (exact deterministic tie-breaking, 0 spills)
// =================================================================================================

static __device__ __forceinline__ bool mtp_is_better_desc(uint32_t ka, int32_t ia, uint32_t kb, int32_t ib) {
    if (ib < 0) {
        return ia >= 0;
    }
    if (ia < 0) {
        return false;
    }
    return ka > kb || (ka == kb && ia < ib);
}

template <int SIZE>
static __device__ __forceinline__ void mtp_bitonic_sort_desc(
        uint32_t * __restrict__ s_key,
        float    * __restrict__ s_val,
        int32_t  * __restrict__ s_idx) {
    const int tid = (int) threadIdx.x;
    for (int size = 2; size <= SIZE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < SIZE / 2) {
                const int p0 = 2 * tid - (tid & (stride - 1));
                const int p1 = p0 + stride;
                const bool desc = ((p0 & size) == 0);
                const uint32_t k0 = s_key[p0], k1 = s_key[p1];
                const int32_t  i0 = s_idx[p0], i1 = s_idx[p1];
                const bool p0_better = mtp_is_better_desc(k0, i0, k1, i1);
                const bool do_swap = desc ? !p0_better : p0_better;
                if (do_swap) {
                    const float v0 = s_val[p0], v1 = s_val[p1];
                    s_key[p0] = k1; s_key[p1] = k0;
                    s_val[p0] = v1; s_val[p1] = v0;
                    s_idx[p0] = i1; s_idx[p1] = i0;
                }
            }
            __syncthreads();
        }
    }
}

struct mtp_cand_pair {
    float   val;
    int32_t idx;
};

// Stage 1: Q8_1 quantize x in smem + Q4_0 GEMV + per-CTA exact Top-K.
// Grid: G <= 256 CTAs, Block: 256 threads (8 warps).
static __global__ void __launch_bounds__(MTP_HEAD_BLOCK, 2)
mtp_q4_0_head_topk_stage1_kernel(
        const void * __restrict__     w_q4,
        const float * __restrict__    x,
        mtp_cand_pair * __restrict__  partial_out,
        const int                     K,
        const int                     N,
        const int                     k) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int n_blocks_k = K / QK8_1;
    block_q8_1 * s_q8 = (block_q8_1 *) smem;

    // 1. Cooperatively quantize x[0..K-1] into shared memory (bit-identical to quantize_q8_1_elem<false>).
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i0 = tid; i0 < K; i0 += MTP_HEAD_BLOCK) {
        quantize_q8_1_elem<false>(x, s_q8, i0, i0);
    }

    __shared__ uint32_t s_top_key[MTP_HEAD_K_MAX];
    __shared__ float    s_top_val[MTP_HEAD_K_MAX];
    __shared__ int32_t  s_top_idx[MTP_HEAD_K_MAX];

    __shared__ uint32_t s_tile_key[256];
    __shared__ float    s_tile_val[256];
    __shared__ int32_t  s_tile_idx[256];

    if (tid < MTP_HEAD_K_MAX) {
        s_top_key[tid] = 0u;
        s_top_val[tid] = -INFINITY;
        s_top_idx[tid] = -1;
    }
    __syncthreads();

    // Contiguous row slice assigned to this CTA (padded in 256-row tiles).
    const int rows_per_cta = ((N + (int) gridDim.x - 1) / (int) gridDim.x);
    const int r_beg = (int) blockIdx.x * rows_per_cta;
    const int r_end = min(N, r_beg + rows_per_cta);

    const block_q4_0 * w_base = (const block_q4_0 *) w_q4;
    const int kbx0 = lane >> 1;      // 0..15 (2 lanes per Q4_0 block, VDR=2, QI4_0=4)
    const int kqs  = 2 * (lane & 1); // 0 or 2

    bool has_top = false;

    for (int tile_base = r_beg; tile_base < r_end; tile_base += 256) {
        float   my_val = -INFINITY;
        int32_t my_row = -1;

        const int warp_row0 = tile_base + warp * 32;
        const int warp_n    = max(0, min(32, r_end - warp_row0));

        // Each warp computes up to 32 rows (2-row ILP for higher DRAM bandwidth); lane j saves row j's result.
        int j = 0;
        for (; j + 1 < warp_n; j += 2) {
            const int row0 = warp_row0 + j;
            const int row1 = row0 + 1;
            const block_q4_0 * rp0 = w_base + (size_t) row0 * (size_t) n_blocks_k;
            const block_q4_0 * rp1 = w_base + (size_t) row1 * (size_t) n_blocks_k;

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (int kbx = kbx0; kbx < n_blocks_k; kbx += 16) {
                const block_q8_1 * y_blk = &s_q8[kbx];
                sum0 += vec_dot_q4_0_q8_1(rp0, y_blk, kbx, kqs);
                sum1 += vec_dot_q4_0_q8_1(rp1, y_blk, kbx, kqs);
            }
            sum0 = warp_reduce_sum<WARP_SIZE>(sum0);
            sum1 = warp_reduce_sum<WARP_SIZE>(sum1);
            if (lane == j) {
                my_val = sum0;
                my_row = row0;
            } else if (lane == j + 1) {
                my_val = sum1;
                my_row = row1;
            }
        }
        if (j < warp_n) {
            const int row = warp_row0 + j;
            const block_q4_0 * row_ptr = w_base + (size_t) row * (size_t) n_blocks_k;
            float sum = 0.0f;
            for (int kbx = kbx0; kbx < n_blocks_k; kbx += 16) {
                sum += vec_dot_q4_0_q8_1(row_ptr, &s_q8[kbx], kbx, kqs);
            }
            sum = warp_reduce_sum<WARP_SIZE>(sum);
            if (lane == j) {
                my_val = sum;
                my_row = row;
            }
        }

        s_tile_key[tid] = (my_row >= 0) ? topk_ampere_ord_key(my_val) : 0u;
        s_tile_val[tid] = my_val;
        s_tile_idx[tid] = my_row;
        __syncthreads();

        // Exact 256-element bitonic sort -> top-k of this tile in s_tile_*[0..k-1].
        mtp_bitonic_sort_desc<256>(s_tile_key, s_tile_val, s_tile_idx);

        if (!has_top) {
            if (tid < k) {
                s_top_key[tid] = s_tile_key[tid];
                s_top_val[tid] = s_tile_val[tid];
                s_top_idx[tid] = s_tile_idx[tid];
            }
            has_top = true;
            __syncthreads();
        } else {
            // Merge previous s_top[0..k-1] with this tile's s_tile[0..k-1] via 128-element bitonic sort.
            if (tid < 128) {
                if (tid < k) {
                    // keep s_tile_*[tid]
                } else if (tid < 64) {
                    s_tile_key[tid] = 0u;
                    s_tile_val[tid] = -INFINITY;
                    s_tile_idx[tid] = -1;
                } else if (tid - 64 < k) {
                    s_tile_key[tid] = s_top_key[tid - 64];
                    s_tile_val[tid] = s_top_val[tid - 64];
                    s_tile_idx[tid] = s_top_idx[tid - 64];
                } else {
                    s_tile_key[tid] = 0u;
                    s_tile_val[tid] = -INFINITY;
                    s_tile_idx[tid] = -1;
                }
            }
            __syncthreads();

            mtp_bitonic_sort_desc<128>(s_tile_key, s_tile_val, s_tile_idx);

            if (tid < k) {
                s_top_key[tid] = s_tile_key[tid];
                s_top_val[tid] = s_tile_val[tid];
                s_top_idx[tid] = s_tile_idx[tid];
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        partial_out[(size_t) blockIdx.x * (size_t) k + (size_t) tid] = { s_top_val[tid], s_top_idx[tid] };
    }
}

// Stage 2: Threshold-pruned wave-batched reduction of G * k L2-resident partial candidates to global
// top-k in descending value order (smaller-index tie-break via topk_ampere_ord_key), then emit either:
//   - Mode A (is_chain == true): llama_mtp_chain_sample_graph sampling epilogue -> id_dst [+ row_dst]
//   - Mode B (is_chain == false): topk_dst (opt), cands_dst (opt), logits_dst in descending value order.
static __global__ void __launch_bounds__(MTP_HEAD_BLOCK, 1)
mtp_q4_0_head_topk_stage2_kernel(
        const mtp_cand_pair * __restrict__ partial_in,
        const int                          n_partial,
        const int32_t                      k,
        const bool                         is_chain,
        const float   * __restrict__       samp,
        const float   * __restrict__       u_ptr,
        const int32_t * __restrict__       id_map,
        int32_t       * __restrict__       id_dst,
        float         * __restrict__       row_dst,
        int32_t       * __restrict__       topk_dst,
        int32_t       * __restrict__       cands_dst,
        float         * __restrict__       logits_dst) {
    __shared__ uint32_t s_key[256];
    __shared__ float    s_val[256];
    __shared__ int32_t  s_idx[256];

    __shared__ uint32_t s_top_key[MTP_HEAD_K_MAX];
    __shared__ float    s_top_val[MTP_HEAD_K_MAX];
    __shared__ int32_t  s_top_idx[MTP_HEAD_K_MAX];

    __shared__ uint32_t s_surv_key[512];
    __shared__ float    s_surv_val[512];
    __shared__ int32_t  s_surv_idx[512];
    __shared__ int32_t  s_buf_cnt;

    const int tid = (int) threadIdx.x;

    // Wave 0: seed running top-k from the first up to 256 partial candidates in one 256-sort.
    if (tid < n_partial) {
        const mtp_cand_pair p = partial_in[tid];
        s_val[tid] = p.val;
        s_idx[tid] = p.idx;
        s_key[tid] = (p.idx >= 0) ? topk_ampere_ord_key(p.val) : 0u;
    } else {
        s_key[tid] = 0u;
        s_val[tid] = -INFINITY;
        s_idx[tid] = -1;
    }
    if (tid == 0) {
        s_buf_cnt = 0;
    }
    __syncthreads();

    mtp_bitonic_sort_desc<256>(s_key, s_val, s_idx);

    if (tid < MTP_HEAD_K_MAX) {
        if (tid < k) {
            s_top_key[tid] = s_key[tid];
            s_top_val[tid] = s_val[tid];
            s_top_idx[tid] = s_idx[tid];
        } else {
            s_top_key[tid] = 0u;
            s_top_val[tid] = -INFINITY;
            s_top_idx[tid] = -1;
        }
    }
    __syncthreads();

    // Flush buffered survivors s_surv[0..cnt-1] into s_top[0..k-1] in batches of up to 192 (or 64 via <128>).
    auto flush_survivors = [&]() {
        const int cnt = s_buf_cnt;
        for (int b = 0; b < cnt; b += 192) {
            const int n_batch = min(192, cnt - b);
            if (n_batch <= 64) {
                if (tid < 128) {
                    if (tid < k) {
                        s_key[tid] = s_top_key[tid];
                        s_val[tid] = s_top_val[tid];
                        s_idx[tid] = s_top_idx[tid];
                    } else if (tid < 64) {
                        s_key[tid] = 0u;
                        s_val[tid] = -INFINITY;
                        s_idx[tid] = -1;
                    } else if (tid - 64 < n_batch) {
                        const int si = b + (tid - 64);
                        s_key[tid] = s_surv_key[si];
                        s_val[tid] = s_surv_val[si];
                        s_idx[tid] = s_surv_idx[si];
                    } else {
                        s_key[tid] = 0u;
                        s_val[tid] = -INFINITY;
                        s_idx[tid] = -1;
                    }
                }
                __syncthreads();
                mtp_bitonic_sort_desc<128>(s_key, s_val, s_idx);
            } else {
                if (tid < k) {
                    s_key[tid] = s_top_key[tid];
                    s_val[tid] = s_top_val[tid];
                    s_idx[tid] = s_top_idx[tid];
                } else if (tid < 64) {
                    s_key[tid] = 0u;
                    s_val[tid] = -INFINITY;
                    s_idx[tid] = -1;
                } else if (tid - 64 < n_batch) {
                    const int si = b + (tid - 64);
                    s_key[tid] = s_surv_key[si];
                    s_val[tid] = s_surv_val[si];
                    s_idx[tid] = s_surv_idx[si];
                } else {
                    s_key[tid] = 0u;
                    s_val[tid] = -INFINITY;
                    s_idx[tid] = -1;
                }
                __syncthreads();
                mtp_bitonic_sort_desc<256>(s_key, s_val, s_idx);
            }
            if (tid < k) {
                s_top_key[tid] = s_key[tid];
                s_top_val[tid] = s_val[tid];
                s_top_idx[tid] = s_idx[tid];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_buf_cnt = 0;
        }
        __syncthreads();
    };

    // Remaining waves: threshold-pruned scan; skip entire 256-candidate waves with zero survivors.
    for (int off = 256; off < n_partial; off += 256) {
        const int src_i = off + tid;
        float    my_val = -INFINITY;
        int32_t  my_idx = -1;
        uint32_t my_key = 0u;
        if (src_i < n_partial) {
            const mtp_cand_pair p = partial_in[src_i];
            my_val = p.val;
            my_idx = p.idx;
            my_key = (p.idx >= 0) ? topk_ampere_ord_key(p.val) : 0u;
        }
        const uint32_t thr_key = s_top_key[k - 1];
        const int32_t  thr_idx = s_top_idx[k - 1];
        const bool beats = (my_idx >= 0) && mtp_is_better_desc(my_key, my_idx, thr_key, thr_idx);
        if (__syncthreads_or(beats)) {
            if (beats) {
                const int slot = atomicAdd(&s_buf_cnt, 1);
                s_surv_key[slot] = my_key;
                s_surv_val[slot] = my_val;
                s_surv_idx[slot] = my_idx;
            }
            __syncthreads();
            if (s_buf_cnt >= 192) {
                flush_survivors();
            }
        }
    }
    if (s_buf_cnt > 0) {
        flush_survivors();
    }

    // s_top_val[0..k-1], s_top_idx[0..k-1] now hold exact global top-k in descending value order
    // (ties broken by smaller row index via topk_ampere_ord_key).
    if (!is_chain) {
        if (tid < k) {
            const int32_t row_id = s_top_idx[tid];
            if (topk_dst != nullptr) {
                topk_dst[tid] = row_id;
            }
            if (cands_dst != nullptr) {
                cands_dst[tid] = (id_map != nullptr) ? id_map[row_id] : row_id;
            }
            logits_dst[tid] = s_top_val[tid];
        }
        return;
    }

    // Mode A: llama_mtp_chain_sample_graph epilogue on descending-sorted s_top_*[0..k-1]
    // (serial float32 softmax/cumsum differs by a few ULP from block-reduced graph ops).
    __shared__ float s_p1[MTP_HEAD_K_MAX];
    __shared__ float s_lt[MTP_HEAD_K_MAX];
    __shared__ float s_e2[MTP_HEAD_K_MAX];

    if (tid == 0) {
        const float inv_t = samp[0];
        const float top_p = samp[1];
        const float lminp = samp[2];
        const float u_val = u_ptr[0];

        float max_l = s_top_val[0];
        for (int j = 1; j < k; ++j) {
            if (s_top_val[j] > max_l) {
                max_l = s_top_val[j];
            }
        }
        float sum1 = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float e = expf(s_top_val[j] - max_l);
            s_p1[j] = e;
            sum1 += e;
        }
        const float inv_sum1 = 1.0f / sum1;
        const float l0 = s_top_val[0];

        float cum1 = 0.0f;
        float max_lt = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float pj = s_p1[j] * inv_sum1;
            cum1 += pj;
            const float excl = cum1 - pj;
            const float keep_p = (-(excl - top_p) > 0.0f) ? 1.0f : 0.0f;
            const float keep_m = (((s_top_val[j] - l0) - lminp) > 0.0f) ? 1.0f : 0.0f;
            const float keep = keep_p * keep_m;
            const float lt_j = s_top_val[j] * inv_t + (1e30f * keep - 1e30f);
            s_lt[j] = lt_j;
            if (j == 0 || lt_j > max_lt) {
                max_lt = lt_j;
            }
        }

        float sum2 = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float e = expf(s_lt[j] - max_lt);
            s_e2[j] = e;
            sum2 += e;
        }
        const float inv_sum2 = 1.0f / sum2;

        float cdf = 0.0f;
        for (int j = 0; j < k; ++j) {
            cdf += s_e2[j] * inv_sum2;
            s_p1[j] = cdf;
        }
        const float thr = u_val * s_p1[k - 1];
        int pick = 0;
        for (int j = 0; j < k; ++j) {
            if (-(s_p1[j] - thr) > 0.0f) {
                ++pick;
            }
        }
        const int pick_clamped = pick < 0 ? 0 : (pick >= k ? k - 1 : pick);
        const int32_t drawn_pos = s_top_idx[pick_clamped];
        const int32_t drawn_id  = id_map != nullptr ? id_map[drawn_pos] : drawn_pos;

        id_dst[0] = drawn_id;
        if (row_dst != nullptr) {
            row_dst[0] = (float) drawn_id;
            row_dst[1] = (float) pick;
        }
    }
    __syncthreads();

    if (row_dst != nullptr && tid < k) {
        const int32_t p = s_top_idx[tid];
        const int32_t pid = id_map != nullptr ? id_map[p] : p;
        row_dst[2 + tid]     = (float) pid;
        row_dst[2 + k + tid] = s_top_val[tid];
    }
}

// =================================================================================================
// 2. Fused mtp_chain pool_cells Live-Masking (16->1 range-mask, 9->1 F16-mask, 0 ULP)
// =================================================================================================

struct mtp_pool_mask_match {
    int  end_idx  = -1;
    bool is_range = false; // true = I32 [2] [lo, hi), false = F16 [n_pool]

    const ggml_tensor * pool_cells = nullptr; // I32 [n_pool]
    const ggml_tensor * pool_mask  = nullptr; // I32 [2, 1] or F16 [n_pool, 1]
    ggml_tensor       * dst        = nullptr; // I32 [n_pool]
};

static bool match_mtp_pool_mask(
        const ggml_backend_cuda_context * ctx,
        mtp_is_local_fn                   is_local,
        const ggml_cgraph *               cgraph,
        int                               i,
        bool                              check_ptrs,
        mtp_pool_mask_match &             out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cells = cgraph->nodes[i];
    if (cells == nullptr || cells->op != GGML_OP_CPY || cells->type != GGML_TYPE_F32 ||
            cells->src[0] == nullptr || cells->src[0]->type != GGML_TYPE_I32 ||
            cells->ne[1] != 1 || cells->ne[2] != 1 || cells->ne[3] != 1 ||
            !ggml_is_contiguous(cells) || !ggml_is_contiguous(cells->src[0])) {
        return false;
    }
    const ggml_tensor * pool_cells = cells->src[0];
    const int64_t n_pool = cells->ne[0];
    if (n_pool < 1 || n_pool > (1 << 24)) {
        return false;
    }

    const int max_scan = std::min(cgraph->n_nodes, i + 32);
    for (int j = i + 1; j < max_scan; ++j) {
        ggml_tensor * dst = cgraph->nodes[j];
        if (dst == nullptr || dst->op != GGML_OP_CPY || dst->type != GGML_TYPE_I32 ||
                dst->ne[0] != n_pool || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
                !ggml_is_contiguous(dst)) {
            continue;
        }
        const ggml_tensor * added = dst->src[0];
        if (added == nullptr || added->op != GGML_OP_ADD) { continue; }
        const ggml_tensor * prod  = added->src[0];
        const ggml_tensor * dummy = added->src[1];
        if (prod == nullptr || prod->op != GGML_OP_MUL ||
                !is_view_of(dummy, cells, (size_t) (n_pool - 1) * sizeof(float)) ||
                dummy->ne[0] != 1 || dummy->ne[1] != 1) {
            continue;
        }
        const ggml_tensor * diff = prod->src[0];
        const ggml_tensor * live = prod->src[1];
        if (diff == nullptr || diff->op != GGML_OP_SUB || diff->src[0] != cells || diff->src[1] != dummy ||
                live == nullptr) {
            continue;
        }

        // Case 2a: Range mask (I32 [2, 1]).
        if (live->op == GGML_OP_MUL) {
            const ggml_tensor * c_lo = live->src[0];
            const ggml_tensor * c_hi = live->src[1];
            if (!is_clamp_01(c_lo) || !is_clamp_01(c_hi)) { continue; }
            const ggml_tensor * r_lo1 = c_lo->src[0];
            const ggml_tensor * nr_hi = c_hi->src[0];
            if (!is_scale_bias(r_lo1, 1.0f, 1.0f) || !is_unary_op(nr_hi, GGML_UNARY_OP_NEG)) { continue; }
            const ggml_tensor * r_lo = r_lo1->src[0];
            const ggml_tensor * r_hi = nr_hi->src[0];
            if (r_lo == nullptr || r_lo->op != GGML_OP_SUB || r_hi == nullptr || r_hi->op != GGML_OP_SUB) { continue; }
            const ggml_tensor * rank = r_lo->src[0];
            const ggml_tensor * lo   = r_lo->src[1];
            const ggml_tensor * hi   = r_hi->src[1];
            if (r_hi->src[0] != rank || !is_scale_bias(rank, 1.0f, -1.0f)) { continue; }
            const ggml_tensor * cs = rank->src[0];
            if (cs == nullptr || cs->op != GGML_OP_CUMSUM) { continue; }
            const ggml_tensor * ones = cs->src[0];
            if (!is_fill_val(ones, 1.0f) || ones->src[0] != cells) { continue; }
            if (lo == nullptr || lo->op != GGML_OP_VIEW || lo->view_offs != 0 || lo->ne[0] != 1) { continue; }
            const ggml_tensor * range = lo->src[0];
            if (range == nullptr || range->op != GGML_OP_CPY || range->type != GGML_TYPE_F32 ||
                    !is_view_of(hi, range, sizeof(float)) || hi->ne[0] != 1) { continue; }
            const ggml_tensor * pool_mask = range->src[0];
            if (pool_mask == nullptr || pool_mask->type != GGML_TYPE_I32 ||
                    pool_mask->ne[0] != 2 || pool_mask->ne[1] != 1 || !is_contiguous_1d_or_2d(pool_mask)) {
                continue;
            }

            std::unordered_set<const ggml_tensor *> owned = {
                cells, range, ones, cs, rank, r_lo, r_lo1, c_lo, r_hi, nr_hi, c_hi, live, diff, prod, added, dst
            };
            std::unordered_set<const ggml_tensor *> exposed = { dst };
            if (!verify_subgraph_closed(cgraph, i, j, owned, exposed)) {
                continue;
            }
            if (check_ptrs) {
                if (!pool_cells->data || !pool_mask->data || !dst->data ||
                        !check_cuda_local(ctx, is_local, pool_cells) || !check_cuda_local(ctx, is_local, pool_mask) || !check_cuda_local(ctx, is_local, dst)) {
                    return false;
                }
                if (ranges_overlap(pool_cells->data, ggml_nbytes(pool_cells), dst->data, ggml_nbytes(dst)) ||
                    ranges_overlap(pool_mask->data,  ggml_nbytes(pool_mask),  dst->data, ggml_nbytes(dst))) {
                    return false;
                }
            }
            out = { j, true, pool_cells, pool_mask, dst };
            return true;
        }

        // Case 2b: F16 mask (F16 [n_pool, 1]).
        if (is_clamp_01(live)) {
            const ggml_tensor * ms = live->src[0];
            if (!is_scale_bias(ms, 1.0f, 1.0f)) { continue; }
            const ggml_tensor * mf1 = ms->src[0];
            if (mf1 == nullptr || mf1->op != GGML_OP_RESHAPE || mf1->ne[0] != n_pool) { continue; }
            const ggml_tensor * mf = mf1->src[0];
            if (mf == nullptr || mf->op != GGML_OP_CPY || mf->type != GGML_TYPE_F32) { continue; }
            const ggml_tensor * pool_mask = mf->src[0];
            if (pool_mask == nullptr || pool_mask->type != GGML_TYPE_F16 ||
                    ggml_nelements(pool_mask) != n_pool || !ggml_is_contiguous(pool_mask)) {
                continue;
            }

            std::unordered_set<const ggml_tensor *> owned = {
                cells, mf, ms, live, diff, prod, added, dst
            };
            std::unordered_set<const ggml_tensor *> exposed = { dst };
            if (!verify_subgraph_closed(cgraph, i, j, owned, exposed)) {
                continue;
            }
            if (check_ptrs) {
                if (!pool_cells->data || !pool_mask->data || !dst->data ||
                        !check_cuda_local(ctx, is_local, pool_cells) || !check_cuda_local(ctx, is_local, pool_mask) || !check_cuda_local(ctx, is_local, dst)) {
                    return false;
                }
                if (ranges_overlap(pool_cells->data, ggml_nbytes(pool_cells), dst->data, ggml_nbytes(dst)) ||
                    ranges_overlap(pool_mask->data,  ggml_nbytes(pool_mask),  dst->data, ggml_nbytes(dst))) {
                    return false;
                }
            }
            out = { j, false, pool_cells, pool_mask, dst };
            return true;
        }
    }
    return false;
}

static __global__ void mtp_pool_cells_mask_range_kernel(
        const int32_t * __restrict__ pool_cells,
        const int32_t * __restrict__ pool_mask,
        int32_t       * __restrict__ dst,
        const int64_t                n_pool) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pool) {
        return;
    }
    const float lo   = (float) pool_mask[0];
    const float hi   = (float) pool_mask[1];
    const float rank = (float) idx;
    const float c_lo = fminf(fmaxf((rank - lo) + 1.0f, 0.0f), 1.0f);
    const float c_hi = fminf(fmaxf(-(rank - hi), 0.0f), 1.0f);
    const float live = c_lo * c_hi;
    const float cf   = (float) pool_cells[idx];
    const float df   = (float) pool_cells[n_pool - 1];
    dst[idx] = (int32_t) __fadd_rn(__fmul_rn(__fsub_rn(cf, df), live), df);
}

static __global__ void mtp_pool_cells_mask_f16_kernel(
        const int32_t * __restrict__ pool_cells,
        const half    * __restrict__ pool_mask,
        int32_t       * __restrict__ dst,
        const int64_t                n_pool) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pool) {
        return;
    }
    const float mf   = __half2float(pool_mask[idx]);
    const float live = fminf(fmaxf(mf + 1.0f, 0.0f), 1.0f);
    const float cf   = (float) pool_cells[idx];
    const float df   = (float) pool_cells[n_pool - 1];
    dst[idx] = (int32_t) __fadd_rn(__fmul_rn(__fsub_rn(cf, df), live), df);
}

// =================================================================================================
// 3. Fused QSA Store: FILL(0.0f) + CONCAT(k_raw, pzero, dim=0) + RESHAPE + SET_ROWS -> 1 launch
// =================================================================================================

struct mtp_qsa_store_match {
    int end_idx = -1;
    const ggml_tensor * k_raw  = nullptr; // F32 [idx_dim, n_tokens]
    const ggml_tensor * k_idxs = nullptr; // I64 [n_tokens]
    ggml_tensor       * dst    = nullptr; // SET_ROWS dst (view of cache [2*idx_dim, 1, n_kv])
};

static bool match_mtp_qsa_store(
        const ggml_backend_cuda_context * ctx,
        mtp_is_local_fn                   is_local,
        const ggml_cgraph *               cgraph,
        int                               i,
        bool                              check_ptrs,
        mtp_qsa_store_match &             out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * pzero = cgraph->nodes[i];
    if (!is_fill_val(pzero, 0.0f) || pzero->type != GGML_TYPE_F32 ||
            pzero->ne[2] != 1 || pzero->ne[3] != 1 || !ggml_is_contiguous(pzero)) {
        return false;
    }
    const int64_t idx_dim  = pzero->ne[0];
    const int64_t n_tokens = pzero->ne[1];
    if (idx_dim <= 0 || idx_dim > 1024 || n_tokens < 1 || n_tokens > 16) {
        return false;
    }

    int cat_idx = -1;
    const ggml_tensor * cat = nullptr;
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 4); ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (!t) { return false; }
        if (is_view_or_reshape_op(t->op)) { continue; }
        if (t->op == GGML_OP_CONCAT && t->op_params[0] == 0 && t->type == GGML_TYPE_F32 &&
                t->src[1] == pzero && t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_F32 &&
                t->src[0]->ne[0] == idx_dim && t->src[0]->ne[1] == n_tokens &&
                t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 &&
                ggml_is_contiguous(t->src[0]) && ggml_is_contiguous(t)) {
            cat_idx = j;
            cat     = t;
        }
        break;
    }
    if (cat_idx < 0 || cat == nullptr) {
        return false;
    }

    int sr_idx = -1;
    ggml_tensor * sr = nullptr;
    for (int j = cat_idx + 1; j < std::min(cgraph->n_nodes, cat_idx + 6); ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (!t) { return false; }
        if (is_view_or_reshape_op(t->op)) { continue; }
        if (t->op == GGML_OP_SET_ROWS &&
                (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) &&
                t->op_params[0] == 0 && t->op_params[1] == 0 && t->op_params[2] == 0 &&
                t->src[0] != nullptr && base_tensor(t->src[0]) == cat && ggml_is_contiguous(t->src[0]) &&
                t->src[0]->ne[0] == 2 * idx_dim && t->src[0]->ne[1] == n_tokens &&
                t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 &&
                t->src[1] != nullptr && t->src[1]->type == GGML_TYPE_I64 &&
                t->src[1]->ne[0] == n_tokens && t->src[1]->ne[1] == 1 &&
                t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1 &&
                ggml_is_contiguous(t->src[1]) &&
                t->ne[0] == 2 * idx_dim && t->ne[2] == 1 && t->ne[3] == 1) {
            sr_idx = j;
            sr     = t;
        }
        break;
    }
    if (sr_idx < 0 || sr == nullptr) {
        return false;
    }

    std::unordered_set<const ggml_tensor *> owned = { pzero, cat, sr };
    std::unordered_set<const ggml_tensor *> exposed = { sr };
    if (!verify_subgraph_closed(cgraph, i, sr_idx, owned, exposed)) {
        return false;
    }

    const ggml_tensor * k_raw  = cat->src[0];
    const ggml_tensor * k_idxs = sr->src[1];
    if (check_ptrs) {
        if (!k_raw->data || !k_idxs->data || !sr->data ||
                !check_cuda_local(ctx, is_local, k_raw) || !check_cuda_local(ctx, is_local, k_idxs) || !check_cuda_local(ctx, is_local, sr)) {
            return false;
        }
        if (ranges_overlap(k_raw->data, ggml_nbytes(k_raw), sr->data, ggml_nbytes(sr)) ||
            ranges_overlap(k_idxs->data, ggml_nbytes(k_idxs), sr->data, ggml_nbytes(sr))) {
            return false;
        }
    }

    out = { sr_idx, k_raw, k_idxs, sr };
    return true;
}

template <typename dst_t>
static __global__ void mtp_qsa_store_kernel(
        const float   * __restrict__ k_raw,
        const int64_t * __restrict__ k_idxs,
        char          * __restrict__ dst_base,
        const int64_t                idx_dim,
        const int64_t                n_tokens,
        const size_t                 dst_nb1) {
    const int64_t t = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens || c >= 2 * idx_dim) {
        return;
    }
    const int64_t row_dst = k_idxs[t];
    dst_t * out_row = (dst_t *) (dst_base + (size_t) row_dst * dst_nb1);
    const float val = (c < idx_dim) ? k_raw[t * idx_dim + c] : 0.0f;
    if constexpr (std::is_same<dst_t, half>::value) {
        out_row[c] = __float2half(val);
    } else {
        out_row[c] = val;
    }
}

} // namespace

void ggml_cuda_mtp_draft_fast_optimize(
        ggml_cgraph *                        cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_mtp_draft_fast_enabled() || cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    auto pin_dep = [&](const ggml_tensor * t, ggml_tensor * last) {
        if (t == nullptr || last == nullptr) {
            return;
        }
        const ggml_tensor * base = base_tensor(t);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(base), last);
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            mtp_head_topk_match m;
            if (match_mtp_head_topk(nullptr, nullptr, cgraph, i, /*check_ptrs=*/false, m)) {
                ggml_tensor * last = cgraph->nodes[m.end_idx];
                pin_dep(m.w, last);
                pin_dep(m.x, last);
                pin_dep(m.id_map, last);
                if (m.is_chain) {
                    pin_dep(m.samp, last);
                    pin_dep(m.u, last);
                    if (m.has_row && m.id_dst != last) {
                        pin_dep(m.id_dst, last);
                    }
                } else {
                    if (m.topk_dst != nullptr && m.topk_dst != last) {
                        pin_dep(m.topk_dst, last);
                    }
                    if (m.cands_dst != nullptr && m.cands_dst != last) {
                        pin_dep(m.cands_dst, last);
                    }
                    if (m.logits_dst != nullptr && m.logits_dst != last) {
                        pin_dep(m.logits_dst, last);
                    }
                }
                i = m.end_idx;
                continue;
            }
        } else if (node->op == GGML_OP_CPY) {
            mtp_pool_mask_match m;
            if (match_mtp_pool_mask(nullptr, nullptr, cgraph, i, /*check_ptrs=*/false, m)) {
                pin_dep(m.pool_cells, m.dst);
                pin_dep(m.pool_mask,  m.dst);
                i = m.end_idx;
                continue;
            }
        } else if (node->op == GGML_OP_FILL) {
            mtp_qsa_store_match m;
            if (match_mtp_qsa_store(nullptr, nullptr, cgraph, i, /*check_ptrs=*/false, m)) {
                pin_dep(m.k_raw,  m.dst);
                pin_dep(m.k_idxs, m.dst);
                i = m.end_idx;
                continue;
            }
        }
    }
}

int ggml_cuda_try_fuse_mtp_draft_fast(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i,
        bool (*is_local)(const ggml_backend_cuda_context &, const ggml_tensor *)) {
    if (!ggml_cuda_mtp_draft_fast_enabled() || cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node == nullptr) {
        return 0;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        mtp_head_topk_match m;
        if (!match_mtp_head_topk(&ctx, is_local, cgraph, i, /*check_ptrs=*/true, m)) {
            return 0;
        }
        const int K = (int) m.w->ne[0];
        const int N = (int) m.w->ne[1];
        const int G = std::min(MTP_HEAD_MAX_GRID, (N + 255) / 256);
        const int n_partial = G * m.k;
        const size_t smem_s1 = (size_t) (K / QK8_1) * sizeof(block_q8_1);

        ggml_cuda_pool_alloc<mtp_cand_pair> scratch(ctx.pool(), (size_t) n_partial);

        mtp_q4_0_head_topk_stage1_kernel<<<G, MTP_HEAD_BLOCK, smem_s1, ctx.stream()>>>(
                m.w->data,
                (const float *) m.x->data,
                scratch.get(),
                K, N, m.k);
        CUDA_CHECK(cudaGetLastError());

        mtp_q4_0_head_topk_stage2_kernel<<<1, MTP_HEAD_BLOCK, 0, ctx.stream()>>>(
                scratch.get(),
                n_partial,
                m.k,
                m.is_chain,
                m.samp      ? (const float *)   m.samp->data      : nullptr,
                m.u         ? (const float *)   m.u->data         : nullptr,
                m.id_map    ? (const int32_t *) m.id_map->data    : nullptr,
                m.id_dst    ? (int32_t *)       m.id_dst->data    : nullptr,
                m.row_dst   ? (float *)         m.row_dst->data   : nullptr,
                m.topk_dst  ? (int32_t *)       m.topk_dst->data  : nullptr,
                m.cands_dst ? (int32_t *)       m.cands_dst->data : nullptr,
                m.logits_dst ? (float *)        m.logits_dst->data : nullptr);
        CUDA_CHECK(cudaGetLastError());
        g_mtp_draft_fast_fires.fetch_add(1, std::memory_order_relaxed);

        static std::atomic<bool> logged_head{false};
        if (!logged_head.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("%s: [MTP-DRAFT-FAST] fused Q4_0 LM-head+TopK+%s engaged (N=%d, K=%d, k=%d, G=%d, nodes=%d)\n",
                    __func__, m.is_chain ? "ChainSample" : "Gather", N, K, m.k, G, m.end_idx - i + 1);
        }
        return m.end_idx - i;
    }

    if (node->op == GGML_OP_CPY) {
        mtp_pool_mask_match m;
        if (!match_mtp_pool_mask(&ctx, is_local, cgraph, i, /*check_ptrs=*/true, m)) {
            return 0;
        }
        const int64_t n_pool = m.pool_cells->ne[0];
        const int grid = (int) ((n_pool + 255) / 256);
        if (m.is_range) {
            mtp_pool_cells_mask_range_kernel<<<grid, 256, 0, ctx.stream()>>>(
                    (const int32_t *) m.pool_cells->data,
                    (const int32_t *) m.pool_mask->data,
                    (int32_t *)       m.dst->data,
                    n_pool);
        } else {
            mtp_pool_cells_mask_f16_kernel<<<grid, 256, 0, ctx.stream()>>>(
                    (const int32_t *) m.pool_cells->data,
                    (const half *)    m.pool_mask->data,
                    (int32_t *)       m.dst->data,
                    n_pool);
        }
        CUDA_CHECK(cudaGetLastError());
        g_mtp_draft_fast_fires.fetch_add(1, std::memory_order_relaxed);

        static std::atomic<bool> logged_pm{false};
        if (!logged_pm.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("%s: [MTP-DRAFT-FAST] fused pool_cells live-mask engaged (mode=%s, n_pool=%lld, nodes=%d)\n",
                    __func__, m.is_range ? "range" : "f16", (long long) n_pool, m.end_idx - i + 1);
        }
        return m.end_idx - i;
    }

    if (node->op == GGML_OP_FILL) {
        mtp_qsa_store_match m;
        if (!match_mtp_qsa_store(&ctx, is_local, cgraph, i, /*check_ptrs=*/true, m)) {
            return 0;
        }
        const int64_t idx_dim  = m.k_raw->ne[0];
        const int64_t n_tokens = m.k_raw->ne[1];
        const dim3 grid((unsigned) ((2 * idx_dim + 127) / 128), (unsigned) n_tokens, 1);
        if (m.dst->type == GGML_TYPE_F16) {
            mtp_qsa_store_kernel<half><<<grid, 128, 0, ctx.stream()>>>(
                    (const float *)   m.k_raw->data,
                    (const int64_t *) m.k_idxs->data,
                    (char *)          m.dst->data,
                    idx_dim, n_tokens, m.dst->nb[1]);
        } else {
            mtp_qsa_store_kernel<float><<<grid, 128, 0, ctx.stream()>>>(
                    (const float *)   m.k_raw->data,
                    (const int64_t *) m.k_idxs->data,
                    (char *)          m.dst->data,
                    idx_dim, n_tokens, m.dst->nb[1]);
        }
        CUDA_CHECK(cudaGetLastError());
        g_mtp_draft_fast_fires.fetch_add(1, std::memory_order_relaxed);

        static std::atomic<bool> logged_qs{false};
        if (!logged_qs.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("%s: [MTP-DRAFT-FAST] fused QSA store engaged (idx_dim=%lld, n_tokens=%lld, type=%s, nodes=%d)\n",
                    __func__, (long long) idx_dim, (long long) n_tokens, ggml_type_name(m.dst->type), m.end_idx - i + 1);
        }
        return m.end_idx - i;
    }

    return 0;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

void ggml_cuda_mtp_draft_fast_optimize(ggml_cgraph *, ggml_backend_graph_optimize_params *) {}
int  ggml_cuda_try_fuse_mtp_draft_fast(ggml_backend_cuda_context &, ggml_cgraph *, int,
        bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *)) { return 0; }

#endif
