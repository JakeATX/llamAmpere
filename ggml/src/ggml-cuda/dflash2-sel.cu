// [DFLASH2-FAST] Fused CUDA kernels for Qwen4 DFlash2 draft LM head + top-k + selector packing:
//   1. dflash2_head_topk (GGML_CUDA_DFLASH2_HEAD_TOPK=1, default 0 opt-in):
//      Batched T=1..16 Q4_0 / Q6_K / Q8_0 LM head GEMV/GEMM with shared-memory Q8_1 activations,
//      optional positive logit scale, exact per-token Top-K (k <= 32, tie-break by smaller row index),
//      unary logit gather, and optional shortlist id_map remapping -- without writing/reading [N, T] logits.
//   2. k_dflash2_selector_pack (GGML_CUDA_DFLASH2_SEL_FAST=1, default 1):
//      Fuses FILL(0) + block 1..B-1 selector anchor/candidate GET_ROWS(Q8_0/F32) + gate MUL + score MUL_MAT +
//      REPEAT/ADD(unary) + CAST + CONCAT + PAD + CONCAT into one capture-safe sm_86 kernel launch.

#include "dflash2-sel.cuh"
#include "q8a16.cuh"
#include "q8p.cuh"
#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "top-k-ampere.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static bool df2_env_default_on(const char * name) {
    const char * v = getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
        strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 || strcmp(v, "no") == 0 || strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

static bool df2_env_default_off(const char * name) {
    const char * v = getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
        strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 || strcmp(v, "no") == 0 || strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_dflash2_head_topk_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return df2_env_default_off("GGML_CUDA_DFLASH2_HEAD_TOPK");
#else
    return false;
#endif
}

bool ggml_cuda_dflash2_sel_fast_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return df2_env_default_on("GGML_CUDA_DFLASH2_SEL_FAST");
#else
    return false;
#endif
}

static std::atomic<uint64_t> g_dflash2_head_fires{0};
static std::atomic<uint64_t> g_dflash2_sel_fires{0};

uint64_t ggml_cuda_dflash2_head_fire_count() {
    return g_dflash2_head_fires.load(std::memory_order_relaxed);
}

uint64_t ggml_cuda_dflash2_sel_fire_count() {
    return g_dflash2_sel_fires.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int DF2_HEAD_K_MAX    = 32;
constexpr int DF2_HEAD_MAX_T    = 16;
constexpr int DF2_HEAD_MAX_GRID = 256;
constexpr int DF2_HEAD_BLOCK    = 256;

constexpr int DF2_SEL_K_MAX     = 32;
constexpr int DF2_SEL_R_MAX     = 512;
constexpr int DF2_SEL_KR_MAX    = 8192;
constexpr int DF2_SEL_BLOCK     = 256;

static bool is_view_or_reshape_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static const ggml_tensor * df2_base_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static const ggml_tensor * df2_unwrap_zero_offset(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        if (t->view_offs != 0) {
            return nullptr;
        }
        t = t->view_src;
    }
    return t;
}

static bool df2_on_device(const ggml_backend_cuda_context * ctx, const ggml_tensor * t) {
    if (ctx == nullptr) {
        return true;
    }
    const ggml_tensor * base = df2_base_tensor(t);
    if (base == nullptr || t->data == nullptr || base->buffer == nullptr) {
        return false;
    }
    return ggml_cuda_q8p_buffer_device(base->buffer) == ctx->device;
}

static bool df2_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return pa < pb + nb && pb < pa + na;
}

static bool df2_shape_eq(const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return t != nullptr && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == ne3;
}

static bool df2_is_fill_zero(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_FILL) {
        return false;
    }
    float v = 1.0f;
    std::memcpy(&v, (const float *) t->op_params + 0, sizeof(float));
    return v == 0.0f;
}

static bool df2_verify_subgraph_closed(
        const ggml_cgraph *                           cgraph,
        int                                           i,
        int                                           end_idx,
        const std::unordered_set<const ggml_tensor *> & owned_compute,
        const std::unordered_set<const ggml_tensor *> & exposed_outputs) {
    size_t n_owned_seen = 0;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr || is_view_or_reshape_op(t->op)) {
            continue;
        }
        if (t->view_src != nullptr || owned_compute.count(t) == 0) {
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
        const ggml_tensor * base = df2_base_tensor(t);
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
            const ggml_tensor * base = df2_base_tensor(src);
            if (owned_compute.count(base) != 0 && exposed_outputs.count(base) == 0) {
                return false;
            }
        }
    }
    return true;
}

static bool df2_tensor_is_exposed_outside(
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
        if (!t) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) {
                ++internal_uses[t->src[s]];
            }
        }
    }
    const bool has_use_counts = (cgraph->use_counts != nullptr && cgraph->visited_hash_set.size > 0);
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t || df2_base_tensor(t) != target) {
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
    for (int m = end_idx + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && df2_base_tensor(t->src[s]) == target) {
                return true;
            }
        }
    }
    return false;
}

// =================================================================================================
// Stage A: Fused Batched LM Head + Optional Scale + Top-K + Unary Gather + Optional Shortlist Remap
// =================================================================================================

struct df2_head_topk_match {
    int     end_idx    = -1;
    int32_t k          = 0;
    int32_t T          = 0;
    float   scale      = 1.0f;
    bool    use_q8_f32 = false;

    const ggml_tensor * w         = nullptr; // Q4_0 / Q6_K / Q8_0 [K, N]
    const ggml_tensor * x         = nullptr; // F32 [K, T]
    const ggml_tensor * id_map    = nullptr; // optional I32 [N]
    ggml_tensor       * unary_dst = nullptr; // F32 [1, k, T]
    ggml_tensor       * cand_dst  = nullptr; // I32 [k, T] or mapped [1, k * T]
};

static bool df2_q8_uses_f32(
        const ggml_tensor * w,
        const ggml_tensor * x,
        int64_t             T,
        bool                check_ptrs) {
    if (w->type != GGML_TYPE_Q8_0 || T > 8) {
        return false;
    }
    if (!ggml_cuda_q8a16_enabled() || T > ggml_cuda_q8a16_max_t()) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) ||
            w->nb[1] != (size_t) (w->ne[0] / QK8_0) * sizeof(block_q8_0)) {
        return false;
    }
    if (check_ptrs) {
        if (w->buffer == nullptr ||
                ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ((uintptr_t) w->data & 1u) != 0 || ((uintptr_t) x->data & 15u) != 0) {
            return false;
        }
    }
    return true;
}

static bool match_df2_head_topk(
        const ggml_backend_cuda_context * ctx,
        const ggml_cgraph *               cgraph,
        int                               i,
        bool                              check_ptrs,
        df2_head_topk_match &             out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * logits_mm = cgraph->nodes[i];
    if (logits_mm == nullptr || logits_mm->op != GGML_OP_MUL_MAT || logits_mm->type != GGML_TYPE_F32 ||
            logits_mm->view_src != nullptr || (logits_mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            logits_mm->src[0] == nullptr || logits_mm->src[1] == nullptr ||
            logits_mm->src[2] != nullptr || logits_mm->src[3] != nullptr ||
            !ggml_is_contiguous(logits_mm) || logits_mm->ne[2] != 1 || logits_mm->ne[3] != 1 ||
            ggml_get_op_params_i32(logits_mm, 1) != 0) {
        return false;
    }

    const ggml_tensor * w = logits_mm->src[0];
    const ggml_tensor * x = logits_mm->src[1];
    if ((w->type != GGML_TYPE_Q4_0 && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) ||
            x->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[0] != x->ne[0] || logits_mm->ne[0] != w->ne[1] || logits_mm->ne[1] != x->ne[1]) {
        return false;
    }

    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    const int64_t T = x->ne[1];
    if (K < 32 || (K % ggml_blck_size(w->type)) != 0 || (K % QK8_1) != 0 ||
            N < 16 || N > 262144 || T < 1 || T > DF2_HEAD_MAX_T) {
        return false;
    }
    const bool use_q8_f32 = df2_q8_uses_f32(w, x, T, check_ptrs);
    const size_t q8_smem = use_q8_f32 ? 0u : ((size_t) T * (size_t) (K / QK8_1) * sizeof(block_q8_1));
    if (q8_smem > (size_t) (T <= 8 ? 40960u : 38912u)) {
        return false;
    }
    if (check_ptrs && (!df2_on_device(ctx, w) || !df2_on_device(ctx, x) ||
            ggml_cuda_q8p_touches(w) || ggml_cuda_q8p_touches(x))) {
        return false;
    }

    auto next_compute = [&](int from, int lim) -> int {
        for (int j = from; j < std::min(cgraph->n_nodes, lim); ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t == nullptr) {
                return -1;
            }
            if (!is_view_or_reshape_op(t->op)) {
                return j;
            }
        }
        return -1;
    };

    int cur_idx = next_compute(i + 1, i + 8);
    if (cur_idx < 0) {
        return false;
    }

    const ggml_tensor * scale_node = nullptr;
    const ggml_tensor * logits_cur = logits_mm;
    float scale_val = 1.0f;
    if (cgraph->nodes[cur_idx]->op == GGML_OP_SCALE) {
        const ggml_tensor * sc = cgraph->nodes[cur_idx];
        float s = 0.0f;
        float b = 0.0f;
        std::memcpy(&s, (const float *) sc->op_params + 0, sizeof(float));
        std::memcpy(&b, (const float *) sc->op_params + 1, sizeof(float));
        if (sc->src[0] != logits_mm || sc->type != GGML_TYPE_F32 || sc->view_src != nullptr ||
                (sc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(sc) ||
                !df2_shape_eq(sc, N, T, 1, 1) || b != 0.0f || !(s > 0.0f) || !std::isfinite(s)) {
            return false;
        }
        scale_node = sc;
        logits_cur = sc;
        scale_val  = s;
        cur_idx = next_compute(cur_idx + 1, cur_idx + 8);
        if (cur_idx < 0) {
            return false;
        }
    }

    ggml_tensor * cand_raw = cgraph->nodes[cur_idx];
    if (cand_raw->op != GGML_OP_TOP_K || cand_raw->type != GGML_TYPE_I32 || cand_raw->view_src != nullptr ||
            !ggml_is_contiguous(cand_raw) || cand_raw->ne[0] < 1 || cand_raw->ne[0] > DF2_HEAD_K_MAX ||
            cand_raw->ne[0] > N || cand_raw->ne[1] != T || cand_raw->ne[2] != 1 || cand_raw->ne[3] != 1 ||
            cand_raw->src[0] == nullptr || df2_unwrap_zero_offset(cand_raw->src[0]) != logits_cur ||
            !ggml_is_contiguous(cand_raw->src[0]) || cand_raw->src[0]->ne[0] != N || cand_raw->src[0]->ne[1] != T) {
        return false;
    }
    const int32_t k = (int32_t) cand_raw->ne[0];

    const int unary_idx = next_compute(cur_idx + 1, cur_idx + 8);
    if (unary_idx < 0) {
        return false;
    }
    ggml_tensor * unary_gr = cgraph->nodes[unary_idx];
    if (unary_gr->op != GGML_OP_GET_ROWS || unary_gr->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(unary_gr) || !df2_shape_eq(unary_gr, 1, k, T, 1) ||
            unary_gr->src[0] == nullptr || df2_unwrap_zero_offset(unary_gr->src[0]) != logits_cur ||
            !ggml_is_contiguous(unary_gr->src[0]) || !df2_shape_eq(unary_gr->src[0], 1, N, T, 1) ||
            unary_gr->src[1] == nullptr || df2_unwrap_zero_offset(unary_gr->src[1]) != cand_raw ||
            !ggml_is_contiguous(unary_gr->src[1]) || ggml_nelements(unary_gr->src[1]) != (int64_t) k * T) {
        return false;
    }

    int end_idx = unary_idx;
    ggml_tensor * cand_dst = cand_raw;
    const ggml_tensor * id_map = nullptr;
    const ggml_tensor * cand_cont = nullptr;
    ggml_tensor * mapped_gr = nullptr;

    // Optional shortlist id remapping: [CONT(cand_raw)] -> RESHAPE -> GET_ROWS(short_ids, flat_cand)
    const int after_idx = next_compute(unary_idx + 1, unary_idx + 8);
    if (after_idx >= 0) {
        int probe_idx = after_idx;
        const ggml_tensor * maybe_cont = cgraph->nodes[probe_idx];
        const ggml_tensor * cand_for_map = cand_raw;
        if (maybe_cont->op == GGML_OP_CONT && maybe_cont->type == GGML_TYPE_I32 &&
                maybe_cont->view_src == nullptr && ggml_is_contiguous(maybe_cont) &&
                maybe_cont->src[0] != nullptr && ggml_is_contiguous(maybe_cont->src[0]) &&
                df2_unwrap_zero_offset(maybe_cont->src[0]) == cand_raw &&
                ggml_nelements(maybe_cont) == (int64_t) k * T) {
            cand_cont = maybe_cont;
            cand_for_map = maybe_cont;
            probe_idx = next_compute(probe_idx + 1, probe_idx + 8);
        }
        if (probe_idx >= 0) {
            ggml_tensor * mg = cgraph->nodes[probe_idx];
            if (mg->op == GGML_OP_GET_ROWS && mg->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(mg) && df2_shape_eq(mg, 1, (int64_t) k * T, 1, 1) &&
                    mg->src[0] != nullptr && mg->src[1] != nullptr &&
                    df2_unwrap_zero_offset(mg->src[1]) == cand_for_map &&
                    ggml_is_contiguous(mg->src[1]) && ggml_nelements(mg->src[1]) == (int64_t) k * T) {
                const ggml_tensor * map_base = df2_unwrap_zero_offset(mg->src[0]);
                if (map_base != nullptr && map_base != logits_cur && map_base->type == GGML_TYPE_I32 &&
                        ggml_is_contiguous(mg->src[0]) && ggml_is_contiguous(map_base) &&
                        ggml_nelements(map_base) == N && df2_shape_eq(mg->src[0], 1, N, 1, 1)) {
                    mapped_gr = mg;
                    id_map    = map_base;
                    cand_dst  = mg;
                    end_idx   = probe_idx;
                }
            }
        }
    }

    if (mapped_gr != nullptr && df2_tensor_is_exposed_outside(cgraph, i, end_idx, cand_raw)) {
        return false;
    }

    std::unordered_set<const ggml_tensor *> owned = { logits_mm, cand_raw, unary_gr };
    if (scale_node != nullptr) { owned.insert(scale_node); }
    if (cand_cont  != nullptr) { owned.insert(cand_cont); }
    if (mapped_gr  != nullptr) { owned.insert(mapped_gr); }

    std::unordered_set<const ggml_tensor *> exposed = { unary_gr, cand_dst };
    if (!df2_verify_subgraph_closed(cgraph, i, end_idx, owned, exposed)) {
        return false;
    }

    if (check_ptrs) {
        if (!df2_on_device(ctx, unary_gr) || !df2_on_device(ctx, cand_dst) ||
                (id_map && !df2_on_device(ctx, id_map)) ||
                ggml_cuda_q8p_touches(unary_gr) || ggml_cuda_q8p_touches(cand_dst) ||
                (id_map && ggml_cuda_q8p_touches(id_map))) {
            return false;
        }
        struct pr { const void * p; size_t n; };
        const pr ins[] = {
            { w->data, ggml_nbytes(w) },
            { x->data, ggml_nbytes(x) },
            { id_map ? id_map->data : nullptr, id_map ? ggml_nbytes(id_map) : 0 },
        };
        const size_t u_b = ggml_nbytes(unary_gr);
        const size_t c_b = ggml_nbytes(cand_dst);
        for (const auto & in : ins) {
            if (df2_ranges_overlap(in.p, in.n, unary_gr->data, u_b)) { return false; }
            if (df2_ranges_overlap(in.p, in.n, cand_dst->data, c_b)) { return false; }
        }
        if (df2_ranges_overlap(unary_gr->data, u_b, cand_dst->data, c_b)) {
            return false;
        }
    }

    out = df2_head_topk_match{};
    out.end_idx    = end_idx;
    out.k          = k;
    out.T          = (int32_t) T;
    out.scale      = scale_val;
    out.use_q8_f32 = use_q8_f32;
    out.w          = w;
    out.x          = x;
    out.id_map     = id_map;
    out.unary_dst  = unary_gr;
    out.cand_dst   = cand_dst;
    return true;
}

static __device__ __forceinline__ bool df2_is_better_desc(uint32_t ka, int32_t ia, uint32_t kb, int32_t ib) {
    if (ib < 0) {
        return ia >= 0;
    }
    if (ia < 0) {
        return false;
    }
    return ka > kb || (ka == kb && ia < ib);
}

template <int SIZE>
static __device__ __forceinline__ void df2_bitonic_sort_desc(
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
                const bool p0_better = df2_is_better_desc(k0, i0, k1, i1);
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

struct df2_cand_pair {
    float   val;
    int32_t idx;
};

template <int MAX_T>
static __device__ __forceinline__ void df2_warp_dot_row_q8_0_f32(
        const void  * __restrict__ row_ptr,
        const float * __restrict__ x_ptr,
        const int                  K,
        const int                  n_blocks_w,
        const int                  T,
        const int                  kbx0,
        const int                  blocks_per_iter,
        const int                  iq,
        float                      (&sums)[MAX_T]) {
    auto cvt4 = [](const int q, float * f) {
        const uint32_t u = (uint32_t) q ^ 0x80808080u;
        f[0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
        f[1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
        f[2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
        f[3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
    };
    for (int kbx = kbx0; kbx < n_blocks_w; kbx += blocks_per_iter) {
        const block_q8_0 * bw = (const block_q8_0 *) row_ptr + kbx;
        const int   q0 = get_int_b2(bw->qs, 2 * iq + 0);
        const int   q1 = get_int_b2(bw->qs, 2 * iq + 1);
        const float d  = __half2float(bw->d);
        float f[8];
        cvt4(q0, f + 0);
        cvt4(q1, f + 4);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4 * xp = (const float4 *) (x_ptr + (size_t) t * (size_t) K + (size_t) kbx * QK8_0 + iq * 8);
                const float4 x0 = __ldg(xp + 0);
                const float4 x1 = __ldg(xp + 1);
                float p = f[0] * x0.x;
                p = fmaf(f[1], x0.y, p);
                p = fmaf(f[2], x0.z, p);
                p = fmaf(f[3], x0.w, p);
                p = fmaf(f[4], x1.x, p);
                p = fmaf(f[5], x1.y, p);
                p = fmaf(f[6], x1.z, p);
                p = fmaf(f[7], x1.w, p);
                sums[t] = fmaf(d, p, sums[t]);
            }
        }
    }
}

enum df2_act_mode {
    DF2_ACT_Q8_1_MMVQ,
    DF2_ACT_Q8_1_D4,
    DF2_ACT_Q8_1_MMQ_DS4,
    DF2_ACT_F32,
};

template <bool D4_SCALE>
static __device__ __forceinline__ void df2_quantize_q8_1_mmq_elem(
        const float * __restrict__ x, block_q8_1 * __restrict__ y, const int64_t i_cont) {
    const int64_t ib  = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;
    const float xi = x[i_cont];
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d_inv = amax == 0.0f ? 0.0f : (127.0f / amax);
    const int8_t q = amax == 0.0f ? 0 : roundf(xi * d_inv);
    y[ib].qs[iqs] = q;
    if (iqs == 0) {
        const float d = amax == 0.0f ? 0.0f : (1.0f / d_inv);
        if constexpr (D4_SCALE) {
            memcpy(&y[ib].ds, &d, sizeof(float));
        } else {
            y[ib].ds = make_half2(d, 0.0f);
        }
    }
}

static __device__ __forceinline__ float df2_vec_dot_q4_0_q8_1_mmq(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        const int v   = get_int_b2(bq4_0->qs, iqs + i);
        const int u0  = get_int_b4(bq8_1->qs, iqs + i);
        const int u1  = get_int_b4(bq8_1->qs, iqs + i + QI4_0);
        const int vi0 = __vsub4((v >> 0) & 0x0F0F0F0F, 0x08080808);
        const int vi1 = __vsub4((v >> 4) & 0x0F0F0F0F, 0x08080808);
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    return __half2float(bq4_0->d) * __low2float(bq8_1->ds) * (float) sumi;
}

static __device__ __forceinline__ float df2_vec_dot_q8_0_q8_1_d4(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }
    float d8_1 = 0.0f;
    memcpy(&d8_1, &bq8_1->ds, sizeof(float));
    return __half2float(bq8_0->d) * d8_1 * (float) sumi;
}

static __device__ __forceinline__ float df2_vec_dot_q6_K_q8_1_d4(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t * scales = bq6_K->scales + scale_offset;
    int   u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        memcpy(&d8[i], &bq8_1[bq8_offset + 2 * i].ds, sizeof(float));
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);
}

template <ggml_type WT, int MAX_T, df2_act_mode ACT>
static __device__ __forceinline__ void df2_warp_dot_row(
        const void       * __restrict__ row_ptr,
        const block_q8_1 * __restrict__ s_q8,
        const int                       n_blocks_w,
        const int                       n_blocks_q8,
        const int                       T,
        const int                       kbx0,
        const int                       blocks_per_iter,
        const int                       kqs,
        float                           (&sums)[MAX_T]) {
    constexpr int qk_ratio = ggml_cuda_type_traits<WT>::qk / QK8_1;
    for (int kbx = kbx0; kbx < n_blocks_w; kbx += blocks_per_iter) {
        const int kby = kbx * qk_ratio;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const block_q8_1 * y_blk = s_q8 + t * n_blocks_q8 + kby;
                if constexpr (WT == GGML_TYPE_Q4_0) {
                    sums[t] += (ACT == DF2_ACT_Q8_1_MMQ_DS4) ? df2_vec_dot_q4_0_q8_1_mmq(row_ptr, y_blk, kbx, kqs)
                                                             : vec_dot_q4_0_q8_1(row_ptr, y_blk, kbx, kqs);
                } else if constexpr (WT == GGML_TYPE_Q6_K) {
                    sums[t] += (ACT == DF2_ACT_Q8_1_D4) ? df2_vec_dot_q6_K_q8_1_d4(row_ptr, y_blk, kbx, kqs)
                                                        : vec_dot_q6_K_q8_1(row_ptr, y_blk, kbx, kqs);
                } else {
                    sums[t] += (ACT == DF2_ACT_Q8_1_D4) ? df2_vec_dot_q8_0_q8_1_d4(row_ptr, y_blk, kbx, kqs)
                                                        : vec_dot_q8_0_q8_1(row_ptr, y_blk, kbx, kqs);
                }
            }
        }
    }
}

template <ggml_type WT, int MAX_T, df2_act_mode ACT>
static __global__ void __launch_bounds__(DF2_HEAD_BLOCK, 1)
df2_head_topk_stage1_kernel(
        const uint8_t   * __restrict__ w_ptr,
        const float     * __restrict__ x_ptr,
        df2_cand_pair   * __restrict__ partial_out,
        const int                      K,
        const int                      N,
        const int                      T,
        const int                      k,
        const float                    scale_val) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int n_blocks_q8 = K / QK8_1;
    constexpr int qk_w  = ggml_cuda_type_traits<WT>::qk;
    constexpr int qi_w  = ggml_cuda_type_traits<WT>::qi;
    constexpr int bs_w  = ggml_cuda_type_traits<WT>::bs;
    constexpr int vdr_w = (WT == GGML_TYPE_Q4_0) ? VDR_Q4_0_Q8_1_MMVQ :
                          (WT == GGML_TYPE_Q6_K) ? VDR_Q6_K_Q8_1_MMVQ : VDR_Q8_0_Q8_1_MMVQ;
    static_assert(qi_w % vdr_w == 0, "qi must divide by vdr");
    constexpr int lanes_per_blk   = qi_w / vdr_w;
    constexpr int blocks_per_iter = 32 / lanes_per_blk;

    const int n_blocks_w = K / qk_w;
    const size_t row_bytes = (size_t) n_blocks_w * (size_t) bs_w;

    block_q8_1 * s_q8 = (block_q8_1 *) smem;

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ACT != DF2_ACT_F32) {
        const int total_in = T * K;
        for (int i0 = tid; i0 < total_in; i0 += DF2_HEAD_BLOCK) {
            if constexpr (ACT == DF2_ACT_Q8_1_D4) {
                df2_quantize_q8_1_mmq_elem<true>(x_ptr, s_q8, i0);
            } else if constexpr (ACT == DF2_ACT_Q8_1_MMQ_DS4) {
                df2_quantize_q8_1_mmq_elem<false>(x_ptr, s_q8, i0);
            } else {
                quantize_q8_1_elem<false>(x_ptr, s_q8, i0, i0);
            }
        }
    }

    __shared__ uint32_t s_top_key[MAX_T][DF2_HEAD_K_MAX];
    __shared__ float    s_top_val[MAX_T][DF2_HEAD_K_MAX];
    __shared__ int32_t  s_top_idx[MAX_T][DF2_HEAD_K_MAX];

    __shared__ uint32_t s_tile_key[256];
    __shared__ float    s_tile_val[256];
    __shared__ int32_t  s_tile_idx[256];

    for (int p = tid; p < MAX_T * DF2_HEAD_K_MAX; p += DF2_HEAD_BLOCK) {
        const int pt = p / DF2_HEAD_K_MAX;
        const int pk = p - pt * DF2_HEAD_K_MAX;
        s_top_key[pt][pk] = 0u;
        s_top_val[pt][pk] = -INFINITY;
        s_top_idx[pt][pk] = -1;
    }
    __syncthreads();

    const int rows_per_cta = (N + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r_beg = (int) blockIdx.x * rows_per_cta;
    const int r_end = min(N, r_beg + rows_per_cta);

    const int kbx0 = lane / lanes_per_blk;
    const int kqs  = vdr_w * (lane % lanes_per_blk);

    bool has_top = false;

    for (int tile_base = r_beg; tile_base < r_end; tile_base += 256) {
        float   my_val[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            my_val[t] = -INFINITY;
        }
        int32_t my_row = -1;

        const int warp_row0 = tile_base + warp * 32;
        const int warp_n    = max(0, min(32, r_end - warp_row0));

        for (int j = 0; j < warp_n; ++j) {
            const int row = warp_row0 + j;
            const uint8_t * rp = w_ptr + (size_t) row * row_bytes;
            float sums[MAX_T] = {};
            if constexpr (ACT == DF2_ACT_F32) {
                df2_warp_dot_row_q8_0_f32<MAX_T>(rp, x_ptr, K, n_blocks_w, T, kbx0, blocks_per_iter, lane & 3, sums);
            } else {
                df2_warp_dot_row<WT, MAX_T, ACT>(rp, s_q8, n_blocks_w, n_blocks_q8, T, kbx0, blocks_per_iter, kqs, sums);
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const float reduced = warp_reduce_sum<WARP_SIZE>(sums[t]);
                    if (lane == j) {
                        my_val[t] = reduced;
                    }
                }
            }
            if (lane == j) {
                my_row = row;
            }
        }

        for (int t = 0; t < T; ++t) {
            const float val_t = (my_row >= 0 && scale_val != 1.0f) ? (my_val[t] * scale_val) : my_val[t];
            s_tile_key[tid] = (my_row >= 0) ? topk_ampere_ord_key(val_t) : 0u;
            s_tile_val[tid] = (my_row >= 0) ? val_t : -INFINITY;
            s_tile_idx[tid] = my_row;
            __syncthreads();

            df2_bitonic_sort_desc<256>(s_tile_key, s_tile_val, s_tile_idx);

            if (!has_top) {
                if (tid < k) {
                    s_top_key[t][tid] = s_tile_key[tid];
                    s_top_val[t][tid] = s_tile_val[tid];
                    s_top_idx[t][tid] = s_tile_idx[tid];
                }
                __syncthreads();
            } else {
                // Merge s_top[t][0..k-1] with s_tile[0..k-1] inside a 64-element bitonic sort (k <= 32).
                if (tid < 64) {
                    if (tid < k) {
                        // keep s_tile_*[tid]
                    } else if (tid < 32) {
                        s_tile_key[tid] = 0u;
                        s_tile_val[tid] = -INFINITY;
                        s_tile_idx[tid] = -1;
                    } else if (tid - 32 < k) {
                        s_tile_key[tid] = s_top_key[t][tid - 32];
                        s_tile_val[tid] = s_top_val[t][tid - 32];
                        s_tile_idx[tid] = s_top_idx[t][tid - 32];
                    } else {
                        s_tile_key[tid] = 0u;
                        s_tile_val[tid] = -INFINITY;
                        s_tile_idx[tid] = -1;
                    }
                }
                __syncthreads();

                df2_bitonic_sort_desc<64>(s_tile_key, s_tile_val, s_tile_idx);

                if (tid < k) {
                    s_top_key[t][tid] = s_tile_key[tid];
                    s_top_val[t][tid] = s_tile_val[tid];
                    s_top_idx[t][tid] = s_tile_idx[tid];
                }
                __syncthreads();
            }
        }
        has_top = true;
    }

    const int G = (int) gridDim.x;
    for (int t = 0; t < T; ++t) {
        if (tid < k) {
            partial_out[((size_t) t * (size_t) G + (size_t) blockIdx.x) * (size_t) k + (size_t) tid] =
                { s_top_val[t][tid], s_top_idx[t][tid] };
        }
    }
}

static __global__ void __launch_bounds__(DF2_HEAD_BLOCK, 2)
df2_head_topk_stage2_kernel(
        const df2_cand_pair * __restrict__ partial_in,
        const int                          G,
        const int                          k,
        const int32_t       * __restrict__ id_map,
        int32_t             * __restrict__ cand_dst,
        float               * __restrict__ unary_dst) {
    __shared__ uint32_t s_key[256];
    __shared__ float    s_val[256];
    __shared__ int32_t  s_idx[256];

    __shared__ uint32_t s_top_key[DF2_HEAD_K_MAX];
    __shared__ float    s_top_val[DF2_HEAD_K_MAX];
    __shared__ int32_t  s_top_idx[DF2_HEAD_K_MAX];

    __shared__ uint32_t s_surv_key[512];
    __shared__ float    s_surv_val[512];
    __shared__ int32_t  s_surv_idx[512];
    __shared__ int32_t  s_buf_cnt;

    const int tid = (int) threadIdx.x;
    const int t   = (int) blockIdx.x;
    const int n_partial = G * k;
    const df2_cand_pair * p_in = partial_in + (size_t) t * (size_t) n_partial;

    if (tid < n_partial) {
        const df2_cand_pair p = p_in[tid];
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

    df2_bitonic_sort_desc<256>(s_key, s_val, s_idx);

    if (tid < DF2_HEAD_K_MAX) {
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

    auto flush_survivors = [&]() {
        const int cnt = s_buf_cnt;
        for (int b = 0; b < cnt; b += 192) {
            const int n_batch = min(192, cnt - b);
            if (n_batch <= 64 && tid < 128) {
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
            if (n_batch <= 64) {
                __syncthreads();
                df2_bitonic_sort_desc<128>(s_key, s_val, s_idx);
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
                df2_bitonic_sort_desc<256>(s_key, s_val, s_idx);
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

    for (int off = 256; off < n_partial; off += 256) {
        const int src_i = off + tid;
        float    my_val = -INFINITY;
        int32_t  my_idx = -1;
        uint32_t my_key = 0u;
        if (src_i < n_partial) {
            const df2_cand_pair p = p_in[src_i];
            my_val = p.val;
            my_idx = p.idx;
            my_key = (p.idx >= 0) ? topk_ampere_ord_key(p.val) : 0u;
        }
        const uint32_t thr_key = s_top_key[k - 1];
        const int32_t  thr_idx = s_top_idx[k - 1];
        const bool beats = (my_idx >= 0) && df2_is_better_desc(my_key, my_idx, thr_key, thr_idx);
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

    // Match ggml_top_k (top-k-ampere.cu): emit surviving candidate rows sorted by ascending row index.
    if (tid < 32) {
        if (tid < k) {
            const int32_t row_id = s_top_idx[tid];
            s_key[tid] = (row_id >= 0) ? (uint32_t) row_id : 0xffffffffu;
            s_val[tid] = s_top_val[tid];
            s_idx[tid] = row_id;
        } else {
            s_key[tid] = 0xffffffffu;
            s_val[tid] = -INFINITY;
            s_idx[tid] = -1;
        }
    }
    __syncthreads();
    for (int size = 2; size <= 32; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < 16) {
                const int p0 = 2 * tid - (tid & (stride - 1));
                const int p1 = p0 + stride;
                const bool asc = ((p0 & size) == 0);
                const uint32_t k0 = s_key[p0], k1 = s_key[p1];
                if (asc ? (k0 > k1) : (k0 < k1)) {
                    const float   v0 = s_val[p0], v1 = s_val[p1];
                    const int32_t i0 = s_idx[p0], i1 = s_idx[p1];
                    s_key[p0] = k1; s_key[p1] = k0;
                    s_val[p0] = v1; s_val[p1] = v0;
                    s_idx[p0] = i1; s_idx[p1] = i0;
                }
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        const int32_t row_id = s_idx[tid];
        const size_t  out_i  = (size_t) t * (size_t) k + (size_t) tid;
        cand_dst[out_i]  = (id_map != nullptr && row_id >= 0) ? id_map[row_id] : row_id;
        unary_dst[out_i] = s_val[tid];
    }
}

template <ggml_type WT>
static void launch_df2_head_stage1_t(
        const uint8_t * w_ptr, const float * x_ptr, df2_cand_pair * scratch,
        int G, int K, int N, int T, int k, float scale_val, bool use_q8_f32, size_t smem, cudaStream_t stream) {
    if constexpr (WT == GGML_TYPE_Q4_0) {
        if (T <= 8) {
            df2_head_topk_stage1_kernel<WT, 8, DF2_ACT_Q8_1_MMVQ><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                    w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
        } else {
            df2_head_topk_stage1_kernel<WT, 16, DF2_ACT_Q8_1_MMQ_DS4><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                    w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
        }
    } else if constexpr (WT == GGML_TYPE_Q6_K) {
        if (T <= 4) {
            df2_head_topk_stage1_kernel<WT, 8, DF2_ACT_Q8_1_MMVQ><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                    w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
        } else if (T <= 8) {
            df2_head_topk_stage1_kernel<WT, 8, DF2_ACT_Q8_1_D4><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                    w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
        } else {
            df2_head_topk_stage1_kernel<WT, 16, DF2_ACT_Q8_1_D4><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                    w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
        }
    } else {
        if (T <= 8) {
            if (use_q8_f32) {
                df2_head_topk_stage1_kernel<WT, 8, DF2_ACT_F32><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                        w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
            } else {
                df2_head_topk_stage1_kernel<WT, 8, DF2_ACT_Q8_1_MMVQ><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                        w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
            }
        } else {
            df2_head_topk_stage1_kernel<WT, 16, DF2_ACT_Q8_1_D4><<<G, DF2_HEAD_BLOCK, smem, stream>>>(
                    w_ptr, x_ptr, scratch, K, N, T, k, scale_val);
        }
    }
}

static void launch_df2_head_topk(ggml_backend_cuda_context & ctx, const df2_head_topk_match & m) {
    const int K = (int) m.w->ne[0];
    const int N = (int) m.w->ne[1];
    const int G = std::min(DF2_HEAD_MAX_GRID, (N + 255) / 256);
    const int n_partial = m.T * G * m.k;
    const size_t q8_smem = m.use_q8_f32 ? 0u : ((size_t) m.T * (size_t) (K / QK8_1) * sizeof(block_q8_1));

    ggml_cuda_pool_alloc<df2_cand_pair> scratch(ctx.pool(), (size_t) n_partial);

    const uint8_t * w_ptr = (const uint8_t *) m.w->data;
    const float   * x_ptr = (const float *) m.x->data;
    if (m.w->type == GGML_TYPE_Q4_0) {
        launch_df2_head_stage1_t<GGML_TYPE_Q4_0>(w_ptr, x_ptr, scratch.get(), G, K, N, m.T, m.k, m.scale, false, q8_smem, ctx.stream());
    } else if (m.w->type == GGML_TYPE_Q6_K) {
        launch_df2_head_stage1_t<GGML_TYPE_Q6_K>(w_ptr, x_ptr, scratch.get(), G, K, N, m.T, m.k, m.scale, false, q8_smem, ctx.stream());
    } else {
        launch_df2_head_stage1_t<GGML_TYPE_Q8_0>(w_ptr, x_ptr, scratch.get(), G, K, N, m.T, m.k, m.scale, m.use_q8_f32, q8_smem, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());

    df2_head_topk_stage2_kernel<<<m.T, DF2_HEAD_BLOCK, 0, ctx.stream()>>>(
            scratch.get(),
            G,
            m.k,
            m.id_map ? (const int32_t *) m.id_map->data : nullptr,
            (int32_t *) m.cand_dst->data,
            (float *)   m.unary_dst->data);
    CUDA_CHECK(cudaGetLastError());
}

// =================================================================================================
// Stage B: Fused DFlash2 Selector Scoring & Lattice Packing
// =================================================================================================

struct df2_sel_run_info {
    int64_t K          = 0;
    int64_t R          = 0;
    int64_t V          = 0;
    int64_t E          = 0;
    int64_t n_pos      = 0;
    int64_t n_blocks   = 0;
    int64_t n_score_rows = 0;
    int64_t beg_pos    = 0;
    int64_t n_pred     = 0;

    const ggml_tensor * cand_base  = nullptr;
    const ggml_tensor * unary_base = nullptr;
    const ggml_tensor * gate_base  = nullptr;
    const ggml_tensor * sel_next   = nullptr;
    const ggml_tensor * sel_prev   = nullptr;
    const ggml_tensor * tokens           = nullptr;
    int64_t             tokens_per_block = 0; // anchor run only
};

static bool match_df2_score_run(
        const ggml_tensor *                       pad,
        bool                                      expect_anchor,
        std::unordered_set<const ggml_tensor *> & owned,
        df2_sel_run_info &                        info) {
    if (pad == nullptr || pad->op != GGML_OP_PAD || pad->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(pad) || pad->ne[3] != 1) {
        return false;
    }
    const int64_t E        = pad->ne[0];
    const int64_t n_pos    = pad->ne[1];
    const int64_t n_blocks = pad->ne[2];
    if (E <= 0 || n_pos <= 0 || n_blocks <= 0) {
        return false;
    }

    const ggml_tensor * cat_row = pad->src[0];
    if (cat_row == nullptr || cat_row->op != GGML_OP_CONCAT || cat_row->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(cat_row, 0) != 0 ||
            !df2_shape_eq(cat_row->src[0], cat_row->ne[0] - (cat_row->src[1] ? cat_row->src[1]->ne[0] : 0), n_pos, n_blocks, 1) ||
            cat_row->ne[1] != n_pos || cat_row->ne[2] != n_blocks || cat_row->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * cast_cand = cat_row->src[0];
    const ggml_tensor * res_score = cat_row->src[1];
    if (cast_cand == nullptr || cast_cand->op != GGML_OP_CPY || cast_cand->type != GGML_TYPE_F32 ||
            cast_cand->view_src != nullptr || cast_cand->src[1] != cast_cand ||
            res_score == nullptr || res_score->op != GGML_OP_RESHAPE || res_score->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * cand_run = cast_cand->src[0];
    if (cand_run == nullptr || cand_run->op != GGML_OP_CONT || cand_run->type != GGML_TYPE_I32 ||
            cand_run->ne[1] != n_pos || cand_run->ne[2] != n_blocks || cand_run->ne[3] != 1) {
        return false;
    }
    const int64_t K = cand_run->ne[0];
    const int64_t row_used = K + K * K;
    if (K < 2 || K > DF2_SEL_K_MAX || E < row_used ||
            !df2_shape_eq(cat_row, row_used, n_pos, n_blocks, 1) ||
            !df2_shape_eq(res_score, K * K, n_pos, n_blocks, 1)) {
        return false;
    }
    if (ggml_get_op_params_i32(pad, 0) != 0 ||
            ggml_get_op_params_i32(pad, 1) != (int32_t) (E - row_used) ||
            ggml_get_op_params_i32(pad, 2) != 0 || ggml_get_op_params_i32(pad, 3) != 0 ||
            ggml_get_op_params_i32(pad, 4) != 0 || ggml_get_op_params_i32(pad, 5) != 0 ||
            ggml_get_op_params_i32(pad, 6) != 0 || ggml_get_op_params_i32(pad, 7) != 0 ||
            ggml_get_op_params_i32(pad, 8) != 0) {
        return false;
    }

    // Note: ggml_new_tensor_impl flattens nested views so *_view->view_src points to the root tensor while
    // *_view->src[0] points to the intermediate GGML_OP_RESHAPE block view.
    const ggml_tensor * cand_view = cand_run->src[0];
    if (cand_view == nullptr || cand_view->op != GGML_OP_VIEW ||
            cand_view->src[0] == nullptr || cand_view->src[0]->op != GGML_OP_RESHAPE ||
            cand_view->src[0]->ne[0] != K || cand_view->src[0]->ne[2] != n_blocks ||
            cand_view->src[0]->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * cand_blk = cand_view->src[0];
    const int64_t n_score_rows = cand_blk->ne[1];
    if (n_score_rows < n_pos || cand_blk->nb[1] == 0 || (cand_view->view_offs % cand_blk->nb[1]) != 0 ||
            cand_view->nb[1] != cand_blk->nb[1] || cand_view->nb[2] != cand_blk->nb[2]) {
        return false;
    }
    const int64_t beg_pos = (int64_t) (cand_view->view_offs / cand_blk->nb[1]);
    if (beg_pos < 0 || beg_pos + n_pos > n_score_rows) {
        return false;
    }
    const ggml_tensor * cand_base = df2_unwrap_zero_offset(cand_blk);
    if (cand_base == nullptr || cand_view->view_src != cand_base ||
            cand_base->type != GGML_TYPE_I32 || !ggml_is_contiguous(cand_base) ||
            ggml_nelements(cand_base) != K * n_score_rows * n_blocks) {
        return false;
    }

    const ggml_tensor * add_score = res_score->src[0];
    if (add_score == nullptr || add_score->op != GGML_OP_ADD || add_score->type != GGML_TYPE_F32 ||
            !df2_shape_eq(add_score, K, K, n_pos, n_blocks)) {
        return false;
    }
    const ggml_tensor * mm_or_rep  = add_score->src[0];
    const ggml_tensor * unary_rep  = add_score->src[1];
    if (mm_or_rep == nullptr || unary_rep == nullptr || unary_rep->op != GGML_OP_REPEAT ||
            !df2_shape_eq(unary_rep, K, K, n_pos, n_blocks)) {
        return false;
    }

    const ggml_tensor * unary_bcast = unary_rep->src[0];
    if (unary_bcast == nullptr || unary_bcast->op != GGML_OP_RESHAPE ||
            !df2_shape_eq(unary_bcast, K, 1, n_pos, n_blocks)) {
        return false;
    }
    const ggml_tensor * unary_run = unary_bcast->src[0];
    if (unary_run == nullptr || unary_run->op != GGML_OP_CONT || unary_run->type != GGML_TYPE_F32 ||
            !df2_shape_eq(unary_run, K, n_pos, n_blocks, 1)) {
        return false;
    }
    const ggml_tensor * unary_view = unary_run->src[0];
    if (unary_view == nullptr || unary_view->op != GGML_OP_VIEW ||
            unary_view->src[0] == nullptr || unary_view->src[0]->op != GGML_OP_RESHAPE ||
            !df2_shape_eq(unary_view->src[0], K, n_score_rows, n_blocks, 1)) {
        return false;
    }
    const ggml_tensor * unary_blk = unary_view->src[0];
    if (unary_view->view_offs != (size_t) beg_pos * unary_blk->nb[1] ||
            unary_view->nb[1] != unary_blk->nb[1] || unary_view->nb[2] != unary_blk->nb[2]) {
        return false;
    }
    const ggml_tensor * unary_base = df2_unwrap_zero_offset(unary_blk);
    if (unary_base == nullptr || unary_view->view_src != unary_base ||
            unary_base->type != GGML_TYPE_F32 || !ggml_is_contiguous(unary_base) ||
            ggml_nelements(unary_base) != K * n_score_rows * n_blocks) {
        return false;
    }

    const ggml_tensor * mm = nullptr;
    const ggml_tensor * mm_rep = nullptr;
    int64_t n_pred = 0;
    if (expect_anchor) {
        if (n_pos != 1 || mm_or_rep->op != GGML_OP_REPEAT || !df2_shape_eq(mm_or_rep, K, K, 1, n_blocks)) {
            return false;
        }
        mm_rep = mm_or_rep;
        mm = mm_rep->src[0];
        n_pred = 1;
    } else {
        mm = mm_or_rep;
        n_pred = K;
    }
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(mm, 1) != 0 || !df2_shape_eq(mm, K, n_pred, n_pos, n_blocks)) {
        return false;
    }

    const ggml_tensor * succ_4d  = mm->src[0];
    const ggml_tensor * cond_mul = mm->src[1];
    if (succ_4d == nullptr || succ_4d->op != GGML_OP_RESHAPE || succ_4d->ne[1] != K ||
            succ_4d->ne[2] != n_pos || succ_4d->ne[3] != n_blocks ||
            cond_mul == nullptr || cond_mul->op != GGML_OP_MUL) {
        return false;
    }
    const int64_t R = succ_4d->ne[0];
    if (R <= 0 || R > DF2_SEL_R_MAX || K * R > DF2_SEL_KR_MAX ||
            !df2_shape_eq(cond_mul, R, n_pred, n_pos, n_blocks)) {
        return false;
    }

    const ggml_tensor * succ_gr = succ_4d->src[0];
    if (succ_gr == nullptr || succ_gr->op != GGML_OP_GET_ROWS || succ_gr->type != GGML_TYPE_F32 ||
            succ_gr->src[0] == nullptr || succ_gr->src[1] == nullptr ||
            succ_gr->src[1]->op != GGML_OP_RESHAPE || succ_gr->src[1]->src[0] != cand_run ||
            !df2_shape_eq(succ_gr->src[1], K * n_pos * n_blocks, 1, 1, 1)) {
        return false;
    }
    const ggml_tensor * sel_next = succ_gr->src[0];
    if ((sel_next->type != GGML_TYPE_F32 && sel_next->type != GGML_TYPE_Q8_0) ||
            !ggml_is_contiguous(sel_next) || sel_next->ne[0] != R ||
            sel_next->ne[1] <= 0 || sel_next->ne[2] != 1 || sel_next->ne[3] != 1) {
        return false;
    }
    const int64_t V = sel_next->ne[1];

    const ggml_tensor * pred_4d  = cond_mul->src[0];
    const ggml_tensor * gate_rep = cond_mul->src[1];
    if (pred_4d == nullptr || pred_4d->op != GGML_OP_RESHAPE || !df2_shape_eq(pred_4d, R, n_pred, n_pos, n_blocks) ||
            gate_rep == nullptr || gate_rep->op != GGML_OP_REPEAT || !df2_shape_eq(gate_rep, R, n_pred, n_pos, n_blocks)) {
        return false;
    }
    const ggml_tensor * gate_bcast = gate_rep->src[0];
    if (gate_bcast == nullptr || gate_bcast->op != GGML_OP_RESHAPE || !df2_shape_eq(gate_bcast, R, 1, n_pos, n_blocks)) {
        return false;
    }
    const ggml_tensor * gate_run = gate_bcast->src[0];
    if (gate_run == nullptr || gate_run->op != GGML_OP_CONT || gate_run->type != GGML_TYPE_F32 ||
            !df2_shape_eq(gate_run, R, n_pos, n_blocks, 1)) {
        return false;
    }
    const ggml_tensor * gate_view = gate_run->src[0];
    if (gate_view == nullptr || gate_view->op != GGML_OP_VIEW ||
            gate_view->src[0] == nullptr || gate_view->src[0]->op != GGML_OP_RESHAPE ||
            !df2_shape_eq(gate_view->src[0], R, n_score_rows, n_blocks, 1)) {
        return false;
    }
    const ggml_tensor * gate_blk = gate_view->src[0];
    if (gate_view->view_offs != (size_t) beg_pos * gate_blk->nb[1] ||
            gate_view->nb[1] != gate_blk->nb[1] || gate_view->nb[2] != gate_blk->nb[2]) {
        return false;
    }
    const ggml_tensor * gate_base = df2_unwrap_zero_offset(gate_blk);
    if (gate_base == nullptr || gate_view->view_src != gate_base ||
            gate_base->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_base) ||
            ggml_nelements(gate_base) != R * n_score_rows * n_blocks) {
        return false;
    }

    const ggml_tensor * pred_gr = pred_4d->src[0];
    if (pred_gr == nullptr || pred_gr->op != GGML_OP_GET_ROWS || pred_gr->type != GGML_TYPE_F32 ||
            pred_gr->src[0] == nullptr || pred_gr->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * sel_prev = pred_gr->src[0];
    if ((sel_prev->type != GGML_TYPE_F32 && sel_prev->type != GGML_TYPE_Q8_0) ||
            !ggml_is_contiguous(sel_prev) || sel_prev->ne[0] != R || sel_prev->ne[1] != V ||
            sel_prev->ne[2] != 1 || sel_prev->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * tokens_base      = nullptr;
    int64_t             tokens_per_block = 0;
    const ggml_tensor * pred_ids_cont    = nullptr;
    if (expect_anchor) {
        const ggml_tensor * aid = pred_gr->src[1];
        if (aid->op != GGML_OP_CONT || aid->type != GGML_TYPE_I32 || !df2_shape_eq(aid, n_blocks, 1, 1, 1) ||
                aid->src[0] == nullptr) {
            return false;
        }
        const ggml_tensor * tok_src = aid->src[0];
        if (tok_src->op == GGML_OP_VIEW) {
            if (tok_src->type != GGML_TYPE_I32 || tok_src->view_offs != 0 ||
                    !df2_shape_eq(tok_src, 1, n_blocks, 1, 1) ||
                    tok_src->nb[0] != sizeof(int32_t) ||
                    tok_src->src[0] == nullptr || tok_src->view_src == nullptr) {
                return false;
            }
            tokens_base = df2_unwrap_zero_offset(tok_src->src[0]);
            if (tokens_base == nullptr || tok_src->view_src != tokens_base || tokens_base->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(tokens_base) ||
                    tokens_base->ne[1] != 1 || tokens_base->ne[2] != 1 || tokens_base->ne[3] != 1 ||
                    (tokens_base->ne[0] % n_blocks) != 0) {
                return false;
            }
            tokens_per_block = tokens_base->ne[0] / n_blocks;
            if (tok_src->nb[1] != (size_t) tokens_per_block * tokens_base->nb[0]) {
                return false;
            }
        } else if (tok_src->op == GGML_OP_NONE && tok_src->view_src == nullptr) {
            // Scheduler split-input copy of the CPU anchor-id view preserves ne/nb stride layout on CUDA.
            if (tok_src->type != GGML_TYPE_I32 || !df2_shape_eq(tok_src, 1, n_blocks, 1, 1) ||
                    tok_src->nb[0] != sizeof(int32_t) ||
                    tok_src->nb[1] < sizeof(int32_t) || (tok_src->nb[1] % sizeof(int32_t)) != 0 ||
                    tok_src->nb[2] < (size_t) n_blocks * tok_src->nb[1]) {
                return false;
            }
            tokens_base      = tok_src;
            tokens_per_block = (int64_t) (tok_src->nb[1] / sizeof(int32_t));
        } else {
            return false;
        }
        pred_ids_cont = aid;
    } else {
        const ggml_tensor * pid = pred_gr->src[1];
        if (pid->op != GGML_OP_RESHAPE || !df2_shape_eq(pid, K * n_pos * n_blocks, 1, 1, 1) ||
                pid->src[0] == nullptr || pid->src[0]->op != GGML_OP_CONT ||
                !df2_shape_eq(pid->src[0], K, n_pos, n_blocks, 1)) {
            return false;
        }
        const ggml_tensor * pcont = pid->src[0];
        const ggml_tensor * pv = pcont->src[0];
        if (pv == nullptr || pv->op != GGML_OP_VIEW || pv->src[0] != cand_blk || pv->view_src != cand_base ||
                beg_pos <= 0 || pv->view_offs != (size_t) (beg_pos - 1) * cand_blk->nb[1] ||
                pv->nb[1] != cand_blk->nb[1] || pv->nb[2] != cand_blk->nb[2]) {
            return false;
        }
        pred_ids_cont = pcont;
    }

    owned.insert(cand_run);
    owned.insert(unary_run);
    owned.insert(gate_run);
    owned.insert(succ_gr);
    owned.insert(pred_ids_cont);
    owned.insert(pred_gr);
    owned.insert(gate_rep);
    owned.insert(cond_mul);
    owned.insert(mm);
    if (mm_rep != nullptr) {
        owned.insert(mm_rep);
    }
    owned.insert(unary_rep);
    owned.insert(add_score);
    owned.insert(cast_cand);
    owned.insert(cat_row);
    owned.insert(pad);

    info.K            = K;
    info.R            = R;
    info.V            = V;
    info.E            = E;
    info.n_pos        = n_pos;
    info.n_blocks     = n_blocks;
    info.n_score_rows = n_score_rows;
    info.beg_pos      = beg_pos;
    info.n_pred       = n_pred;
    info.cand_base    = cand_base;
    info.unary_base   = unary_base;
    info.gate_base    = gate_base;
    info.sel_next     = sel_next;
    info.sel_prev         = sel_prev;
    info.tokens           = tokens_base;
    info.tokens_per_block = tokens_per_block;
    return true;
}

struct df2_sel_pack_match {
    int end_idx = -1;

    int32_t K                = 0;
    int32_t R                = 0;
    int32_t V                = 0;
    int32_t E                = 0;
    int32_t block_size       = 0;
    int32_t n_blocks         = 0;
    int32_t n_score_rows     = 0;
    int32_t row_off          = 0;
    int32_t tokens_per_block = 0;

    const ggml_tensor * cand     = nullptr;
    const ggml_tensor * unary    = nullptr;
    const ggml_tensor * gate     = nullptr;
    const ggml_tensor * tokens   = nullptr;
    const ggml_tensor * sel_next = nullptr;
    const ggml_tensor * sel_prev = nullptr;
    ggml_tensor       * out      = nullptr;
};

static bool match_df2_selector_pack(
        const ggml_backend_cuda_context * ctx,
        const ggml_cgraph *               cgraph,
        int                               i,
        bool                              check_ptrs,
        df2_sel_pack_match &              out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * fill0 = cgraph->nodes[i];
    if (!df2_is_fill_zero(fill0) || fill0->type != GGML_TYPE_F32 || fill0->view_src != nullptr ||
            (fill0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(fill0) ||
            fill0->ne[1] != 1 || fill0->ne[3] != 1) {
        return false;
    }
    const int64_t E        = fill0->ne[0];
    const int64_t n_blocks = fill0->ne[2];
    if (E <= 0 || n_blocks <= 0 || n_blocks > 65535) {
        return false;
    }

    const int scan_lim = std::min(cgraph->n_nodes, i + 96);
    int cat1_idx = -1;
    ggml_tensor * cat1 = nullptr;
    for (int j = i + 1; j < scan_lim; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t != nullptr && t->op == GGML_OP_CONCAT && ggml_get_op_params_i32(t, 0) == 1 &&
                t->src[0] == fill0 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                df2_shape_eq(t, E, 2, n_blocks, 1)) {
            cat1_idx = j;
            cat1 = t;
            break;
        }
    }
    if (cat1_idx < 0 || cat1 == nullptr) {
        return false;
    }

    int cat2_idx = -1;
    ggml_tensor * cat2 = nullptr;
    for (int j = cat1_idx + 1; j < scan_lim; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t != nullptr && t->op == GGML_OP_CONCAT && ggml_get_op_params_i32(t, 0) == 1 &&
                t->src[0] == cat1 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                t->ne[0] == E && t->ne[1] >= 3 && t->ne[1] <= 32 && t->ne[2] == n_blocks && t->ne[3] == 1) {
            cat2_idx = j;
            cat2 = t;
            break;
        }
    }

    std::unordered_set<const ggml_tensor *> owned = { fill0, cat1 };
    df2_sel_run_info r1;
    if (!match_df2_score_run(cat1->src[1], /*expect_anchor=*/true, owned, r1)) {
        return false;
    }
    if (r1.E != E || r1.n_blocks != n_blocks) {
        return false;
    }
    const int64_t row_off = 1 - r1.beg_pos;
    if (row_off != 0 && row_off != 1) {
        return false;
    }
    const int64_t tokens_per_block = r1.tokens_per_block;

    ggml_tensor * final_cat = cat1;
    int           end_idx   = cat1_idx;
    int64_t       block_sz  = 2;

    if (cat2 != nullptr) {
        std::unordered_set<const ggml_tensor *> owned_both = owned;
        owned_both.insert(cat2);
        df2_sel_run_info r2;
        if (match_df2_score_run(cat2->src[1], /*expect_anchor=*/false, owned_both, r2) &&
                r2.K == r1.K && r2.R == r1.R && r2.V == r1.V && r2.E == E && r2.n_blocks == n_blocks &&
                r2.n_score_rows == r1.n_score_rows && r2.beg_pos == r1.beg_pos + 1 &&
                r2.n_pos == cat2->ne[1] - 2 &&
                r2.cand_base == r1.cand_base && r2.unary_base == r1.unary_base && r2.gate_base == r1.gate_base &&
                r2.sel_next == r1.sel_next && r2.sel_prev == r1.sel_prev) {
            std::unordered_set<const ggml_tensor *> exposed = { cat2 };
            if (df2_verify_subgraph_closed(cgraph, i, cat2_idx, owned_both, exposed)) {
                final_cat = cat2;
                end_idx   = cat2_idx;
                block_sz  = cat2->ne[1];
                owned     = std::move(owned_both);
            } else {
                cat2 = nullptr;
            }
        } else {
            cat2 = nullptr;
        }
    }

    if (cat2 == nullptr) {
        std::unordered_set<const ggml_tensor *> exposed = { cat1 };
        if (!df2_verify_subgraph_closed(cgraph, i, cat1_idx, owned, exposed)) {
            return false;
        }
    }

    if (row_off == 1 && (r1.n_score_rows != block_sz - 1 || tokens_per_block != block_sz)) {
        return false;
    }
    if (row_off == 0 && (r1.n_score_rows < block_sz || tokens_per_block != r1.n_score_rows)) {
        return false;
    }

    if (check_ptrs) {
        if (!df2_on_device(ctx, r1.cand_base) || !df2_on_device(ctx, r1.unary_base) ||
                !df2_on_device(ctx, r1.gate_base) || !df2_on_device(ctx, r1.tokens) ||
                !df2_on_device(ctx, r1.sel_next) || !df2_on_device(ctx, r1.sel_prev) ||
                !df2_on_device(ctx, final_cat) ||
                ggml_cuda_q8p_touches(r1.cand_base) || ggml_cuda_q8p_touches(r1.unary_base) ||
                ggml_cuda_q8p_touches(r1.gate_base) || ggml_cuda_q8p_touches(r1.tokens) ||
                ggml_cuda_q8p_touches(r1.sel_next) || ggml_cuda_q8p_touches(r1.sel_prev) ||
                ggml_cuda_q8p_touches(final_cat)) {
            return false;
        }
        const void * op = final_cat->data;
        const size_t ob = ggml_nbytes(final_cat);
        if (df2_ranges_overlap(op, ob, r1.cand_base->data,  ggml_nbytes(r1.cand_base))  ||
            df2_ranges_overlap(op, ob, r1.unary_base->data, ggml_nbytes(r1.unary_base)) ||
            df2_ranges_overlap(op, ob, r1.gate_base->data,  ggml_nbytes(r1.gate_base))  ||
            df2_ranges_overlap(op, ob, r1.tokens->data,     ggml_nbytes(r1.tokens))     ||
            df2_ranges_overlap(op, ob, r1.sel_next->data,   ggml_nbytes(r1.sel_next))   ||
            df2_ranges_overlap(op, ob, r1.sel_prev->data,   ggml_nbytes(r1.sel_prev))) {
            return false;
        }
    }

    out = df2_sel_pack_match{};
    out.end_idx          = end_idx;
    out.K                = (int32_t) r1.K;
    out.R                = (int32_t) r1.R;
    out.V                = (int32_t) r1.V;
    out.E                = (int32_t) E;
    out.block_size       = (int32_t) block_sz;
    out.n_blocks         = (int32_t) n_blocks;
    out.n_score_rows     = (int32_t) r1.n_score_rows;
    out.row_off          = (int32_t) row_off;
    out.tokens_per_block = (int32_t) tokens_per_block;
    out.cand             = r1.cand_base;
    out.unary            = r1.unary_base;
    out.gate             = r1.gate_base;
    out.tokens           = r1.tokens;
    out.sel_next         = r1.sel_next;
    out.sel_prev         = r1.sel_prev;
    out.out              = final_cat;
    return true;
}

template <ggml_type ST>
static __device__ __forceinline__ float df2_load_tbl_elem(const uint8_t * row_ptr, int d) {
    if constexpr (ST == GGML_TYPE_F32) {
        return ((const float *) row_ptr)[d];
    } else {
        const block_q8_0 * blk = (const block_q8_0 *) row_ptr + (d >> 5);
        return __half2float(blk->d) * (float) blk->qs[d & 31];
    }
}

template <ggml_type NEXT_T, ggml_type PREV_T>
static __global__ void __launch_bounds__(DF2_SEL_BLOCK, 2)
k_dflash2_selector_pack(
        const int32_t * __restrict__ cand,
        const float   * __restrict__ unary,
        const float   * __restrict__ gate,
        const int32_t * __restrict__ tokens,
        const uint8_t * __restrict__ sel_next,
        const uint8_t * __restrict__ sel_prev,
        float         * __restrict__ out,
        const int                    K,
        const int                    R,
        const int                    V,
        const int                    E,
        const int                    block_size,
        const int                    n_score_rows,
        const int                    row_off,
        const int                    tokens_per_block,
        const size_t                 next_row_bytes,
        const size_t                 prev_row_bytes) {
    extern __shared__ float s_dyn[];
    float * s_gate = s_dyn;
    float * s_succ = s_dyn + R;

    __shared__ int32_t s_cand[DF2_SEL_K_MAX];
    __shared__ float   s_unary[DF2_SEL_K_MAX];
    __shared__ float   s_r1[DF2_SEL_K_MAX];

    const int r   = (int) blockIdx.x;
    const int b   = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float * out_row = out + ((size_t) b * (size_t) block_size + (size_t) r) * (size_t) E;
    if (r == 0) {
        for (int c = tid; c < E; c += DF2_SEL_BLOCK) {
            out_row[c] = 0.0f;
        }
        return;
    }

    const int score_row = r - row_off;
    const size_t tok = (size_t) b * (size_t) n_score_rows + (size_t) score_row;

    if (tid < K) {
        const int32_t cid = cand[tok * (size_t) K + (size_t) tid];
        s_cand[tid]   = cid;
        s_unary[tid]  = unary[tok * (size_t) K + (size_t) tid];
        out_row[tid]  = (float) cid;
    }
    for (int c = K + K * K + tid; c < E; c += DF2_SEL_BLOCK) {
        out_row[c] = 0.0f;
    }
    for (int d = tid; d < R; d += DF2_SEL_BLOCK) {
        s_gate[d] = gate[tok * (size_t) R + (size_t) d];
    }
    __syncthreads();

    const int kr = K * R;
    for (int idx = tid; idx < kr; idx += DF2_SEL_BLOCK) {
        const int kk = idx / R;
        const int dd = idx - kk * R;
        const int32_t cid = s_cand[kk];
        float val = 0.0f;
        if (cid >= 0 && cid < V) {
            val = df2_load_tbl_elem<NEXT_T>(sel_next + (size_t) cid * next_row_bytes, dd);
        }
        s_succ[idx] = val;
    }
    __syncthreads();

    constexpr int MAX_REG_D = DF2_SEL_R_MAX / 32;
    const int n_iters = (R + 31) >> 5;

    if (r == 1) {
        const int32_t aid = tokens[(size_t) b * (size_t) tokens_per_block];
        const uint8_t * prev_ptr = (aid >= 0 && aid < V) ? (sel_prev + (size_t) aid * prev_row_bytes) : nullptr;
        float cond_reg[MAX_REG_D];
        for (int it = 0; it < n_iters; ++it) {
            const int d = it * 32 + lane;
            cond_reg[it] = (d < R && prev_ptr != nullptr) ? (df2_load_tbl_elem<PREV_T>(prev_ptr, d) * s_gate[d]) : 0.0f;
        }
        for (int kk = warp; kk < K; kk += 8) {
            float acc = 0.0f;
            for (int it = 0; it < n_iters; ++it) {
                const int d = it * 32 + lane;
                if (d < R) {
                    acc += s_succ[kk * R + d] * cond_reg[it];
                }
            }
            acc = warp_reduce_sum<WARP_SIZE>(acc);
            if (lane == 0) {
                s_r1[kk] = acc + s_unary[kk];
            }
        }
        __syncthreads();
        const int kk2 = K * K;
        for (int m = tid; m < kk2; m += DF2_SEL_BLOCK) {
            out_row[K + m] = s_r1[m % K];
        }
        return;
    }

    for (int j = warp; j < K; j += 8) {
        const int32_t pid = cand[(tok - 1) * (size_t) K + (size_t) j];
        const uint8_t * prev_ptr = (pid >= 0 && pid < V) ? (sel_prev + (size_t) pid * prev_row_bytes) : nullptr;
        float cond_reg[MAX_REG_D];
        for (int it = 0; it < n_iters; ++it) {
            const int d = it * 32 + lane;
            cond_reg[it] = (d < R && prev_ptr != nullptr) ? (df2_load_tbl_elem<PREV_T>(prev_ptr, d) * s_gate[d]) : 0.0f;
        }
        for (int kk = 0; kk < K; ++kk) {
            float acc = 0.0f;
            for (int it = 0; it < n_iters; ++it) {
                const int d = it * 32 + lane;
                if (d < R) {
                    acc += s_succ[kk * R + d] * cond_reg[it];
                }
            }
            acc = warp_reduce_sum<WARP_SIZE>(acc);
            if (lane == 0) {
                out_row[K + j * K + kk] = acc + s_unary[kk];
            }
        }
    }
}

template <ggml_type NEXT_T, ggml_type PREV_T>
static void launch_df2_sel_pack_t(ggml_backend_cuda_context & ctx, const df2_sel_pack_match & m) {
    const dim3 grid((unsigned int) m.block_size, (unsigned int) m.n_blocks, 1u);
    const size_t smem = (size_t) (m.R + m.K * m.R) * sizeof(float);
    k_dflash2_selector_pack<NEXT_T, PREV_T><<<grid, DF2_SEL_BLOCK, smem, ctx.stream()>>>(
            (const int32_t *) m.cand->data,
            (const float   *) m.unary->data,
            (const float   *) m.gate->data,
            (const int32_t *) m.tokens->data,
            (const uint8_t *) m.sel_next->data,
            (const uint8_t *) m.sel_prev->data,
            (float         *) m.out->data,
            m.K, m.R, m.V, m.E,
            m.block_size, m.n_score_rows, m.row_off, m.tokens_per_block,
            m.sel_next->nb[1], m.sel_prev->nb[1]);
    CUDA_CHECK(cudaGetLastError());
}

static void launch_df2_sel_pack(ggml_backend_cuda_context & ctx, const df2_sel_pack_match & m) {
    const bool nf = m.sel_next->type == GGML_TYPE_F32;
    const bool pf = m.sel_prev->type == GGML_TYPE_F32;
    if (nf && pf) {
        launch_df2_sel_pack_t<GGML_TYPE_F32, GGML_TYPE_F32>(ctx, m);
    } else if (nf && !pf) {
        launch_df2_sel_pack_t<GGML_TYPE_F32, GGML_TYPE_Q8_0>(ctx, m);
    } else if (!nf && pf) {
        launch_df2_sel_pack_t<GGML_TYPE_Q8_0, GGML_TYPE_F32>(ctx, m);
    } else {
        launch_df2_sel_pack_t<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, m);
    }
}

} // namespace

void ggml_cuda_dflash2_sel_optimize(
        ggml_cgraph *                        cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    const bool do_head = ggml_cuda_dflash2_head_topk_enabled();
    const bool do_sel  = ggml_cuda_dflash2_sel_fast_enabled();
    if (!do_head && !do_sel) {
        return;
    }

    auto pin_dep = [&](const ggml_tensor * t, ggml_tensor * last) {
        if (t == nullptr || last == nullptr) {
            return;
        }
        const ggml_tensor * base = df2_base_tensor(t);
        if (base != last) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(base), last);
        }
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr) {
            continue;
        }
        if (do_head && node->op == GGML_OP_MUL_MAT) {
            df2_head_topk_match m;
            if (match_df2_head_topk(nullptr, cgraph, i, /*check_ptrs=*/false, m)) {
                ggml_tensor * last = cgraph->nodes[m.end_idx];
                pin_dep(m.w, last);
                pin_dep(m.x, last);
                pin_dep(m.id_map, last);
                pin_dep(m.unary_dst, last);
                pin_dep(m.cand_dst, last);
                i = m.end_idx;
                continue;
            }
        }
        if (do_sel && node->op == GGML_OP_FILL) {
            df2_sel_pack_match m;
            if (match_df2_selector_pack(nullptr, cgraph, i, /*check_ptrs=*/false, m)) {
                pin_dep(m.cand,     m.out);
                pin_dep(m.unary,    m.out);
                pin_dep(m.gate,     m.out);
                pin_dep(m.tokens,   m.out);
                pin_dep(m.sel_next, m.out);
                pin_dep(m.sel_prev, m.out);
                i = m.end_idx;
                continue;
            }
        }
    }
}

int ggml_cuda_try_fuse_dflash2_sel(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes ||
            !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node == nullptr) {
        return 0;
    }

    if (ggml_cuda_dflash2_head_topk_enabled() && node->op == GGML_OP_MUL_MAT) {
        df2_head_topk_match m;
        if (match_df2_head_topk(&ctx, cgraph, i, /*check_ptrs=*/true, m)) {
            launch_df2_head_topk(ctx, m);
            g_dflash2_head_fires.fetch_add(1, std::memory_order_relaxed);
            static std::atomic<bool> logged_head{false};
            if (!logged_head.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("%s: [DFLASH2-HEAD-TOPK] fused %s head+TopK engaged (N=%lld, K=%lld, T=%d, k=%d, map=%d, scale=%.4f, nodes=%d)\n",
                        __func__, ggml_type_name(m.w->type), (long long) m.w->ne[1], (long long) m.w->ne[0],
                        m.T, m.k, m.id_map != nullptr ? 1 : 0, (double) m.scale, m.end_idx - i + 1);
            }
            return m.end_idx - i;
        }
    }

    if (ggml_cuda_dflash2_sel_fast_enabled() && node->op == GGML_OP_FILL) {
        df2_sel_pack_match m;
        if (match_df2_selector_pack(&ctx, cgraph, i, /*check_ptrs=*/true, m)) {
            launch_df2_sel_pack(ctx, m);
            g_dflash2_sel_fires.fetch_add(1, std::memory_order_relaxed);
            static std::atomic<bool> logged_sel{false};
            if (!logged_sel.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_INFO("%s: [DFLASH2-SEL-FAST] fused selector pack engaged (K=%d, R=%d, E=%d, blk=%d, nb=%d, next=%s, prev=%s, nodes=%d)\n",
                        __func__, m.K, m.R, m.E, m.block_size, m.n_blocks,
                        ggml_type_name(m.sel_next->type), ggml_type_name(m.sel_prev->type), m.end_idx - i + 1);
            }
            return m.end_idx - i;
        }
    }

    return 0;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

void ggml_cuda_dflash2_sel_optimize(ggml_cgraph *, ggml_backend_graph_optimize_params *) {}
int  ggml_cuda_try_fuse_dflash2_sel(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#endif
