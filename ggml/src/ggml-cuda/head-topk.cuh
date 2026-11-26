#pragma once

// [HEADTOPK] GGML_CUDA_HEADTOPK=2: fused LM-head matmul + optional softcap + per-row top-K + sequence scatter.
// Mode 0 (unset/0) and mode 1 (diagnostic report only) keep the unfused path byte-identical.

#include "common.cuh"

#include <cstdint>
#include <vector>

enum ggml_cuda_head_topk_regime {
    GGML_CUDA_HEAD_TOPK_NONE    = 0,
    GGML_CUDA_HEAD_TOPK_Q8A16   = 1,
    GGML_CUDA_HEAD_TOPK_NK_GRID = 2,
    GGML_CUDA_HEAD_TOPK_MMQ     = 3,
};

struct ggml_cuda_head_topk_seq {
    ggml_tensor       * dst_ids   = nullptr; // TOP_K output [K_s, n_rows_s] I32
    ggml_tensor       * dst_vals  = nullptr; // GET_ROWS value gather [1, K_s, n_rows_s] F32
    const ggml_tensor * rows      = nullptr; // rows_s [n_rows_s] I32, or nullptr for contiguous VIEW slice
    int                 fixed_row = 0;       // starting row index in L when rows == nullptr
    int                 n_rows_s  = 0;
    int                 k_s       = 0;
};

struct ggml_cuda_head_topk_plan {
    bool                       active       = false;
    ggml_cuda_head_topk_regime regime       = GGML_CUDA_HEAD_TOPK_NONE;
    int                        head_idx     = -1;
    int                        last_idx     = -1;
    const ggml_tensor        * w            = nullptr;
    const ggml_tensor        * h            = nullptr;
    float                      softcap      = 0.0f;
    float                      inv_softcap  = 0.0f;
    int                        n_cols       = 0;
    int                        n_rows       = 0;
    int                        k_max        = 0;
    int                        mmq_j        = 0;
    bool                       mmq_fallback = false;
    bool                       nk_l2_ef     = true;
    std::vector<ggml_cuda_head_topk_seq> seqs;
    std::vector<uint8_t>                 skip;
};

// Resolve the backing buffer for a tensor (following view_src for VIEW/RESHAPE tensors).
static inline ggml_backend_buffer_t ggml_cuda_head_topk_buffer(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    while (t->view_src) {
        t = t->view_src;
    }
    return t->buffer;
}

// 0 = off, 1 = diagnostic report only, 2 = fused kernel + report
int     ggml_cuda_head_topk_mode();
int64_t ggml_cuda_head_topk_count();
// GGML_CUDA_HEADTOPK=2 only: log "[HEADTOPK] <what>" once per distinct message (engagement / decline proof in server logs)
void    ggml_cuda_head_topk_note(const char * what);

// Build a fused execution plan for cgraph on ctx. Returns false (plan.active == false) if any guard fails,
// including cross-split readers of L/tail/chain via cgraph->use_counts.
bool ggml_cuda_head_topk_plan_build(
        const ggml_backend_cuda_context & ctx,
        const ggml_cgraph               * cgraph,
        ggml_cuda_head_topk_plan        & plan);

// Execute a validated plan on ctx.stream() using ctx.pool().
void ggml_cuda_head_topk_execute(
        ggml_backend_cuda_context      & ctx,
        const ggml_cuda_head_topk_plan & plan);

// Direct test entry point (test-backend-ops GGML_TEST_HEAD_TOPK_FUSED=1):
// runs Phase 1 + Phase 2 into ids_out [k, n_rows] I32 and vals_out [k, n_rows] F32.
bool ggml_cuda_head_topk_direct(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * h,
        float                       softcap,
        float                       inv_softcap,
        int                         n_cols,
        int                         k_max,
        ggml_tensor               * ids_out,
        ggml_tensor               * vals_out);
