#pragma once

#include "ggml.h"

#ifdef __cplusplus
#include <cstdlib>

// fork: limit the per-row radix sort to wide top-2048 verification batches.
static constexpr bool ggml_top_k_mr_enabled(const char * flag) {
    return flag && flag[0] == '1' && flag[1] == '\0';
}

static constexpr bool ggml_top_k_mr_fits(int64_t ncols, int64_t nrows, int64_t k) {
    return k == 2048 && nrows >= 2 && nrows <= 8 && ncols >= 65536 && ncols <= 131072;
}

// TOP_K op_params[0] requests one-row chunks during capture. Other indexers can have identical shapes.
static inline void ggml_top_k_mr_hint(ggml_tensor * top_k) {
    static const bool enabled = ggml_top_k_mr_enabled(std::getenv("LLAMA_NANO_TOPK_MR"));
    if (enabled && ggml_top_k_mr_fits(top_k->src[0]->ne[0], ggml_nrows(top_k), top_k->ne[0])) {
        top_k->op_params[0] = 1;
    }
}

// TOP_K op_params[1] = 1 requests batched histogram radix top-k (k <= 2048) with exact lowest-column tie-break.
static inline void ggml_top_k_radix_hint(ggml_tensor * top_k) {
    if (top_k != nullptr && top_k->op == GGML_OP_TOP_K) {
        top_k->op_params[1] = 1;
    }
}
#endif // __cplusplus
