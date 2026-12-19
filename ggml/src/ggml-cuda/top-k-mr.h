#pragma once

#include <cstdint>

// fork: limit the per-row radix sort to wide top-2048 verification batches.
static constexpr bool ggml_cuda_top_k_mr_enabled(const char * flag) {
    return flag && flag[0] == '1' && flag[1] == '\0';
}

static constexpr bool ggml_cuda_top_k_mr_fits(int64_t ncols, int64_t nrows, int64_t k) {
    return k == 2048 && nrows >= 2 && nrows <= 8 && ncols >= 65536 && ncols <= 131072;
}
