#pragma once

#include "common.cuh"

bool ggml_cuda_top_k_rows_packed_supported(const ggml_tensor * dst);

size_t ggml_cuda_top_k_rows_packed_get_alloc_size(const ggml_tensor * dst);

void ggml_cuda_op_top_k_rows_packed(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Fuses GGML_OP_TOP_K + GGML_OP_TOP_K_ROWS_PACKED (n_group == 1) when eligible; returns true if handled.
bool ggml_cuda_try_qsa_topk_rows_packed(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         node_idx);
