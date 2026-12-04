#pragma once

#include "common.cuh"

// Direct row-list SJ-KVaRN 4/4 attention for QSA packed top-k row lists (src[9] = kv_rows, optional src[8] = counts).
bool ggml_cuda_flash_attn_ext_sj_kvarn_rows_supported(int device, const ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_sj_kvarn_rows_is_prefill(const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_sj_kvarn_rows_alloc_size(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_sj_kvarn_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
