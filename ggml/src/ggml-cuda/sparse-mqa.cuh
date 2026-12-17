#pragma once

#include "common.cuh"

// GGML_OP_SPARSE_MQA on CUDA (lane M5-ATTN): attention over the picked rows only, straight from SJ-KVaRN 4/4 storage.
// 16 query heads of 256 share one K/V head; each K/V row is decoded once for all 16 heads.
void ggml_cuda_sparse_mqa(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_sparse_mqa_supported(int device, const ggml_tensor * dst);
