#pragma once

#include "common.cuh"

// INKATTN-RAG (fork, D2): SM86 ragged multi-stream window attention in one FLASH_ATTN_EXT node.
// Node form: Q [128, T_total, H, 1], K/V [128, n_kv, Hkv, S] (S in 2..8), mask [>=n_kv, >=T_total, ne32, 1],
// op_params[12] = row-group start bitmask (S groups, each 1..8 rows, sum = T_total <= 32).
// Default OFF; GGML_CUDA_INKATTN_RAG=1 enables it. Unset preserves base behavior bit-for-bit.
bool ggml_cuda_inkattn_rag_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_inkattn_rag_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
