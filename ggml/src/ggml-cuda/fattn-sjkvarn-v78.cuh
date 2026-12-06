#pragma once
// INT8 tensor-core K-scoring SJ-KVaRN 4/4 verify attention for widths 7..8 at GQA 6 (sm_80+).
// Opt-in via GGML_SJKVARN_V78=1 (default 0 = off).

#include "common.cuh"

bool ggml_cuda_flash_attn_ext_sj_kvarn_v78_supported(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_sj_kvarn_v78(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
