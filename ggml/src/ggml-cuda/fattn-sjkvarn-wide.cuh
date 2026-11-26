#pragma once

#include "common.cuh"

// Wide verify SJ-KVaRN 4/4 attention for 9..16 query rows (or 8..16 with GGML_SJKVARN_WIDE_VERIFY_MIN=8, default off).
bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
