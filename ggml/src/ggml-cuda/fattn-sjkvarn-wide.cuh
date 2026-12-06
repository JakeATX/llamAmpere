#pragma once

#include "common.cuh"

// Wide verify SJ-KVaRN 4/4 attention for 9..16 query rows (or 8..16 with GGML_SJKVARN_WIDE_VERIFY_MIN=8, default off).
bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Wide verify W5 (GGML_SJKVARN_WIDE_VERIFY_APPEND=1, requires GGML_SJKVARN_WIDE_VERIFY=1, default off):
// folds K/V set_rows_sj_kvarn_rot writes into W3's Q-rotation prologue launch (bit-exact).
bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_append_enabled();
bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_append_applies(const ggml_tensor * dst, int device, bool plan_mode);
bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run_append(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * sk, ggml_tensor * sv);
