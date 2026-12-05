#pragma once

#include "common.cuh"

// [Q4_ATTN_OUT_PREP] Fused 1-warp Attention output post-op:
//   - Pattern 3->1: TURBO_WHT(plain256) -> RESHAPE -> QWEN4_ATTN_GATE_MUL(head_dim=256) -> ai_prep_cache (AI65 S128_256)
//   - Pattern 2->1: QWEN4_ATTN_GATE_MUL(head_dim=256) -> ai_prep_cache (AI65 S128_256)
// Switch: GGML_CUDA_Q4_ATTN_OUT_PREP=0|1|2 (default 0; =2 runs unfused reference + traps on any 1-bit mismatch).

int ggml_cuda_q4_attn_out_prep_mode();

bool ggml_cuda_q4_attn_out_prep_match_wht_gate(
        const ggml_cgraph * cgraph,
        int                 i,
        const ggml_tensor * & wht_out,
        const ggml_tensor * & reshape_out,
        ggml_tensor       * & gate_out);

bool ggml_cuda_q4_attn_out_prep_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        int                       & skip_out);
