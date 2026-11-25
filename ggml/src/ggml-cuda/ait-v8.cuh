#pragma once

#include "common.cuh"

// Opt-in warp-pair cp.async SMEM ring kernel for AIT3/AIT4 at NT = 7..8 (GGML_CUDA_AIT_V8=1).
bool ggml_cuda_ait_v8_enabled();

bool ggml_cuda_ait_v8_try(
        ggml_backend_cuda_context & ctx,
        const char * w,
        const int8_t * xq,
        const float * sa,
        float * Y,
        int M,
        int K,
        int k,
        int NT,
        float * partial,
        int det);
