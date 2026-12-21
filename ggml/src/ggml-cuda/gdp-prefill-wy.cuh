#pragma once

#include "common.cuh"

// Clean-room 2-stage Chunk-Parallel Householder WY prefill path for GGML_OP_GDP_NET (D=128, DV=64, R=3).
// Dispatched from ggml_cuda_gdp_net in gdp-net.cu for T >= 32 (lens == nullptr, sequential arithmetic mode).
// Controlled by GGML_CUDA_GDP_WY_PREFILL (default ON unless LLAMA_DEFAULTS=legacy; =0 disables).

bool ggml_cuda_gdp_prefill_wy_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
