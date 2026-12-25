#pragma once

#include "common.cuh"

// Fast pre-quantized, zero-CTA-sync routed MXFP4 UP kernel for Mistral 5 Nano (K=768, sm_80+).
// Pre-quantizes the <= 8 shared input latent rows once per layer instead of repeating inline
// Q8_1 quantization inside every CTA, and uses per-warp independent double-buffered 2-row
// cp.async.cg.16 weight strips with zero __syncthreads() in the compute loop.
// 0-ULP bit-exact to k_nano_mxfp4_small<24, MULTI_TOK>.
//
// Kill switch: GGML_CUDA_NANO_MXFP4_UP_PREQ=0 (or LLAMA_DEFAULTS=legacy) disables.
bool ggml_cuda_nano_mxfp4_up_preq_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok);
