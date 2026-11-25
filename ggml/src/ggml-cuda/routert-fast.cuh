#pragma once

#include "common.cuh"
#include "topk-moe.cuh"

// Fast single-wave 1-warp-per-expert fused BF16 router + topk_moe (uint4 16B loads, 0-barrier matvec).
// Env: GGML_CUDA_ROUTERT_FAST=0 (off), 1 (32 CTAs x 4 warps), 2 (64 CTAs x 2 warps), 3 (16 CTAs x 8 warps).
bool ggml_cuda_routert_fast_try(ggml_backend_cuda_context &     ctx,
                                const ggml_tensor *             w,
                                const ggml_tensor *             y,
                                ggml_tensor *                   logits,
                                ggml_tensor *                   weights,
                                ggml_tensor *                   ids,
                                const ggml_tensor *             clamp,
                                const ggml_tensor *             scale,
                                const ggml_tensor *             bias,
                                const ggml_cuda_topk_moe_args & args,
                                int                             slot);
