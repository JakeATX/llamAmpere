#pragma once
// INKTSPLIT A1: split-shard fused NVFP4 MoE decode/verify (GGML_CUDA_NVFP4MOE_SPLIT=1, default off).
// Handles tensor-split hidden shards Fl % 64 == 0, 64 <= Fl < 1152 (K = 2304, n_used = 8, sm_80/sm_86)
// with a fused fixed-order (slot 0..7) weighted partial-sum epilogue into the SUM_ROWS output buffer.

#include "nvfp4moe.cuh"

bool ggml_cuda_nvfp4moe_split_enabled();

// Supported shard shapes: NVIDIA Ampere/Ada, K = 2304, n_used = 8, F % 64 == 0, 64 <= F < 1152 (F == 1152 declined)
bool ggml_cuda_nvfp4moe_split_supported(int cc, int64_t K, int64_t F, int64_t n_used);

// Launches gate_up (+ scale) + SITU + down (+ scale) + fixed-order weighted expert sum into P.out ([K, T] FP32).
// Allocates q8_1 scratch from ctx.pool(); stages P.out through pool + D2D copy if out_alias_inputs is true.
void ggml_cuda_nvfp4moe_split_launch(ggml_backend_cuda_context & ctx, const nvfp4moe_params & P, bool out_alias_inputs);

// Process-wide launch counter (exposed as "nvfp4moe_split" in ggml_backend_cuda_fusion_count)
int64_t ggml_cuda_nvfp4moe_split_count();
