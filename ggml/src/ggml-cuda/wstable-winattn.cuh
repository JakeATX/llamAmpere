#pragma once
// Width-stable verify bit 8 (GGML_CUDA_WSTABLE & 8): window / near attention (D = 128, T = 9..64; GQA-3 INKREL 6..64).

#include "common.cuh"

// True when bit 8 wants INKGQA to decline INKREL factor form at T = 9..64 so the graph keeps table form.
bool ggml_cuda_wstable_winattn_block_factor(const ggml_tensor * dst);

// Slices a 9..64-row window attention node into <= min(8, 16/g)-row INKATTN launches.
bool ggml_cuda_wstable_winattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
