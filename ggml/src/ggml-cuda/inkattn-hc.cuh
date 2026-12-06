#pragma once

#include "common.cuh"

// Fast SM 8.6 SWA & near-window decode attention (D=128, F16 K/V, g*T <= 16):
//   - Dead-tile (-inf mask) early skip before K/V/rel loads and MMAs
//   - Coalesced cp.async K/V into bank-swizzled SMEM + ldmatrix.x4 / ldmatrix.x4.trans
//   - Overlapped K cp.async with rel-bias gather, V cp.async with QK^T + softmax
//   - Strided tile assignment for balanced live-tile load across all warps
//   - Fused multi-row combine for all R = g*T <= 16
// Opt-in via GGML_CUDA_INKATTN_HC=1 (default off until verified).
bool ggml_cuda_inkattn_hc_enabled();
bool ggml_cuda_inkattn_hc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
