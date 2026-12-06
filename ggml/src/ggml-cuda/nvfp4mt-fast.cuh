#pragma once

#include "nvfp4moe.cuh"

// Fast SM 8.6 NVFP4 MoE multi-token kernels (T=1..8, K=2304, F=1152, 8 experts):
//   - Bit-exact branchless register UE4M3 scale decode (zero SMEM ue[256], zero bank conflicts)
//   - Half-precision SMEM activation scales -> gu SMEM <= 33,616 B -> 3 CTAs/SM (12 warps/SM) at D=2
//   - Explicit __launch_bounds__(128, minBlocks) -> zero stack spills on k_nvfp4mt_dn (was 24 B)
//   - L2::evict_first cp.async cache policy on streaming NVFP4 expert weights
// Opt-in via GGML_CUDA_NVFP4MT_FAST=1 (D=2, 3 CTAs/SM) or =2 (D=3, 2 CTAs/SM).
bool ggml_cuda_nvfp4mt_fast_launch(const nvfp4moe_params & P, cudaStream_t stream);
