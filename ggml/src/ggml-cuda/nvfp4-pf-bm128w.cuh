#pragma once
// Ampere (sm_80 / sm_86) BM=128 Wide-K SMEM-LUT NVFP4 MoE Prefill GEMM (KF=64, IMMA.16832.S8):
//   - Combines BOTH silicon-proven wins:
//       1. BM=128 (M_WARPS=8, N_WARPS=1 -> ZERO redundant decode across warps, 1x X traffic)
//          + SMEM LUT (lut[577]+em[128] = 4,752 B in SMEM -> 20-cycle LDS, ZERO __ldg LUT stalls)
//          + 4-SHFL.BFLY direct-register decode (ZERO adec SMEM, ZERO wsc SMEM, ZERO STS, ZERO bar.sync 64)
//       2. Coalesced wide cp.async weight loads:
//          - BN=32/64: 2-stage BK_W=256 (144 B/row = 9x16B cp.async.cg.16 or 18x8B cp.async.ca.8), 2 CTAs/SM
//          - BN=128:   2-stage BK_W=128 (72 B/row = 9x8B cp.async.ca.8) or opt-in 1-stage BK_W=256 (16B), 2 CTAs/SM
//   - 100% bit-exact (0 ULP, memcmp==0) to k_nk_pf_mm<KF=64> and k_nvfp4_pf_fast<KF=64>
// Kill switch: GGML_CUDA_NVFP4_PF_BM128W=0 (or GGML_CUDA_NVFP4_MOE_PF_FAST=0).

#include "common.cuh"
#include "nk-pf-mm.cuh"

#include <cstdint>

bool ggml_cuda_nvfp4_pf_bm128w_enabled();
int  ggml_cuda_nvfp4_pf_bm128w_pick_bn(int64_t n_expert, int64_t n_pairs);
bool ggml_cuda_nvfp4_pf_bm128w_can_run(
        int KF, int bn, const void * w, int64_t stride_blk, int64_t nb02, int K);

void ggml_cuda_nvfp4_pf_bm128w_launch(
        int bn,
        const char * w, int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int M, int K,
        const nk_pf_map & map, int max_tiles,
        const float * s_exp, int device, cudaStream_t stream);
