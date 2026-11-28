#pragma once

// Ampere (sm_80 / sm_86) 4x2 BM=128 Wide-K (BK_W=256) SMEM-LUT NVFP4 MoE Prefill GEMM (KF=64, IMMA.16832.S8).
// Design:
//   - Unified 4x2 warp layout (mw=0..3, nw=0..1; halves X SMEM reads vs 8x1, 0 SHFL.BFLY, 0-bank-conflict XOR adec)
//   - Coalesced BK_W=256 (144 B/row) cp.async.cg.16 (or cp.async.ca.8 for K%256==128) W loads overlapped 100% with
//     sub64==3 IMMA compute (1-stage W = 18,432 B)
//   - 3-stage X ring (BN=32/64) and 2-stage X (BN=128); full nk_pf_lut_blob (lut + wsc + em) in SMEM (0 __ldg in K-loop)
//   - Guaranteed 2 CTAs/SM on sm_86: 2 * (ceil_1KB(smem) + 1024) <= 102400 (BN=32: 38,928 B, BN=64: 45,456 B, BN=128: 49,808 B)
//   - 100% bit-exact (0 ULP, memcmp==0) to k_nk_pf_mm<KF=64> and k_nvfp4_pf_fast<KF=64>
//   - Default OFF (GGML_CUDA_NVFP4_PF_BM128W=1 enables; opt-in until verified faster on 6-seed ABBA gate)

#include "nk-pf-mm.cuh"

#include <cstdint>

bool    ggml_cuda_nvfp4_pf_bm128w_enabled();
int64_t ggml_cuda_nvfp4_pf_bm128w_count();
int     ggml_cuda_nvfp4_pf_bm128w_pick_bn(int64_t n_expert, int64_t n_pairs);
bool    ggml_cuda_nvfp4_pf_bm128w_can_run(
        int KF, int bn, const void * w, int64_t stride_blk, int64_t nb02, int K,
        int64_t n_expert, int64_t n_pairs);

void ggml_cuda_nvfp4_pf_bm128w_launch(
        int bn,
        const char * w, int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int M, int K,
        const nk_pf_map & map, int max_tiles,
        const float * s_exp, int device, cudaStream_t stream);
