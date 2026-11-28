#pragma once
// Fast Ampere (sm_80 / sm_86) NVFP4 MoE prefill GEMM (BM=128, BK=128, BN=32|64, STAGES=2):
//   - 100% coalesced cp.async.ca 8B weight loads (72B/row = 2x36B NVFP4 blocks) + cp.async.cg 16B XOR-swizzled Xq
//   - Direct-register 3-PRMT NVFP4 -> int8 decode (zero adec SMEM, zero wsc SMEM, zero STS, zero bar64/WARPSYNC)
//   - ldmatrix.x4 B-loads + mma.m16n8k32.s8, bit-exact with k_nvfp4pf_mm / k_nk_pf_mm for KF=64 and KF=32
//   - BN=32 (3 CTAs/SM) unlocks T=64..511 (eliminates MMQ fallback); BN=64 (2 CTAs/SM) matches AIT4_U geometry
//   - Optional fused gate_up + SITU + quantize_nvfp4pf epilogue (64 SITU rows/CTA == 1 KF=64 block!)
// Kill switch: GGML_CUDA_NVFP4_MOE_PF_FAST=0 restores exact baseline NVFP4PF / NK_PF_MM behavior.

#include "common.cuh"
#include "nk-pf-mm.cuh"

#include <cstdint>

bool    ggml_cuda_nvfp4_moe_pf_fast_enabled();
int     ggml_cuda_nvfp4_moe_pf_fast_mode(); // 0=OFF, 64=lossless KF=64 (default), 128=opt-in KF=128
bool    ggml_cuda_nvfp4_moe_pf_fast_fuse_situ_enabled();
int     ggml_cuda_nvfp4_moe_pf_fast_bn_override();
int     ggml_cuda_nvfp4pf_min_tok();
int     ggml_cuda_nvfp4pf_pick_bn(int64_t n_expert, int64_t n_pairs, bool use_fast);
int64_t ggml_cuda_nvfp4_pf_fast_count();
void    ggml_cuda_nvfp4_pf_fast_inc_count();

// Parallel warp-scan device routing (drop-in replacement for k_nvfp4pf_route; optionally zeroes out_xq/out_xs on invalid ids)
void ggml_cuda_nvfp4_pf_fast_route(
        const char * ids, int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_tok, int ne11, int n_expert, int bn, int max_tiles,
        int * work, float * y, int m,
        int8_t * out_xq, float * out_xs, cudaStream_t stream);

// True if alignment / tile width allow k_nvfp4_pf_fast
bool ggml_cuda_nvfp4_pf_fast_can_run(int bn, const void * w, int64_t stride_blk, int64_t nb02, int kf = 64);

// Plain MoE prefill GEMM (SITU=false)
void ggml_cuda_nvfp4_pf_fast_launch(
        int KF, int bn,
        const char * w, int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int M, int K,
        const nk_pf_map & map, int max_tiles,
        const float * s_exp, int device, cudaStream_t stream);

// Fused gate_up + SITU (+ optional quantize_nvfp4pf when out_xq && out_xs && KF == 64 && M % 128 == 0)
struct ink_situ_params;
void ggml_cuda_nvfp4_pf_fast_launch_situ(
        int KF, int bn,
        const char * w, int64_t stride_blk,
        const int8_t * xq, const float * xs,
        float * y, int8_t * out_xq, float * out_xs,
        int M, int K,
        const nk_pf_map & map, int max_tiles,
        const float * s_exp, const ink_situ_params & situ, int device, cudaStream_t stream);

// Helper implemented in prefill-glue.cu (declared here to avoid touching prefill-glue.cuh)
bool ggml_cuda_prefill_nvfp4_reserve_act(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int last_prod_idx,
        const ggml_tensor * act, int kf, int8_t ** out_xq, float ** out_xs);
