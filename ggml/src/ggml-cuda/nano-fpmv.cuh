#pragma once

#include "common.cuh"

// [NANO-FPMV] Dedicated Ampere+ FP32/BF16 matvec kernels for Mistral 5 Nano decode/verify shapes (N = 1..4).
// Wired behind GGML_CUDA_NANO_FPMV=1 (default OFF; flag-off is byte-identical to base).
//
// Targets (verified from b04.sqlite on RTX 3090 Ti, sm_86):
//   1. BF16, K = 3072: ffn_latent_down (M=768), indexer.attn_q_b (M=512), attn_k/v (M=256),
//                      indexer.attn_k (M=128), ssm_beta (M=72), ssm_alpha (M=24)
//   2. F32,  K = 3072: ffn_gate_inp router (M=512), indexer.proj (M=4; also avoids cuBLAS fallback at N=4)
//   3. BF16, K = 768:  ffn_latent_up (M=3072, zero-SMEM zero-barrier warp-per-row)
//
// Properties:
//   - Single pass over weights for all N = 1..4 columns.
//   - 16-byte aligned LDG.E.128 loads (uint4 for BF16 = 8 elems, float4 for F32 = 4 elems).
//   - Exact FP32 FMA accumulation (no TF32 weight truncation, no BF16 activation truncation).
//   - Deterministic reduction order independent of N (N=1..4 bit-identical per column).
//   - Zero dynamic shared memory, <= 256 B static smem (0 B for K=768), 0 register spills on sm_86.

bool ggml_cuda_nano_fpmv_enabled();

bool ggml_cuda_nano_fpmv_wants(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_nano_fpmv_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Direct raw-pointer launch helpers (used by ggml_cuda_nano_fpmv_mul_mat and standalone bench/parity tests).
// variant_r / variant_nt = 0 selects the default shape-tuned policy.
void ggml_cuda_nano_fpmv_launch_bf16_k3072(
        const nv_bfloat16 * x, const float * y, float * dst,
        int nrows, int ncols_dst,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst,
        cudaStream_t stream, int force_r = 0);

void ggml_cuda_nano_fpmv_launch_f32_k3072(
        const float * x, const float * y, float * dst,
        int nrows, int ncols_dst,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst,
        cudaStream_t stream, int force_r = 0, int force_nt = 0);

void ggml_cuda_nano_fpmv_launch_bf16_k768(
        const nv_bfloat16 * x, const float * y, float * dst,
        int nrows, int ncols_dst,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst,
        cudaStream_t stream, int force_rw = 0);

extern int64_t ggml_cuda_nano_fpmv_count;
