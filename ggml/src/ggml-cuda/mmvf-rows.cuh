#pragma once

#include <atomic>

#include "common.cuh"

// [FROWS] Float-weight row kernel for narrow F32 / F16 / BF16 weights at 2..8 columns (GGML_CUDA_FROWS=1, default off).
//
// Why: on Ampere a 2-D float weight at 4..8 columns goes to the tensor-core GEMM (mul_mat_f), which tiles 32 output rows
// per block. The Flash-Next router (2560 x 512, F32, 48 layers) then runs on 16 blocks of an 82-84 SM card: 28.9 us per
// launch at width 4 on the Taichi (about 180 GB/s, 1.32 ms per verify round). The vector kernel (mul_mat_vec_f, also
// what GGML_CUDA_NARROW_MMVF=1 picks) puts one block on every row, but then every block reads the whole activation
// again: at 4 columns that is 4x the weight bytes through L2, and it only reached 12.3 us.
//
// This kernel gives each block R consecutive rows, so one read of the activation serves R rows, and every thread issues
// all its loads for one K step (R weight vectors + the columns' activation vectors) before the multiply-adds.
// 16-byte loads: 4 floats of an F32 row, 8 halves of an F16/BF16 row.
//
// Math: fp32 multiply-add of the exact weight value (F16/BF16 widen exactly) and the f32 activation, in a fixed order
// (per thread along K, then a butterfly across the warp, then warps 0..NW-1 in order), so results are deterministic run
// to run. It is valid math, not bit-identical to mul_mat_f (which rounds both operands to TF32 for F32 weights, or the
// activation to the weight type for F16/BF16).
//
// Env: GGML_CUDA_FROWS=1 on; GGML_CUDA_FROWS_MAX_ROWS (default 1024) widest weight it takes; GGML_CUDA_FROWS_MIN_N /
// GGML_CUDA_FROWS_MAX_N (default 2 / 8) the widths it takes; GGML_CUDA_FROWS_R=1|2|4|8
// and GGML_CUDA_FROWS_NT=128|256 force rows per block / threads per block (default: 4 rows per block, 128 threads; the
// measured best or within 10% of it at every timed shape).
// GGML_CUDA_FROWS_BF16_F32_ORDER=1 uses the F32 reduction order for BF16 weights when GGML_PREC_F32 is requested.

bool ggml_cuda_frows_wants(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_frows_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

extern int64_t ggml_cuda_frows_count; // launches, for test-backend-ops' required-kernel check
extern int64_t ggml_cuda_frows_bf16_f32_order_count;

// [MMVF-SKINNY] GGML_CUDA_MMVF_SKINNY=1 (default off): F16 / BF16 weights of at most 64 rows at 9..16 columns that neither
// mul_mat_vec_f (limit 8 columns) nor mul_mat_f (needs a multiple of 32 rows) take, e.g. the 24 x 2304 sink projection at a
// 9..16-token verify batch; they otherwise fall to a cuBLAS GEMM (activation conversion, and an output conversion for F16). The product runs as two
// launches of the row kernel above on halves of the columns (each 4..8 wide), one block per row; the sums are the row
// kernel's own (f32, exact weight widening; NOT the cuBLAS route, which rounds the activations to the weight type, so flag-on output
// differs from flag-off by rounding: validate with CPU agreement, repeatability and KLD, not byte identity), identical to what a single wider launch would produce column by column.
// GGML_CUDA_MMVF_SKINNY_R=1|2|4 rows per block (default 1: a 24-row weight is 24 blocks). Independent of GGML_CUDA_FROWS_*.
bool ggml_cuda_skinny_wants(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc, int warp_size);

void ggml_cuda_skinny_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

extern std::atomic<int64_t> ggml_cuda_skinny_count;
