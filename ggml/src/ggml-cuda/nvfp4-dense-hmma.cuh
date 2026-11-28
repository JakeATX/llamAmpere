#pragma once
// Ampere (sm_80 / sm_86) Dense NVFP4 (MUL_MAT) Acceleration Suite:
//   - T = 1 decode: k_nvfp4_dense_t1 (zero-LUT, zero-ldexpf, 2-stage per-warp cp.async.cg.16 ring, direct FP32 activations)
//   - T = 2..8 speculative verify: k_nvfp4_dense_hmma (BM=64, BN=8, STAGES=3, ldmatrix.x2, HMMA.16816.F16.F16)
//   - T = 9..4096 prefill: k_nvfp4_dense_hmma (BN in {16, 32, 64, 128}, bit-exact NVFP4->FP16 + HMMA.16816.F16.F16,
//     FP32 drain every K=64, 8-tile M-group L2 swizzle, 0 SMEM LUT, 0 spills on sm_80 & sm_86)
//   - Supports any K % 64 == 0 (including K=576, 4096, 5120, 8192, 14336, 17408), any M >= 1, optional scalar tensor scale.
// Kill switch: GGML_CUDA_NVFP4_DENSE_HMMA=0 restores legacy MMVQ/MMQ paths.

#include "common.cuh"

bool ggml_cuda_nvfp4_dense_hmma_enabled();

// Check whether dense NVFP4 fast path will handle (src0, src1, dst) on device cc (without executing).
bool ggml_cuda_nvfp4_dense_hmma_can_run(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

// Try executing dense MUL_MAT (optionally with fused scalar F32 tensor scale) on Ampere sm_80/sm_86.
// Returns true if executed, false to fall back to standard MMVQ/MMQ/cuBLAS path.
bool ggml_cuda_nvfp4_dense_hmma_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * scale = nullptr);
