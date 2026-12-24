#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <stdint.h>

// Opt-in kill switches (all default to 0 until 3090 GPU gates complete):
//   GGML_CUDA_AI8H_COOP128=1       : enable IMMA.16832.S8 prefill/batch kernel for N >= 9 (or > MAXT)
//   GGML_CUDA_AI8H_ACT128=1        : use A8_H_s128 (1 act scale/128K, 4x fewer convs) instead of A8_H_s32
//   GGML_CUDA_AI8H_TILE=128x64|64x128|128x128 : optional tile override (default auto)
bool ggml_cuda_ai8_coop128_enabled(void);

#ifdef __CUDACC__
#include "common.cuh"

bool ggml_cuda_ai8_coop128_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_ai8_coop128_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);

// [M5-RES] 2..8 AI8H matmuls sharing one 2..8-token f32 src1: one activation quantize, then each member's own GEMM (m5-ai8h-vgroup.inc)
bool     ggml_cuda_m5_ai8h_vgroup_enabled(void);
// [AI8H-KVF] GGML_CUDA_AI8H_KV_FUSE=1|2: the verify group above runs as one segmented launch (m5-ai8h-vgroup.inc)
bool     ggml_cuda_ai8h_kv_fuse_enabled(void);
bool     ggml_cuda_ai8_coop128_group(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n);
#endif

GGML_BACKEND_API uint64_t ggml_cuda_ai8_coop128_fire_count(int which); // 0=dense, 1=id
GGML_BACKEND_API void     ggml_cuda_ai8_coop128_reset_fire_count(void);
