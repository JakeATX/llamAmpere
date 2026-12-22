#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <stdint.h>

#ifdef __CUDACC__
#include "common.cuh"

// Verify-width (T = 2..8) fused AI8H dense gate + up + SwiGLU using IMMA.16832.S8 (m16n8k32).
// Integer-domain m_j * p accumulation across each 128-K unit (4x fewer I2FP converts, zero rounding loss),
// 3-stage private per-warp cp.async.cg + L2::evict_first ring, zero __syncthreads(), zero intermediate DRAM.
// Opt-in via GGML_CUDA_AI8H_SWIGLU_V=1 (default 0 until GPU parity/ABBA gate completes).
bool ggml_cuda_ai8h_swiglu_v_enabled(void);

bool ggml_cuda_ai8h_swiglu_v(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        ggml_tensor * dst);
#endif

GGML_BACKEND_API uint64_t ggml_cuda_ai8h_swiglu_v_count(void);
