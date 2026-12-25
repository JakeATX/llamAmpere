#pragma once

#include "common.cuh"
#include <cstdint>

// Predecoded-fragment 128x128 8-warp 3-stage cp.async IGEMM prefill for uniform-G256 Q4_K weights:
//   - Case A: compact 133 B/block Q4U tiles (direct decode, zero rebuild to 144 B!)
//   - Case B: raw 144 B/block uniform-scale block_q4_K weights (zero extra resident VRAM!)
// Default ON on >= 20 GiB Ampere GPUs; GGML_CUDA_Q4U_IGEMM=0 disables, =1 forces on smaller cards.
// Activation quant group size: GGML_CUDA_Q4U_IGEMM_GRP=128|64|32 (default 64).
bool ggml_cuda_q4u_igemm_try_q4u(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_q4u_igemm_try_q4k(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_q4u_igemm_on_buffer_free(ggml_backend_buffer_t buffer);
