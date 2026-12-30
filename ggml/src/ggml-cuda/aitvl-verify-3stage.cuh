#pragma once

#include "ggml-aitvl.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace aitvl_pc {
struct cache_key;
}

// 3-stage cp.async.cg.L2::evict_first 4-warp 64-row Ampere (SM >= 8.0) verify kernels
// for GGML_TYPE_AIT2V, AIT25V, AIT3V2, and AIT35V2 at N = 2..16.
// Kill switch: GGML_CUDA_AITVL_VERIFY_3STAGE=0 (also respects LLAMA_DEFAULTS=legacy).
bool ggml_cuda_aitvl_v3s_enabled();

bool ggml_cuda_aitvl_v3s_try_mul_mat_f32(
        enum ggml_type type,
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream);
