#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <stdint.h>

#ifdef __CUDACC__
#include "common.cuh"

bool ggml_cuda_s4g64_supported(const ggml_tensor * op, int cc);
void ggml_cuda_op_mul_mat_s4g64(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_id_s4g64(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_s4g64_id_needs_sync(int cc, enum ggml_type type);
#endif

// Runtime tuning & diagnostics:
//   GGML_CUDA_S4G64_A16=0|1      : use W4A16 (HMMA.16816) instead of default W4A8 (IMMA.16832) (default 0)
//   GGML_CUDA_S4G64_SPLITK=N     : override Split-K factor for small-M decode (default auto)
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API uint64_t ggml_cuda_s4g64_fire_count(int which); // 0=dense_w4a8, 1=moe_w4a8, 2=dense_w4a16
GGML_BACKEND_API void     ggml_cuda_s4g64_reset_fire_count(void);
#ifdef __cplusplus
}
#endif
