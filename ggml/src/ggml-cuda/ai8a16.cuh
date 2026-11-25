#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <stdint.h>

#ifdef __CUDACC__
#include "common.cuh"

bool ggml_cuda_ai8h_supported(const ggml_tensor * op, int cc);
void ggml_cuda_op_mul_mat_ai8h(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_id_ai8h(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_ai8h_id_needs_sync(int cc, enum ggml_type type);
bool ggml_cuda_ai8h_group_enabled(void);
bool ggml_cuda_ai8h_swiglu_enabled(void);
bool ggml_cuda_ai8a16_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
bool ggml_cuda_ai8a16_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_w, const ggml_tensor * up_w, const ggml_tensor * src1, ggml_tensor * dst);
#endif

// Kill switches & tuning knobs:
//   GGML_CUDA_AI8H_A16=0|1           : dense T = 1..DENSE_MAXT fast AI8A16 kernel (default 1)
//   GGML_CUDA_AI8H_A16_ID=0|1        : MoE MUL_MAT_ID T = 1..ID_MAXT fast AI8A16 kernel (default 1)
//   GGML_CUDA_AI8H_A16_DENSE_MAXT=N  : dense decode/prefill boundary (default 1 -> T>=2 uses coop128)
//   GGML_CUDA_AI8H_A16_ID_MAXT=N     : MoE decode/prefill boundary (default 8)
//   GGML_CUDA_AI8H_A16_MAXT=N        : fallback boundary override for both dense and MoE
//   GGML_CUDA_AI8H_GROUP=0|1         : T=1 grouped AI8A16 for back-to-back MUL_MAT sharing src1 (default 1)
//   GGML_CUDA_AI8H_SWIGLU=0|1        : T=1 fused AI8A16 gate+up+SwiGLU kernel (default 1)
GGML_BACKEND_API uint64_t ggml_cuda_ai8a16_fire_count(int which); // 0=dense, 1=id, 2=ref, 3=group, 4=swiglu
GGML_BACKEND_API void     ggml_cuda_ai8a16_reset_fire_count(void);
GGML_BACKEND_API void *   ggml_cuda_ai8h_backend_stream(ggml_backend_t backend);
