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
// [W3-S4GLU] gate/up/glu dense S4G64 products as one fused verify launch (default on, GGML_CUDA_S4G64_GLU=0 off); false = caller runs the nodes
bool ggml_cuda_s4g64_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);
#endif

// Runtime tuning & diagnostics:
//   GGML_CUDA_S4G64_A16=0|1         : use W4A16 (HMMA.16816) instead of default W4A8 (default 0)
//   GGML_CUDA_S4G64_SPLITK=N        : override Split-K factor for small-M IMMA decode (default auto)
//   GGML_CUDA_S4G64_GEMV_DP4A=1|0   : direct dp4a GEMV for T=1..4 & zero-ids_helper T=1 MoE (default 1)
//   GGML_CUDA_S4G64_INLINE_T1=1|0|2 : fuse D*H64 + A8 into single-launch T=1 GEMV (1=auto K<=8192 & slabs*nu<=8192, 2=force K<=8192, 0=off)
//   GGML_CUDA_S4G64_EVICT_FIRST=1|0 : L2::evict_first streaming hints on 1-shot weight loads (default 1)
//   GGML_CUDA_S4G64_L2_SWIZZLE=1|0  : 2D L2-aware CTA swizzle on dense prefill (default 1)
//   GGML_CUDA_S4G64_PF_DEEP=1|0     : deepened single-barrier XOR-swizzled prefill pipeline (default 1)
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API uint64_t ggml_cuda_s4g64_fire_count(int which); // 0=dense_w4a8, 1=moe_w4a8, 2=dense_w4a16
GGML_BACKEND_API void     ggml_cuda_s4g64_reset_fire_count(void);
#ifdef __cplusplus
}
#endif
