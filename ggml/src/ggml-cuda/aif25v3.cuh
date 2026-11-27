#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
struct ggml_backend_cuda_context;

bool ggml_cuda_aif25_v3_supported(const ggml_tensor * op, int cc);
void ggml_cuda_op_mul_mat_aif25_v3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_id_aif25_v3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_aif25_v3_id_needs_sync(int cc, enum ggml_type type);
bool ggml_cuda_aif25_v3_dense_glu_try(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);
#endif

// Independent runtime kill switches (all default ON = 1; zero effect on other quantization types):
//   GGML_CUDA_AIF25_V3=0|1               : master CUDA SM >= 8.0 dispatch for AIF25_V3 / AIF25_V3_128 (default 1)
//   GGML_CUDA_AIF25_VERIFY_FAST=0|1      : enable ai_prep_cache sharing + fused dense_glu + L2::evict_first (default 1)
//   GGML_CUDA_AIF25_V3_SPLITK=0|1        : enable SPLIT_K=2 on small-M dense T=1..32 (default 1)
//   GGML_CUDA_AIF25_V3_PREFILL_BN128=0|1 : enable BN=128 IMMA tile for T > 64 prefill (default 1; =0 forces BN=64)
//   GGML_CUDA_AIF25_V3_MOE_BALLOT=0|1    : enable T=2..8 inline warp-ballot dedup MoE kernel (default 1)
//
// Fire counter indices:
//   0 = dense_t1,        1 = dense_t1_splitk,  2 = dense_t8_imma,   3 = dense_t8_imma_splitk,
//   4 = dense_bn16_32,   5 = dense_bn64,       6 = dense_bn128,     7 = moe_t1_direct,
//   8 = moe_ballot_dedup, 9 = moe_tile_imma,  10 = moe_bn16_32,    11 = moe_bn64,
//  12 = dense_glu
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API uint64_t ggml_cuda_aif25_v3_fire_count(int which);
GGML_BACKEND_API void     ggml_cuda_aif25_v3_reset_fire_count(void);
GGML_BACKEND_API void *   ggml_cuda_aif25_v3_backend_stream(ggml_backend_t backend);
#ifdef __cplusplus
}
#endif
