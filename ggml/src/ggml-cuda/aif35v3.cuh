#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
#include "common.cuh"

bool ggml_cuda_aif35_v3_supported(const ggml_tensor * op, int cc);
void ggml_cuda_op_mul_mat_aif35_v3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_id_aif35_v3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_aif35_v3_id_needs_sync(int cc, enum ggml_type type);

// MoE expert cache (Flash-Next 24 GB) slot-table & host-dispatched slot compute for AIF35_V3 (157) / AIF35_V3_128 (158)
size_t ggml_cuda_moe_aif35_v3_act_bytes(int64_t rows, int64_t K);
void   ggml_cuda_moe_aif35_v3_quantize(ggml_type type, const float * x, int64_t rows, int64_t K, char * out, cudaStream_t stream);
bool   ggml_cuda_moe_aif35_v3_table_supported(ggml_type type, int64_t K, int64_t M, int64_t n_tok, int cc);
bool   ggml_cuda_moe_aif35_v3_table_mmv(
        const void * const * table, ggml_type type, const char * act, const int32_t * ids,
        float * dst, int64_t K, int64_t M, int64_t n_used, int64_t n_tok, int64_t ne11,
        int64_t ids_stride, int n_expert, const uint8_t * filter, int filter_val, cudaStream_t stream,
        const void * const * table2 = nullptr, float * dst2 = nullptr, const uint8_t * filter2 = nullptr);
bool   ggml_cuda_moe_aif35_v3_slot_mmv(
        const void * pool_slab, ggml_type type, const char * act, const int32_t * slot_ids,
        const int32_t * act_map, float * dst, int64_t K, int64_t M, int64_t expert_stride,
        int n_hits, int act_rows, cudaStream_t stream);
#endif

// Independent runtime kill switches (all default ON = 1; zero effect on other quantization types):
//   GGML_CUDA_AIF35_V3=0|1               : master CUDA SM >= 8.0 dispatch for AIF35_V3 / AIF35_V3_128 (default 1)
//   GGML_CUDA_AIF35_V3_SPLITK=0|1        : enable SPLIT_K=2 on small-M dense T=1..32 (default 1)
//   GGML_CUDA_AIF35_V3_PREFILL_BN128=0|1 : enable BN=128 IMMA tile for T > 64 prefill (default 1; =0 forces BN=64)
//   GGML_CUDA_AIF35_V3_MOE_BALLOT=0|1    : enable T=2..5 inline warp-ballot dedup MoE kernel (default 1)
//
// Fire counter indices:
//   0 = dense_t1,        1 = dense_t1_splitk,  2 = dense_t8_imma,   3 = dense_t8_imma_splitk,
//   4 = dense_bn16_32,   5 = dense_bn64,       6 = dense_bn128,     7 = moe_t1_direct,
//   8 = moe_ballot_dedup, 9 = moe_tile_imma,  10 = moe_bn16_32,    11 = moe_bn64
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API uint64_t ggml_cuda_aif35_v3_fire_count(int which);
GGML_BACKEND_API void     ggml_cuda_aif35_v3_reset_fire_count(void);
#ifdef __cplusplus
}
#endif
