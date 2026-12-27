#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
#include "common.cuh"

// sm_86 large-K MXFP4 routed-expert MUL_MAT_ID kernel (default ON on sm_86; LLAMA_NANO_MMID_DOWN=0 or LLAMA_DEFAULTS=legacy disables).
// Targets ffn_moe_down shapes (K >= 2048, K % 512 == 0, ne11 == n_ids, e.g. M=768, K=4096, n_exp=512, n_ids=10).
// Runtime switches:
//   LLAMA_NANO_MMID_DOWN=0|1         : master enable (default 1 on sm_86 unless LLAMA_DEFAULTS=legacy)
//   LLAMA_NANO_MMID_DOWN_MAX_TOK=1..8: max tokens (default 8; set 7 to match stock mmvq max batch)
//   LLAMA_NANO_MMID_DOWN_BCAST_X=0|1 : also allow ne11 == 1 broadcast-X large-K shapes (default 0)
// Numerics:
//   - n_tok = 1:    0-ULP bit-identical to stock mul_mat_vec_q<GGML_TYPE_MXFP4, 1> (4-warp coop-K).
//   - n_tok = 2..7: 0-ULP bit-identical to stock mul_mat_vec_q_moe<GGML_TYPE_MXFP4> (1-warp/row).
//   - n_tok = 8:    same 1-warp Q8_1 order (FP16 Q8 scales vs stock MMQ FP32 D4 scales).
bool ggml_cuda_mmid_mxfp4_down_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// Same eligibility checks as ggml_cuda_mmid_mxfp4_down_try without launching anything.
bool ggml_cuda_mmid_mxfp4_down_would_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
#endif

#ifdef __cplusplus
extern "C" {
#endif
// Host dispatch counters (note: under CUDA graphs these count graph captures, not replays):
//   which: 0 = T1 coop4 (n_tok=1), 1 = MAX_FC=2 (n_tok=2), 2 = MAX_FC=3 (n_tok=3),
//          3 = MAX_FC=4 (n_tok=4), 4 = MAX_FC=6 (n_tok=5..8), -1 = total across all 5 buckets.
GGML_BACKEND_API uint64_t ggml_cuda_mmid_mxfp4_down_fire_count(int which);
GGML_BACKEND_API void     ggml_cuda_mmid_mxfp4_down_reset_fire_count(void);
#ifdef __cplusplus
}
#endif
