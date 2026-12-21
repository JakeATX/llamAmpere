#pragma once

#include "common.cuh"
#include "fattn-union-sfa-common.h"

// [UNION-SFA] Opt-in (GGML_CUDA_UNION_SFA=1, default OFF):
// Union block-list sparse attention across N in [2..4] contiguous same-sequence verify rows
// with PV-overlapped next-step KV base pointer lookup (D=256 F16 KV, Ampere sm_80+).

bool ggml_cuda_union_sfa_enabled();

// Returns true if dst (GGML_OP_FLASH_ATTN_EXT) was executed via the union block-list sparse attention path.
// Strictly returns false when GGML_CUDA_UNION_SFA != 1 or any eligibility guard fails.
bool ggml_cuda_union_sfa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
