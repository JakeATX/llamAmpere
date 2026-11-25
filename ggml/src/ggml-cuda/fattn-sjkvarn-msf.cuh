#pragma once

#include "common.cuh"

// Multi-stream SJ-KVaRN 4/4 fast far attention at n_q = 2..8 (GGML_SJKVARN_MSF=1, default OFF).
// Serves S in [2..GGML_SJKVARN_MAX_STREAMS] streams using mode 1 (FP32 HMMA + raw_pairs K/V).
bool ggml_cuda_fattn_sj_kvarn_msf_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_fattn_sj_kvarn_msf_rot_in_kernel(int device, const ggml_tensor * dst);
bool ggml_cuda_fattn_sj_kvarn_msf_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
