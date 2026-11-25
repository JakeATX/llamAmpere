#pragma once

#include "common.cuh"

// Multi-stream SJ-KVaRN 4/4 far attention at n_q = 1 (GGML_SJKVARN_MS=1, default OFF).
// Serves S in [2..GGML_SJKVARN_MAX_STREAMS] streams in one kernel launch and one combine.
bool ggml_cuda_fattn_sj_kvarn_ms_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_fattn_sj_kvarn_ms_rot_in_kernel(int device, const ggml_tensor * dst);
bool ggml_cuda_fattn_sj_kvarn_ms_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Per-stream fallback for valid multi-stream SJ-KVaRN nodes declined by MS/MSF (or when env is OFF).
bool ggml_cuda_fattn_sj_kvarn_ms_fallback_supported(
        int cc, const ggml_tensor * dst, bool (*single_supported)(int, const ggml_tensor *));
void ggml_cuda_fattn_sj_kvarn_ms_fallback(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*run)(ggml_backend_cuda_context &, ggml_tensor *));
