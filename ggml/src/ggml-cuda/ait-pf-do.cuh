#pragma once

#include "common.cuh"

#include <cstdint>

// Decode-once int8 IMMA prefill path for AIT tile types (code 0, rates k = 2, 3, 4)
// at prompt width (T >= GGML_CUDA_AIT_PF_DO_MIN_T, default 512) on Ampere+ NVIDIA GPUs.
// Default ON (MERGESWEEP8); GGML_CUDA_AIT_PF_DO=0 / off / false / no turns it off.
bool ggml_cuda_ait_pf_do_enabled();

// Test-only override: -1 = defer to GGML_CUDA_AIT_PF_DO env, 0 = force OFF, 1 = force ON.
void ggml_cuda_ait_pf_do_set_override(int mode);

// Total calls handled by the decode-once AIT prefill path in this process.
uint64_t ggml_cuda_ait_pf_do_fires();

// Attempts to run the decode-once AIT prefill path using activations already quantized by
// k_ait_actq_t<false> (xq [K/32][T][32] and sa [T][K/512]).
// Returns true if handled; returns false to fall back to the existing ait_mmq path untouched.
bool ggml_cuda_ait_pf_do_try(
        ggml_backend_cuda_context & ctx,
        const char * W,
        const int8_t * xq,
        const float * sa,
        float * Y,
        int64_t T,
        int M,
        int K,
        int k,
        int code);
