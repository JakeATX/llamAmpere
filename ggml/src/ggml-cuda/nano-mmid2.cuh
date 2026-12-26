#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
#include "common.cuh"

// Default-ON sm_86 UP-only routed-expert MUL_MAT_ID kernels for MXFP4 and AIF25_V3 / AIF25_V3_128.
// Kill switches: LLAMA_NANO_MMID2=0 or LLAMA_DEFAULTS=legacy.
bool ggml_cuda_nano_mmid2_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// Same routing decision as ggml_cuda_nano_mmid2_try (including the large-K MXFP4 down path) without launching.
bool ggml_cuda_nano_mmid2_would_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
// One-shot diagnostic when GGML_MOE_CACHE_DEVICE=1 intercepts an eligible UP-only MUL_MAT_ID before nano-mmid2.
void ggml_cuda_nano_mmid2_warn_device_cache_bypass(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
#endif

// Runtime switches (default ON on sm_86, UP-only; LLAMA_NANO_MMID2=0 or LLAMA_DEFAULTS=legacy disables):
//   LLAMA_NANO_MMID2=0|1           : master enable (default 1 on sm_86 unless LLAMA_DEFAULTS=legacy)
//   LLAMA_NANO_MMID2_MXFP4=0|1     : isolate MXFP4 routed-expert kernels (default = master)
//   LLAMA_NANO_MMID2_AIF25=0|1     : isolate AIF25_V3 / AIF25_V3_128 routed-expert kernels (default = master)
//   LLAMA_NANO_MMID2_LARGE=0|1     : enable large-K (DOWN) kernels (default 0; regressed vs stock on sm_86)
//   LLAMA_NANO_MMID2_AIF25_MAX_N=n : max tokens (0..8) for AIF25 small-K (UP) kernels (default 5)
//
// Fire counter indices (ggml_cuda_nano_mmid2_fire_count):
//   0 = mxfp4_small_t1   1 = mxfp4_small_tn   2 = mxfp4_large_t1   3 = mxfp4_large_tn
//   4 = aif25_small_t1   5 = aif25_small_tn   6 = aif25_large_t1   7 = aif25_large_tn
//   -1 = sum of all 8 counters
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API bool     ggml_cuda_nano_mmid2_capable(ggml_backend_t backend);
GGML_BACKEND_API uint64_t ggml_cuda_nano_mmid2_fire_count(ggml_backend_t backend, int which);
GGML_BACKEND_API void     ggml_cuda_nano_mmid2_reset_fire_count(ggml_backend_t backend);
// Test-only override: mode 0 = use env (default), 1 = force ON, 2 = include test shapes, -1 = force OFF.
GGML_BACKEND_API void     ggml_cuda_nano_mmid2_set_force(ggml_backend_t backend, int mode);
#ifdef __cplusplus
}
#endif
