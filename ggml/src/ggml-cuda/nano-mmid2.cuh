#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
#include "common.cuh"

// Opt-in high-bandwidth Ampere (sm_80+) routed-expert MUL_MAT_ID kernels for MXFP4 and AIF25_V3 / AIF25_V3_128.
// Controlled by LLAMA_NANO_MMID2=1 (default OFF; flag-off path is 100% byte-identical to stock).
bool ggml_cuda_nano_mmid2_enabled(void);
bool ggml_cuda_nano_mmid2_supported(const ggml_tensor * dst, int cc);
bool ggml_cuda_nano_mmid2_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif

// Runtime switches (all gated behind master LLAMA_NANO_MMID2=1, default 0):
//   LLAMA_NANO_MMID2=0|1       : master enable (default 0)
//   LLAMA_NANO_MMID2_MXFP4=0|1 : isolate MXFP4 routed-expert kernels (default = master)
//   LLAMA_NANO_MMID2_AIF25=0|1 : isolate AIF25_V3 / AIF25_V3_128 routed-expert kernels (default = master)
//
// Fire counter indices (ggml_cuda_nano_mmid2_fire_count):
//   0 = mxfp4_small_t1   1 = mxfp4_small_tn   2 = mxfp4_large_t1   3 = mxfp4_large_tn
//   4 = aif25_small_t1   5 = aif25_small_tn   6 = aif25_large_t1   7 = aif25_large_tn
//   -1 = sum of all 8 counters
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API bool     ggml_cuda_nano_mmid2_capable(ggml_backend_t backend);
GGML_BACKEND_API uint64_t ggml_cuda_nano_mmid2_fire_count(int which);
GGML_BACKEND_API void     ggml_cuda_nano_mmid2_reset_fire_count(void);
// Test-only override: mode 0 = use env (default), 1 = force ON, -1 = force OFF.
GGML_BACKEND_API void     ggml_cuda_nano_mmid2_set_force(int mode);
#ifdef __cplusplus
}
#endif
