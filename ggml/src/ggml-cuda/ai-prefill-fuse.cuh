#pragma once

// Opt-in runtime prefill fusion extensions:
//   1. Graph-safe dead FP32 store elimination (write_f32=false) for fused RMSNorm/GLU producers
//      whose downstream consumers all take the cached quantized representation directly.
//   2. Fused RMSNorm(+ADD)*gamma and GLU/SITU -> AI65NL S128 quantized activation kernels.
//
// Kill switch: GGML_CUDA_AI_PREFILL_FUSE=1 enables (default 0 = off, zero change to baseline).

#include "common.cuh"
#include "inkglue.cuh"
#include "prefill-glue-math.h"

#include <cstdint>

static constexpr int AI_PREFILL_VARIANT_AI65_S128 = 4;

bool     ggml_cuda_ai_prefill_fuse_on();
uint64_t ggml_cuda_ai_prefill_f32_skip_count();
void     ggml_cuda_ai_prefill_f32_skip_reset();
void     ggml_cuda_ai_prefill_f32_skip_note();
void     ggml_cuda_ai_prefill_f32_reject_note(int reject_code);
void     ggml_cuda_ai_prefill_f32_pin_fb_note();
void     ggml_cuda_ai_prefill_log_stats();

// Fused GLU / SITU -> AI65NL S128 quantized activation (optional FP32 output write).
void ggml_cuda_ai_prefill_launch_glu_ai65_s128(
        int glu_kind, const void * g, const void * u, float * out,
        int8_t * q, float * s, int K, int64_t rows, int64_t ne1,
        int64_t g_nb1, int64_t g_nb2, int64_t u_nb1, int64_t u_nb2,
        bool write_f32, const ink_situ_params & situ,
        float glu_limit, float oai_alpha, float oai_limit, cudaStream_t stream);

// Fused RMSNorm(+ADD) * gamma -> AI65NL S128 quantized activation (optional mul_dst FP32 write;
// add_dst is always written when r != nullptr).
void ggml_cuda_ai_prefill_launch_norm_ai65_s128(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * q, float * s, int64_t n_rows, int K, float eps,
        bool write_f32, cudaStream_t stream);
