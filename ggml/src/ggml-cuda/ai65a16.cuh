#pragma once

#include "ggml.h"
#include <cstdint>

struct ggml_backend_cuda_context;

bool ggml_cuda_ai65nl_a16_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);

bool ggml_cuda_ai65nl_a16_glu_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * up_w,
    const ggml_tensor * gate_w,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    enum ggml_glu_op glu_op,
    float glu_limit);

bool ggml_cuda_ai65nl_a16_group_try(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * const * dsts,
    int n);

bool ggml_cuda_ai65nl_a16_id_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * dst,
    float * y_into);

uint64_t ggml_cuda_ai65a16_fire_count(int which);
void     ggml_cuda_ai65a16_fire_reset(void);
