#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>

struct ggml_backend_cuda_context;

bool ggml_cuda_ai65nl_supported(const ggml_tensor * op);
bool ggml_cuda_ai65nl_id_needs_sync(int cc, const ggml_tensor * dst);

void ggml_cuda_mul_mat_ai65nl(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);

bool ggml_cuda_ai65nl_coop_group_try(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * const * dsts,
    int n);

void ggml_cuda_mul_mat_id_ai65nl(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * dst,
    float * y_into = nullptr);

#if defined(__CUDACC__)
void ggml_cuda_ai65nl_reconstruct(
    const void * src,
    float * W,
    int64_t K,
    int64_t M,
    bool unrot,
    cudaStream_t stream);
#endif

uint64_t ggml_cuda_ai65_coop128_fire_count(int which);
void     ggml_cuda_ai65_coop128_fire_reset(void);
void *   ggml_cuda_ai65nl_backend_stream(ggml_backend_t backend);
