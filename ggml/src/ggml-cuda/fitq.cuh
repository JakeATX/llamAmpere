#pragma once
#include "common.cuh"

// FITQ matrices (GGML_TYPE_FITQ) and row tables (GGML_TYPE_FITQ_ROWS), blob layout in ggml-fitq.h. Needs sm_80 or newer.

// by shape and type only: the blob need not be loaded yet
bool ggml_cuda_fitq_supported(const ggml_tensor * op, int cc);

void ggml_cuda_fitq_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);    // MUL_MAT and MUL_MAT_ID
void ggml_cuda_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the host keeps a summary of every blob it has used: drop those in [base, base + size) when the memory changes hands
void ggml_cuda_fitq_forget(const void * base, size_t size);
