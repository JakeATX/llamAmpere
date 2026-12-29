#pragma once

#include "common.cuh"

struct mmq_args;

// The prompt tiles of IQ2 and IQ3 weights with the codebook in shared memory (GGML_CUDA_MMQ_TAB, see mmq-tab.cu). false: not taken, nothing was launched
bool ggml_cuda_mmq_tab(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
