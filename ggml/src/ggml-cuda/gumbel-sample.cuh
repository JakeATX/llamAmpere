#pragma once

#include "common.cuh"

// [SAMPLER-SPLIT-GUMBEL] split-CTA row reductions over a long vocabulary row:
//   GGML_OP_GUMBEL_SAMPLE: argmax_i (logit_i + Gumbel(key_row, i)), 2 kernels (partials per split, then one CTA per row)
//   GGML_OP_ARGMAX with LLAMA_SAMPLER_GUMBEL_GPU=1 and rows <= 64, cols >= 16384: same split reduction (ties: lowest index)
bool ggml_cuda_gumbel_sample_supported(const ggml_tensor * op);
void ggml_cuda_gumbel_sample(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// returns true when handled (flag on and shape eligible); false = caller runs the one-CTA-per-row kernel
bool ggml_cuda_argmax_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
