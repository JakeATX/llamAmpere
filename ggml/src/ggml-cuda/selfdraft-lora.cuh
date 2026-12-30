#pragma once

#include "common.cuh"

// Kernels for the few LoRA rows at the end of a self-draft ubatch (ggml-selfdraft.h). Only tagged nodes come here, the tags
// are set by libllama while GGML_CUDA_SELFDRAFT_FAST is on (default 1, 0 = plain ggml nodes).

// MUL_MAT of an F16 matrix with a few F32 rows, split over K. false = not tagged or not a supported shape, nothing launched
bool ggml_cuda_selfdraft_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// ACC dst += scale*src1 on the rows that src1 covers, the other rows are neither read nor written. false = not tagged
bool ggml_cuda_selfdraft_acc(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// ARGMAX with a skipped id, NaN skipped, smallest id on ties, -1 = no candidate. false = not tagged
bool ggml_cuda_selfdraft_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// {MUL_MAT, ACC} at nodes i, i + 1 in one launch. Returns the number of extra nodes done
int ggml_cuda_selfdraft_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
