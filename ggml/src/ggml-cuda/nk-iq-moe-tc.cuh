#pragma once
// sm_86 int8 tensor-core MUL_MAT_ID for MoE prompt batches with IQ1_S, IQ1_M, Q1_0, IQ2_XXS, IQ2_XS, IQ2_S experts.
// Off by default: GGML_CUDA_IQ_MOE_TC=1 turns it on; GGML_CUDA_IQ_MOE_TC_MIN is the smallest token count that takes it and
// GGML_CUDA_IQ_MOE_TC_MAX the largest average column count per expert (defaults per type, in the .cu).
// IQ1_M additionally needs GGML_CUDA_IQ_MOE_TC_IQ1M=1 (off until a KLD run decides on int8 activations).

#include "common.cuh"

// true when the switch is on and the MUL_MAT_ID node dst takes the tensor-core path. Every refusal test is here, so
// that the stream-sync prediction and the dispatch cannot disagree.
bool ggml_cuda_iq_moe_tc_wants(const ggml_tensor * dst);

// runs dst = MUL_MAT_ID on the tensor-core path; false = not taken, nothing was launched
bool ggml_cuda_iq_moe_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
