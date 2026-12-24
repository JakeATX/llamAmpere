#pragma once
// sm_86 int8 tensor-core MUL_MAT_ID for MoE prompt batches with IQ1_S, IQ1_M, Q1_0, IQ2_XXS, IQ2_XS, IQ2_S experts.
// Off by default: GGML_CUDA_IQ_MOE_TC=1 turns it on; GGML_CUDA_IQ_MOE_TC_MIN is the smallest token count that takes it.

#include "common.cuh"

// true when the switch is on and this MUL_MAT_ID (weights src0, activations src1) takes the tensor-core path
bool ggml_cuda_iq_moe_tc_wants(const ggml_tensor * src0, const ggml_tensor * src1);

// runs dst = MUL_MAT_ID on the tensor-core path; false = not taken, nothing was launched
bool ggml_cuda_iq_moe_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
