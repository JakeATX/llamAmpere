#pragma once

#include "common.cuh"

// GGML_CUDA_MMQ_ACT_SHARE=1 (default off): dense MMQ products with fewer than 64 src1 columns that read the same src1
// in the same graph eval (Q/K/V, shared-expert gate/up) quantize it once. Rows >= 64 are the PF-ACT cache's.
bool ggml_cuda_mmq_act_share_enabled();

// only the src1 named here (a graph tensor, never a stack copy over pool memory) may be shared; nullptr clears it
void ggml_cuda_mmq_act_share_allow(const ggml_tensor * src1);

// buffer of at least need bytes for the q8_1 MMQ copy of src1 in this ds layout; hit = it already holds that copy
char * ggml_cuda_mmq_act_share(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int ds_layout, int64_t ne10_padded,
                               size_t need, bool & hit);

void ggml_cuda_mmq_act_share_free(ggml_backend_cuda_context * ctx);
