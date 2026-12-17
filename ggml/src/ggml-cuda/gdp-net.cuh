#pragma once

#include "common.cuh"

// GGML_OP_GDP_NET (Mistral 5 Nano linear attention): R = 3 delta-rule updates per token on one 128 x 64 state per head,
// in one pass over the state. See ggml.h (ggml_gdp_net) for the contract and gdp-net.cu for the three kernel paths.
bool ggml_cuda_gdp_net_supported(const ggml_tensor * op);
void ggml_cuda_gdp_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
