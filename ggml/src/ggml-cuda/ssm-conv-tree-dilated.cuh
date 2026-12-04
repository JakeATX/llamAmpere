#pragma once

#include "common.cuh"

// Parent-indexed dilated causal depthwise 1D conv for 1-sequence tree verify
// (qwen4exp PLE dilated conv, dilation > 1). Invoked only when
// ggml_ssm_conv_get_tree_parent(dst) != nullptr and dilation > 1.
void ggml_cuda_op_ssm_conv_tree_dilated(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst);
