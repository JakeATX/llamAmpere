#pragma once

#include "common.cuh"

// TREE1SEQ N2: parent-indexed short-conv taps for tree verify ubatches.
// Invoked only when ggml_ssm_conv_get_tree_parent(dst) != nullptr;
// chain SSM_CONV paths in ssm-conv.cu stay bit-identical.
void ggml_cuda_op_ssm_conv_tree(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst);
