#pragma once

#include "common.cuh"
#include "ggml.h"

bool ggml_cuda_op_gated_delta_net_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_tree1seq_check_error(int device);
