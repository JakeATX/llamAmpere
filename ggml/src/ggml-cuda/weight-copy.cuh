#pragma once
#include "ggml-backend.h"
#include <cuda_runtime.h>

// To be called after bytes up to `end` of t were written on this stream. When t is a copy of a quantized weight in a compute buffer (the scheduler's copy of a weight in
// host memory) and its last row is now complete, the padding behind it is cleared as well. Kernels read whole steps, and otherwise only the padding of weight buffers is cleared
void ggml_cuda_weight_copy_tail(const ggml_tensor * t, size_t end, cudaStream_t stream);
