#pragma once
#include "ggml-backend.h"
#include <cuda_runtime.h>

// To be called after bytes up to `end` of t were written on this stream. When t is a copy of a quantized weight in a compute buffer (the scheduler's copy of a weight in
// host memory) and its last row is now complete, the padding behind it is cleared as well. Kernels read whole steps, and otherwise only the padding of weight buffers is cleared.
// Every way bytes reach such a tensor calls it; the peer copy of the two-card pipeline (ggml_backend_cuda_cpy_tensor_peer_src_async) refuses these tensors instead.
// true: something was cleared, on this stream
bool ggml_cuda_weight_copy_tail(const ggml_tensor * t, size_t end, cudaStream_t stream);
