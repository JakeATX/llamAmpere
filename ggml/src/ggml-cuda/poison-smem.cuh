#pragma once
// GGML_CUDA_POISON_SMEM=1, for tests: in front of every node all shared memory of the card is filled with a pattern that is NaN as F16, BF16 and F32. A launch
// finds what the last one has left there, so a kernel that reads shared memory it has not written shows as NaN instead of now and then as a wrong value.
#include "common.cuh"

bool ggml_cuda_poison_smem_on();
void ggml_cuda_poison_smem(ggml_backend_cuda_context & ctx);
// GGML_CUDA_POISON_POOL, for tests, a sum: 1 = in front of every node the free pool memory (its first 512 MiB) is filled with bytes 0xFF, NaN in the same three types and
// -1 as an integer: a launch that leaves a part of its scratch unwritten and reads it shows. 2 = so is the scratch a node has reserved behind its result
int  ggml_cuda_poison_pool_on();
void ggml_cuda_poison_pool(ggml_backend_cuda_context & ctx, const ggml_tensor * node); // node: nullptr if it does not lie in a buffer of this backend
// words that hold the pattern when a kernel with this much shared memory starts, of all it looked at: whether the test works on this card
double ggml_cuda_poison_smem_share(ggml_backend_cuda_context & ctx, size_t bytes);
