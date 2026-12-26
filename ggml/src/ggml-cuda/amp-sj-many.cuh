#pragma once
// Decode attention for several tokens on an SJ-KVaRN 4/4 cache of heads of 256 or 512, see amp-sj-many.cu. amp-sj-wide.cu checks the node and fills in the arguments
#include "amp-sj-kernel.cuh"

// a.r: query rows per KV head = a.gqa heads x a.tokens tokens, 9 to 64; the rows of the cache aligned to 16 bytes
void ggml_cuda_amp_sj_many(ggml_backend_cuda_context & ctx, amp_sj_args a, int D);
