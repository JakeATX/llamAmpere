#pragma once
// Decode attention for several tokens on an SJ-KVaRN 4/4 cache of heads of 128 (in pairs), 256 or 512, see amp-sj-many.cu. amp-sj.cu and amp-sj-wide.cu check the
// node and fill in the arguments
#include "amp-sj-kernel.cuh"

// a.r: query rows per KV head = a.gqa heads x a.tokens tokens, 9 to 64, D = 128: to 128; the rows of the cache aligned to 16 bytes, D = 128: to 8
void ggml_cuda_amp_sj_many(ggml_backend_cuda_context & ctx, amp_sj_args a, int D);

// a.tier for a cache of which the card holds a part, see kv-tier-buf.cuh. heads: of a record
void ggml_cuda_amp_sj_tier(const ggml_backend_cuda_context & ctx, const ggml_tensor * body, int heads, amp_sj_args & a);

bool ggml_cuda_amp_sj_many_pairs(); // heads of 128: on, or bit 32 where GGML_CUDA_AMP_SJ_WIDE is set
