#pragma once
// Decode attention for several tokens on an SJ-KVaRN 4/4 cache of heads of 128 (in pairs), 256 or 512, see amp-sj-many.cu. amp-sj.cu and amp-sj-wide.cu check the
// node and fill in the arguments
#include "amp-sj-kernel.cuh"

// a.r: query rows per KV head = a.gqa heads x a.tokens tokens, 9 to 64, D = 128: to 128; the rows of the cache aligned to 16 bytes, D = 128: to 8
// users > 1 (a.user): D = 128, or one token each with 9 to 16 heads per KV head; the queries and results of a user behind those of the one before
void ggml_cuda_amp_sj_many(ggml_backend_cuda_context & ctx, amp_sj_args a, int D, int users = 1);

// a.tier for a cache of which the card holds a part, see kv-tier-buf.cuh. heads: of a record
void ggml_cuda_amp_sj_tier(const ggml_backend_cuda_context & ctx, const ggml_tensor * body, int heads, amp_sj_args & a);

bool ggml_cuda_amp_sj_many_pairs(); // heads of 128: on, or bit 32 where GGML_CUDA_AMP_SJ_WIDE is set
int  ggml_cuda_amp_sj_many_users_rows(); // query rows per KV head that each of several users may have: 8, or 128 with GGML_CUDA_AMP_SJ_MANY_USERS=1
