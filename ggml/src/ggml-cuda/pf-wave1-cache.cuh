#pragma once

#include "common.cuh"
#include "ai4-kern.cuh"

// Wave 1 Prefill Caches (lossless, bit-exact):
//   1) MoE ids_helper routing cache across gate/up/down (GGML_CUDA_PF_IDS_CACHE=0 disables)
//   2) Per-tensor activation quant/rotation reuse cache (GGML_CUDA_PF_ACT_CACHE=0 disables)

bool ggml_cuda_pf_ids_cache_on();
bool ggml_cuda_pf_act_cache_on();

void ggml_cuda_pf_wave1_reset(ggml_backend_cuda_context * ctx);
void ggml_cuda_pf_wave1_free(ggml_backend_cuda_context * ctx);
void ggml_cuda_pf_wave1_invalidate_ptr(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes);

// AI+ prefill ids_helper cache (3x -> 1x per MoE layer across gate/up/down).
// Returns true if idm_out was filled from cache or freshly populated into the cache buffer;
// returns false if ineligible/OOM/capturing (caller falls back to ctx.pool() + launch_ids_helper).
bool ggml_cuda_pf_ai4_ids_cache_get(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * ids,
    int n_used, int n_tok, int ne11, int n_expert, int bn, int max_tiles,
    int64_t nb02, bool aggregate, bool compact,
    ai4k::idmap & idm_out);

// MMQ prefill mm_ids_helper cache (3x -> 1x per MoE layer across gate/up/down).
// Returns true if ids_src1_out, ids_dst_out, tile_spec_out were filled from cache or freshly populated;
// returns false if ineligible/OOM/capturing (caller falls back to ctx.pool() + ggml_cuda_launch_mm_ids_helper).
struct ggml_cuda_mm_id_tile_spec;
bool ggml_cuda_pf_mmq_ids_cache_get(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * ids,
    int n_experts, int n_tokens, int n_expert_used, int ne11, int J_best,
    int si1, int sis1, bool dedup_bcast,
    const int32_t * & ids_src1_out,
    const int32_t * & ids_dst_out,
    const ggml_cuda_mm_id_tile_spec * & tile_spec_out);
