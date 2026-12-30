#pragma once
// Decode attention for one query token per stream (users with a KV cache of their own) on Ampere tensor cores: K and V in F16 with heads of
// 64 or 128, or (GGML_CUDA_AMP_ATTN_Q8=0 turns that off) in Q8_0 with heads of 128, 2 to 8 query heads per KV head (with one
// the generic vector kernel sums in FP32 and stays).
// K and V go from memory straight into the fragments of m16n8k16 products with 16-byte (Q8_0: 8-byte) loads, the partial results of the blocks are
// merged inside the same launch. GGML_CUDA_AMP_ATTN=0 or LLAMA_DEFAULTS=legacy: the generic kernel and its fixup launch.
#include "amp-mv.cuh"
#include "amp-pf.cuh"

bool ggml_cuda_amp_attn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// the same for F16 caches of 256- and 512-wide heads and Q8_0 caches of 256-wide ones (GGML_CUDA_AMP_ATTN_WIDE, bits 1, 2 and 4; off by default)
bool ggml_cuda_amp_attn_wide_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_amp_attn_wide_fits(const int device, const ggml_tensor * dst);
// and for the F16 cache of a multi-head latent attention, one KV head for all query heads (GGML_CUDA_AMP_ATTN_MLA: 1, 2 = from two streams on; off by default)
bool ggml_cuda_amp_attn_mla_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_amp_attn_mla_run(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * out); // where _fits says yes; the result goes to `out`
bool ggml_cuda_amp_attn_mla_fits(const int device, const ggml_tensor * dst);
// before dst is computed on this thread: next_x is the view of dst that a mat-vec with activation layout fmt reads, so the launch writes that activation, too
void ggml_cuda_amp_attn_next(const ggml_tensor * dst, const ggml_tensor * next_x, ggml_cuda_amp_fmt fmt);
// what the launch of dst brings into the L2 cache for the next one, if it is ggml_cuda_amp_attn_try that runs dst
void ggml_cuda_amp_attn_prefetch(const ggml_tensor * dst, const ggml_cuda_amp_pf & pf);
// what those two said about dst, for another launch that computes it: act stays nullptr if nobody waits for the K64 activation of its values
void ggml_cuda_amp_attn_take(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, char *& act, size_t & act_stride, ggml_cuda_amp_pf & pf);
// whether ggml_cuda_amp_attn_try takes this node (its mask may be a descriptor without data)
bool ggml_cuda_amp_attn_fits(const int device, const ggml_tensor * dst);
ggml_cuda_amp_pf ggml_cuda_amp_attn_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, size_t bytes);
// The query whose first value is at q was left without its 1/rms (ggml_cuda_amp_qkv_item::norm == 2): the attention launch that reads it applies it
void ggml_cuda_amp_attn_q_norm(const void * q, float eps);
bool ggml_cuda_amp_attn_q_pending(); // a query still waits for its attention node
static constexpr int AMP_ATTN_COUNTERS = 1024;
uint32_t * ggml_cuda_amp_attn_counters(ggml_backend_cuda_context & ctx); // that many counters of finished blocks per CUDA stream, zero between launches
void ggml_cuda_amp_attn_free(const ggml_backend_cuda_context * ctx);
