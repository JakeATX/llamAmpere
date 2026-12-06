#pragma once

#include "common.cuh"
#include "topk-moe.cuh"

#include <cstdint>

// [Q4-ROUTER-UNION] 1-launch fused MoE router GEMM + top-8 selection + unique-expert union map
// for n_expert = 256, n_expert_used = 8, T = 1..8 tokens (default OFF; GGML_CUDA_Q4_ROUTER_UNION=1 to enable).
// Replays the exact MMVF (T=1 or narrow MMVF) / FROWS (T=2..8) dot-product reduction order and
// topk_moe_row<256>() arithmetic so logits, weights, and ids are 0-ULP bit-identical to unfused CUDA,
// while emitting a compact sorted unique-expert bitmap and route mask for grouped expert dispatch.

static constexpr int GGML_CUDA_ROUTER_UNION_MAX_EXPERTS = 256;
static constexpr int GGML_CUDA_ROUTER_UNION_MAX_TOPK    = 8;
static constexpr int GGML_CUDA_ROUTER_UNION_MAX_TOKENS  = 8;
static constexpr int GGML_CUDA_ROUTER_UNION_MAX_UNIQUE  =
    GGML_CUDA_ROUTER_UNION_MAX_TOKENS * GGML_CUDA_ROUTER_UNION_MAX_TOPK;

struct ggml_cuda_router_union_map {
    uint32_t bitmap[8];
    int32_t  n_unique;
    int32_t  n_tokens;
    uint64_t ids_tag;
    int32_t  unique_experts[GGML_CUDA_ROUTER_UNION_MAX_UNIQUE];
    uint64_t route_masks[GGML_CUDA_ROUTER_UNION_MAX_UNIQUE];
};

static_assert(sizeof(ggml_cuda_router_union_map) == 816, "unexpected router_union_map layout");

// Returns whether GGML_CUDA_Q4_ROUTER_UNION is enabled (default false; =1 enables).
bool ggml_cuda_q4_router_union_enabled();

// Returns total number of fused router-union launches across the process.
int64_t ggml_cuda_q4_router_union_count();

// Checks shapes, dtypes, and stride requirements independent of buffer pointers (safe for graph_optimize).
bool ggml_cuda_router_union_supported_shape(
        const ggml_tensor * w,
        const ggml_tensor * y,
        const ggml_tensor * mm,
        const ggml_tensor * weights,
        const ggml_tensor * ids,
        const ggml_tensor * bias,
        int                 cc,
        int                 warp_size,
        bool                is_frows);

// Launches the fused router projection + top-8 + union map kernel, returning false if any runtime guard declines.
bool ggml_cuda_op_router_union(
        ggml_backend_cuda_context &     ctx,
        const ggml_tensor *             w,
        const ggml_tensor *             y,
        ggml_tensor *                   logits,
        ggml_tensor *                   weights,
        ggml_tensor *                   ids,
        const ggml_tensor *             clamp,
        const ggml_tensor *             scale,
        const ggml_tensor *             bias,
        const ggml_cuda_topk_moe_args & args,
        bool                            is_frows);

// Returns the device pointer to the union map for (ctx, ids) on `ctx` stream 0, else nullptr.
// When non-null, *out_tag receives the per-launch/capture tag written on device to ids_tag for stale-slot detection.
const ggml_cuda_router_union_map * ggml_cuda_router_union_get_device_map(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               ids,
        uint64_t *                        out_tag = nullptr);

// Synchronizes ctx stream 0 and copies the latest union map to host for verification/tests.
bool ggml_cuda_router_union_get_last_map(
        ggml_backend_cuda_context &  ctx,
        ggml_cuda_router_union_map * out_map);

// Releases per-context completion counter / union slot state when a CUDA backend context is destroyed.
void ggml_cuda_router_union_ctx_free(const ggml_backend_cuda_context * ctx);
