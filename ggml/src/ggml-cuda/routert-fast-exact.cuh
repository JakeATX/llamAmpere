#pragma once

// Order-stable exact single-wave router kernel for GGML_CUDA_ROUTERT_FAST_EXACT=1.
// Matches stock k_fuse_routert (fuse-routert.cu:48-67) logits bit-for-bit by replaying its
// 8-warp stride-256 col2 loops + per-warp butterfly + 8-partial butterfly inside 1 warp/expert
// (0-barrier matvec, 1 wave on 82 SMs, 16 atomics, zero-spill top-k).

#include "common.cuh"
#include "topk-moe-device.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace routert_fast_exact {

constexpr int RTFE_MAX_SLOTS = 64;
static __device__ unsigned int g_rtfe_done[RTFE_MAX_SLOTS];

static bool enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ROUTERT_FAST_EXACT");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

template <int n_experts, bool has_bias, int ncols, int NW, typename TopKFn>
static __global__ void __launch_bounds__(NW * WARP_SIZE)
k_routert_fast_exact(const nv_bfloat16 * __restrict__ w, const float * __restrict__ y,
                     float * logits, float * weights, int32_t * ids, const float * bias,
                     const int ncols2, const int64_t stride_row, const int64_t stride_col_y2,
                     const int n_expert_used, const float clamp_val, const float scale_val,
                     const topk_moe_config config, const int slot, TopKFn topk_fn) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2,
                     n_expert_used, clamp_val, scale_val, config, slot, topk_fn);
    NO_DEVICE_CODE;
#else
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row  = blockIdx.x * NW + warp;

    ggml_cuda_pdl_sync();

    const nv_bfloat162 * x2 = reinterpret_cast<const nv_bfloat162 *>(w + (int64_t) row * stride_row);
    const float2       * y2 = reinterpret_cast<const float2 *>(y);

    float wsum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        wsum[j] = 0.0f;
    }

    // Exact replay of stock k_fuse_routert (block_size = 256 = 8 warps x 32 lanes)
#pragma unroll
    for (int w_s = 0; w_s < 8; ++w_s) {
        float sub[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sub[j] = 0.0f;
        }
        for (int col2 = w_s * WARP_SIZE + lane; col2 < ncols2; col2 += 256) {
            const nv_bfloat162 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
                ggml_cuda_mad(sub[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sub[j], tmpx.y, tmpy.y);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float s = warp_reduce_sum<WARP_SIZE>(sub[j]);
            if (lane == w_s) {
                wsum[j] = s;
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const float total = warp_reduce_sum<WARP_SIZE>(wsum[j]);
        if (lane == 0) {
            logits[j * n_experts + row] = total;
        }
    }

    __shared__ unsigned int s_last;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_rtfe_done[slot], 1u);
        s_last = prev == gridDim.x - 1;
        if (s_last) {
            g_rtfe_done[slot] = 0u;
        }
        __threadfence();
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();

    constexpr int EPT    = n_experts / WARP_SIZE;
    constexpr int PASSES = (ncols + NW - 1) / NW;
    float wt[PASSES][EPT];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int r = warp + p * NW;
        if (r < ncols) {
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                wt[p][i] = __ldcg(logits + r * n_experts + i * WARP_SIZE + lane);
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int r = warp + p * NW;
        if (r < ncols) {
            topk_fn.template run<has_bias>(wt[p], weights + r * n_expert_used, ids + r * n_experts,
                bias, n_expert_used, clamp_val, scale_val, config);
        }
    }
#endif
}

template <int n_experts, int ncols, int NW, typename TopKFn>
static void launch_bias(const dim3 grid, const dim3 block, cudaStream_t stream,
        const nv_bfloat16 * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int ncols2, int64_t stride_row, int64_t stride_col_y2,
        int n_expert_used, float clamp_val, float scale_val, topk_moe_config config, int slot, TopKFn fn) {
    if (bias) {
        k_routert_fast_exact<n_experts, true, ncols, NW><<<grid, block, 0, stream>>>(
            w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2,
            n_expert_used, clamp_val, scale_val, config, slot, fn);
    } else {
        k_routert_fast_exact<n_experts, false, ncols, NW><<<grid, block, 0, stream>>>(
            w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2,
            n_expert_used, clamp_val, scale_val, config, slot, fn);
    }
}

template <int n_experts, int NW, typename TopKFn>
static void launch_rows(const int n_rows, cudaStream_t stream,
        const nv_bfloat16 * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int ncols2, int64_t stride_row, int64_t stride_col_y2,
        int n_expert_used, float clamp_val, float scale_val, topk_moe_config config, int slot, TopKFn fn) {
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_CUDA_ROUTERT_FAST_EXACT: k_routert_fast_exact first launch T=%d n_experts=%d k=%d\n",
            n_rows, n_experts, n_expert_used);
    }
    const dim3 grid(n_experts / NW, 1, 1);
    const dim3 block(WARP_SIZE, NW, 1);
    switch (n_rows) {
        case 2: launch_bias<n_experts, 2, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        case 3: launch_bias<n_experts, 3, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        case 4: launch_bias<n_experts, 4, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        case 5: launch_bias<n_experts, 5, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        case 6: launch_bias<n_experts, 6, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        case 7: launch_bias<n_experts, 7, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        case 8: launch_bias<n_experts, 8, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn); break;
        default: break;
    }
}

} // namespace routert_fast_exact
