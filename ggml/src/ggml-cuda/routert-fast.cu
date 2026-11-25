// Fast single-wave 1-warp-per-expert fused BF16 router + zero-spill register-only topk_moe.
// Replaces 128-CTA 10-barrier matvec with 16/32/64 CTAs (1 wave on 82 SMs), uint4 16B loads,
// 0-barrier warp reduction, and a register-only topk_moe_row_fast128 (STACK:0, LOCAL:0).

#include "routert-fast.cuh"
#include "routert-fast-exact.cuh"
#include "topk-moe-device.cuh"

#include <atomic>
#include <cstdlib>
#include <cstdint>

namespace {

constexpr int RTF_MAX_SLOTS = 64;
static __device__ unsigned int g_rtf_done[RTF_MAX_SLOTS];

static int rtf_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_ROUTERT_FAST");
        return e && *e ? atoi(e) : 0;
    }();
    return m;
}

// Register-only zero-spill topk_moe_row for n_experts=128, n_expert_used<=32, n_groups==0.
// Bit-identical arithmetic and tie-breaking to topk_moe_row() in topk-moe-device.cuh,
// eliminating all dynamic array indexing so nvcc keeps wt/sel/out in registers (STACK:0).
template <bool has_bias>
static __device__ __forceinline__ void topk_moe_row_fast128(
        float (&wt)[4],
        float *               weights,
        int32_t *             ids,
        const float *         bias,
        const int             n_expert_used,
        const float           clamp_val,
        const float           scale_val,
        const topk_moe_config config) {
    const int lane = threadIdx.x;
    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<4, false>(wt, 128, lane);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<4, false>(wt, 128, lane);
        } else {
            softmax_warp_inplace<4, false>(wt, 128, lane);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    float sel0 = wt[0], sel1 = wt[1], sel2 = wt[2], sel3 = wt[3];
    if constexpr (has_bias) {
        sel0 = wt[0] + bias[lane +  0]; if (__isnanf(sel0)) sel0 = -FLT_MAX;
        sel1 = wt[1] + bias[lane + 32]; if (__isnanf(sel1)) sel1 = -FLT_MAX;
        sel2 = wt[2] + bias[lane + 64]; if (__isnanf(sel2)) sel2 = -FLT_MAX;
        sel3 = wt[3] + bias[lane + 96]; if (__isnanf(sel3)) sel3 = -FLT_MAX;
    }

    float wt_sum = 0.0f;
    float out_w  = 0.0f; // n_expert_used <= 32 -> at most 1 output weight per lane!

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; ++k) {
        float max_val    = wt[0];
        int   max_expert = lane;

        if constexpr (has_bias) {
            float max_val_s = sel0;
            if (sel1 > max_val_s) { max_val = wt[1]; max_val_s = sel1; max_expert = lane + 32; }
            if (sel2 > max_val_s) { max_val = wt[2]; max_val_s = sel2; max_expert = lane + 64; }
            if (sel3 > max_val_s) { max_val = wt[3]; max_val_s = sel3; max_expert = lane + 96; }

#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val,    mask, WARP_SIZE);
                const float val_s  = __shfl_xor_sync(0xFFFFFFFF, max_val_s,  mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }
            if ((max_expert & 31) == lane) {
                const int slot = max_expert >> 5;
                if (slot == 0) sel0 = -INFINITY;
                if (slot == 1) sel1 = -INFINITY;
                if (slot == 2) sel2 = -INFINITY;
                if (slot == 3) sel3 = -INFINITY;
            }
        } else {
            if (wt[1] > max_val) { max_val = wt[1]; max_expert = lane + 32; }
            if (wt[2] > max_val) { max_val = wt[2]; max_expert = lane + 64; }
            if (wt[3] > max_val) { max_val = wt[3]; max_expert = lane + 96; }

#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val,    mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }
            if ((max_expert & 31) == lane) {
                const int slot = max_expert >> 5;
                if (slot == 0) wt[0] = -INFINITY;
                if (slot == 1) wt[1] = -INFINITY;
                if (slot == 2) wt[2] = -INFINITY;
                if (slot == 3) wt[3] = -INFINITY;
            }
        }

        if (k == lane) {
            out_w = max_val;
        }
        if ((max_expert & 31) == lane) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.norm_eps) {
        float s = warp_reduce_sum(out_w);
        s = 1.0f * s + clamp_val;
        out_w = out_w / s;
    } else if (config.with_norm) {
        wt_sum = warp_reduce_sum(wt_sum);
        wt_sum = max(wt_sum, clamp_val);
        out_w *= (1.0f / wt_sum);
    }

    if (config.delayed_softmax) {
        float ow1[1] = { out_w };
        softmax_warp_inplace<1, true>(ow1, n_expert_used, lane);
        out_w = ow1[0];
    }

    if (lane < n_expert_used) {
        weights[lane] = out_w * scale_val;
    }
}

struct rtf_topk_dispatch {
    template <bool has_bias>
    __device__ __forceinline__ void run(float (&wt)[4], float * weights, int32_t * ids, const float * bias,
            int n_expert_used, float clamp_val, float scale_val, topk_moe_config config) const {
        topk_moe_row_fast128<has_bias>(wt, weights, ids, bias, n_expert_used, clamp_val, scale_val, config);
    }
};

template <int n_experts, bool has_bias, int ncols, int NW>
static __global__ void __launch_bounds__(NW * WARP_SIZE)
k_routert_fast(const nv_bfloat16 * __restrict__ w, const float * __restrict__ y,
               float * logits, float * weights, int32_t * ids, const float * bias,
               const int ncols8, const int64_t stride_row8, const int64_t stride_y4,
               const int n_expert_used, const float clamp_val, const float scale_val,
               const topk_moe_config config, const int slot) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
#else
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row  = blockIdx.x * NW + warp;

    ggml_cuda_pdl_sync();

    const uint4  * x8 = reinterpret_cast<const uint4 *>(w) + (int64_t) row * stride_row8;
    const float4 * y4 = reinterpret_cast<const float4 *>(y);

    float sumf[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sumf[j] = 0.0f;
    }

    for (int c8 = lane; c8 < ncols8; c8 += WARP_SIZE) {
        const uint4 xv = x8[c8];
        const nv_bfloat162 * b = reinterpret_cast<const nv_bfloat162 *>(&xv);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float4 ya = y4[(int64_t) j * stride_y4 + 2 * c8 + 0];
            const float4 yb = y4[(int64_t) j * stride_y4 + 2 * c8 + 1];
            ggml_cuda_mad(sumf[j], b[0].x, ya.x);
            ggml_cuda_mad(sumf[j], b[0].y, ya.y);
            ggml_cuda_mad(sumf[j], b[1].x, ya.z);
            ggml_cuda_mad(sumf[j], b[1].y, ya.w);
            ggml_cuda_mad(sumf[j], b[2].x, yb.x);
            ggml_cuda_mad(sumf[j], b[2].y, yb.y);
            ggml_cuda_mad(sumf[j], b[3].x, yb.z);
            ggml_cuda_mad(sumf[j], b[3].y, yb.w);
        }
    }

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sumf[j] = warp_reduce_sum<WARP_SIZE>(sumf[j]);
        if (lane == 0) {
            logits[j * n_experts + row] = sumf[j];
        }
    }

    __shared__ unsigned int s_last;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_rtf_done[slot], 1u);
        s_last = prev == gridDim.x - 1;
        if (s_last) {
            g_rtf_done[slot] = 0u;
        }
        __threadfence();
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();

    // Load ALL rows before storing ANY weights/ids (safe if ids/weights alias logits)
    constexpr int EPT    = n_experts / WARP_SIZE; // 4 for n_experts=128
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
            topk_moe_row_fast128<has_bias>(wt[p], weights + r * n_expert_used, ids + r * n_experts,
                bias, n_expert_used, clamp_val, scale_val, config);
        }
    }
#endif
}

template <int n_experts, int ncols, int NW>
static void rtf_launch_bias(const dim3 grid, const dim3 block, cudaStream_t stream,
        const nv_bfloat16 * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int ncols8, int64_t stride_row8, int64_t stride_y4,
        int n_expert_used, float clamp_val, float scale_val, topk_moe_config config, int slot) {
    if (bias) {
        k_routert_fast<n_experts, true, ncols, NW><<<grid, block, 0, stream>>>(
            w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4,
            n_expert_used, clamp_val, scale_val, config, slot);
    } else {
        k_routert_fast<n_experts, false, ncols, NW><<<grid, block, 0, stream>>>(
            w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4,
            n_expert_used, clamp_val, scale_val, config, slot);
    }
}

template <int n_experts, int NW>
static void rtf_launch_rows(const int n_rows, cudaStream_t stream,
        const nv_bfloat16 * w, const float * y, float * logits, float * weights, int32_t * ids,
        const float * bias, int ncols8, int64_t stride_row8, int64_t stride_y4,
        int n_expert_used, float clamp_val, float scale_val, topk_moe_config config, int slot) {
    const dim3 grid(n_experts / NW, 1, 1);
    const dim3 block(WARP_SIZE, NW, 1);
    switch (n_rows) {
        case 2: rtf_launch_bias<n_experts, 2, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        case 3: rtf_launch_bias<n_experts, 3, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        case 4: rtf_launch_bias<n_experts, 4, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        case 5: rtf_launch_bias<n_experts, 5, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        case 6: rtf_launch_bias<n_experts, 6, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        case 7: rtf_launch_bias<n_experts, 7, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        case 8: rtf_launch_bias<n_experts, 8, NW>(grid, block, stream, w, y, logits, weights, ids, bias, ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot); break;
        default: break;
    }
}

} // namespace

bool ggml_cuda_routert_fast_try(ggml_backend_cuda_context &     ctx,
                                const ggml_tensor *             w,
                                const ggml_tensor *             y,
                                ggml_tensor *                   logits,
                                ggml_tensor *                   weights,
                                ggml_tensor *                   ids,
                                const ggml_tensor *             clamp,
                                const ggml_tensor *             scale,
                                const ggml_tensor *             bias,
                                const ggml_cuda_topk_moe_args & args,
                                int                             slot) {
    const int mode = rtf_mode();
    if (mode == 0 || slot < 0 || slot >= RTF_MAX_SLOTS) {
        return false;
    }
    const int n_experts     = (int) logits->ne[0];
    const int n_rows        = (int) logits->ne[1];
    const int n_expert_used = (int) weights->ne[1];
    if (n_experts != 128 || n_rows < 2 || n_rows > 8 || n_expert_used > WARP_SIZE || args.n_groups > 0) {
        return false;
    }
    if ((w->ne[0] % 8) != 0 || ((uintptr_t) w->data & 15) != 0 || (w->nb[1] & 15) != 0 ||
            ((uintptr_t) y->data & 15) != 0 || (y->nb[1] & 15) != 0) {
        return false;
    }
    const bool norm_eps = clamp != nullptr && clamp->op == GGML_OP_SCALE;
    float clamp_val = -INFINITY;
    if (clamp) {
        clamp_val = ggml_get_op_params_f32(clamp, norm_eps ? 1 : 0);
    }
    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = clamp != nullptr;
    config.norm_eps          = norm_eps;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;

    const int ncols8          = (int) (w->ne[0] / 8);
    const int64_t stride_row8 = (int64_t) (w->nb[1] / 16);
    const int64_t stride_y4   = (int64_t) (y->nb[1] / 16);
    const float scale_val     = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    if (routert_fast_exact::enabled()) {
        rtf_topk_dispatch fn{};
        const int ncols2 = (int) (w->ne[0] / 2);
        const int64_t stride_row = (int64_t) (w->nb[1] / ggml_type_size(w->type));
        const int64_t stride_col_y2 = (int64_t) (y->nb[1] / sizeof(float) / 2);
        if (mode == 2) {
            routert_fast_exact::launch_rows<128, 4>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
                (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
                bias ? (const float *) bias->data : nullptr,
                ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn);
        } else if (mode == 3) {
            routert_fast_exact::launch_rows<128, 2>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
                (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
                bias ? (const float *) bias->data : nullptr,
                ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn);
        } else if (mode == 4) {
            routert_fast_exact::launch_rows<128, 16>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
                (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
                bias ? (const float *) bias->data : nullptr,
                ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn);
        } else {
            routert_fast_exact::launch_rows<128, 8>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
                (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
                bias ? (const float *) bias->data : nullptr,
                ncols2, stride_row, stride_col_y2, n_expert_used, clamp_val, scale_val, config, slot, fn);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_CUDA_ROUTERT_FAST: k_routert_fast first launch T=%d n_experts=%d k=%d\n",
            n_rows, n_experts, n_expert_used);
    }

    if (mode == 2) {
        rtf_launch_rows<128, 4>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
            (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
            bias ? (const float *) bias->data : nullptr,
            ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot);
    } else if (mode == 3) {
        rtf_launch_rows<128, 2>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
            (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
            bias ? (const float *) bias->data : nullptr,
            ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot);
    } else if (mode == 4) {
        rtf_launch_rows<128, 16>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
            (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
            bias ? (const float *) bias->data : nullptr,
            ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot);
    } else {
        // Default mode=1: NW=8 (16 CTAs x 8 warps = 1 warp/expert, 16 atomics, 1-pass parallel topk for T<=8)
        rtf_launch_rows<128, 8>(n_rows, ctx.stream(), (const nv_bfloat16 *) w->data, (const float *) y->data,
            (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
            bias ? (const float *) bias->data : nullptr,
            ncols8, stride_row8, stride_y4, n_expert_used, clamp_val, scale_val, config, slot);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
