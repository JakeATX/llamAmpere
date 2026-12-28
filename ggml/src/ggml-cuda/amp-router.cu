// amp-router.cuh: one block per token norms h and writes n1 = gamma*h/rms and its quantized form, one block per expert adds up w*gamma*h and h*h itself, so no
// block waits for another one. The expert block that finishes last selects, as in router-f32.cu.
#include "amp-router.cuh"
#include "amp-act-kernel.cuh"
#include "topk-moe-device.cuh"

struct amp_router_kargs {
    ggml_cuda_amp_router_norm h;
    ggml_cuda_amp_router_args r;
    topk_moe_config           config;
    size_t                    act_stride;
};

static constexpr int AMP_ROUTER_BLOCK = 256; // 8 warps as threadIdx.y: topk_moe_row takes threadIdx.x for the lane

template <int VPT>
static __device__ __forceinline__ void amp_router_act(const amp_router_kargs & a, const int row, const int tid) {
    const int K = (int) a.h.K;
    float4 v[VPT];
    amp_act_norm<AMP_ROUTER_BLOCK, VPT>(tid, a.h.x + (size_t) row*K, a.h.gamma, a.h.eps, a.h.dst + (size_t) row*K, K, v);
    char * act = a.h.act + row*a.act_stride;
    const int fmt = a.h.fmt;
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        const int  i  = tid + r*AMP_ROUTER_BLOCK;
        const bool ok = i < K/4;
        switch (fmt) {
            case GGML_CUDA_AMP_FMT_K64:    amp_act_store<GGML_CUDA_AMP_FMT_K64   >(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_B34:    amp_act_store<GGML_CUDA_AMP_FMT_B34   >(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_IQ32:   amp_act_store<GGML_CUDA_AMP_FMT_IQ32  >(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_N18_LH: amp_act_store<GGML_CUDA_AMP_FMT_N18_LH>(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_N18_IL: amp_act_store<GGML_CUDA_AMP_FMT_N18_IL>(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_K128:   amp_act_store<GGML_CUDA_AMP_FMT_K128  >(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_B32:    amp_act_store<GGML_CUDA_AMP_FMT_B32   >(v[r], i, ok, act, K); break;
            case GGML_CUDA_AMP_FMT_F32:    amp_act_store<GGML_CUDA_AMP_FMT_F32   >(v[r], i, ok, act, K); break;
        }
    }
}

// topk_moe_row without gating functions, groups, bias and norm: the `used` largest of the row's logits (ties: the lower expert) and their softmax, by one warp.
// Every lane keeps its experts in descending order, so a round compares one value per lane, and all that is written goes out at the end
template <int n_experts>
static __device__ __forceinline__ void amp_router_select(const float (&logit)[n_experts/32], float * weights, int32_t * ids, const int used, const float scale) {
    constexpr int P = n_experts/32;
    constexpr uint32_t all = 0xffffffffu;
    const uint32_t lane = threadIdx.x;
    uint32_t key[P + 1], id[P + 1];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        key[i] = topk_redux_key(__isnanf(logit[i]) ? -FLT_MAX : logit[i]);
        id[i]  = lane + 32*i;
    }
    key[P] = 0; // below every key
    id[P]  = all;
    const auto order = [&](const int a, const int b) {
        const bool swap = key[b] > key[a] || (key[b] == key[a] && id[b] < id[a]);
        const uint32_t k0 = key[a], i0 = id[a];
        key[a] = swap ? key[b] : k0;
        id[a]  = swap ? id[b]  : i0;
        key[b] = swap ? k0 : key[b];
        id[b]  = swap ? i0 : id[b];
    };
    if constexpr (P == 2) {
        order(0, 1);
    } else if constexpr (P == 4) {
        order(0, 1); order(2, 3); order(0, 2); order(1, 3); order(1, 2);
    } else if constexpr (P == 8) {
        order(0, 1); order(2, 3); order(4, 5); order(6, 7); order(0, 2); order(1, 3); order(4, 6); order(5, 7); order(1, 2); order(5, 6);
        order(0, 4); order(1, 5); order(2, 6); order(3, 7); order(2, 4); order(3, 5); order(1, 2); order(3, 4); order(5, 6);
    } else {
        static_assert(P == 1);
    }
    uint32_t my_key = 0, my_id = 0;
    for (uint32_t k = 0; k < (uint32_t) used; ++k) {
        const uint32_t top = __reduce_max_sync(all, key[0]);
        const uint32_t win = __reduce_min_sync(all, key[0] == top ? id[0] : all);
        if (lane == k) {
            my_key = top;
            my_id  = win;
        }
        const bool pop = id[0] == win;
#pragma unroll
        for (int i = 0; i < P; ++i) {
            key[i] = pop ? key[i + 1] : key[i];
            id[i]  = pop ? id[i + 1]  : id[i];
        }
    }
    // softmax_warp_inplace over the selected ones
    const bool  mine = lane < (uint32_t) used;
    const float v    = __uint_as_float((my_key & 0x80000000u) ? my_key ^ 0x80000000u : ~my_key);
    const float m    = warp_reduce_max(mine ? v : -INFINITY);
    const float e    = mine ? expf(v - m) : 0.0f;
    const float inv  = 1.0f/warp_reduce_sum(e);
    if (mine) {
        ids[lane]     = (int32_t) my_id;
        weights[lane] = e*inv*scale;
    }
}

template <int n_experts, int ncols, int VPT, bool PLAIN>
static __global__ void __launch_bounds__(AMP_ROUTER_BLOCK) amp_router_kernel(const amp_router_kargs a) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = 32*warp + lane;
    if (blockIdx.x < ncols) {
        amp_router_act<VPT>(a, blockIdx.x, tid);
        return;
    }
    const int row = blockIdx.x - ncols;
    const int K   = (int) a.h.K;
    float4 w[VPT], g[VPT], h[VPT][ncols];
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        const int  i  = tid + r*AMP_ROUTER_BLOCK;
        const bool ok = i < K/4;
        w[r] = g[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ok) {
            w[r] = ((const float4 *) (a.r.w + (size_t) row*K))[i];
            g[r] = ((const float4 *) a.h.gamma)[i];
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            h[r][j] = ok ? ((const float4 *) (a.h.x + (size_t) j*K))[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __shared__ float2       part[8][ncols];
    __shared__ unsigned int s_last;
    float2 s[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        s[j] = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < VPT; ++r) {
            const float4 v = h[r][j];
            s[j].x += w[r].x*(g[r].x*v.x) + w[r].y*(g[r].y*v.y) + w[r].z*(g[r].z*v.z) + w[r].w*(g[r].w*v.w);
            s[j].y += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        s[j].x = warp_reduce_sum<32>(s[j].x);
        s[j].y = warp_reduce_sum<32>(s[j].y);
        if (lane == 0) {
            part[warp][j] = s[j];
        }
    }
    __syncthreads();
    if (tid < ncols) {
        float2 t = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            t.x += part[i][tid].x;
            t.y += part[i][tid].y;
        }
        a.r.logits[tid*n_experts + row] = t.x*rsqrtf(t.y/K + a.h.eps) + (a.r.logit_bias ? a.r.logit_bias[row] : 0.0f);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicInc(a.r.done, n_experts - 1) == n_experts - 1; // the last ticket wraps to zero for the next launch
        __threadfence();
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    constexpr int per_lane = n_experts / 32;
    float wt[per_lane];
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        wt[i] = warp < ncols ? __ldcg(a.r.logits + warp*n_experts + i*32 + lane) : -INFINITY;
    }
    // ids and weights may lie over any row's logits: every row is loaded before any row stores
    __syncthreads();
    if (warp >= ncols) {
        return;
    }
    if constexpr (PLAIN) {
        amp_router_select<n_experts>(wt, a.r.weights + warp*a.r.n_expert_used, a.r.ids + warp*n_experts, a.r.n_expert_used, a.r.scale_val);
    } else {
        topk_moe_row<n_experts, false, true>(wt, a.r.weights + warp*a.r.n_expert_used, a.r.ids + warp*n_experts, nullptr, a.r.n_expert_used, a.r.clamp_val,
            a.r.scale_val, a.config);
    }
}

bool ggml_cuda_amp_router_fits(const int64_t K, const int64_t n_experts, const int64_t n) {
    return K % 32 == 0 && K >= 256 && K <= 16*AMP_ROUTER_BLOCK && (n_experts == 32 || n_experts == 64 || n_experts == 128 || n_experts == 256) && n >= 1 && n <= 4;
}

template <int n_experts, int ncols>
static void amp_router_launch(const amp_router_kargs & a, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3(ncols + n_experts, 1, 1), dim3(32, AMP_ROUTER_BLOCK/32, 1), 0, stream);
    const bool short_row = a.h.K <= 8*AMP_ROUTER_BLOCK;
    const topk_moe_config & c = a.config;
    if (c.delayed_softmax && !c.with_norm && !c.norm_eps && c.n_groups <= 0 && a.r.n_expert_used <= 32) {
        short_row ? ggml_cuda_kernel_launch(amp_router_kernel<n_experts, ncols, 2, true>, lp, a) : ggml_cuda_kernel_launch(amp_router_kernel<n_experts, ncols, 4, true>, lp, a);
    } else {
        short_row ? ggml_cuda_kernel_launch(amp_router_kernel<n_experts, ncols, 2, false>, lp, a) : ggml_cuda_kernel_launch(amp_router_kernel<n_experts, ncols, 4, false>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int n_experts>
static void amp_router_launch_n(const amp_router_kargs & a, cudaStream_t stream) {
    switch (a.h.n) {
        case 1:  amp_router_launch<n_experts, 1>(a, stream); break;
        case 2:  amp_router_launch<n_experts, 2>(a, stream); break;
        case 3:  amp_router_launch<n_experts, 3>(a, stream); break;
        default: amp_router_launch<n_experts, 4>(a, stream); break;
    }
}

void ggml_cuda_amp_router(const ggml_cuda_amp_router_norm & h, const ggml_cuda_amp_router_args & r, const int n_experts, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_amp_router_fits(h.K, n_experts, h.n));
    topk_moe_config delayed = {};
    delayed.delayed_softmax = true;
    const amp_router_kargs a = { h, r, r.config ? *r.config : delayed, ggml_cuda_amp_act_bytes(h.fmt, h.K) };
    switch (n_experts) {
        case 32:  amp_router_launch_n< 32>(a, stream); break;
        case 64:  amp_router_launch_n< 64>(a, stream); break;
        case 128: amp_router_launch_n<128>(a, stream); break;
        default:  amp_router_launch_n<256>(a, stream); break;
    }
}
