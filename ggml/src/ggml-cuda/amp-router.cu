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
        }
    }
}

template <int n_experts, int ncols, int VPT>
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
    topk_moe_row<n_experts, false, true>(wt, a.r.weights + warp*a.r.n_expert_used, a.r.ids + warp*n_experts, nullptr, a.r.n_expert_used, a.r.clamp_val,
        a.r.scale_val, a.config);
}

bool ggml_cuda_amp_router_fits(const int64_t K, const int64_t n_experts, const int64_t n) {
    return K % 32 == 0 && K >= 256 && K <= 16*AMP_ROUTER_BLOCK && (n_experts == 32 || n_experts == 64 || n_experts == 128 || n_experts == 256) && n >= 1 && n <= 4;
}

template <int n_experts, int ncols>
static void amp_router_launch(const amp_router_kargs & a, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3(ncols + n_experts, 1, 1), dim3(32, AMP_ROUTER_BLOCK/32, 1), 0, stream);
    if (a.h.K <= 8*AMP_ROUTER_BLOCK) {
        ggml_cuda_kernel_launch(amp_router_kernel<n_experts, ncols, 2>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_router_kernel<n_experts, ncols, 4>, lp, a);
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
