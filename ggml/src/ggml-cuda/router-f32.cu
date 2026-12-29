#include "router-f32.cuh"
#include "topk-moe-device.cuh"
#include "ggml-defaults.h"
#include "amp-router.cuh"

#include <climits>
#include <atomic>

#define ROUTER_F32_BLOCK     256
#define ROUTER_F32_MAX_ROWS  8

static int router_f32_max_rows(const int64_t n_expert) {
    return n_expert < 256 ? 4 : ROUTER_F32_MAX_ROWS;
}

// Grid = n_experts blocks of (32, 8) threads (linear id = mul_mat_vec_f's tid for its block of 256). Block `row` computes
// expert row `row` against every column as mul_mat_vec_f<float, float, ncols, 256> does (its float2 branch: thread tid
// adds col2 = tid, tid + 256, ... in that order, x then y halves; then warp, block and warp reductions per column).
// niter > 0: ncols2 <= niter*256, and every thread issues its niter weight loads before the first add (the adds keep
// their order; only the loads move up). all: ncols2 == niter*256, no thread runs short; without it the loads of the rows go
// ahead too, and the columns share their two barriers. The last block to finish selects: warp r takes row r.
template <int n_experts, bool has_bias, int ncols, int niter, bool all, bool redux>
static __global__ void __launch_bounds__(ROUTER_F32_BLOCK)
k_router_f32(const float * w_ptr, const float * y_ptr, float * logits, float * weights, int32_t * ids,
             const float * bias, const int ncols2, const int64_t stride_row, const int64_t stride_col_y2,
             const int n_expert_used, const float clamp_val, const float scale_val, const topk_moe_config config,
             unsigned int * done) {
    constexpr int block_size = ROUTER_F32_BLOCK;
    constexpr int warp_size  = WARP_SIZE;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
#else
    const int row = blockIdx.x;
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    const float * GGML_CUDA_RESTRICT w = w_ptr; const float * GGML_CUDA_RESTRICT y = y_ptr;
    ggml_cuda_pdl_sync();

    const float2 * x2 = (const float2 *) (w + row*stride_row);
    const float2 * y2 = (const float2 *) y;

    constexpr bool ahead = niter > 0 && !all;
    __shared__ float        buf_iw[ahead ? ncols : 1][warp_size];
    __shared__ unsigned int s_last;
    if (ahead ? tid < ncols*warp_size : tid < warp_size) {
        buf_iw[ahead ? threadIdx.y : 0][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float sumf[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sumf[j] = 0.0f;
    }
    if constexpr (ahead) {
        float2 tx[niter], ty[niter][ncols];
#pragma unroll
        for (int it = 0; it < niter; ++it) {
            const int  i  = tid + it*block_size;
            const bool ok = i < ncols2;
            tx[it] = ok ? x2[i] : make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                ty[it][j] = ok ? y2[j*stride_col_y2 + i] : make_float2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int it = 0; it < niter; ++it) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                ggml_cuda_mad(sumf[j], tx[it].x, ty[it][j].x);
                ggml_cuda_mad(sumf[j], tx[it].y, ty[it][j].y);
            }
        }
    } else if constexpr (niter > 0) {
        float2 tx[niter];
#pragma unroll
        for (int it = 0; it < niter; ++it) {
            tx[it] = x2[tid + it*block_size];
        }
#pragma unroll
        for (int it = 0; it < niter; ++it) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + tid + it*block_size];
                ggml_cuda_mad(sumf[j], tx[it].x, tmpy.x);
                ggml_cuda_mad(sumf[j], tx[it].y, tmpy.y);
            }
        }
    } else {
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    }
    if constexpr (ahead) { // warp j ends column j: the same values in the same lanes
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
            if (threadIdx.x == 0) {
                buf_iw[j][threadIdx.y] = sumf[j];
            }
        }
        __syncthreads();
        if (threadIdx.y < ncols) {
            const float t = warp_reduce_sum<warp_size>(buf_iw[threadIdx.y][threadIdx.x]);
            if (threadIdx.x == 0) {
                logits[threadIdx.y*n_experts + row] = t;
            }
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
            if (threadIdx.x == 0) {
                buf_iw[0][threadIdx.y] = sumf[j];
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[0][tid];
                sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        if constexpr (!ahead) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                logits[j*n_experts + row] = sumf[j];
            }
        }
        __threadfence();
        // The last ticket wraps to zero for the next launch on this stream.
        s_last = atomicInc(done, gridDim.x - 1) == gridDim.x - 1;
        if (s_last) {
            __threadfence();
        }
    }
    __syncthreads();
    if (!s_last) {
        return;
    }

    // topk_moe_cuda's load of a row (through L2: other blocks wrote the logits); warp r < ncols takes row r
    const int r = threadIdx.y;
    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? n_experts / WARP_SIZE : 1;
    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }
    if (r < ncols) {
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            wt[i / WARP_SIZE] = __ldcg(logits + r*n_experts + i + threadIdx.x);
        }
    }
    // ids / weights may alias any row's logits: every row is loaded before any row stores (as topk_moe_cuda's block)
    __syncthreads();
    if (r >= ncols) {
        return;
    }
    topk_moe_row<n_experts, has_bias, redux>(wt, weights + r*n_expert_used, ids + r*n_experts, bias, n_expert_used,
        clamp_val, scale_val, config);
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

bool ggml_cuda_router_f32_supported(const ggml_tensor * w, const ggml_tensor * y, const int64_t n_expert_used,
                                    const int64_t n_rows, const int warp_size) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(w, y, n_expert_used, n_rows, warp_size);
    return false;
#else
    const int64_t ncols    = w->ne[0];
    const int64_t n_expert = w->ne[1];
    if (warp_size != WARP_SIZE || w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32) {
        return false;
    }
    if (n_expert != 64 && n_expert != 128 && n_expert != 256 && n_expert != 512) {
        return false;
    }
    if (n_rows < 1 || n_rows > router_f32_max_rows(n_expert) || n_expert_used < 1 || n_expert_used > WARP_SIZE) {
        return false;
    }
    if (ncols <= 0 || ncols % 2 != 0 || ncols > INT_MAX / n_rows || y->ne[0] != ncols || y->nb[1] % sizeof(float2) != 0) {
        return false;
    }
    // launch_mul_mat_vec_f_cuda keeps the first block size with the fewest iterations.
    // The iteration count decreases monotonically, so 256 must strictly beat 224.
    const int64_t step = 2*ROUTER_F32_BLOCK;
    const int64_t prev = 2*(ROUTER_F32_BLOCK - warp_size);
    return (ncols + step - 1)/step < (ncols + prev - 1)/prev;
#endif
}

struct router_f32_args {
    const float * w; const float * y; float * logits; float * weights; int32_t * ids; const float * bias;
    int ncols2; int64_t stride_row; int64_t stride_col_y2; int n_expert_used; float clamp_val; float scale_val;
    topk_moe_config config; unsigned int * done;
};

template <int n_experts, int ncols, int niter, bool all, bool redux>
static void router_f32_launch(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a) {
    if (a.bias) {
        ggml_cuda_kernel_launch(k_router_f32<n_experts, true, ncols, niter, all, redux>, lp, a.w, a.y, a.logits, a.weights,
            a.ids, a.bias, a.ncols2, a.stride_row, a.stride_col_y2, a.n_expert_used, a.clamp_val, a.scale_val, a.config,
            a.done);
    } else {
        ggml_cuda_kernel_launch(k_router_f32<n_experts, false, ncols, niter, all, redux>, lp, a.w, a.y, a.logits, a.weights,
            a.ids, a.bias, a.ncols2, a.stride_row, a.stride_col_y2, a.n_expert_used, a.clamp_val, a.scale_val, a.config,
            a.done);
    }
}

// GGML_CUDA_ROUTER_AHEAD (0 = off): weights and rows of up to 3,072 values are asked for before the first of them is needed, same bits
static bool router_f32_ahead() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ROUTER_AHEAD");
        const bool r = e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
        if (r) {
            GGML_LOG_WARN("[ROUTER_AHEAD] the router asks for a whole row of weights before it adds; GGML_CUDA_ROUTER_AHEAD=0 turns it off\n");
        }
        return r;
    }();
    return on;
}

// niter 6 = K 3072, 0 = the general loop
template <int n_experts, int ncols, bool redux>
static void router_f32_launch_k(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a) {
    if (a.ncols2 > 2*ROUTER_F32_BLOCK && a.ncols2 <= 6*ROUTER_F32_BLOCK && router_f32_ahead()) {
        if (a.ncols2 <= 4*ROUTER_F32_BLOCK) {
            router_f32_launch<n_experts, ncols, 4, false, redux>(lp, a);
        } else {
            router_f32_launch<n_experts, ncols, 6, false, redux>(lp, a);
        }
        return;
    }
    if constexpr (n_experts >= 256) {
        if (a.ncols2 == 6*ROUTER_F32_BLOCK) {
            router_f32_launch<n_experts, ncols, 6, true, redux>(lp, a);
            return;
        }
    }
    router_f32_launch<n_experts, ncols, 0, false, redux>(lp, a);
}

template <int n_experts, bool redux>
static void router_f32_launch_rows(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a, const int n_rows) {
    switch (n_rows) {
        case 1: router_f32_launch_k<n_experts, 1, redux>(lp, a); break;
        case 2: router_f32_launch_k<n_experts, 2, redux>(lp, a); break;
        case 3: router_f32_launch_k<n_experts, 3, redux>(lp, a); break;
        case 4: router_f32_launch_k<n_experts, 4, redux>(lp, a); break;
        default: break;
    }
    if constexpr (n_experts >= 256) { // braces around the switch: nvcc on Windows loses one of an "else switch" it drops
        switch (n_rows) {
            case 5: router_f32_launch_k<n_experts, 5, redux>(lp, a); break;
            case 6: router_f32_launch_k<n_experts, 6, redux>(lp, a); break;
            case 7: router_f32_launch_k<n_experts, 7, redux>(lp, a); break;
            case 8: router_f32_launch_k<n_experts, 8, redux>(lp, a); break;
            default: break;
        }
    }
}

template <bool redux>
static void router_f32_launch_experts(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a,
                                      const int n_experts, const int n_rows) {
    switch (n_experts) {
        case  64: router_f32_launch_rows< 64, redux>(lp, a, n_rows); break;
        case 128: router_f32_launch_rows<128, redux>(lp, a, n_rows); break;
        case 256: router_f32_launch_rows<256, redux>(lp, a, n_rows); break;
        case 512: router_f32_launch_rows<512, redux>(lp, a, n_rows); break;
        default: GGML_ABORT("router_f32: unsupported n_expert %d", n_experts);
    }
}

static thread_local const ggml_cuda_amp_router_norm * t_router_norm = nullptr;
static thread_local bool t_router_norm_done = false;

void ggml_cuda_router_f32_set_norm(const ggml_cuda_amp_router_norm * norm) {
    t_router_norm      = norm;
    t_router_norm_done = false;
}

bool ggml_cuda_router_f32_norm_done() {
    const bool done = t_router_norm_done;
    ggml_cuda_router_f32_set_norm(nullptr);
    return done;
}

bool ggml_cuda_op_router_f32(ggml_backend_cuda_context &     ctx,
                             const ggml_tensor *             w,
                             const ggml_tensor *             y,
                             ggml_tensor *                   logits,
                             ggml_tensor *                   weights,
                             ggml_tensor *                   ids,
                             const ggml_tensor *             clamp,
                             const ggml_tensor *             scale,
                             const ggml_tensor *             bias,
                             const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(!args.delayed_softmax && args.n_groups == 0);

    const int n_experts = (int) logits->ne[0];
    const int n_rows    = (int) logits->ne[1];
    if (ctx.curr_stream_no != 0 || n_rows < 1 || n_rows > router_f32_max_rows(n_experts) ||
            (n_experts != 64 && n_experts != 128 && n_experts != 256 && n_experts != 512)) {
        return false;
    }
    if (!ctx.router_f32_done || ctx.device != ggml_cuda_get_device()) {
        return false;
    }
    GGML_ASSERT(ggml_nrows(logits) == n_rows && y->ne[1] == n_rows && ggml_is_contiguous(y) && ggml_is_contiguous(logits));
    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    // ggml_cuda_op_topk_moe's arguments (topk-moe.cu)
    const bool norm_eps  = clamp != nullptr && clamp->op == GGML_OP_SCALE;
    float clamp_val = -INFINITY;
    if (clamp) {
        clamp_val = ggml_get_op_params_f32(clamp, norm_eps ? 1 : 0); // SCALE: its bias (eps)
    }
    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = clamp != nullptr;
    config.norm_eps          = norm_eps;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;

    router_f32_args a;
    a.w             = (const float *) w->data;
    a.y             = (const float *) y->data;
    a.logits        = (float *) logits->data;
    a.weights       = (float *) weights->data;
    a.ids           = (int32_t *) ids->data;
    a.bias          = bias ? (const float *) bias->data : nullptr;
    a.ncols2        = (int) (w->ne[0] / 2);
    a.stride_row    = w->nb[1] / ggml_type_size(w->type);
    a.stride_col_y2 = (int64_t) (y->nb[1] / sizeof(float) / 2);
    a.n_expert_used = (int) weights->ne[1];
    a.clamp_val     = clamp_val;
    a.scale_val     = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    a.config        = config;
    a.done          = ctx.router_f32_done;

    const bool redux = ggml_cuda_topk_redux_on(ctx.device);
    const ggml_cuda_kernel_launch_params lp(dim3(n_experts, 1, 1), dim3(WARP_SIZE, ROUTER_F32_BLOCK/WARP_SIZE, 1), 0,
                                            ctx.stream());
    if (t_router_norm) {
        if (!redux || bias || !ggml_cuda_amp_router_fits(w->ne[0], n_experts, n_rows) || t_router_norm->n != n_rows || t_router_norm->K != w->ne[0] ||
                a.stride_row != w->ne[0] || (uintptr_t) a.w % sizeof(float4) != 0) {
            return false;
        }
        ggml_cuda_amp_router(*t_router_norm, { a.w, a.logits, a.weights, a.ids, a.n_expert_used, a.clamp_val, a.scale_val, &a.config, a.done, nullptr }, n_experts, ctx.stream());
        t_router_norm_done = true;
        ++ctx.fusion_stats.router_f32;
        ++ctx.fusion_stats.topk_redux;
        static std::atomic_flag logged_norm = ATOMIC_FLAG_INIT;
        if (!logged_norm.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_WARN("[AMP_ME] norm, router and top-k in one launch (first: %s, %d experts, K %lld, top-%d, %d row(s)); GGML_CUDA_AMP_ROUTER=0 keeps the norm apart\n",
                          w->name, n_experts, (long long) w->ne[0], a.n_expert_used, n_rows);
        }
        return true;
    }
    static std::atomic_flag logged_exact = ATOMIC_FLAG_INIT;
    if (n_rows > 3 && ggml_cuda_router_f32_exact(n_experts, n_rows, ggml_cuda_info().devices[ctx.device].nsm) && !logged_exact.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[ROUTER_EXACT] F32 router of %d rows without the 11-bit tile kernel (first: %s, %d experts, K %lld); GGML_CUDA_ROUTER_EXACT=0 turns it off\n",
                      n_rows, w->name, n_experts, (long long) w->ne[0]);
    }
    ++ctx.fusion_stats.router_f32;
    if (redux) {
        ++ctx.fusion_stats.topk_redux;
        router_f32_launch_experts<true>(lp, a, n_experts, n_rows);
    } else {
        router_f32_launch_experts<false>(lp, a, n_experts, n_rows);
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[ROUTERT_V2] F32 router and top-k in one launch (first: %s, %d experts, K %lld, top-%d, %d row(s)%s); GGML_CUDA_ROUTERT_V2=0 turns it off\n",
                      w->name, n_experts, (long long) w->ne[0], a.n_expert_used, n_rows, redux ? ", TOPK_REDUX" : "");
    }
    return true;
}
