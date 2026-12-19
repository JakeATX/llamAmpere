#include "router-f32.cuh"
#include "topk-moe-device.cuh"

#include <climits>
#include <mutex>
#include <unordered_map>

#define ROUTER_F32_BLOCK     256
#define ROUTER_F32_MAX_ROWS  8
#define ROUTER_F32_MAX_SLOTS 64

// Zero at module load; the last block of every launch resets its slot, so a CUDA graph replays with no host work.
static __device__ unsigned int g_router_f32_done[ROUTER_F32_MAX_SLOTS];

// Grid = n_experts blocks of (32, 8) threads (linear id = mul_mat_vec_f's tid for its block of 256). Block `row` computes
// expert row `row` against every column as mul_mat_vec_f<float, float, ncols, 256> does (its float2 branch: thread tid
// adds col2 = tid, tid + 256, ... in that order, x then y halves; then warp, block and warp reductions per column).
// niter > 0: ncols2 == niter*256, so every thread issues its niter weight loads before the first add (the adds keep
// their order; only the loads move up). The last block to finish selects: warp r takes row r.
template <int n_experts, bool has_bias, int ncols, int niter, bool redux>
static __global__ void __launch_bounds__(ROUTER_F32_BLOCK)
k_router_f32(const float * w_ptr, const float * y_ptr, float * logits, float * weights, int32_t * ids,
             const float * bias, const int ncols2, const int64_t stride_row, const int64_t stride_col_y2,
             const int n_expert_used, const float clamp_val, const float scale_val, const topk_moe_config config,
             const int slot) {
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

    __shared__ float        buf_iw[warp_size];
    __shared__ unsigned int s_last;
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    float sumf[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sumf[j] = 0.0f;
    }
    if constexpr (niter > 0) {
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
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        if (threadIdx.x == 0) {
            buf_iw[threadIdx.y] = sumf[j];
        }
        __syncthreads();
        if (tid < warp_size) {
            sumf[j] = buf_iw[tid];
            sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            logits[j*n_experts + row] = sumf[j];
        }
        __threadfence();
        const unsigned int prev = atomicAdd(&g_router_f32_done[slot], 1u);
        s_last = prev == gridDim.x - 1;
        if (s_last) {
            g_router_f32_done[slot] = 0; // every block has counted: ready for the next launch
        }
        __threadfence();
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();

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

// mmvf.cu launch_mul_mat_vec_f_cuda: the block size it picks for ncols
static int64_t router_f32_mmvf_block_size(const int64_t ncols, const int warp_size, const int cc) {
    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    return block_size_best;
}

bool ggml_cuda_router_f32_supported(const ggml_tensor * w, const ggml_tensor * y, const int n_expert_used, const int n_rows,
                                    const int cc, const int warp_size) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(w, y, n_expert_used, n_rows, cc, warp_size);
    return false;
#else
    const int64_t ncols    = w->ne[0];
    const int64_t n_expert = w->ne[1];
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != WARP_SIZE || w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32) {
        return false;
    }
    if (n_expert != 256 && n_expert != 512) {
        return false;
    }
    if (n_rows < 1 || n_rows > ROUTER_F32_MAX_ROWS || n_expert_used < 1 || n_expert_used > WARP_SIZE) {
        return false;
    }
    if (ncols % 2 != 0 || ncols > INT_MAX || y->ne[0] != ncols) {
        return false;
    }
    return router_f32_mmvf_block_size(ncols, warp_size, cc) == ROUTER_F32_BLOCK;
#endif
}

static int router_f32_slot(const ggml_backend_cuda_context * ctx) {
    static std::mutex                            mtx;
    static std::unordered_map<const void *, int> slots;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(ctx);
    if (it != slots.end()) {
        return it->second;
    }
    if (slots.size() >= ROUTER_F32_MAX_SLOTS) {
        return -1;
    }
    const int slot = (int) slots.size();
    slots.emplace(ctx, slot);
    return slot;
}

struct router_f32_args {
    const float * w; const float * y; float * logits; float * weights; int32_t * ids; const float * bias;
    int ncols2; int64_t stride_row; int64_t stride_col_y2; int n_expert_used; float clamp_val; float scale_val;
    topk_moe_config config; int slot;
};

template <int n_experts, int ncols, int niter, bool redux>
static void router_f32_launch(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a) {
    if (a.bias) {
        ggml_cuda_kernel_launch(k_router_f32<n_experts, true, ncols, niter, redux>, lp, a.w, a.y, a.logits, a.weights,
            a.ids, a.bias, a.ncols2, a.stride_row, a.stride_col_y2, a.n_expert_used, a.clamp_val, a.scale_val, a.config,
            a.slot);
    } else {
        ggml_cuda_kernel_launch(k_router_f32<n_experts, false, ncols, niter, redux>, lp, a.w, a.y, a.logits, a.weights,
            a.ids, a.bias, a.ncols2, a.stride_row, a.stride_col_y2, a.n_expert_used, a.clamp_val, a.scale_val, a.config,
            a.slot);
    }
}

// niter 6 = K 3072 (Nano), 0 = the general loop
template <int n_experts, int ncols, bool redux>
static void router_f32_launch_k(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a) {
    if (a.ncols2 == 6*ROUTER_F32_BLOCK) {
        router_f32_launch<n_experts, ncols, 6, redux>(lp, a);
    } else {
        router_f32_launch<n_experts, ncols, 0, redux>(lp, a);
    }
}

template <int n_experts, bool redux>
static void router_f32_launch_rows(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a, const int n_rows) {
    switch (n_rows) {
        case 1: router_f32_launch_k<n_experts, 1, redux>(lp, a); break;
        case 2: router_f32_launch_k<n_experts, 2, redux>(lp, a); break;
        case 3: router_f32_launch_k<n_experts, 3, redux>(lp, a); break;
        case 4: router_f32_launch_k<n_experts, 4, redux>(lp, a); break;
        case 5: router_f32_launch_k<n_experts, 5, redux>(lp, a); break;
        case 6: router_f32_launch_k<n_experts, 6, redux>(lp, a); break;
        case 7: router_f32_launch_k<n_experts, 7, redux>(lp, a); break;
        case 8: router_f32_launch_k<n_experts, 8, redux>(lp, a); break;
        default: GGML_ABORT("router_f32: unsupported row count %d", n_rows);
    }
}

template <bool redux>
static void router_f32_launch_experts(const ggml_cuda_kernel_launch_params & lp, const router_f32_args & a,
                                      const int n_experts, const int n_rows) {
    switch (n_experts) {
        case 256: router_f32_launch_rows<256, redux>(lp, a, n_rows); break;
        case 512: router_f32_launch_rows<512, redux>(lp, a, n_rows); break;
        default: GGML_ABORT("router_f32: unsupported n_expert %d", n_experts);
    }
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
    if (ctx.curr_stream_no != 0 || n_rows < 1 || n_rows > ROUTER_F32_MAX_ROWS ||
            (n_experts != 256 && n_experts != 512)) {
        return false;
    }
    const int slot = router_f32_slot(&ctx);
    if (slot < 0) {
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
    a.slot          = slot;

    const int  cc    = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool redux = ggml_cuda_topk_redux_on() && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
    const ggml_cuda_kernel_launch_params lp(dim3(n_experts, 1, 1), dim3(WARP_SIZE, ROUTER_F32_BLOCK/WARP_SIZE, 1), 0,
                                            ctx.stream());
    if (redux) {
        router_f32_launch_experts<true>(lp, a, n_experts, n_rows);
    } else {
        router_f32_launch_experts<false>(lp, a, n_experts, n_rows);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_CUDA_ROUTERT_V2 engaged: F32 router %s, %d experts x K %lld, top-%d, %d row(s)%s\n", __func__,
                      w->name, n_experts, (long long) w->ne[0], a.n_expert_used, n_rows, redux ? ", TOPK_REDUX" : "");
    }
    return true;
}
