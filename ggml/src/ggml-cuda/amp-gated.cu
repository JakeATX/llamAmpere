// See amp-gated.cuh. A warp holds a head of 128 values, four per lane.
#include "amp-gated.cuh"
#include "amp-act-kernel.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>

struct amp_gated_args {
    const float * x;
    const float * gate;
    const float * gamma; // or nullptr
    float *       y;
    char *        act;
    size_t        act_stride;
    int64_t       x_nb1, x_nb2, g_nb1, g_nb2; // in values: from head to head, from row to row
    int64_t       n;     // heads of all rows
    int           H;
    float         eps;
    bool          silu;
    uint32_t      blocks; // the ones behind these prefetch
    ggml_cuda_amp_pf pf;
};

static constexpr int AMP_GATED_WARPS = 4;

// Sum of the squares of a head in the order of rms_norm_rows_f32 (norm.cu): there lane j of part w holds value 32*w + j, the lanes are added first, highest bit
// of j first, then the parts. Here lane l holds values 4*l .. 4*l + 3. Products by __fmul_rn: they must not melt into the sums
static __device__ __forceinline__ float amp_gated_squares(const float4 & v) {
    float s[4] = { __fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y), __fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w) };
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            s[e] += __shfl_xor_sync(0xffffffffu, s[e], m);
        }
    }
    float t = (s[0] + s[2]) + (s[1] + s[3]);
    t += __shfl_xor_sync(0xffffffffu, t, 16);
    t += __shfl_xor_sync(0xffffffffu, t, 8);
    return t;
}

// HEADS: heads per warp, one after the other
template <int fmt, int HEADS>
__launch_bounds__(32*AMP_GATED_WARPS)
static __global__ void amp_gated_kernel(const amp_gated_args a) {
    const int lane = threadIdx.x;
    if (blockIdx.x >= a.blocks) {
        amp_pf_line(a.pf, (blockIdx.x - a.blocks)*(32*AMP_GATED_WARPS) + threadIdx.y*32 + lane);
        return;
    }
    const float4  w     = a.gamma ? ((const float4 *) a.gamma)[lane] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const int64_t first = ((int64_t) blockIdx.x*AMP_GATED_WARPS + threadIdx.y)*HEADS;
    const int64_t last  = min(a.n, first + HEADS);
    for (int64_t r = first; r < last; ++r) {
        const int64_t tok = r/a.H;
        const int     h   = (int) (r - tok*a.H);
        float4       v = ((const float4 *) (a.x    + tok*a.x_nb2 + h*a.x_nb1))[lane];
        const float4 g = ((const float4 *) (a.gate + tok*a.g_nb2 + h*a.g_nb1))[lane];
        if (a.gamma) {
            const float s = rsqrtf(amp_gated_squares(v)/128 + a.eps);
            v = make_float4(s*v.x*w.x, s*v.y*w.y, s*v.z*w.z, s*v.w*w.w);
        }
        const auto open = [&](const float t) { return (a.silu ? t : 1.0f)/(1.0f + expf(-t)); };
        v = make_float4(v.x*open(g.x), v.y*open(g.y), v.z*open(g.z), v.w*open(g.w));
        ((float4 *) (a.y + r*128))[lane] = v;
        if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
            amp_act_store<fmt>(v, h*32 + lane, true, a.act + tok*a.act_stride, a.H*128);
        }
    }
}

bool ggml_cuda_amp_gated_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_GATED"); // off until measured
        return e && atoi(e) != 0;
    }();
    return on && ggml_cuda_amp_mv_on(device);
}

// F32 rows of 128 values, heads and rows evenly apart; [128, H, tokens, sequences] or, without a norm, [128*H, T]
static bool amp_gated_rows(const ggml_tensor * t, const ggml_cuda_amp_gated_run & run, int64_t & nb1, int64_t & nb2) {
    const size_t F = sizeof(float);
    if (t->type != GGML_TYPE_F32 || t->nb[0] != F || ggml_nelements(t) != 128*run.H*run.T) {
        return false;
    }
    if (t->ne[0] == 128 && t->ne[1] == run.H && t->ne[2]*t->ne[3] == run.T) {
        const size_t row = t->ne[2] == 1 ? t->nb[3] : t->nb[2];
        nb1 = (int64_t) (t->nb[1]/F);
        nb2 = (int64_t) (row/F);
        return (t->ne[2] == 1 || t->ne[3] == 1 || t->nb[3] == t->ne[2]*t->nb[2]) && ((uintptr_t) t->data | t->nb[1] | (run.T > 1 ? row : 0)) % 16 == 0;
    }
    if (t->ne[0] == 128*run.H && ggml_is_contiguous(t)) {
        nb1 = 128;
        nb2 = 128*run.H;
        return (uintptr_t) t->data % 16 == 0;
    }
    return false;
}

bool ggml_cuda_amp_gated_fits(const ggml_cuda_amp_gated_run & run) {
    int64_t a, b;
    if (run.H < 1 || run.T < 1 || run.H > INT_MAX/128 || run.H*run.T > (int64_t) INT_MAX || !amp_gated_rows(run.x, run, a, b) || !amp_gated_rows(run.gate, run, a, b) ||
            !amp_gated_rows(run.dst, run, a, b) || !ggml_is_contiguous(run.dst)) {
        return false;
    }
    const ggml_tensor * g = run.gamma;
    return g == nullptr || (g->type == GGML_TYPE_F32 && ggml_is_contiguous(g) && ggml_nelements(g) == 128 && (uintptr_t) g->data % 16 == 0 && run.eps >= 0.0f);
}

bool ggml_cuda_amp_gated_act_fits(const ggml_cuda_amp_gated_run & run, const ggml_cuda_amp_fmt fmt) {
    return fmt != GGML_CUDA_AMP_FMT_NONE && fmt != GGML_CUDA_AMP_FMT_F16 && ggml_cuda_amp_norm_fits(128, fmt) && run.T <= 8;
}

template <int fmt, int HEADS>
static void amp_gated_launch(amp_gated_args & a, cudaStream_t stream) {
    constexpr int NT = 32*AMP_GATED_WARPS;
    a.blocks = (uint32_t) ((a.n + AMP_GATED_WARPS*HEADS - 1)/(AMP_GATED_WARPS*HEADS));
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks + (a.pf.lines + NT - 1)/NT, 1, 1), dim3(32, AMP_GATED_WARPS, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_gated_kernel<fmt, HEADS>, lp, a);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_gated(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_gated_run & run, char * act, const ggml_cuda_amp_fmt fmt, const size_t act_stride,
                         const ggml_cuda_amp_pf & pf) {
    GGML_ASSERT(ggml_cuda_amp_gated_fits(run) && (act == nullptr || ggml_cuda_amp_gated_act_fits(run, fmt)));
    amp_gated_args a{};
    amp_gated_rows(run.x,    run, a.x_nb1, a.x_nb2);
    amp_gated_rows(run.gate, run, a.g_nb1, a.g_nb2);
    a.x          = (const float *) run.x->data;
    a.gate       = (const float *) run.gate->data;
    a.gamma      = run.gamma ? (const float *) run.gamma->data : nullptr;
    a.y          = (float *) run.dst->data;
    a.act        = act;
    a.act_stride = act_stride;
    a.n          = run.H*run.T;
    a.H          = (int) run.H;
    a.eps        = run.eps;
    a.silu       = run.silu;
    a.pf         = pf;
    const cudaStream_t stream = ctx.stream();
    switch (act ? fmt : GGML_CUDA_AMP_FMT_NONE) {
        case GGML_CUDA_AMP_FMT_NONE:
            if (run.T <= 8) {
                amp_gated_launch<GGML_CUDA_AMP_FMT_NONE, 1>(a, stream);
            } else {
                amp_gated_launch<GGML_CUDA_AMP_FMT_NONE, 8>(a, stream);
            }
            break;
        case GGML_CUDA_AMP_FMT_K64:    amp_gated_launch<GGML_CUDA_AMP_FMT_K64,    1>(a, stream); break;
        case GGML_CUDA_AMP_FMT_B34:    amp_gated_launch<GGML_CUDA_AMP_FMT_B34,    1>(a, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32:   amp_gated_launch<GGML_CUDA_AMP_FMT_IQ32,   1>(a, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_gated_launch<GGML_CUDA_AMP_FMT_N18_LH, 1>(a, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_gated_launch<GGML_CUDA_AMP_FMT_N18_IL, 1>(a, stream); break;
        case GGML_CUDA_AMP_FMT_K128:   amp_gated_launch<GGML_CUDA_AMP_FMT_K128,   1>(a, stream); break;
        case GGML_CUDA_AMP_FMT_B32:    amp_gated_launch<GGML_CUDA_AMP_FMT_B32,    1>(a, stream); break;
        default: GGML_ABORT("amp-gated: no layout");
    }
    static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[run.gamma != nullptr].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_GATED] %s%s of the gate%s in one launch (first: %s, %d heads of 128, %d rows); GGML_CUDA_AMP_GATED=0 turns it off\n", run.gamma ? "norm, weights and " : "",
                run.silu ? "silu" : "sigmoid", act ? " and the 8-bit rows of the output projection" : "", run.dst->name, (int) run.H, (int) run.T);
    }
}
