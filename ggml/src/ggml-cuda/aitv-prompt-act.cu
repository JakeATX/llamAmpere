// The 8-bit activation of a prompt's mat-mul from the launch in front of it, for the trellis types with vector codes (aitv-prompt-act.cuh)

#include "aitv-prompt-act.cuh"
#include "ait5v.cuh"
#include "ait5v-glu.cuh"
#include "ait5v-igemm.cuh"
#include "aitv-igemm.cuh"
#include "unary.cuh"
#include "ggml-ait5v.h"
#include "ggml-backend-impl.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

int ggml_cuda_aitv_prompt_act_mode() {
    return 0;
}

bool ggml_cuda_aitv_glu_mm_try(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_aitv_norm_mm_try(ggml_backend_cuda_context &, ggml_tensor * const *, ggml_tensor * const *, int) {
    return false;
}

void ggml_cuda_aitv_glu_prep(ggml_glu_op, const float *, const float *, float, float, int64_t, int64_t, int8_t *, float *, float *, cudaStream_t) {
    GGML_ABORT("needs an NVIDIA card with SM 8.0 or later");
}

bool ggml_cuda_aitv_norm_prep(const float *, const float *, const float *, float *, const float *, float, float, int64_t, int64_t,
        int8_t *, float *, float *, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"

namespace aitv_prompt_act {

// 256 values in shared memory with 4 floats of padding after every 32: neither float4 stores of lane l at 4l nor float4 loads at 8l
// share a bank
constexpr int PAD_256 = 256 + 8*4;

static __device__ __forceinline__ int padded(const int i) {
    return i + ((i >> 5) << 2);
}

// k_ait5v_prep_q8 (ait5v.cu) from the point where lane l holds the values 8l..8l+7 of 256: transform, scale, rounding, sum
static __device__ __forceinline__ void act_store(
        float (&v)[8], const int lane, int8_t * GGML_CUDA_RESTRICT q, float * GGML_CUDA_RESTRICT d, float * GGML_CUDA_RESTRICT s) {
    const uint32_t sw = ait5v_kern::c_sign_bits[lane >> 2] >> ((lane & 3) << 3);
    constexpr float nrm = 0.0625f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= ((sw >> k) & 1u) ? -nrm : nrm;
    }
    // 256-point Hadamard transform: three stages in registers, five between lanes
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if ((k & h) == 0) {
                const float a = v[k], b = v[k + h];
                v[k]     = a + b;
                v[k + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d_x   = amax*(1.0f/127.0f);
    const float inv_s = amax > 0.0f ? 127.0f/amax : 0.0f;

    int      sum  = 0;
    uint32_t p[2] = { 0u, 0u };
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = max(-127, min(127, __float2int_rn(v[k]*inv_s)));
        sum += r;
        p[k >> 2] |= (uint32_t) (uint8_t) (int8_t) r << (8*(k & 3));
    }
    *reinterpret_cast<uint2 *>(q + (lane << 3)) = make_uint2(p[0], p[1]);
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane == 0) {
        *d = d_x;
        *s = (float) sum*d_x;
    }
}

static __device__ __forceinline__ void load8(const float * p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4 *>(p);
    const float4 b = *reinterpret_cast<const float4 *>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// ---- GLU ------------------------------------------------------------------------------------------------------------------------------

constexpr int GLU_WARPS = 4;

template <ggml_glu_op OP>
static __device__ __forceinline__ float glu(const float gate, const float up, const float alpha, const float limit) {
    if constexpr (OP == GGML_GLU_OP_SWIGLU) {
        return ggml_cuda_op_silu_single(gate) * up;
    } else if constexpr (OP == GGML_GLU_OP_GEGLU) {
        return ggml_cuda_op_gelu_single(gate) * up;
    } else if constexpr (OP == GGML_GLU_OP_SWIGLU_OAI) {
        return ggml_cuda_op_swiglu_oai_single(gate, up, alpha, limit);
    } else {
        return ggml_cuda_op_swiglu_clamp_single(gate, up, limit);
    }
}

// grid (blocks of 4 x 256 values, rows), a warp takes 256 values of a row. Lane l reads the values 4l..4l+3 and 128+4l..128+4l+3 of gate and
// up in whole cache lines
template <ggml_glu_op OP>
static __global__ void __launch_bounds__(32*GLU_WARPS) k_aitv_glu_prep(
        const float * __restrict__ G, const float * __restrict__ U, const float alpha, const float limit,
        int8_t * __restrict__ Xq, float * __restrict__ Xd, float * __restrict__ Xs, const int K) {
    __shared__ __align__(16) float sx[GLU_WARPS][PAD_256];

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_h256 = K >> 8;
    const int hb     = blockIdx.x*GLU_WARPS + warp;
    if (hb >= n_h256) {
        return;
    }
    const int64_t row = (int64_t) blockIdx.y*K + (hb << 8);
    const int64_t job = (int64_t) blockIdx.y*n_h256 + hb;

    float * s = sx[warp];
    const float4 * gp = reinterpret_cast<const float4 *>(G + row) + lane;
    const float4 * up = reinterpret_cast<const float4 *>(U + row) + lane;
    const float4 g0 = __ldg(gp), g1 = __ldg(gp + 32), u0 = __ldg(up), u1 = __ldg(up + 32);
    *reinterpret_cast<float4 *>(s + padded(4*lane)) = make_float4(
        glu<OP>(g0.x, u0.x, alpha, limit), glu<OP>(g0.y, u0.y, alpha, limit), glu<OP>(g0.z, u0.z, alpha, limit), glu<OP>(g0.w, u0.w, alpha, limit));
    *reinterpret_cast<float4 *>(s + padded(128 + 4*lane)) = make_float4(
        glu<OP>(g1.x, u1.x, alpha, limit), glu<OP>(g1.y, u1.y, alpha, limit), glu<OP>(g1.z, u1.z, alpha, limit), glu<OP>(g1.w, u1.w, alpha, limit));
    __syncwarp();

    float v[8];
    load8(s + padded(8*lane), v);
    act_store(v, lane, Xq + row, Xd + job, Xs + job);
}

template <ggml_glu_op OP>
static void glu_launch(const float * g, const float * u, const float alpha, const float limit, const int64_t N, const int64_t K,
        int8_t * Xq, float * Xd, float * Xs, cudaStream_t stream) {
    const int64_t n_h256 = K >> 8;
    constexpr int64_t MAX_Y = 65535;
    for (int64_t t = 0; t < N; t += MAX_Y) {
        const dim3 grid((unsigned) ((n_h256 + GLU_WARPS - 1)/GLU_WARPS), (unsigned) std::min(N - t, MAX_Y));
        k_aitv_glu_prep<OP><<<grid, 32*GLU_WARPS, 0, stream>>>(g + t*K, u + t*K, alpha, limit, Xq + t*K, Xd + t*n_h256, Xs + t*n_h256, (int) K);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---- norm, residual, norm --------------------------------------------------------------------------------------------------------------

constexpr int NORM_THREADS = 1024;
constexpr int NORM_SUMS    = 32; // floats in front of the row in shared memory

static constexpr size_t norm_smem(const int64_t K) {
    return (NORM_SUMS + (size_t) K/256*PAD_256)*sizeof(float);
}

// Arithmetic and order of g15_sandwich_reg_f32 (g15-fuse.cu, with the notice there): a block takes a row, a thread the values
// tid + 1024k. The normed row then passes through shared memory to warps that hold 256 neighbouring values each.
template <int NPT>
static __global__ void __launch_bounds__(NORM_THREADS, 1) k_aitv_norm_prep(
        const float * x, const float * post, const float * res, float * sum, const float * gamma,
        int8_t * __restrict__ Xq, float * __restrict__ Xd, float * __restrict__ Xs, const int K, const float eps1, const float eps2) {
    extern __shared__ __align__(16) float smem[];
    float * s_sum = smem;
    float * s_row = smem + NORM_SUMS;

    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;
    x += row*K; res += row*K; sum += row*K;

    float xr[NPT], pr[NPT], rr[NPT];
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*NORM_THREADS;
        xr[k] = col < K ? x[col]    : 0.0f;
        rr[k] = col < K ? res[col]  : 0.0f;
        pr[k] = col < K ? post[col] : 0.0f;
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        if (tid + k*NORM_THREADS < K) {
            acc = __fmaf_rn(xr[k], xr[k], acc);
        }
    }
    acc = block_reduce<block_reduce_method::SUM, NORM_THREADS>(acc, s_sum);
    const float inv_n  = 1.0f/(float) K;
    const float scale1 = rsqrtf(__fmaf_rn(acc, inv_n, eps1));
    __syncthreads(); // s_sum is used again

    acc = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*NORM_THREADS;
        if (col < K) {
            const float r = __fmaf_rn(scale1*xr[k], pr[k], rr[k]);
            sum[col] = r;
            xr[k]    = r;
            acc      = __fmaf_rn(r, r, acc);
        }
    }
    acc = block_reduce<block_reduce_method::SUM, NORM_THREADS>(acc, s_sum);
    const float scale2 = rsqrtf(__fmaf_rn(acc, inv_n, eps2));

#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int col = tid + k*NORM_THREADS;
        if (col < K) {
            s_row[padded(col)] = scale2*xr[k]*gamma[col];
        }
    }
    __syncthreads();

    const int hb = tid >> 5;
    if (hb < K >> 8) {
        const int lane = tid & 31;
        float v[8];
        load8(s_row + hb*PAD_256 + padded(8*lane), v);
        act_store(v, lane, Xq + row*K + (hb << 8), Xd + row*(K >> 8) + hb, Xs + row*(K >> 8) + hb);
    }
}

template <int NPT>
static void norm_launch(const float * x, const float * post, const float * res, float * sum, const float * gamma, const float eps1, const float eps2,
        const int64_t N, const int64_t K, int8_t * Xq, float * Xd, float * Xs, cudaStream_t stream) {
    k_aitv_norm_prep<NPT><<<(unsigned) N, NORM_THREADS, norm_smem(K), stream>>>(x, post, res, sum, gamma, Xq, Xd, Xs, (int) K, eps1, eps2);
    CUDA_CHECK(cudaGetLastError());
}

// ---- host side ------------------------------------------------------------------------------------------------------------------------

struct act_buf {
    ggml_cuda_pool_alloc<uint8_t> mem;
    int8_t * xq;
    float  * xd;
    float  * xs;

    act_buf(ggml_backend_cuda_context & ctx, const int64_t N, const int64_t K) : mem(ctx.pool()) {
        const size_t xq_b = GGML_PAD((size_t) N*(size_t) K, 256);
        const size_t xd_b = GGML_PAD((size_t) N*(size_t) (K >> 8)*sizeof(float), 256);
        mem.alloc(xq_b + 2*xd_b);
        xq = reinterpret_cast<int8_t *>(mem.get());
        xd = reinterpret_cast<float *>(mem.get() + xq_b);
        xs = reinterpret_cast<float *>(mem.get() + xq_b + xd_b);
    }
};

static bool on_card(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
    return base->buffer != nullptr && base->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device);
}

static bool rows_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ((uintptr_t) t->data & 15) == 0 && on_card(ctx, t);
}

// The most rows for which the separate mat-mul runs the kernels for few rows, whose sums are not those of the prompt kernels
static int64_t few_rows(const ggml_type type) {
    return type == GGML_TYPE_AIT5V_U2_512 && ggml_cuda_ait5v_ef_enabled() ? std::max<int64_t>(16, ggml_cuda_ait5v_small_max_n()) : 16;
}

// The default covers the 5-bit type, whose speed is measured; GGML_CUDA_AITV_PROMPT_ACT set by hand covers both types
static bool type_on(const ggml_type type) {
    static const bool by_hand = [] {
        const char * e = getenv("GGML_CUDA_AITV_PROMPT_ACT");
        return e != nullptr && e[0] != '\0';
    }();
    return type == GGML_TYPE_AIT5V_U2_512 || (by_hand && ggml_is_aitv(type));
}

// mm = W * x for the rows x of a prompt
static bool mm_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * x) {
    const ggml_tensor * w = mm->src[0];
    return mm->op == GGML_OP_MUL_MAT && w != nullptr && mm->src[1] == x && type_on(w->type) && ggml_get_op_params_i32(mm, 1) == 0 &&
        ggml_cuda_ait5v_supported(mm, ggml_cuda_info().devices[ctx.device].cc) && x->ne[1] > few_rows(w->type) && x->ne[1] <= (1 << 24) && x->ne[2] == 1 && x->ne[3] == 1 &&
        w->ne[0] == x->ne[0] && mm->ne[0] == w->ne[1] && mm->ne[1] == x->ne[1] && ggml_is_contiguous(mm) && on_card(ctx, w) && on_card(ctx, mm);
}

static void product(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const act_buf & x) {
    const ggml_tensor * w = mm->src[0];
    const int64_t K = w->ne[0], M = w->ne[1], N = mm->ne[1];
    const uint8_t * W = static_cast<const uint8_t *>(w->data);
    float         * Y = static_cast<float *>(mm->data);
    if (w->type == GGML_TYPE_AIT4V_U2_512) {
        if (!ggml_cuda_aitv_igemm_try(ctx, w->type, W, x.xq, x.xd, x.xs, Y, M, N, K, M, ctx.stream())) {
            ggml_cuda_ait4v_mul_mat_raw(W, x.xq, x.xd, x.xs, Y, M, N, K, M, 0, ctx.stream());
        }
    } else if (!ggml_cuda_ait5v_igemm_try(ctx, W, x.xq, x.xd, x.xs, Y, M, M, N, K, ctx.stream())) {
        ggml_cuda_ait5v_mul_mat_raw(W, x.xq, x.xd, x.xs, Y, M, N, K, M, 0, ctx.stream());
    }
}

static void log_once(std::atomic_flag & logged, const char * what, const ggml_tensor * mm) {
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AITV_PROMPT_ACT] %s of a prompt writes only the 8-bit activation of the mat-muls behind it (first: %s, %lld rows, K %lld); "
                "GGML_CUDA_AITV_PROMPT_ACT=0 turns it off\n", what, ggml_type_name(mm->src[0]->type), (long long) mm->ne[1], (long long) mm->src[0]->ne[0]);
    }
}

} // namespace aitv_prompt_act

int ggml_cuda_aitv_prompt_act_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AITV_PROMPT_ACT");
        return e != nullptr && e[0] != '\0' ? atoi(e) : ggml_defaults_legacy() ? 0 : 3;
    }();
    return mode;
}

void ggml_cuda_aitv_glu_prep(
        const ggml_glu_op op, const float * g, const float * u, const float alpha, const float limit, const int64_t N, const int64_t K,
        int8_t * Xq, float * Xd, float * Xs, cudaStream_t stream) {
    using namespace aitv_prompt_act;
    GGML_ASSERT(K > 0 && K <= INT_MAX && K % 256 == 0);
    switch (op) {
        case GGML_GLU_OP_SWIGLU:       glu_launch<GGML_GLU_OP_SWIGLU      >(g, u, alpha, limit, N, K, Xq, Xd, Xs, stream); break;
        case GGML_GLU_OP_GEGLU:        glu_launch<GGML_GLU_OP_GEGLU       >(g, u, alpha, limit, N, K, Xq, Xd, Xs, stream); break;
        case GGML_GLU_OP_SWIGLU_OAI:   glu_launch<GGML_GLU_OP_SWIGLU_OAI  >(g, u, alpha, limit, N, K, Xq, Xd, Xs, stream); break;
        case GGML_GLU_OP_SWIGLU_CLAMP: glu_launch<GGML_GLU_OP_SWIGLU_CLAMP>(g, u, alpha, limit, N, K, Xq, Xd, Xs, stream); break;
        default: GGML_ABORT("no such GLU here");
    }
}

// The widths for which ggml_cuda_g15_sandwich runs the kernel whose bits these are
bool ggml_cuda_aitv_norm_prep(
        const float * x, const float * post, const float * res, float * sum, const float * gamma, const float eps1, const float eps2,
        const int64_t N, const int64_t K, int8_t * Xq, float * Xd, float * Xs, cudaStream_t stream) {
    using namespace aitv_prompt_act;
    if (K % 256 != 0) {
        return false;
    }
    switch ((K + NORM_THREADS - 1)/NORM_THREADS) {
        case 5: norm_launch<5>(x, post, res, sum, gamma, eps1, eps2, N, K, Xq, Xd, Xs, stream); return true;
        case 6: norm_launch<6>(x, post, res, sum, gamma, eps1, eps2, N, K, Xq, Xd, Xs, stream); return true;
        case 7: norm_launch<7>(x, post, res, sum, gamma, eps1, eps2, N, K, Xq, Xd, Xs, stream); return true;
        case 8: norm_launch<8>(x, post, res, sum, gamma, eps1, eps2, N, K, Xq, Xd, Xs, stream); return true;
        default: return false;
    }
}

bool ggml_cuda_aitv_glu_mm_try(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mm) {
    using namespace aitv_prompt_act;
    if ((ggml_cuda_aitv_prompt_act_mode() & 1) == 0 || glu->op != GGML_OP_GLU || ggml_get_op_params_i32(glu, 1) != 0 || !mm_ok(ctx, mm, glu)) {
        return false;
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    if (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU && op != GGML_GLU_OP_SWIGLU_OAI && op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    for (int j = 0; j < 2; ++j) {
        if (!rows_ok(ctx, glu->src[j]) || !ggml_are_same_shape(glu->src[j], glu)) {
            return false;
        }
    }
    const act_buf x(ctx, glu->ne[1], glu->ne[0]);
    ggml_cuda_aitv_glu_prep(op, static_cast<const float *>(glu->src[0]->data), static_cast<const float *>(glu->src[1]->data),
        ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3), glu->ne[1], glu->ne[0], x.xq, x.xd, x.xs, ctx.stream());
    product(ctx, mm, x);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    log_once(logged, "GLU", mm);
    return true;
}

bool ggml_cuda_aitv_norm_mm_try(ggml_backend_cuda_context & ctx, ggml_tensor * const * chain, ggml_tensor * const * mm, const int n) {
    using namespace aitv_prompt_act;
    const ggml_tensor * n0 = chain[0], * n1 = chain[1], * n3 = chain[3], * h = chain[4];
    ggml_tensor * n2 = chain[2];
    const int64_t K = h->ne[0], N = h->ne[1];
    if ((ggml_cuda_aitv_prompt_act_mode() & 2) == 0 || n < 1 || K <= 4096 || K > 8192 || K % 256 != 0) {
        return false;
    }
    for (int j = 0; j < n; ++j) {
        if (!mm_ok(ctx, mm[j], h)) {
            return false;
        }
    }
    const ggml_tensor * post  = n1->src[0] == n0 ? n1->src[1] : n1->src[0];
    const ggml_tensor * res   = n2->src[0] == n1 ? n2->src[1] : n2->src[0];
    const ggml_tensor * gamma = h->src[0] == n3 ? h->src[1] : h->src[0];
    for (const ggml_tensor * t : { (const ggml_tensor *) n0->src[0], post, res, (const ggml_tensor *) n2, gamma }) {
        if (!rows_ok(ctx, t)) {
            return false;
        }
    }
    float eps1, eps2;
    memcpy(&eps1, n0->op_params, sizeof(float));
    memcpy(&eps2, n3->op_params, sizeof(float));
    const act_buf x(ctx, N, K);
    if (!ggml_cuda_aitv_norm_prep(static_cast<const float *>(n0->src[0]->data), static_cast<const float *>(post->data), static_cast<const float *>(res->data),
            static_cast<float *>(n2->data), static_cast<const float *>(gamma->data), eps1, eps2, N, K, x.xq, x.xd, x.xs, ctx.stream())) {
        return false;
    }
    for (int j = 0; j < n; ++j) {
        product(ctx, mm[j], x);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    log_once(logged, "norm", mm[0]);
    return true;
}

#endif // NVIDIA CUDA
