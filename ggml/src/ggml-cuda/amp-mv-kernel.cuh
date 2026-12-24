#pragma once
// Kernel of amp-mv.cu (also built by the lane's microbench).
#include "amp-mv-types.cuh"
#include "unary.cuh"

#include <type_traits>

struct amp_mv_member {
    const char *  x;         // weights
    const char *  gate;      // GLU gate weights of the same type and shape, or nullptr
    const float * bias;      // or nullptr
    const float * gate_bias; // or nullptr
    float *       dst;
    uint32_t      nrows;
    uint32_t      blk_end;   // first block of the next member
};

struct amp_mv_args {
    amp_mv_member m[GGML_CUDA_AMP_MV_MAX];
    int           n;
    size_t        gate_row_bytes;
};

// The matrix of a group that owns this block, and its first block
static __device__ __forceinline__ int amp_mv_find(const amp_mv_args & a, uint32_t & b0) {
    int im = 0;
    b0 = 0;
    while (im < a.n - 1 && blockIdx.x >= a.m[im].blk_end) {
        b0 = a.m[im].blk_end;
        ++im;
    }
    return im;
}

// ---- kernel: one row per block (and its GLU gate row), P warps take the steps of K in turn, their sums meet in shared memory
// glu: 0 none, 1 SWIGLU, 2 any (glu_op). grouped: several members; one member reads its fields as fixed constants, an indexed
// constant load costs each block a round trip (7B q4_K gate + up 99 vs 91 us, RTX 3090, 300 W).
// G: weight type of the GLU gate, with the activation layout of C
template <typename C, int P, int glu, bool grouped, typename G = C>
__launch_bounds__(32*P, 1)
static __global__ void amp_mv_kernel(const amp_mv_args a, const char * __restrict__ act, const int K, const size_t row_bytes,
                                     const ggml_glu_op glu_op, const float glu_limit) {
    uint32_t b0 = 0;
    int      im = 0;
    if constexpr (grouped) {
        im = amp_mv_find(a, b0);
    }
    const int row  = blockIdx.x - b0;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    float b_up = 0.0f;
    float b_gt = 0.0f;
    if (warp == 0 && lane == 0) {
        // requested here so that the epilogue does not wait for them
        if (a.m[im].bias)             { b_up = a.m[im].bias[row]; }
        if (glu != 0 && a.m[im].gate_bias) { b_gt = a.m[im].gate_bias[row]; }
    }

    const typename C::lane L = C::mk_lane(lane);
    const int nb = K / C::qk;
    const char * x = a.m[im].x + (size_t) row*row_bytes;
    [[maybe_unused]] const char * g = glu != 0 ? a.m[im].gate + (size_t) row*a.gate_row_bytes : nullptr;
    [[maybe_unused]] const typename G::lane LG = G::mk_lane(lane);

    float s = 0.0f;
    [[maybe_unused]] float sg = 0.0f;
    for (int k = C::step*warp + C::blk(lane); k < nb; k += C::step*P) {
        const typename C::act y = C::load_act(act, K, k, L);
        const char * xk = x + (size_t) k*C::bs;
        typename C::hot w;
        C::load(w, xk, L);
        if constexpr (glu != 0) {
            const char * gk = g + (size_t) k*G::bs;
            typename G::hot v;
            G::load(v, gk, LG);
            if constexpr (std::is_same_v<C, G>) {
                sg += G::dot(v, y, LG, gk);
            } else {
                const typename G::act z = G::load_act(act, K, k, LG);
                sg += G::dot(v, z, LG, gk);
            }
        }
        s += C::dot(w, y, L, xk);
    }

    __shared__ float part[P - 1][glu != 0 ? 2 : 1][32];
    if (warp > 0) {
        part[warp - 1][0][lane] = s;
        if constexpr (glu != 0) {
            part[warp - 1][1][lane] = sg;
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int l = 0; l < P - 1; ++l) {
        s += part[l][0][lane];
        if constexpr (glu != 0) {
            sg += part[l][1][lane];
        }
    }
    s = warp_reduce_sum<32>(s);
    if constexpr (glu != 0) {
        sg = warp_reduce_sum<32>(sg);
    }
    if (lane != 0) {
        return;
    }
    float r = s + b_up;
    if constexpr (glu != 0) {
        const float v = sg + b_gt;
        switch (glu == 1 ? GGML_GLU_OP_SWIGLU : glu_op) {
            case GGML_GLU_OP_SWIGLU:       r *= ggml_cuda_op_silu_single(v); break;
            case GGML_GLU_OP_GEGLU:        r *= ggml_cuda_op_gelu_single(v); break;
            case GGML_GLU_OP_SWIGLU_OAI:   r  = ggml_cuda_op_swiglu_oai_single(v, r); break;
            case GGML_GLU_OP_SWIGLU_CLAMP: r  = ggml_cuda_op_swiglu_clamp_single(v, r, glu_limit); break;
            default:                       r *= v; break;
        }
    }
    a.m[im].dst[row] = r;
}

// amp-mv-mix.cu: SWIGLU, up and gate of two different K-quant types
void ggml_cuda_amp_mv_launch_mix(ggml_type up, ggml_type gate, const amp_mv_args & a, const char * act, int64_t K, size_t row_bytes, cudaStream_t stream);
