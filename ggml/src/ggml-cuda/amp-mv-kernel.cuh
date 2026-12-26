#pragma once
// Kernel of amp-mv.cu (also built by the lane's microbench).
#include "amp-iq-types.cuh"
#include "unary.cuh"

#include <type_traits>

struct amp_mv_member {
    const char *  x;         // weights
    const char *  gate;      // GLU gate weights of the same type and shape, or nullptr
    const float * bias;      // or nullptr
    const float * gate_bias; // or nullptr; without a gate a second row to add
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

// up value r, gate value v
static __device__ __forceinline__ float amp_mv_glu(const ggml_glu_op glu_op, const float r, const float v, const float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return r*ggml_cuda_op_silu_single(v);
        case GGML_GLU_OP_GEGLU:        return r*ggml_cuda_op_gelu_single(v);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(v, r);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(v, r, glu_limit);
        default:                       return r*v;
    }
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
        if (a.m[im].gate_bias)        { b_gt = a.m[im].gate_bias[row]; }
        if (glu == 0)                 { b_up += b_gt; }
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
        r = amp_mv_glu(glu == 1 ? GGML_GLU_OP_SWIGLU : glu_op, r, sg + b_gt, glu_limit);
    }
    a.m[im].dst[row] = r;
}

// R rows per block (blk_end in units of R rows), each with its GLU gate row when glu != 0 (as in amp_mv_kernel): the rows share the
// activation loads and the block start, which counts for short rows and for the codebook types
template <typename C, int P, int R, int glu, bool grouped>
static __device__ __forceinline__ void amp_mv_rows(const amp_mv_args & a, const char * act, const int K, const size_t row_bytes,
                                                   const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int S = glu != 0 ? 2*R : R; // sums per block: rows, then gate rows
    uint32_t b0 = 0;
    int      im = 0;
    if constexpr (grouped) {
        im = amp_mv_find(a, b0);
    }
    const int row0  = R*(blockIdx.x - b0);
    const int nrows = (int) a.m[im].nrows;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;

    float b_up = 0.0f;
    float b_gt = 0.0f;
    if (warp == 0 && lane < R && row0 + lane < nrows) {
        if (a.m[im].bias)                  { b_up = a.m[im].bias[row0 + lane]; }
        if (a.m[im].gate_bias)             { b_gt = a.m[im].gate_bias[row0 + lane]; }
        if (glu == 0)                      { b_up += b_gt; }
    }

    const typename C::lane L = C::mk_lane(lane);
    const int nb = K / C::qk;
    const char * p[S];
#pragma unroll
    for (int r = 0; r < S; ++r) {
        const size_t row = min(row0 + r%R, nrows - 1);
        p[r] = r < R ? a.m[im].x + row*row_bytes : a.m[im].gate + row*a.gate_row_bytes;
    }
    float s[S] = {};
    for (int k = C::step*warp + C::blk(lane); k < nb; k += C::step*P) {
        const typename C::act y = C::load_act(act, K, k, L);
        typename C::hot w[S];
#pragma unroll
        for (int r = 0; r < S; ++r) {
            C::load(w[r], p[r] + (size_t) k*C::bs, L);
        }
#pragma unroll
        for (int r = 0; r < S; ++r) {
            s[r] += C::dot(w[r], y, L, p[r] + (size_t) k*C::bs);
        }
    }
    __shared__ float part[P - 1][S][32];
    if (warp > 0) {
#pragma unroll
        for (int r = 0; r < S; ++r) {
            part[warp - 1][r][lane] = s[r];
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int r = 0; r < S; ++r) {
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
            s[r] += part[l][r][lane];
        }
        s[r] = warp_reduce_sum<32>(s[r]);
    }
    if (lane >= R || row0 + lane >= nrows) {
        return;
    }
    float u = s[0];
    float v = s[S - R];
#pragma unroll
    for (int r = 1; r < R; ++r) {
        u = lane == r ? s[r] : u;
        v = lane == r ? s[S - R + r] : v;
    }
    float r = u + b_up;
    if constexpr (glu != 0) {
        r = amp_mv_glu(glu == 1 ? GGML_GLU_OP_SWIGLU : glu_op, r, v + b_gt, glu_limit);
    }
    a.m[im].dst[row0 + lane] = r;
}

template <typename C, int P, int R, int glu, bool grouped>
__launch_bounds__(32*P, 1)
static __global__ void amp_mv_rows_kernel(const amp_mv_args a, const char * __restrict__ act, const int K, const size_t row_bytes,
                                          const ggml_glu_op glu_op, const float glu_limit) {
    amp_mv_rows<C, P, R, glu, grouped>(a, act, K, row_bytes, glu_op, glu_limit);
}

// a group whose first n1 matrices are of type C and the others of type D, both with the activation layout of C
template <typename C, typename D, int P, int R>
__launch_bounds__(32*P, 1)
static __global__ void amp_mv_rows_mix_kernel(const amp_mv_args a, const char * __restrict__ act, const int K, const int n1,
                                              const size_t row_bytes1, const size_t row_bytes2) {
    if (blockIdx.x < a.m[n1 - 1].blk_end) {
        amp_mv_rows<C, P, R, 0, true>(a, act, K, row_bytes1, GGML_GLU_OP_SWIGLU, 0.0f);
    } else {
        amp_mv_rows<D, P, R, 0, true>(a, act, K, row_bytes2, GGML_GLU_OP_SWIGLU, 0.0f);
    }
}

// amp-mv-mix.cu: SWIGLU, up and gate of two different K-quant types
void ggml_cuda_amp_mv_launch_mix(ggml_type up, ggml_type gate, const amp_mv_args & a, const char * act, int64_t K, size_t row_bytes, cudaStream_t stream);
// a group of two K-quant types: a.m[0..n1) of type t1, the others of type t2; sets blk_end
void ggml_cuda_amp_mv_launch_group_mix(ggml_type t1, ggml_type t2, amp_mv_args & a, int n1, const char * act, int64_t K, size_t row_bytes1, size_t row_bytes2, cudaStream_t stream);
