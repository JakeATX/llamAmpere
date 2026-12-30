#pragma once
// Kernels of amp-me.cu (also built by the lane's microbench).
#include "amp-mv-kernel.cuh"

struct amp_me_args {
    const char *    x;          // weights [K, rows, experts]
    const char *    gate;       // GLU gate weights of the same shape and type, or nullptr
    size_t          nb1, nb2;   // bytes per row, per expert
    size_t          gb1, gb2;
    const int32_t * ids;        // [n_used, tokens]
    size_t          ids_stride; // ids between two tokens
    const char *    act;        // activation rows
    size_t          act_e;      // bytes between the activations of two selected experts, 0 = one for all
    size_t          act_t;      // bytes between two tokens
    const float *   w;          // routing weights [n_used, tokens] (amp_me_sum_kernel)
    const float *   res;        // residual added to the sum [ld, tokens], or nullptr
    const float *   bias;       // [rows, experts], or nullptr: added to the products with x
    const float *   gate_bias;  // the same for the gate
    size_t          bias_n, gate_bias_n; // floats between two experts
    float *         dst;
    size_t          ld;         // floats between the results of two selected experts, or of two tokens for the sum
    int             K, n_used, nrows;
};

// Order of the blocks: gridDim.x rows of every selected expert of every token, then the next rows. Tokens that picked the same expert read
// the same rows at nearly the same time, so all but the first find them in the L2 cache.

// y_e = W_e h_e, or glu(gate_e h_e) * (up_e h_e): one row of one expert per block. blockIdx = { row, token and selected expert, group of rows }
// An expert id below 0 is a route that another device computes: its result is 0.
template <typename C, int P, int glu>
__launch_bounds__(32*P, 1)
static __global__ void amp_me_kernel(const amp_me_args a, const ggml_glu_op glu_op, const float glu_limit) {
    const int lane = threadIdx.x, warp = threadIdx.y, row = blockIdx.z*gridDim.x + blockIdx.x;
    const int tok = blockIdx.y/a.n_used, e = blockIdx.y - tok*a.n_used;
    if (row >= a.nrows) {
        return;
    }
    const typename C::lane L = C::mk_lane(lane);
    const int nb = a.K/C::qk;
    const int id = __ldg(a.ids + tok*a.ids_stride + e);
    const char * act = a.act + tok*a.act_t + e*a.act_e;
    const char * x = a.x + id*a.nb2 + row*a.nb1;
    [[maybe_unused]] const char * g = glu != 0 ? a.gate + id*a.gb2 + row*a.gb1 : nullptr;
    float s = 0.0f;
    [[maybe_unused]] float sg = 0.0f;
    if (warp == 0 && lane == 0 && id >= 0) { // requested here so that the end does not wait for them
        s = a.bias ? __ldg(a.bias + id*a.bias_n + row) : 0.0f;
        if constexpr (glu != 0) {
            sg = a.gate_bias ? __ldg(a.gate_bias + id*a.gate_bias_n + row) : 0.0f;
        }
    }
    for (int k = C::step*warp + C::blk(lane); k < (id < 0 ? 0 : nb); k += C::step*P) {
        const typename C::act y = C::load_act(act, a.K, k, L);
        const char * xk = x + (size_t) k*C::bs;
        typename C::hot w;
        C::load(w, xk, L);
        if constexpr (glu != 0) {
            const char * gk = g + (size_t) k*C::bs;
            typename C::hot v;
            C::load(v, gk, L);
            sg += C::dot(v, y, L, gk);
        }
        s += C::dot(w, y, L, xk);
    }
    if constexpr (P > 1) {
        __shared__ float part[P > 1 ? P - 1 : 1][glu != 0 ? 2 : 1][32];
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
    }
    s = warp_reduce_sum<32>(s);
    if constexpr (glu != 0) {
        sg = warp_reduce_sum<32>(sg);
    }
    if (lane == 0) {
        a.dst[(size_t) blockIdx.y*a.ld + row] = glu != 0 ? amp_mv_glu(glu == 1 ? GGML_GLU_OP_SWIGLU : glu_op, s, sg, glu_limit) : s;
    }
}

// y = residual + sum over the selected experts of w_e (W_e h_e): R rows per block, the warps share the superblocks of all experts. blockIdx = { rows, token, group of rows }
template <typename C, int P, int R>
__launch_bounds__(32*P, 1)
static __global__ void amp_me_sum_kernel(const amp_me_args a) {
    const int lane = threadIdx.x, warp = threadIdx.y, row0 = R*(blockIdx.z*gridDim.x + blockIdx.x), nrows = a.nrows;
    if (row0 >= nrows) {
        return;
    }
    const typename C::lane L = C::mk_lane(lane);
    const int nb = a.K/C::qk, n = nb*a.n_used;
    float res = 0.0f; // residual and weighted biases of row0 + lane
    if (warp == 0 && lane < R && row0 + lane < nrows) {
        res = a.res ? a.res[blockIdx.y*a.ld + row0 + lane] : 0.0f;
        for (int e = 0; a.bias && e < a.n_used; ++e) {
            const int id = __ldg(a.ids + blockIdx.y*a.ids_stride + e);
            res += id < 0 ? 0.0f : __ldg(a.w + blockIdx.y*a.n_used + e)*__ldg(a.bias + id*a.bias_n + row0 + lane);
        }
    }
    float s[R] = {};
    for (int i = C::step*warp + C::blk(lane); i < n; i += C::step*P) {
        const int e = i/nb, k = i - e*nb;
        const int   id = __ldg(a.ids + blockIdx.y*a.ids_stride + e);
        const float we = __ldg(a.w + blockIdx.y*a.n_used + e);
        if (id < 0) {
            continue;
        }
        const typename C::act y = C::load_act(a.act + blockIdx.y*a.act_t + e*a.act_e, a.K, k, L);
        const char * x = a.x + id*a.nb2 + row0*a.nb1 + (size_t) k*C::bs;
        typename C::hot w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            C::load(w[r], x + (row0 + r < nrows ? r*a.nb1 : 0), L);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s[r] += we*C::dot(w[r], y, L, x + (row0 + r < nrows ? r*a.nb1 : 0));
        }
    }
    __shared__ float part[P - 1][R][32];
    if (warp > 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            part[warp - 1][r][lane] = s[r];
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
            s[r] += part[l][r][lane];
        }
        s[r] = warp_reduce_sum<32>(s[r]);
    }
    if (lane < R && row0 + lane < nrows) {
        float v = s[0];
#pragma unroll
        for (int r = 1; r < R; ++r) {
            v = lane == r ? s[r] : v;
        }
        a.dst[blockIdx.y*a.ld + row0 + lane] = v + res;
    }
}

// amp-me.cu: blocks per group of rows, for launches of one and of several tokens
uint32_t ggml_cuda_amp_me_group(int64_t blocks, int64_t tokens);

// amp-me.cu: products of gate and up with their GLU, from the 8-bit activation of x
amp_me_args ggml_cuda_amp_me_args(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * x, const ggml_tensor * ids, const char * act, const ggml_tensor * dst);

// amp-me-iq.cu: weights of 2, 3 and 4 bits with codebooks or small blocks (GGML_CUDA_AMP_ME_IQ). With routing weights in a: the weighted sum over the experts
bool ggml_cuda_amp_me_iq_takes(ggml_type type, int64_t tokens);
void ggml_cuda_amp_me_iq_launch(ggml_type type, const amp_me_args & a, int64_t tokens, ggml_glu_op glu_op, float glu_limit, cudaStream_t stream);
