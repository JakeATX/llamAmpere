// The selected experts of 1 to 8 tokens (amp-me.cuh) with weights of 2, 3 and 4 bits: IQ2, IQ3, IQ4_XS, IQ4_NL, Q2_K and Q3_K.
// Their rows are short in bytes, and the codebook types copy their table into shared memory, so several rows of one expert share a block.
#include "amp-me-kernel.cuh"

#include <cstdlib>

// y_e = W_e h_e, or glu(gate_e h_e) * (up_e h_e), R rows of one expert per block. blockIdx = { rows, token and selected expert, group of rows } as in amp_me_kernel
template <typename C, int P, int R, int glu>
__launch_bounds__(32*P, 1)
static __global__ void amp_me_rows_kernel(const amp_me_args a, const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int S = glu != 0 ? 2*R : R; // sums per block: rows, then gate rows
    const int lane = threadIdx.x, warp = threadIdx.y, row0 = R*(blockIdx.z*gridDim.x + blockIdx.x), nrows = a.nrows;
    const int tok = blockIdx.y/a.n_used, e = blockIdx.y - tok*a.n_used;
    if (row0 >= nrows) {
        return;
    }
    const typename C::lane L = C::mk_lane(lane);
    const int nb = a.K/C::qk;
    const int id = __ldg(a.ids + tok*a.ids_stride + e); // below 0: a route that another device computes, its result is 0
    const char * act = a.act + tok*a.act_t + e*a.act_e;
    float b_up = 0.0f;
    float b_gt = 0.0f;
    if (warp == 0 && lane < R && row0 + lane < nrows && id >= 0) {
        b_up = a.bias ? __ldg(a.bias + id*a.bias_n + row0 + lane) : 0.0f;
        if constexpr (glu != 0) {
            b_gt = a.gate_bias ? __ldg(a.gate_bias + id*a.gate_bias_n + row0 + lane) : 0.0f;
        }
    }
    const char * p[S];
#pragma unroll
    for (int r = 0; r < S; ++r) {
        const size_t row = min(row0 + r%R, nrows - 1);
        p[r] = r < R ? a.x + id*a.nb2 + row*a.nb1 : a.gate + id*a.gb2 + row*a.gb1;
    }
    float s[S] = {};
    for (int k = C::step*warp + C::blk(lane); k < (id < 0 ? 0 : nb); k += C::step*P) {
        const typename C::act y = C::load_act(act, a.K, k, L);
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
    if constexpr (P > 1) {
        __shared__ float part[P > 1 ? P - 1 : 1][S][32];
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
        }
    }
#pragma unroll
    for (int r = 0; r < S; ++r) {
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
    u += b_up;
    if constexpr (glu != 0) {
        u = amp_mv_glu(glu == 1 ? GGML_GLU_OP_SWIGLU : glu_op, u, v + b_gt, glu_limit);
    }
    a.dst[(size_t) blockIdx.y*a.ld + row0 + lane] = u;
}

// GGML_CUDA_AMP_ME_IQ, off until measured: 1 one token, 2 two to eight tokens
// GGML_CUDA_AMP_ME_IQ_ROWS: rows per block of products with a gate, 2, 4 or 8
static int amp_me_iq_env(const char * name, const int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

bool ggml_cuda_amp_me_iq_takes(const ggml_type type, const int64_t tokens) {
    static const int bits = amp_me_iq_env("GGML_CUDA_AMP_ME_IQ", 0);
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K: return (bits & (tokens > 1 ? 2 : 1)) != 0;
        default:             return false;
    }
}

template <typename C, int R>
static void amp_me_iq_rows(const amp_me_args & a, const uint32_t tokens, const ggml_glu_op glu_op, const float glu_limit, cudaStream_t stream) {
    constexpr int P = C::type == GGML_TYPE_IQ4_NL ? 4 : 2;
    const uint32_t blocks = (a.nrows + R - 1)/R, group = ggml_cuda_amp_me_group(blocks, tokens);
    const ggml_cuda_kernel_launch_params lp(dim3(group, a.n_used*tokens, (blocks + group - 1)/group), dim3(32, P, 1), 0, stream);
    if (!a.gate) {
        ggml_cuda_kernel_launch(amp_me_rows_kernel<C, P, R, 0>, lp, a, glu_op, glu_limit);
    } else if (glu_op == GGML_GLU_OP_SWIGLU) {
        ggml_cuda_kernel_launch(amp_me_rows_kernel<C, P, R, 1>, lp, a, glu_op, glu_limit);
    } else {
        ggml_cuda_kernel_launch(amp_me_rows_kernel<C, P, R, 2>, lp, a, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename C>
static void amp_me_iq_sum(const amp_me_args & a, const uint32_t tokens, cudaStream_t stream) {
    constexpr int P = 4, R = 4;
    const uint32_t blocks = (a.nrows + R - 1)/R, group = ggml_cuda_amp_me_group(blocks, tokens);
    const ggml_cuda_kernel_launch_params lp(dim3(group, tokens, (blocks + group - 1)/group), dim3(32, P, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_me_sum_kernel<C, P, R>, lp, a);
    CUDA_CHECK(cudaGetLastError());
}

template <typename C>
static void amp_me_iq(const amp_me_args & a, const uint32_t tokens, const ggml_glu_op glu_op, const float glu_limit, cudaStream_t stream) {
    if (a.w) {
        amp_me_iq_sum<C>(a, tokens, stream);
        return;
    }
    static const int gate_rows = amp_me_iq_env("GGML_CUDA_AMP_ME_IQ_ROWS", 4);
    switch (a.gate ? gate_rows : 4) {
        case 2:  amp_me_iq_rows<C, 2>(a, tokens, glu_op, glu_limit, stream); break;
        case 8:  amp_me_iq_rows<C, 8>(a, tokens, glu_op, glu_limit, stream); break;
        default: amp_me_iq_rows<C, 4>(a, tokens, glu_op, glu_limit, stream); break;
    }
}

void ggml_cuda_amp_me_iq_launch(const ggml_type type, const amp_me_args & a, const int64_t tokens, const ggml_glu_op glu_op, const float glu_limit, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: amp_me_iq<amp_iq2_xxs>(a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ2_XS:  amp_me_iq<amp_iq2_xs> (a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ2_S:   amp_me_iq<amp_iq2_s>  (a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ3_XXS: amp_me_iq<amp_iq3_xxs>(a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ3_S:   amp_me_iq<amp_iq3_s>  (a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ4_XS:  amp_me_iq<amp_iq4_xs> (a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ4_NL:  amp_me_iq<amp_iq4_nl> (a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q2_K:    amp_me_iq<amp_q2_k>   (a, tokens, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q3_K:    amp_me_iq<amp_q3_k>   (a, tokens, glu_op, glu_limit, stream); break;
        default: GGML_ABORT("amp-me-iq: unsupported weight type");
    }
}
