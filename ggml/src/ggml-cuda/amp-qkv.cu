// Q, K and V of one decode token in one launch (see amp-mv.cuh): mat-vec, bias, rotary embedding and the F16 write into the
// KV cache. A block computes the two rows of a rotated pair, P warps share them. The angles are those of rope.cu (rope_norm /
// rope_neox with n_dims = head size), same expressions, same bits.
#include "amp-iq-types.cuh"

#include <atomic>

struct amp_qkv_member {
    const char *    x;
    const float *   bias;
    void *          dst;      // F32 row, or the F16 cache base when idx is set
    const int64_t * idx;      // cache row index (one value on the device), or nullptr
    size_t          idx_nb;   // bytes per cache row
    uint32_t        nrows;
    uint32_t        blk_end;
    int             rope;     // 0 none, 1 pairs (2i, 2i+1), 2 pairs (i, i + D/2) within a head of D rows
};

struct amp_qkv_args {
    amp_qkv_member m[GGML_CUDA_AMP_MV_MAX];
    int            n;
    ggml_cuda_amp_rope rope;
    float          theta_scale;
};

static __device__ __forceinline__ void amp_rope_angle(const ggml_cuda_amp_rope & p, const float theta_scale, const int i, float & c, float & s) {
    // rope.cu: iw = 2*i
    const int   iw           = 2*i;
    const float theta_base   = p.pos[0]*powf(theta_scale, iw/2.0f);
    const float freq_factor  = p.freq_factors ? p.freq_factors[iw/2] : 1.0f;
    const float theta_extrap = theta_base/freq_factor;
    const float theta_interp = p.freq_scale * theta_extrap;
    float theta  = theta_interp;
    float mscale = p.attn_factor;
    if (p.ext_factor != 0.0f) {
        const float y = (iw / 2 - p.corr_low) / max(0.001f, p.corr_high - p.corr_low);
        const float ramp_mix = (1.0f - min(1.0f, max(0.0f, y))) * p.ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / p.freq_scale);
    }
    c = cosf(theta) * mscale;
    s = sinf(theta) * mscale;
}

// two rows per block, P warps take the steps of K in turn
template <typename C, int P>
static __device__ __forceinline__ void amp_qkv(const amp_qkv_args & a, const char * act, const int K, const size_t row_bytes) {
    int      im = 0;
    uint32_t b0 = 0;
    while (im < a.n - 1 && blockIdx.x >= a.m[im].blk_end) {
        b0 = a.m[im].blk_end;
        ++im;
    }
    const int nrows = a.m[im].nrows;
    const int pair  = blockIdx.x - b0;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int mode  = a.m[im].rope;
    const int hd2   = a.rope.n_dims/2;
    int row[2] = { 2*pair, 2*pair + 1 };
    int i_rot  = pair;
    if (mode != 0) {
        i_rot = pair % hd2;
        if (mode == 2) {
            row[0] = (pair/hd2)*(2*hd2) + i_rot;
            row[1] = row[0] + hd2;
        }
    }
    // the epilogue's own inputs, requested first
    float   b[2] = { 0.0f, 0.0f };
    float   ct = 1.0f, st = 0.0f;
    int64_t off = 0;
    if (warp == 0 && lane < 2) {
        if (a.m[im].bias) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                b[i] = row[i] < nrows ? a.m[im].bias[row[i]] : 0.0f;
            }
        }
        if (a.m[im].idx) {
            off = *a.m[im].idx * (int64_t) a.m[im].idx_nb;
        }
        if (mode != 0) {
            amp_rope_angle(a.rope, a.theta_scale, i_rot, ct, st);
        }
    }

    const typename C::lane L = C::mk_lane(lane);
    const int nb = K / C::qk;
    const char * p[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        p[r] = a.m[im].x + (size_t) min(row[r], nrows - 1)*row_bytes;
    }
    float s[2] = { 0.0f, 0.0f };
    for (int k = C::step*warp + C::blk(lane); k < nb; k += C::step*P) {
        const typename C::act y = C::load_act(act, K, k, L);
        typename C::hot w[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            C::load(w[r], p[r] + (size_t) k*C::bs, L);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            s[r] += C::dot(w[r], y, L, p[r] + (size_t) k*C::bs);
        }
    }
    __shared__ float part[P - 1][2][32];
    if (warp > 0) {
        part[warp - 1][0][lane] = s[0];
        part[warp - 1][1][lane] = s[1];
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int l = 0; l < P - 1; ++l) {
        s[0] += part[l][0][lane];
        s[1] += part[l][1][lane];
    }
    const float x0 = warp_reduce_sum<32>(s[0]) + b[0];
    const float x1 = warp_reduce_sum<32>(s[1]) + b[1];
    if (lane >= 2 || row[lane] >= nrows) {
        return;
    }
    const float v = mode == 0 ? (lane == 0 ? x0 : x1) : (lane == 0 ? x0*ct - x1*st : x0*st + x1*ct);
    if (a.m[im].idx) {
        ((half *) ((char *) a.m[im].dst + off))[row[lane]] = __float2half(v);
    } else {
        ((float *) a.m[im].dst)[row[lane]] = v;
    }
}

template <typename C, int P>
__launch_bounds__(32*P, 1)
static __global__ void amp_qkv_kernel(const amp_qkv_args a, const char * __restrict__ act, const int K, const size_t row_bytes) {
    amp_qkv<C, P>(a, act, K, row_bytes);
}

// the first n1 matrices are of type C, the others of type D, see amp_mv_rows_mix_kernel
template <typename C, typename D, int P>
__launch_bounds__(32*P, 1)
static __global__ void amp_qkv_mix_kernel(const amp_qkv_args a, const char * __restrict__ act, const int K, const int n1, const size_t row_bytes1, const size_t row_bytes2) {
    if (blockIdx.x < a.m[n1 - 1].blk_end) {
        amp_qkv<C, P>(a, act, K, row_bytes1);
    } else {
        amp_qkv<D, P>(a, act, K, row_bytes2);
    }
}

template <typename C, typename D>
static void amp_qkv_launch_mix(amp_qkv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    if constexpr (!std::is_same_v<C, D>) {
        uint32_t blk = 0;
        for (int i = 0; i < a.n; ++i) {
            blk += (a.m[i].nrows + 1)/2;
            a.m[i].blk_end = blk;
        }
        constexpr int P = 4;
        const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
        ggml_cuda_kernel_launch(amp_qkv_mix_kernel<C, D, P>, lp, a, act, (int) K, n1, rb1, rb2);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename C>
static void amp_qkv_second(const ggml_type t2, amp_qkv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    switch (t2) {
        case GGML_TYPE_Q4_K: amp_qkv_launch_mix<C, amp_q4_k>(a, n1, act, K, rb1, rb2, stream); break;
        case GGML_TYPE_Q5_K: amp_qkv_launch_mix<C, amp_q5_k>(a, n1, act, K, rb1, rb2, stream); break;
        case GGML_TYPE_Q6_K: amp_qkv_launch_mix<C, amp_q6_k>(a, n1, act, K, rb1, rb2, stream); break;
        default: GGML_ABORT("amp-qkv: unsupported weight type");
    }
}

template <typename C>
static void amp_qkv_launch(amp_qkv_args & a, const char * act, const int64_t K, const size_t row_bytes, cudaStream_t stream) {
    uint32_t blk = 0;
    for (int i = 0; i < a.n; ++i) {
        blk += (a.m[i].nrows + 1)/2;
        a.m[i].blk_end = blk;
    }
    constexpr int P = amp_mv_warps<C>();
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_qkv_kernel<C, P>, lp, a, act, (int) K, row_bytes);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_qkv(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_cuda_amp_qkv_item * it, int n, const ggml_cuda_amp_rope & rope) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_AMP_MV_MAX);
    // every layout first: an output may take the bytes of x. Ascending layouts keep the pool's allocations LIFO.
    ggml_cuda_pool_alloc<char> local1(ctx.pool()), local2(ctx.pool()), local3(ctx.pool()), local4(ctx.pool()), local5(ctx.pool()), local7(ctx.pool()), local8(ctx.pool());
    ggml_cuda_pool_alloc<char> * local[GGML_CUDA_AMP_FMT_COUNT] = { nullptr, &local1, &local2, &local3, &local4, &local5, nullptr, &local7, &local8 }; // no weight type takes FMT_F16 here
    const char * act[GGML_CUDA_AMP_FMT_COUNT] = {};
    for (int f = 1; f < GGML_CUDA_AMP_FMT_COUNT; ++f) {
        for (int i = 0; i < n && act[f] == nullptr; ++i) {
            if (ggml_cuda_amp_mv_fmt(it[i].w->type) == f) {
                act[f] = ggml_cuda_amp_act(ctx, x, (ggml_cuda_amp_fmt) f, *local[f]);
            }
        }
    }
    bool done[GGML_CUDA_AMP_MV_MAX] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        amp_qkv_args a{};
        a.rope        = rope;
        a.theta_scale = rope.n_dims > 0 ? powf(rope.freq_base, -2.0f / rope.n_dims) : 0.0f;
        const auto add = [&](const ggml_type type) {
            size_t row_bytes = 0;
            for (int k = i; k < n; ++k) {
                if (done[k] || it[k].w->type != type || (row_bytes != 0 && it[k].w->nb[1] != row_bytes)) {
                    continue;
                }
                row_bytes = it[k].w->nb[1];
                amp_qkv_member & m = a.m[a.n++];
                m.x      = (const char *) it[k].w->data;
                m.bias   = it[k].bias ? (const float *) it[k].bias->data : nullptr;
                m.dst    = it[k].dst->data;
                m.idx    = it[k].idx ? (const int64_t *) it[k].idx->data : nullptr;
                m.idx_nb = it[k].idx ? it[k].dst->nb[1] : 0;
                m.nrows  = (uint32_t) it[k].w->ne[1];
                m.rope   = it[k].rope;
                done[k]  = true;
            }
            return row_bytes;
        };
        const int64_t K  = it[i].w->ne[0];
        const size_t  rb = add(it[i].w->type);
        const char *  ac = act[ggml_cuda_amp_mv_fmt(it[i].w->type)];
        const ggml_type second = ggml_cuda_amp_group_second(it, done, i, n);
        if (second != GGML_TYPE_COUNT) {
            const int    n1  = a.n;
            const size_t rb2 = add(second);
            switch (it[i].w->type) {
                case GGML_TYPE_Q4_K: amp_qkv_second<amp_q4_k>(second, a, n1, ac, K, rb, rb2, ctx.stream()); break;
                case GGML_TYPE_Q5_K: amp_qkv_second<amp_q5_k>(second, a, n1, ac, K, rb, rb2, ctx.stream()); break;
                case GGML_TYPE_Q6_K: amp_qkv_second<amp_q6_k>(second, a, n1, ac, K, rb, rb2, ctx.stream()); break;
                default: GGML_ABORT("amp-qkv: unsupported weight type");
            }
            continue;
        }
        switch (it[i].w->type) {
            case GGML_TYPE_IQ2_XXS: amp_qkv_launch<amp_iq2_xxs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ2_XS: amp_qkv_launch<amp_iq2_xs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ2_S: amp_qkv_launch<amp_iq2_s>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ3_XXS: amp_qkv_launch<amp_iq3_xxs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ3_S: amp_qkv_launch<amp_iq3_s>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q2_K: amp_qkv_launch<amp_q2_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q3_K: amp_qkv_launch<amp_q3_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q4_K: amp_qkv_launch<amp_q4_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q5_K: amp_qkv_launch<amp_q5_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q6_K: amp_qkv_launch<amp_q6_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q8_0: amp_qkv_launch<amp_q8_0>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ4_XS: amp_qkv_launch<amp_iq4_xs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q4_0: amp_qkv_launch<amp_q4_0>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ4_NL: amp_qkv_launch<amp_iq4_nl>(a, ac, K, rb, ctx.stream()); break;
            default: GGML_ABORT("amp-qkv: unsupported weight type");
        }
    }
}
