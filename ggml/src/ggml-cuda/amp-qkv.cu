// Q, K and V of one decode token in one launch (see amp-mv.cuh): mat-vec, bias, rotary embedding and the write into the KV
// cache, F16 or, with its 128-point rotation in between, SJ-KVaRN rows in F16 or Q8_0. A block computes the two rows of a rotated pair, P warps share them. The angles are those of rope.cu (rope_norm /
// rope_neox with n_dims = head size), same expressions, same bits.
#include "amp-iq-types.cuh"
#include "amp-rot.cuh"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>

struct amp_qkv_member {
    const char *    x;
    const float *   bias;
    void *          dst;      // F32 row, or the F16 cache base when idx is set
    const int64_t * idx;      // cache row index (one value on the device), or nullptr
    size_t          idx_nb;   // bytes per cache row
    uint32_t        nrows;
    uint32_t        blk_end;
    int             rope;     // 0 none, 1 pairs (2i, 2i+1), 2 pairs (i, i + D/2) within a head of D rows
    const float *   gamma;    // see ggml_cuda_amp_qkv_item
    float *         sq;       // [heads][D/2]
    float           eps;
    int             norm;
    int             had;      // 0 no Hadamard rotation, 1 into an F16 row, 2 into a Q8_0 row
    int             raw0;     // what is finished head by head: first value of the member in raw, first counter
    int             cnt0;
};

struct amp_qkv_args {
    amp_qkv_member m[GGML_CUDA_AMP_MV_MAX];
    int            n;
    ggml_cuda_amp_rope rope;
    float          theta_scale;
    float *        raw;
    uint32_t *     count;
    ggml_cuda_amp_pf pf;      // from the blocks from pf_first on
    uint32_t         pf_first;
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

static __device__ __forceinline__ uint32_t amp_h2_bits(const float a, const float b) {
    const half2 h = make_half2(a, b);
    return *(const uint32_t *) &h;
}

// 1/rms of a head, by one warp
static __device__ __forceinline__ float amp_qkv_head_scale(const float * sq, const int D, const float eps) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < D/2; i += 32) {
        s += sq[i];
    }
    return rsqrtf(warp_reduce_sum<32>(s)/D + eps);
}

// one warp of the block that finishes a head last: the whole head times 1/rms into the F16 cache row, or Q into its F32 row
template <typename V2>
static __device__ __forceinline__ void amp_qkv_finish_head(const float * raw, const float * sq, const int D, const float eps, V2 * dst) {
    const float s = amp_qkv_head_scale(sq, D, eps);
    for (int i = threadIdx.x; i < D/2; i += 32) {
        const float2 v = ((const float2 *) raw)[i];
        if constexpr (std::is_same_v<V2, half2>) {
            dst[i] = make_half2(v.x*s, v.y*s);
        } else {
            dst[i] = make_float2(v.x*s, v.y*s);
        }
    }
}

// one warp of the block that finishes a head of 128 last: `scale` (1/rms), rotation, and the head's part of the cache row in F16 or Q8_0 (as quantize_f32_q8_0_block)
static __device__ __forceinline__ void amp_qkv_finish_rotated(const float * raw, const float scale, const int had, char * dst) {
    const int lane = threadIdx.x;
    float4 v = ((const float4 *) raw)[lane];
    v = amp_rotate<0>(make_float4(v.x*scale, v.y*scale, v.z*scale, v.w*scale), lane);
    if (had == 1) {
        ((uint2 *) dst)[lane] = make_uint2(amp_h2_bits(v.x, v.y), amp_h2_bits(v.z, v.w));
        return;
    }
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int k = 4; k > 0; k >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    }
    const float  d  = m/((1 << 7) - 1);
    const float  id = d ? 1.0f/d : 0.0f;
    char *       b  = dst + (lane >> 3)*(2 + 32);
    if ((lane & 7) == 0) {
        *(half *) b = __float2half(d);
    }
    int8_t * q = (int8_t *) b + 2 + 4*(lane & 7);
    q[0] = (int8_t) roundf(v.x*id);
    q[1] = (int8_t) roundf(v.y*id);
    q[2] = (int8_t) roundf(v.z*id);
    q[3] = (int8_t) roundf(v.w*id);
}

// NP pairs of rows per block, P warps take the steps of K in turn; lane q of the first warp finishes pair q
template <typename C, int P, int NP>
static __device__ __forceinline__ void amp_qkv(const amp_qkv_args & a, const char * act, const int K, const size_t row_bytes) {
    int      im = 0;
    uint32_t b0 = 0;
    while (im < a.n - 1 && blockIdx.x >= a.m[im].blk_end) {
        b0 = a.m[im].blk_end;
        ++im;
    }
    const int nrows = a.m[im].nrows;
    const int pair0 = (blockIdx.x - b0)*NP;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int mode  = a.m[im].rope;
    const int hd2   = a.rope.n_dims/2;
    const auto rows_of = [&](const int pr, int & r0, int & r1) {
        r0 = 2*pr;
        r1 = 2*pr + 1;
        if (mode == 2) {
            r0 = (pr/hd2)*(2*hd2) + pr % hd2;
            r1 = r0 + hd2;
        }
    };
    const bool mine = warp == 0 && lane < NP;
    const int  pair = pair0 + (lane < NP ? lane : 0);
    int row0, row1;
    rows_of(pair, row0, row1);
    // the epilogue's own inputs, requested first
    float   b0r = 0.0f, b1r = 0.0f;
    float   gm0 = 1.0f, gm1 = 1.0f;
    float   ct  = 1.0f, st  = 0.0f;
    int64_t off = 0;
    if (warp == 0 && (a.m[im].norm == 1 || a.m[im].had)) {
        off = *a.m[im].idx * (int64_t) a.m[im].idx_nb; // every lane of the block that finishes a head needs it
    }
    if (mine) {
        if (a.m[im].norm) {
            gm0 = a.m[im].gamma[row0 % (2*hd2)];
            gm1 = a.m[im].gamma[row1 % (2*hd2)];
        }
        if (a.m[im].bias) {
            b0r = row0 < nrows ? a.m[im].bias[row0] : 0.0f;
            b1r = row1 < nrows ? a.m[im].bias[row1] : 0.0f;
        }
        if (a.m[im].idx) {
            off = *a.m[im].idx * (int64_t) a.m[im].idx_nb;
        }
        if (mode != 0) {
            amp_rope_angle(a.rope, a.theta_scale, pair % hd2, ct, st);
        }
    }

    const typename C::lane L = C::mk_lane(lane);
    const int nb = K / C::qk;
    constexpr int NR = 2*NP;
    const char * p[NR];
    float        s[NR];
#pragma unroll
    for (int q = 0; q < NP; ++q) {
        int r0, r1;
        rows_of(pair0 + q, r0, r1);
        p[2*q]     = a.m[im].x + (size_t) min(r0, nrows - 1)*row_bytes;
        p[2*q + 1] = a.m[im].x + (size_t) min(r1, nrows - 1)*row_bytes;
        s[2*q] = s[2*q + 1] = 0.0f;
    }
    for (int k = C::step*warp + C::blk(lane); k < nb; k += C::step*P) {
        const typename C::act y = C::load_act(act, K, k, L);
        typename C::hot w[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            C::load(w[r], p[r] + (size_t) k*C::bs, L);
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            s[r] += C::dot(w[r], y, L, p[r] + (size_t) k*C::bs);
        }
    }
    __shared__ float part[P - 1][NR][32];
    if (warp > 0) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            part[warp - 1][r][lane] = s[r];
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
    float x0 = 0.0f, x1 = 0.0f; // of this lane's pair
#pragma unroll
    for (int q = 0; q < NP; ++q) {
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
            s[2*q]     += part[l][2*q][lane];
            s[2*q + 1] += part[l][2*q + 1][lane];
        }
        const float t0 = warp_reduce_sum<32>(s[2*q]);
        const float t1 = warp_reduce_sum<32>(s[2*q + 1]);
        if (lane == q) {
            x0 = t0 + b0r;
            x1 = t1 + b1r;
        }
    }
    if (a.m[im].had) {
        const int  head = pair/64;
        float *    raw  = a.raw + a.m[im].raw0;
        uint32_t * cnt  = a.count + a.m[im].cnt0 + head;
        float *    sq   = a.m[im].norm ? a.m[im].sq + (size_t) head*64 : nullptr;
        int        last = 0;
        if (mine) {
            const float y0 = sq ? x0*gm0 : x0;
            const float y1 = sq ? x1*gm1 : x1;
            raw[row0] = mode == 0 ? y0 : y0*ct - y1*st;
            raw[row1] = mode == 0 ? y1 : y0*st + y1*ct;
            if (sq) {
                sq[pair % 64] = x0*x0 + x1*x1;
            }
            __threadfence();
            last = atomicAdd(cnt, 1u) == 63u;
            if (last) {
                *cnt = 0;
            }
        }
        if (__any_sync(0xffffffffu, last)) {
            __threadfence();
            const int bytes = a.m[im].had == 1 ? 256 : 4*(2 + 32);
            const float scale = sq ? amp_qkv_head_scale(sq, 128, a.m[im].eps) : 1.0f;
            amp_qkv_finish_rotated(raw + (size_t) head*128, scale, a.m[im].had, (char *) a.m[im].dst + off + (size_t) head*bytes);
        }
        return;
    }
    if (a.m[im].norm) {
        const int   head = pair/hd2;
        const float y0   = x0*gm0;
        const float y1   = x1*gm1;
        float *     sq   = a.m[im].sq + (size_t) head*hd2;
        const bool  ends = a.m[im].norm != 2; // here, head by head
        float *     raw  = a.raw + a.m[im].raw0;
        uint32_t *  cnt  = a.count + a.m[im].cnt0 + head;
        float *     out  = ends ? raw : (float *) a.m[im].dst;
        int         last = 0;
        if (mine) {
            out[row0]      = y0*ct - y1*st;
            out[row1]      = y0*st + y1*ct;
            sq[pair % hd2] = x0*x0 + x1*x1;
            if (ends) {
                __threadfence();
                last = atomicAdd(cnt, 1u) == (uint32_t) hd2 - 1;
                if (last) {
                    *cnt = 0;
                }
            }
        }
        if (ends && __any_sync(0xffffffffu, last)) {
            __threadfence();
            if (a.m[im].norm == 1) {
                amp_qkv_finish_head(raw + (size_t) head*(2*hd2), sq, 2*hd2, a.m[im].eps, (half2 *) ((char *) a.m[im].dst + off) + (size_t) head*hd2);
            } else {
                amp_qkv_finish_head(raw + (size_t) head*(2*hd2), sq, 2*hd2, a.m[im].eps, (float2 *) a.m[im].dst + (size_t) head*hd2);
            }
        }
        return;
    }
    if (!mine) {
        return;
    }
    const float v0 = mode == 0 ? x0 : x0*ct - x1*st;
    const float v1 = mode == 0 ? x1 : x0*st + x1*ct;
    if (a.m[im].idx) {
        half * d = (half *) ((char *) a.m[im].dst + off);
        if (row0 < nrows) { d[row0] = __float2half(v0); }
        if (row1 < nrows) { d[row1] = __float2half(v1); }
    } else {
        float * d = (float *) a.m[im].dst;
        if (row0 < nrows) { d[row0] = v0; }
        if (row1 < nrows) { d[row1] = v1; }
    }
}

template <int P>
static __device__ __forceinline__ void amp_qkv_prefetch(const amp_qkv_args & a) {
    if (blockIdx.x >= a.pf_first) {
        amp_pf_line(a.pf, (blockIdx.x - a.pf_first)*(32*P) + threadIdx.y*32 + threadIdx.x);
    }
}

template <typename C, int P, int NP>
__launch_bounds__(32*P, 1)
static __global__ void amp_qkv_kernel(const amp_qkv_args a, const char * __restrict__ act, const int K, const size_t row_bytes) {
    amp_qkv<C, P, NP>(a, act, K, row_bytes);
    amp_qkv_prefetch<P>(a);
}

// the first n1 matrices are of type C, the others of type D, see amp_mv_rows_mix_kernel
template <typename C, typename D, int P, int NP>
__launch_bounds__(32*P, 1)
static __global__ void amp_qkv_mix_kernel(const amp_qkv_args a, const char * __restrict__ act, const int K, const int n1, const size_t row_bytes1, const size_t row_bytes2) {
    if (blockIdx.x < a.m[n1 - 1].blk_end) {
        amp_qkv<C, P, NP>(a, act, K, row_bytes1);
    } else {
        amp_qkv<D, P, NP>(a, act, K, row_bytes2);
    }
    amp_qkv_prefetch<P>(a);
}

// the last blocks prefetch, one line per thread
static void amp_qkv_prefetch_from(amp_qkv_args & a, const uint32_t blk, const int threads) {
    const uint32_t nb = (a.pf.lines + threads - 1)/threads;
    a.pf_first = blk - std::min(blk, nb);
}

// blocks of NP pairs of rows for every matrix
static uint32_t amp_qkv_blocks(amp_qkv_args & a, const int NP) {
    uint32_t blk = 0;
    for (int i = 0; i < a.n; ++i) {
        blk += (a.m[i].nrows + 2*NP - 1)/(2*NP);
        a.m[i].blk_end = blk;
    }
    return blk;
}

template <typename C, typename D>
static void amp_qkv_launch_mix(amp_qkv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    if constexpr (!std::is_same_v<C, D>) {
        constexpr int P = 2, NP = 2; // K-quants, see amp_qkv_launch
        const uint32_t blk = amp_qkv_blocks(a, NP);
        amp_qkv_prefetch_from(a, blk, 32*P);
        const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
        ggml_cuda_kernel_launch(amp_qkv_mix_kernel<C, D, P, NP>, lp, a, act, (int) K, n1, rb1, rb2);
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
    // K-quants, us per token with one pair and four warps / two pairs and two warps per block (RTX 3090, 300 W): Qwen3-30B-A3B 683 / 546, Qwen2.5-7B 505 / 462;
    // Q8_0: gpt-oss-20b 525 / 600, Qwen2.5-7B 603 / 619
    constexpr bool kq = C::fmt == GGML_CUDA_AMP_FMT_K64;
    constexpr int  P  = kq ? 2 : amp_mv_warps<C>(), NP = kq ? 2 : 1;
    const uint32_t blk = amp_qkv_blocks(a, NP);
    amp_qkv_prefetch_from(a, blk, 32*P);
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_qkv_kernel<C, P, NP>, lp, a, act, (int) K, row_bytes);
    CUDA_CHECK(cudaGetLastError());
}

// Captured CUDA graphs point at these: kept until the context goes
static std::mutex g_amp_qk_mutex;
static std::map<const ggml_backend_cuda_context *, ggml_cuda_amp_qk_scratch> g_amp_qk;

ggml_cuda_amp_qk_scratch ggml_cuda_amp_qk_buffers(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(g_amp_qk_mutex);
    ggml_cuda_amp_qk_scratch & s = g_amp_qk[&ctx];
    if (s.sq == nullptr) {
        const size_t nf = (GGML_CUDA_AMP_QK_ROWS/2 + GGML_CUDA_AMP_QK_ROWS)*sizeof(float), nb = nf + GGML_CUDA_AMP_QK_HEADS*sizeof(uint32_t);
        char * p;
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &p, nb, ctx.device));
        // on a stream of its own: this must not become a node of a graph that is being captured
        cudaStream_t once;
        CUDA_CHECK(cudaStreamCreate(&once));
        CUDA_CHECK(cudaMemsetAsync(p, 0, nb, once));
        CUDA_CHECK(cudaStreamSynchronize(once));
        CUDA_CHECK(cudaStreamDestroy(once));
        s = { (float *) p, (float *) p + GGML_CUDA_AMP_QK_ROWS/2, (uint32_t *) (p + nf) };
    }
    return s;
}

void ggml_cuda_amp_qk_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_amp_qk_mutex);
    const auto it = g_amp_qk.find(ctx);
    if (it != g_amp_qk.end()) {
        cudaFree(it->second.sq);
        g_amp_qk.erase(it);
    }
}

void ggml_cuda_amp_qkv(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_cuda_amp_qkv_item * it, int n, const ggml_cuda_amp_rope & rope) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_AMP_MV_MAX);
    const ggml_cuda_amp_pf pf = ggml_cuda_amp_pf_take(); // before the activation's launch could take it
    // every layout first: an output may take the bytes of x. Ascending layouts keep the pool's allocations LIFO.
    ggml_cuda_pool_alloc<char> local1(ctx.pool()), local2(ctx.pool()), local3(ctx.pool()), local4(ctx.pool()), local5(ctx.pool()), local7(ctx.pool()), local8(ctx.pool());
    ggml_cuda_pool_alloc<char> * local[GGML_CUDA_AMP_FMT_COUNT] = { nullptr, &local1, &local2, &local3, &local4, &local5, nullptr, &local7, &local8 }; // no weight type takes FMT_F16 here
    const char * act[GGML_CUDA_AMP_FMT_COUNT] = {};
    for (int f = 1; f < GGML_CUDA_AMP_FMT_COUNT; ++f) {
        for (int i = 0; i < n && act[f] == nullptr; ++i) {
            if (ggml_cuda_amp_mv_fmt(it[i].w->type, it[i].w->ne[0]) == f) {
                act[f] = ggml_cuda_amp_act(ctx, x, (ggml_cuda_amp_fmt) f, *local[f]);
            }
        }
    }
    // Q first in the squares, so amp-attn finds them at the start of the buffer
    ggml_cuda_amp_qk_scratch qk{};
    float * sq[GGML_CUDA_AMP_MV_MAX] = {};
    size_t  n_sq = 0;
    for (const int norm : { 2, 3, 1 }) {
        for (int k = 0; k < n; ++k) {
            if (it[k].norm == norm) {
                qk    = ggml_cuda_amp_qk_buffers(ctx);
                sq[k] = qk.sq + n_sq;
                n_sq += it[k].w->ne[1]/2;
            }
        }
    }
    GGML_ASSERT(n_sq <= GGML_CUDA_AMP_QK_ROWS/2);
    int raw0[GGML_CUDA_AMP_MV_MAX] = {}, cnt0[GGML_CUDA_AMP_MV_MAX] = {};
    int n_raw = 0, n_cnt = 0;
    const auto by_head = [&](const int k) { return it[k].hadamard || it[k].norm == 1 || it[k].norm == 3; }; // its last block finishes a head
    for (int k = 0; k < n; ++k) {
        if (by_head(k)) {
            GGML_ASSERT(!it[k].hadamard || (it[k].idx && it[k].w->ne[1] % 128 == 0 && (it[k].norm == 0 || (it[k].norm == 1 && rope.n_dims == 128))));
            qk      = ggml_cuda_amp_qk_buffers(ctx);
            raw0[k] = n_raw;
            cnt0[k] = n_cnt;
            n_raw  += (int) it[k].w->ne[1];
            n_cnt  += (int) it[k].w->ne[1]/(it[k].hadamard ? 128 : rope.n_dims);
        }
    }
    GGML_ASSERT(n_raw <= GGML_CUDA_AMP_QK_ROWS && n_cnt <= GGML_CUDA_AMP_QK_HEADS);
    bool done[GGML_CUDA_AMP_MV_MAX] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        amp_qkv_args a{};
        a.pf          = pf;
        a.raw         = qk.raw;
        a.count       = qk.count;
        a.rope        = rope;
        a.theta_scale = rope.n_dims > 0 ? powf(rope.freq_base, -2.0f / rope.n_dims) : 0.0f;
        const auto add = [&](const ggml_type type) {
            size_t row_bytes = 0;
            for (int kk = 0; kk < 2*n; ++kk) {
                const int k = kk % n;
                // what is finished head by head goes first: the last block of a head has more to do, while the others still read weights
                if (k < i || done[k] || it[k].w->type != type || (row_bytes != 0 && it[k].w->nb[1] != row_bytes) || (kk < n && !by_head(k))) {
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
                m.gamma  = it[k].gamma ? (const float *) it[k].gamma->data : nullptr;
                m.sq     = sq[k];
                m.eps    = it[k].eps;
                m.norm   = it[k].norm;
                m.had    = it[k].hadamard ? (it[k].dst->type == GGML_TYPE_F16 ? 1 : 2) : 0;
                m.raw0   = raw0[k];
                m.cnt0   = cnt0[k];
                done[k]  = true;
            }
            return row_bytes;
        };
        const int64_t K  = it[i].w->ne[0];
        const char *  ac = act[ggml_cuda_amp_mv_fmt(it[i].w->type, it[i].w->ne[0])];
        ggml_type first = it[i].w->type, second = ggml_cuda_amp_group_second(it, done, i, n);
        const auto rows_only = [&](const ggml_type type) { // of this type: is there one whose blocks end with their rows?
            for (int k = i; k < n; ++k) {
                if (!done[k] && it[k].w->type == type && !by_head(k)) {
                    return true;
                }
            }
            return false;
        };
        if (second != GGML_TYPE_COUNT && rows_only(first) && !rows_only(second)) {
            std::swap(first, second); // as inside add(): what is finished head by head must not be last
        }
        const size_t rb = add(first);
        if (second != GGML_TYPE_COUNT) {
            const int    n1  = a.n;
            const size_t rb2 = add(second);
            switch (first) {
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
            case GGML_TYPE_Q8_0:
                if (K % 256 == 0) {
                    amp_qkv_launch<amp_q8_0>(a, ac, K, rb, ctx.stream());
                } else {
                    amp_qkv_launch<amp_q8_0u>(a, ac, K, rb, ctx.stream());
                }
                break;
            case GGML_TYPE_MXFP4: amp_qkv_launch<amp_mxfp4>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ4_XS: amp_qkv_launch<amp_iq4_xs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q4_0: amp_qkv_launch<amp_q4_0>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ4_NL: amp_qkv_launch<amp_iq4_nl>(a, ac, K, rb, ctx.stream()); break;
            default: GGML_ABORT("amp-qkv: unsupported weight type");
        }
    }
}
