// See amp-attn.cuh.
//
// One warp step takes 16 cells of one KV head (mma.sync m16n8k16, fragment layout: PTX ISA 9.7.13.4.8):
//   S = Q K^T   A = the (up to 8) query rows, B = K^T of 8 cells: lane holds cell lane/4 and 8 consecutive head dims per 32
//   O += P V    A = P, which is the C fragment of S as it stands, B = V: lane holds cells 2q, 2q+1, 2q+8, 2q+9 and D/8 consecutive dims
// The order of dims inside a dot product and the column order of O are free, which is what lets every load be 16 bytes wide.
// Each warp keeps its own softmax maximum and rescales its sums when it rises; warps meet in shared memory, blocks in a scratch
// buffer. The block that finishes last for a KV head (one atomic counter per head, back to zero in the same launch) adds them up.
#include "amp-attn.cuh"
#include "amp-act-kernel.cuh"
#include "fattn-common.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

static constexpr int AMP_ATTN_WARPS  = 8;
static constexpr int AMP_ATTN_BLOCKS = 20; // most blocks per KV head of a stream

struct amp_attn_args {
    const char *  q;
    size_t        nbq;                 // bytes from query head to query head
    size_t        nbqs, nbks, nbvs;    // stream
    const char *  k;
    size_t        nbk1, nbk2;          // cell, KV head
    const char *  v;
    size_t        nbv1, nbv2;
    const half *  mask;
    size_t        mask_stride;         // values from stream to stream
    float *       dst;                 // [streams][H][D]
    char *        act;                 // the same D*H values per stream as the activation of the next product (amp-mv.cuh), layout fmt
    size_t        act_stride;
    float *       part;                // [streams*Hkv][blocks][8][D]
    float2 *      part_ms;             // [streams*Hkv][blocks][8]: maximum, sum
    uint32_t *    count;               // [streams*Hkv]
    int           n_kv, hkv, r, blocks;
    float         scale;
    const float * q_sq;                // the queries still miss 1/rms: sums of squares, [H][D/2]; one stream. Or nullptr
    float         q_eps;
    ggml_cuda_amp_pf pf;               // a line per thread that is done
};

static __device__ __forceinline__ uint32_t amp_h2u(const float a, const float b) {
    const half2 h = make_half2(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

// rows 8..15 of A are zero: only the first eight rows of C exist
static __device__ __forceinline__ void amp_attn_mma(float (&c)[2], const uint32_t a0, const uint32_t a2, const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    float c2 = 0.0f;
    float c3 = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c2), "+f"(c3) : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a2, b0, b1);
#endif
}

static __device__ __forceinline__ uint32_t amp_word(const uint4 & u, const int i) {
    return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w;
}

template <int D>
struct amp_attn_tile {
    uint4 k[2][D/32]; // cells g and g + 8, dims 32j + 8q .. +7
    uint4 v[4][D/64]; // cells 2q, 2q + 1, 2q + 8, 2q + 9, dims g*D/8 ..
};

template <int D>
static __device__ __forceinline__ void amp_attn_load(amp_attn_tile<D> & t, const char * k, const char * v, const size_t nbk1, const size_t nbv1,
                                                     const int g, const int q) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const half * kc = (const half *) (k + (size_t) (g + 8*e)*nbk1) + 8*q;
#pragma unroll
        for (int j = 0; j < D/32; ++j) {
            t.k[e][j] = __ldg((const uint4 *) (kc + 32*j));
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const half * vc = (const half *) (v + (size_t) (2*q + (e & 1) + 8*(e >> 1))*nbv1) + g*(D/8);
#pragma unroll
        for (int j = 0; j < D/64; ++j) {
            t.v[e][j] = __ldg((const uint4 *) vc + j);
        }
    }
}

template <int D, int fmt>
static __device__ __forceinline__ void amp_attn_body(const amp_attn_args & a) {
    constexpr int W = AMP_ATTN_WARPS;
    const int hk   = blockIdx.y;
    const int st   = blockIdx.z;
    const int hs   = st*a.hkv + hk; // KV heads of all streams
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2; // query head of the group
    const int q    = lane & 3;
    const int nt   = a.n_kv/16;
    const int t0   = nt*b/a.blocks;
    const int t1   = nt*(b + 1)/a.blocks;

    // query fragments: F16 of q*scale, as the generic tensor-core kernel
    uint32_t qa[D/16][2];
    float    scale = a.scale;
    float4   sq[D/32];
    if (a.q_sq) {
#pragma unroll
        for (int i = 0; i < D/32; ++i) {
            sq[i] = g < a.r ? __ldg((const float4 *) (a.q_sq + (size_t) (hk*a.r + g)*(D/2)) + q*(D/32) + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    float4 qx[D/16];
#pragma unroll
    for (int s = 0; s < D/16; ++s) {
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g < a.r) {
            x = __ldg((const float4 *) ((const float *) (a.q + st*a.nbqs + (size_t) (hk*a.r + g)*a.nbq) + 32*(s >> 1) + 8*q + 4*(s & 1)));
        }
        qx[s] = x;
    }
    if (a.q_sq) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < D/32; ++i) {
            ss += (sq[i].x + sq[i].y) + (sq[i].z + sq[i].w);
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        scale *= rsqrtf(ss/D + a.q_eps);
    }
#pragma unroll
    for (int s = 0; s < D/16; ++s) {
        qa[s][0] = amp_h2u(qx[s].x*scale, qx[s].y*scale);
        qa[s][1] = amp_h2u(qx[s].z*scale, qx[s].w*scale);
    }

    const char * kh = a.k + st*a.nbks + (size_t) hk*a.nbk2;
    const char * vh = a.v + st*a.nbvs + (size_t) hk*a.nbv2;
    const half * mh = a.mask + st*a.mask_stride;
    float o[D/8][2] = {}; // query g, dims (2q + u)*D/8 + i
    float mx  = -INFINITY;
    float sum = 0.0f;

    // the next tile is requested before the current one is computed
    amp_attn_tile<D> next;
    int t = t0 + warp;
    if (t < t1) {
        amp_attn_load<D>(next, kh + (size_t) t*16*a.nbk1, vh + (size_t) t*16*a.nbv1, a.nbk1, a.nbv1, g, q);
    }
    for (; t < t1; t += W) {
        const amp_attn_tile<D> c = next;
        if (t + W < t1) {
            amp_attn_load<D>(next, kh + (size_t) (t + W)*16*a.nbk1, vh + (size_t) (t + W)*16*a.nbv1, a.nbk1, a.nbv1, g, q);
        }
        float s0[2] = {}; // cells 2q, 2q + 1
        float s1[2] = {}; // cells 2q + 8, 2q + 9
#pragma unroll
        for (int s = 0; s < D/16; ++s) {
            const int j = s >> 1;
            const int e = s & 1;
            amp_attn_mma(s0, qa[s][0], qa[s][1], amp_word(c.k[0][j], 2*e), amp_word(c.k[0][j], 2*e + 1));
            amp_attn_mma(s1, qa[s][0], qa[s][1], amp_word(c.k[1][j], 2*e), amp_word(c.k[1][j], 2*e + 1));
        }
        const half2 * mp = (const half2 *) (mh + (size_t) t*16);
        const float2 m0 = __half22float2(mp[q]);
        const float2 m1 = __half22float2(mp[q + 4]);
        s0[0] += m0.x;
        s0[1] += m0.y;
        s1[0] += m1.x;
        s1[1] += m1.y;

        float nm = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])), mx);
        nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
        nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
        if (nm > mx) {
            const float f = mx == -INFINITY ? 0.0f : expf(mx - nm);
            sum *= f;
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                o[i][0] *= f;
                o[i][1] *= f;
            }
            mx = nm;
        }
        if (nm == -INFINITY) {
            nm = 0.0f; // no visible cell yet: every weight is exp(-inf) = 0
        }
        s0[0] = expf(s0[0] - nm);
        s0[1] = expf(s0[1] - nm);
        s1[0] = expf(s1[0] - nm);
        s1[1] = expf(s1[1] - nm);
        sum += (s0[0] + s0[1]) + (s1[0] + s1[1]);
        const uint32_t p0 = amp_h2u(s0[0], s0[1]);
        const uint32_t p1 = amp_h2u(s1[0], s1[1]);
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            const int j = i >> 3;
            const int w = (i & 7) >> 1;
            const uint32_t sel = (i & 1) ? 0x7632 : 0x5410;
            amp_attn_mma(o[i], p0, p1, __byte_perm(amp_word(c.v[0][j], w), amp_word(c.v[1][j], w), sel),
                                       __byte_perm(amp_word(c.v[2][j], w), amp_word(c.v[3][j], w), sel));
        }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);

    // ---- warps of the block
    __shared__ float smax[W][8];
    __shared__ float ssum[W][8];
    __shared__ __align__(16) float4 so[W][D/16][32];
    if (q == 0) {
        smax[warp][g] = mx;
    }
    __syncthreads();
    float bm = -INFINITY;
#pragma unroll
    for (int i = 0; i < W; ++i) {
        bm = fmaxf(bm, smax[i][g]);
    }
    {
        const float f = mx == -INFINITY ? 0.0f : expf(mx - bm);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int i = 0; i < D/32; ++i) {
                so[warp][u*(D/32) + i][lane] = make_float4(o[4*i][u]*f, o[4*i + 1][u]*f, o[4*i + 2][u]*f, o[4*i + 3][u]*f);
            }
        }
        if (q == 0) {
            ssum[warp][g] = sum*f;
        }
    }
    __syncthreads();

    // whole 32-byte sectors go out: two float4 in a row per lane
    float *  po = a.part + (size_t) (hs*a.blocks + b)*8*D;
    float2 * pm = a.part_ms + (size_t) (hs*a.blocks + b)*8;
    for (int j = 2*warp; j < D/16; j += 2*W) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float4 x = so[0][j + e][lane];
#pragma unroll
            for (int l = 1; l < W; ++l) {
                const float4 y = so[l][j + e][lane];
                x.x += y.x;
                x.y += y.y;
                x.z += y.z;
                x.w += y.w;
            }
            const int u = (j + e)/(D/32);
            const int i = (j + e)%(D/32);
            *(float4 *) (po + g*D + (2*q + u)*(D/8) + 4*i) = x;
        }
    }
    if (warp == 0 && q == 0) {
        float s = 0.0f;
#pragma unroll
        for (int l = 0; l < W; ++l) {
            s += ssum[l][g];
        }
        pm[g] = make_float2(bm, s);
    }

    // ---- blocks of the KV head
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (warp == 0 && lane == 0) {
        last = atomicAdd(a.count + hs, 1u) == (uint32_t) a.blocks - 1;
        if (last) {
            a.count[hs] = 0;
        }
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    __shared__ float2 fm[8][AMP_ATTN_BLOCKS];
    const float *  ph  = a.part + (size_t) hs*a.blocks*8*D;
    const float2 * pmh = a.part_ms + (size_t) hs*a.blocks*8;
    const int tid = 32*warp + lane;
    static_assert(8*(D/4) <= 32*W, "one float4 of the result per thread");
    const int  qh   = tid/(D/4);
    const int  d4   = tid%(D/4);
    const bool mine = qh < a.r;
    // every partial in one round of loads
    float4 v[AMP_ATTN_BLOCKS];
#pragma unroll
    for (int i = 0; i < AMP_ATTN_BLOCKS; ++i) {
        if (mine && i < a.blocks) {
            v[i] = *(const float4 *) (ph + (size_t) (i*8 + qh)*D + 4*d4);
        }
    }
    if (tid < 8*a.blocks) {
        fm[tid & 7][tid >> 3] = pmh[tid];
    }
    __syncthreads();
    if (tid < 8) {
        float m = -INFINITY;
        for (int i = 0; i < a.blocks; ++i) {
            m = fmaxf(m, fm[tid][i].x);
        }
        float z = 0.0f;
        for (int i = 0; i < a.blocks; ++i) {
            const float f = fm[tid][i].x == -INFINITY ? 0.0f : expf(fm[tid][i].x - m);
            z += f*fm[tid][i].y;
            fm[tid][i].x = f;
        }
        z = 1.0f/z;
        for (int i = 0; i < a.blocks; ++i) {
            fm[tid][i].x *= z;
        }
    }
    __syncthreads();
    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mine) {
#pragma unroll
        for (int i = 0; i < AMP_ATTN_BLOCKS; ++i) {
            if (i < a.blocks) {
                const float f = fm[qh][i].x;
                x.x += f*v[i].x;
                x.y += f*v[i].y;
                x.z += f*v[i].z;
                x.w += f*v[i].w;
            }
        }
        ((float4 *) (a.dst + (size_t) (hs*a.r + qh)*D))[d4] = x;
    }
    if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
        amp_act_store<fmt>(x, (hk*a.r + qh)*(D/4) + d4, mine, a.act + st*a.act_stride, a.hkv*a.r*D);
    }
}

template <int D, int fmt>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_attn_kernel(const amp_attn_args a) {
    amp_attn_body<D, fmt>(a);
    amp_pf_line(a.pf, ((blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*AMP_ATTN_WARPS) + threadIdx.y*32 + threadIdx.x);
}

// counters of one context: zero between launches, so cleared once. Captured CUDA graphs point at them: kept until the context goes.
static std::mutex g_amp_attn_mutex;
static std::map<const ggml_backend_cuda_context *, uint32_t *> g_amp_attn_count;
static constexpr int AMP_ATTN_MAX_HKV = 256;

static uint32_t * amp_attn_count(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(g_amp_attn_mutex);
    uint32_t *& c = g_amp_attn_count[&ctx];
    if (c == nullptr) {
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &c, GGML_CUDA_MAX_STREAMS*AMP_ATTN_MAX_HKV*sizeof(uint32_t), ctx.device));
        // on a stream of its own: this must not become a node of a graph that is being captured
        cudaStream_t once;
        CUDA_CHECK(cudaStreamCreate(&once));
        CUDA_CHECK(cudaMemsetAsync(c, 0, GGML_CUDA_MAX_STREAMS*AMP_ATTN_MAX_HKV*sizeof(uint32_t), once));
        CUDA_CHECK(cudaStreamSynchronize(once));
        CUDA_CHECK(cudaStreamDestroy(once));
    }
    return c + ctx.curr_stream_no*AMP_ATTN_MAX_HKV; // nodes on two streams may overlap in time
}

void ggml_cuda_amp_attn_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_amp_attn_mutex);
    auto it = g_amp_attn_count.find(ctx);
    if (it != g_amp_attn_count.end()) {
        cudaFree(it->second);
        g_amp_attn_count.erase(it);
    }
}

static bool amp_attn_on(const int cc) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    return mode != 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

template <int D>
static void amp_attn_launch(const amp_attn_args & a, const int64_t streams, const ggml_cuda_amp_fmt fmt, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, streams), dim3(32, AMP_ATTN_WARPS, 1), 0, stream);
    if (fmt == GGML_CUDA_AMP_FMT_K64) {
        ggml_cuda_kernel_launch(amp_attn_kernel<D, GGML_CUDA_AMP_FMT_K64>,  lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_attn_kernel<D, GGML_CUDA_AMP_FMT_NONE>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

struct amp_attn_next {
    const ggml_tensor * dst    = nullptr;
    const ggml_tensor * next_x = nullptr;
    ggml_cuda_amp_fmt   fmt    = GGML_CUDA_AMP_FMT_NONE;
};
static thread_local amp_attn_next t_amp_attn_next;

struct amp_attn_prefetch {
    const ggml_tensor * dst = nullptr;
    ggml_cuda_amp_pf    pf  = {};
};
static thread_local amp_attn_prefetch t_amp_attn_prefetch;

void ggml_cuda_amp_attn_prefetch(const ggml_tensor * dst, const ggml_cuda_amp_pf & pf) {
    t_amp_attn_prefetch = { dst, pf };
}

void ggml_cuda_amp_attn_next(const ggml_tensor * dst, const ggml_tensor * next_x, ggml_cuda_amp_fmt fmt) {
    t_amp_attn_next = { dst, next_x, fmt };
}

static int amp_attn_blocks(const int64_t heads) {
    return (int) std::min<int64_t>(std::max<int64_t>((40 + heads/2)/heads, 1), AMP_ATTN_BLOCKS);
}

// what the blocks of the launch read first: the cells at the start of each block's part, K and V, if all KV heads of a cell lie side by side
ggml_cuda_amp_pf ggml_cuda_amp_attn_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const size_t bytes) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const size_t cell = (size_t) K->ne[0]*K->ne[2]*sizeof(half);
    if (bytes == 0 || !ggml_cuda_amp_attn_fits(ctx, dst) || K->ne[3] != 1 || K->nb[1] != cell || V->nb[1] != cell || K->nb[2] != K->ne[0]*sizeof(half) ||
            V->nb[2] != K->ne[0]*sizeof(half)) {
        return {};
    }
    const int     blocks = amp_attn_blocks(K->ne[2]);
    const int64_t part   = K->ne[1]/16/blocks*16; // cells
    const size_t  seg    = std::min<size_t>(bytes/2/blocks, part*cell)/128;
    if (seg == 0) {
        return {};
    }
    return { (const char *) K->data, (const char *) V->data, (uint32_t) (2*blocks*seg), 0, (uint32_t) seg, part*cell };
}

bool ggml_cuda_amp_attn_fits(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!amp_attn_on(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || M == nullptr || M->type != GGML_TYPE_F16) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // sinks and the fork's extra inputs
        }
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) { // 3: precision, the sums here are FP32
        const int32_t p = ggml_get_op_params_i32(dst, i);
        if (p != 0 && !(i == GGML_FA_MASK_ARBITRARY_PARAM && p == GGML_FA_MASK_ARBITRARY_BIT)) {
            return false;
        }
    }
    const int64_t D = Q->ne[0], H = Q->ne[2], Hkv = K->ne[2], n_kv = K->ne[1], S = Q->ne[3]; // S: users with a cache of their own, one query each
    if ((D != 64 && D != 128) || K->ne[0] != D || V->ne[0] != D || Q->ne[1] != 1 || S < 1 || S > 16 || K->ne[3] != S || V->ne[3] != S || V->ne[2] != Hkv ||
            V->ne[1] != n_kv || H % Hkv != 0 || H/Hkv < 2 || H/Hkv > 8 || S*Hkv > AMP_ATTN_MAX_HKV || n_kv % 16 != 0 || n_kv < 256 || n_kv > (1 << 24) ||
            M->ne[0] < n_kv || M->ne[2] != 1 || M->ne[3] != S || M->nb[0] != sizeof(half) || Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) ||
            V->nb[0] != sizeof(half) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uintptr_t al = (uintptr_t) Q->data | Q->nb[2] | (uintptr_t) K->data | K->nb[1] | K->nb[2] | (uintptr_t) V->data | V->nb[1] | V->nb[2] | (uintptr_t) dst->data |
        (S > 1 ? Q->nb[3] | K->nb[3] | V->nb[3] : 0);
    if (al % 16 != 0 || ((uintptr_t) M->data | (S > 1 ? M->nb[3] : 0)) % 4 != 0) {
        return false;
    }
    return true;
}

struct amp_attn_q_norm {
    const void * q   = nullptr;
    float        eps = 0.0f;
};
static thread_local amp_attn_q_norm t_amp_attn_q_norm;

void ggml_cuda_amp_attn_q_norm(const void * q, const float eps) {
    GGML_ASSERT(t_amp_attn_q_norm.q == nullptr && "a query without its norm was never read");
    t_amp_attn_q_norm = { q, eps };
}

bool ggml_cuda_amp_attn_q_pending() {
    return t_amp_attn_q_norm.q != nullptr;
}

bool ggml_cuda_amp_attn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const amp_attn_next next = t_amp_attn_next;
    t_amp_attn_next = {};
    const amp_attn_prefetch pre = t_amp_attn_prefetch;
    t_amp_attn_prefetch = {};
    const amp_attn_q_norm qn = t_amp_attn_q_norm;
    t_amp_attn_q_norm = {};
    GGML_ASSERT(qn.q == nullptr || (qn.q == dst->src[0]->data && dst->src[0]->ne[3] == 1));
    if (!ggml_cuda_amp_attn_fits(ctx, dst)) {
        GGML_ASSERT(qn.q == nullptr && "the query misses its norm");
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));
    const int64_t D = Q->ne[0], H = Q->ne[2], Hkv = K->ne[2], n_kv = K->ne[1], S = Q->ne[3];

    amp_attn_args a{};
    a.q    = (const char *) Q->data;
    a.nbq  = Q->nb[2];
    a.nbqs = Q->nb[3];
    a.nbks = K->nb[3];
    a.nbvs = V->nb[3];
    a.k    = (const char *) K->data;
    a.nbk1 = K->nb[1];
    a.nbk2 = K->nb[2];
    a.v    = (const char *) V->data;
    a.nbv1 = V->nb[1];
    a.nbv2 = V->nb[2];
    a.mask = (const half *) M->data;
    a.mask_stride = M->nb[3]/sizeof(half);
    a.dst  = (float *) dst->data;
    a.n_kv = (int) n_kv;
    a.hkv  = (int) Hkv;
    a.r    = (int) (H/Hkv);
    a.scale = scale;
    if (qn.q) {
        a.q_sq  = ggml_cuda_amp_qk_buffers(ctx).sq;
        a.q_eps = qn.eps;
    }
    // About 40 blocks of 8 warps keep the memory busy; fewer partial results make the merge short
    const int64_t heads = S*Hkv;
    a.blocks = amp_attn_blocks(heads);
    if (pre.dst == dst) {
        a.pf = pre.pf;
    }
    a.count  = amp_attn_count(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) heads*a.blocks*8*(D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) heads*a.blocks*8*D*sizeof(float));

    if (next.dst == dst && next.fmt == GGML_CUDA_AMP_FMT_K64 && next.next_x->data == dst->data && next.next_x->ne[0] == D*H && ggml_nrows(next.next_x) == S) {
        a.act        = ggml_cuda_amp_act_claim(ctx, next.next_x, next.fmt);
        a.act_stride = ggml_cuda_amp_act_bytes(next.fmt, D*H);
    }
    if (D == 64) {
        amp_attn_launch<64>(a, S, a.act ? next.fmt : GGML_CUDA_AMP_FMT_NONE, ctx.stream());
    } else {
        amp_attn_launch<128>(a, S, a.act ? next.fmt : GGML_CUDA_AMP_FMT_NONE, ctx.stream());
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_ATTN] one-launch tensor-core decode attention (head size %d, %d x %d query heads, %d cells, %d stream(s)); GGML_CUDA_AMP_ATTN=0 turns it off\n",
                (int) D, (int) Hkv, a.r, (int) n_kv, (int) S);
    }
    return true;
}
