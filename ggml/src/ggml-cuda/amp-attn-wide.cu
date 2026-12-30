// See amp-attn.cuh: F16 caches of 256- or 512-wide heads and Q8_0 caches of 256-wide ones, one query token per stream.
// The warps of a block go in teams, one for every 128 of the channels, and add up their scores (amp_attn_team). Everything else is the launch of amp-attn.cu.
// Behind many cells the generic tensor-core kernel is as fast, so heads of 256 come here for short caches and sliding windows only.
#include "amp-attn-kernel.cuh"
#include "amp-attn-q8-kernel.cuh"
#include "fattn-common.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

// most blocks per KV head, and how many the last one reads in one go
template <int SIDES> struct amp_attn_wide_blocks    { static constexpr int MOST = 24, ROUND = 12; };
template <>          struct amp_attn_wide_blocks<4> { static constexpr int MOST = 24, ROUND = 8;  };

template <template <int> class cache, int SIDES, int fmt>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_attn_wide_kernel(const amp_attn_args a) {
    constexpr int N = 128; // channels of a warp
    constexpr int D = SIDES*N;
    constexpr int W = AMP_ATTN_WARPS;
    constexpr int TEAMS = W/SIDES;
    using C = cache<N>; // Q8_0: the side's blocks of 32, whole words like in a head of 128
    const int hk   = blockIdx.y;
    const int st   = blockIdx.z;
    const int hs   = st*a.hkv + hk; // KV heads of all streams
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int side = warp % SIDES;
    const int pair = warp/SIDES;
    const int g    = lane >> 2; // query head of the group
    const int q    = lane & 3;
    const half * mh = a.mask + st*a.mask_stride;
    __shared__ amp_attn_seen seen;
    __shared__ float smax[TEAMS][8];
    __shared__ float ssum[TEAMS][8];
    __shared__ __align__(16) typename amp_attn_team<SIDES>::slots slots;
    __shared__ __align__(16) char mem[sizeof(typename C::sums)];
    typename C::sums & so = *(typename C::sums *) mem;
    amp_attn_team<SIDES> team(slots);

    uint32_t qa[C::NQ][2]; // fragments of the queries: F16 of q*scale
    {
        const float * x = (const float *) (a.q + st*a.nbqs + (size_t) (hk*a.r + (g < a.r ? g : 0))*a.nbq) + side*N;
        const float scale = g < a.r ? a.scale : 0.0f;
        float4 qx[C::NQ];
#pragma unroll
        for (int s = 0; s < C::NQ; ++s) {
            qx[s] = C::query(x, s, q);
        }
#pragma unroll
        for (int s = 0; s < C::NQ; ++s) {
            qa[s][0] = amp_h2u(qx[s].x*scale, qx[s].y*scale);
            qa[s][1] = amp_h2u(qx[s].z*scale, qx[s].w*scale);
        }
    }
    const int nt = a.window ? amp_attn_look(seen, mh, a.n_kv/16) : a.n_kv/16;
    const int t0 = nt*b/a.blocks;
    const int t1 = nt*(b + 1)/a.blocks;

    const char * kh = a.k + st*a.nbks + (size_t) (hk >> a.kv_shift)*a.nbk2 + side*C::ROW;
    const char * vh = a.v + st*a.nbvs + (size_t) (hk >> a.kv_shift)*a.nbv2 + side*C::ROW;
    float o[C::NO][2] = {}; // query g, columns 2q and 2q + 1 of product i
    float mx  = -INFINITY;
    float sum = 0.0f;
    amp_attn_sum<C>(a, qa, t0 + pair, t1, [&](const int i) { // it goes in steps of TEAMS
        const int t = a.window ? (int) seen.at[i] : i;
        return amp_attn_strip{ kh + (size_t) t*16*a.nbk1, vh + (size_t) t*16*a.nbv1, mh + (size_t) t*16 };
    }, team, g, q, o, mx, sum);

    if (q == 0 && side == 0) {
        smax[pair][g] = mx;
    }
    __syncthreads();
    float bm = -INFINITY;
#pragma unroll
    for (int i = 0; i < TEAMS; ++i) {
        bm = fmaxf(bm, smax[i][g]);
    }
    {
        const float f = mx == -INFINITY ? 0.0f : expf(mx - bm);
        C::put(so, warp, o, f, g, q);
        if (q == 0 && side == 0) {
            ssum[pair][g] = sum*f;
        }
    }
    __syncthreads();
    amp_attn_block_out<D, SIDES>(a, hs, b, bm, ssum, so);

    using most = amp_attn_wide_blocks<SIDES>;
    amp_attn_head_out<D, most::MOST, most::ROUND>(a, hs, [&](const float4 (&x)[SIDES], const int qh, const int d4, const bool mine) {
        const int h = hk*a.r + qh;
#pragma unroll
        for (int e = 0; e < SIDES; ++e) {
            if (mine) {
                *((float4 *) (a.dst + (size_t) (hs*a.r + qh)*D) + 32*e + d4) = x[e];
            }
            if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
                amp_act_store<fmt>(x[e], h*(D/4) + 32*e + d4, mine, a.act + st*a.act_stride, a.hkv*a.r*D);
            }
        }
    });
    amp_pf_line(a.pf, ((blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*W) + threadIdx.y*32 + threadIdx.x);
}

static int amp_attn_wide_mode() { // 1: F16 heads of 256 on few cells, 2: F16 heads of 512, 4: Q8_0 heads of 256 on few cells
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN_WIDE");
        return e && *e ? atoi(e) : 0;
    }();
    return mode;
}

static int64_t amp_attn_wide_cells() { // heads of 256: the most cells a query may see
    static const int64_t n = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN_WIDE_CELLS");
        return e && *e ? (int64_t) atoll(e) : (int64_t) 2048;
    }();
    return n;
}

static int amp_attn_wide_shift(const int64_t r) { // KV heads with 9 to 16 query heads count as two
    return r > 8 && r <= 16 && r % 2 == 0 ? 1 : 0;
}

static int64_t amp_attn_wide_seen(const ggml_tensor * mask, const int64_t n_kv) {
    const int64_t n = ggml_kq_mask_window(mask);
    return n > 0 ? std::min(n, n_kv) : n_kv;
}

bool ggml_cuda_amp_attn_wide_fits(const int device, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (amp_attn_wide_mode() == 0 || !ampere_mma_available(cc) || cc < 800 || cc >= 890) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || V->type != K->type || M == nullptr || M->type != GGML_TYPE_F16) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // sinks, the fork's extra inputs
        }
    }
    float max_bias, softcap;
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
    const int     bit = D == 256 ? (K->type == GGML_TYPE_Q8_0 ? 4 : 1) : D == 512 && K->type == GGML_TYPE_F16 ? 2 : 0;
    if (!(amp_attn_wide_mode() & bit) || (D == 256 && amp_attn_wide_seen(M, n_kv) > amp_attn_wide_cells())) {
        return false;
    }
    if (K->ne[0] != D || V->ne[0] != D || Q->ne[1] != 1 || S < 1 || S > 16 || K->ne[3] != S || V->ne[3] != S || V->ne[2] != Hkv || V->ne[1] != n_kv || H % Hkv != 0) {
        return false;
    }
    const int64_t r  = H/Hkv;
    const int     sh = amp_attn_wide_shift(r);
    if (r < 2 || r > 8 << sh || (S*Hkv << sh) > AMP_ATTN_COUNTERS || n_kv % 16 != 0 || n_kv < 256 || n_kv > (1 << 24) ||
            M->ne[0] < n_kv || M->ne[2] != 1 || M->ne[3] != S || M->nb[0] != sizeof(half) || Q->nb[0] != sizeof(float) || K->nb[0] != ggml_type_size(K->type) ||
            V->nb[0] != ggml_type_size(V->type) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uintptr_t al = (uintptr_t) Q->data | Q->nb[2] | (uintptr_t) dst->data | (uintptr_t) K->data | K->nb[1] | K->nb[2] | (uintptr_t) V->data | V->nb[1] | V->nb[2] |
        (S > 1 ? Q->nb[3] | K->nb[3] | V->nb[3] : 0);
    return al % 16 == 0 && ((uintptr_t) M->data | (S > 1 ? M->nb[3] : 0)) % 4 == 0;
}

template <template <int> class cache, int SIDES>
static void amp_attn_wide_launch(const amp_attn_args & a, const int64_t streams, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, streams), dim3(32, AMP_ATTN_WARPS, 1), 0, stream);
    if (a.act) {
        ggml_cuda_kernel_launch(amp_attn_wide_kernel<cache, SIDES, GGML_CUDA_AMP_FMT_K64>,  lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_attn_wide_kernel<cache, SIDES, GGML_CUDA_AMP_FMT_NONE>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_attn_wide_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_amp_attn_wide_fits(ctx.device, dst)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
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
    a.kv_shift = amp_attn_wide_shift(H/Hkv);
    a.hkv  = (int) Hkv << a.kv_shift;
    a.r    = (int) (H/a.hkv);
    memcpy(&a.scale, dst->op_params, sizeof(float));
    const int64_t seen = amp_attn_wide_seen(M, n_kv);
    a.window = seen < n_kv && n_kv <= 16*AMP_ATTN_STRIPS && ((uintptr_t) M->data | (S > 1 ? M->nb[3] : 0)) % 16 == 0;
    // about two strips of 16 cells a team and pass, as long as the card has room for that many blocks
    static const int per = [] { const char * e = getenv("GGML_CUDA_AMP_ATTN_WIDE_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 0; }();
    const int64_t heads  = S*a.hkv;
    const int     teams  = AMP_ATTN_WARPS/(int) (D/128);
    const int64_t strips = (a.window ? seen + 16 : n_kv)/16;
    const int64_t want   = per ? per : (strips + 2*teams - 1)/(2*teams);
    a.blocks = (int) std::min<int64_t>(std::max<int64_t>(std::min<int64_t>(want, (80 + heads/2)/heads), 1), amp_attn_wide_blocks<2>::MOST);
    ggml_cuda_amp_attn_take(ctx, dst, a.act, a.act_stride, a.pf);
    a.count = ggml_cuda_amp_attn_counters(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) heads*a.blocks*8*(D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) heads*a.blocks*8*D*sizeof(float));
    const bool q8 = K->type == GGML_TYPE_Q8_0;
    if (q8) {
        amp_attn_wide_launch<amp_cache_q8, 2>(a, S, ctx.stream());
    } else if (D == 512) {
        amp_attn_wide_launch<amp_cache_f16, 4>(a, S, ctx.stream());
    } else {
        amp_attn_wide_launch<amp_cache_f16, 2>(a, S, ctx.stream());
    }
    static std::atomic_flag logged[3] = {};
    if (!logged[q8 ? 2 : D == 512].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_ATTN_WIDE] one-launch decode attention on a %s cache of %d-wide heads (%d x %d query heads, %d of %d cells in the window, %d stream(s), %d block(s) a head); "
                "GGML_CUDA_AMP_ATTN_WIDE=0 turns it off\n", ggml_type_name(K->type), (int) D, (int) Hkv, (int) (H/Hkv), (int) seen, (int) n_kv, (int) S, a.blocks);
    }
    return true;
}
