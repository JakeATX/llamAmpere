// See amp-sj.cuh: heads of 256 or 512, whose records hold one KV head
#include "amp-sj-many.cuh"
#include "amp-attn.cuh"
#include "amp-rot.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "kv-tier-buf.cuh"
#include "q8p.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

// The warps of a block go in teams, one for every 128 of the channels, and add up their scores (amp_attn_team). Everything else is the launch of amp-sj.cu
// MS: several users, each with cells, mask and descriptor of his own, or several tokens of one user

// most blocks per KV head of a user (with two KV heads of 256 or four of 512 that is still a block per SM), and how many the last one reads in one go
template <int SIDES> struct amp_sjw_blocks    { static constexpr int MOST = 40, ROUND = 20; };
template <>          struct amp_sjw_blocks<4> { static constexpr int MOST = 40, ROUND = 8;  };
static constexpr int AMP_SJW_BLOCKS_512 = 24; // heads of 512 get no more unless GGML_CUDA_AMP_SJ_BLOCKS asks for it

template <int SIDES, int fmt, bool MS, bool MAP = false>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_wide_kernel(const amp_sj_args a) {
    constexpr int D = SIDES*AMP_SJ_D;
    constexpr int W = AMP_ATTN_WARPS;
    constexpr int TEAMS = W/SIDES;
    constexpr int QB = 8*AMP_SJ_D*sizeof(float); // bytes that hold 8 queries' values of a side
    using R = amp_cache_q8<AMP_SJ_D>;
    const int hk   = blockIdx.y;
    const int st   = MS ? (int) blockIdx.z : 0;
    const int hs   = st*a.hkv + hk; // KV heads of all users
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int side = warp % SIDES;
    const int pair = warp/SIDES;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    __shared__ float smax[TEAMS][8];
    __shared__ float ssum[TEAMS][8];
    __shared__ __align__(16) typename amp_attn_team<SIDES>::slots slots;
    using sums = amp_attn_sums<AMP_SJ_D>;
    __shared__ __align__(16) char mem[sizeof(sums)]; // first the queries as each kind of run wants them, then the sums of the warps
    static_assert(sizeof(mem) >= 2*SIDES*QB);
    const amp_sj_user u = amp_sj_pick<MS>(a, st);
    // every team has a run of cells of its own: sealed ones or the others
    const amp_sj_cut c(a, u, TEAMS*a.blocks);
    const int run = TEAMS*b + pair;
    amp_attn_team<SIDES> team(slots);

    { // the queries in the basis of the cache, times scale
        float4 x[SIDES] = {};
        if (warp < a.r) {
            const float4 * at = (const float4 *) (a.q + (size_t) st*a.nbqt + (size_t) (hk*a.r + warp)*a.nbq) + lane;
#pragma unroll
            for (int e = 0; e < SIDES; ++e) {
                x[e] = __ldg(at + 32*e);
            }
        }
        amp_rotate_sides(x, lane);
#pragma unroll
        for (int e = 0; e < SIDES; ++e) {
            const float4 y = make_float4(x[e].x*a.scale, x[e].y*a.scale, x[e].z*a.scale, x[e].w*a.scale);
            if (TEAMS*b < c.nb) {
                ((float4 *) mem)[warp*(D/4) + 32*e + lane] = y;
            }
            if (TEAMS*(b + 1) > c.nb) {
                R::put_query(mem + (SIDES + e)*QB, warp, lane, y);
            }
        }
    }

    float bm = -INFINITY;
    sums & so = *(sums *) mem;
    __syncthreads();
    const auto maximum = [&] {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TEAMS; ++i) {
            bm = fmaxf(bm, smax[i][g]);
        }
    };
    if (run < c.nb) {
        ggml_cuda_mma::tile<16, 8, float> acc[AMP_SJ_TILES];
        float mx[2]  = { -FLT_MAX/2, -FLT_MAX/2 };
        float sum[2] = {};
        const float (* sq)[D] = (const float (*)[D]) (mem + side*AMP_SJ_D*sizeof(float));
        if constexpr (MAP) {
            const amp_sj_home<D> home(a.tier, hk, c.size, (size_t) a.hkv*c.size, hk == 0 && side == 0);
            amp_sj_records<false, D, true>(a, u.mask, sq, nullptr, c.table, 0, c.S, c.G, side, c.body*run/c.nb, c.body*(run + 1)/c.nb, team, acc, mx, sum, &home);
        } else {
            amp_sj_records<false, D>(a, u.mask, sq, a.body + (size_t) hk*c.size, c.table, (size_t) a.hkv*c.size, c.S, c.G, side, c.body*run/c.nb, c.body*(run + 1)/c.nb, team, acc, mx, sum);
        }
        if (lane < 4 && side == 0) {
            smax[pair][2*q]     = mx[0];
            smax[pair][2*q + 1] = mx[1];
        }
        maximum();
        float m2[2] = { -INFINITY, -INFINITY };
#pragma unroll
        for (int i = 0; i < TEAMS; ++i) {
            m2[0] = fmaxf(m2[0], smax[i][2*q]);
            m2[1] = fmaxf(m2[1], smax[i][2*q + 1]);
        }
        const float f[2] = { __expf(mx[0] - m2[0]), __expf(mx[1] - m2[1]) };
        amp_sj_put<AMP_SJ_D>(so, acc, f);
        if (lane < 4 && side == 0) {
            ssum[pair][2*q]     = sum[0]*f[0];
            ssum[pair][2*q + 1] = sum[1]*f[1];
        }
    } else {
        const char * kh = u.k + (size_t) hk*a.nbk2 + side*R::ROW;
        const char * vh = u.v + (size_t) hk*a.nbv2 + side*R::ROW;
        uint32_t qa[R::NQ][2];
#pragma unroll
        for (int s = 0; s < R::NQ; ++s) {
            R::get_query(qa[s], mem + (SIDES + side)*QB, g, s, q);
        }
        float o[R::NO][2] = {};
        float mx  = -INFINITY;
        float sum = 0.0f;
        const int t0 = c.rows*(run - c.nb)/c.nr;
        const int t1 = c.rows*(run - c.nb + 1)/c.nr;
        amp_attn_sum<R>(a, qa, 0, TEAMS*(t1 - t0), [&](const int t) { // it goes in steps of TEAMS
            const int p   = c.cell(t0 + t/TEAMS);
            const int row = c.row(p);
            return amp_attn_strip{ kh + (size_t) row*a.nbk1, vh + (size_t) row*a.nbv1, u.mask + p };
        }, team, g, q, o, mx, sum);
        if (q == 0 && side == 0) {
            smax[pair][g] = mx;
        }
        maximum();
        const float f = mx == -INFINITY ? 0.0f : expf(mx - bm);
        R::put_plain(so, warp, o, f, g, q);
        if (q == 0 && side == 0) {
            ssum[pair][g] = sum*f;
        }
    }
    __syncthreads();
    amp_attn_block_out<D, SIDES>(a, hs, b, bm, ssum, so);

    using most = amp_sjw_blocks<SIDES>;
    amp_attn_head_out<D, most::MOST, most::ROUND>(a, hs, [&](float4 (&x)[SIDES], const int qh, const int d4, const bool mine) { // one warp per query row
        amp_rotate_sides(x, d4);
        const int h = hk*a.r + qh;
#pragma unroll
        for (int e = 0; e < SIDES; ++e) {
            if (mine) {
                *((float4 *) (a.dst + (size_t) (st*a.heads + h)*D) + 32*e + d4) = x[e];
            }
            if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
                amp_act_store<fmt>(x[e], h*(D/4) + 32*e + d4, mine, a.act + st*a.act_stride, a.heads*D);
            }
        }
    });
    amp_pf_line(a.pf, ((st*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*W) + warp*32 + lane);
}

static int amp_sj_wide_mode() { // 1: heads of 256, 2: heads of 512, 4: 512 with several tokens, a read each; 8 and 16: 512 and 256 with several tokens, one read (amp-sj-many.cu)
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJ_WIDE");
        return e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 27;
    }();
    return mode;
}

// several tokens, or one with more than 8 query heads per KV head, with one read of the cache for all
static bool amp_sj_wide_many(const ggml_tensor * fa) {
    const ggml_tensor * q = fa->src[0];
    const ggml_tensor * k = fa->src[1];
    const ggml_tensor * v = fa->src[2];
    const int64_t   rows = q->ne[1]*q->ne[2]/k->ne[2];
    const uintptr_t al   = (uintptr_t) k->data | k->nb[1] | k->nb[2] | (uintptr_t) v->data | v->nb[1] | v->nb[2];
    // heads of 256: from about 160K cells read by tokens on the generic kernel is level or better (measured on an RTX 3090 at 300 W, 1,400 to 98,304 cells, 2 to 8 tokens)
    const bool wide = q->ne[0] == 4*AMP_SJ_D;
    return (amp_sj_wide_mode() & (wide ? 8 : 16)) && (wide || k->ne[1]*q->ne[1] <= 160*1024) && rows > 8 && rows <= 64 && al % 16 == 0;
}

bool ggml_cuda_amp_sj_wide_on(const int device) {
    return (amp_sj_wide_mode() & 31) != 0 && ggml_cuda_amp_sj_on(device);
}

// One query per head (or up to 8, each with its row of the mask) on an SJ-KVaRN 4/4 cache of 256- or 512-wide heads, whose node rotates queries and results itself
static bool amp_sj_wide_fits(const ggml_backend_cuda_context & ctx, const ggml_tensor * fa) {
    const ggml_tensor * q    = fa->src[0];
    const ggml_tensor * k    = fa->src[1];
    const ggml_tensor * v    = fa->src[2];
    const ggml_tensor * m    = fa->src[3];
    const ggml_tensor * body = fa->src[5];
    const ggml_tensor * desc = fa->src[6];
    if (m == nullptr || body == nullptr || desc == nullptr || fa->src[4] != nullptr) {
        return false;
    }
    for (int i = 7; i < GGML_MAX_SRC; ++i) {
        if (fa->src[i] != nullptr) {
            return false; // picked rows, LSA, log-sum-exp
        }
    }
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) fa->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) fa->op_params + 2, sizeof(float));
    const int32_t n_kv = ggml_get_op_params_i32(fa, 6);
    if (max_bias != 0.0f || softcap != 0.0f || n_kv <= 0 || n_kv % 16 != 0 || n_kv > (1 << 24)) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) {
        const int32_t p = ggml_get_op_params_i32(fa, i);
        const bool ok = i == 5 ? p == ((4 << 8) | 4) : i == GGML_SJKVARN_ROT_PARAM ? p == 256 : i == 6 || i == 12 /* users of the rows, a hint */ || p == 0 ||
            (i == GGML_FA_MASK_ARBITRARY_PARAM && p == GGML_FA_MASK_ARBITRARY_BIT);
        if (!ok) {
            return false;
        }
    }
    const int64_t D = q->ne[0], T = q->ne[1], H = q->ne[2], Hkv = k->ne[2];
    if ((D != 2*AMP_SJ_D && D != 4*AMP_SJ_D) || T > GGML_CUDA_AMP_SJ_USERS) {
        return false;
    }
    const bool wide = D == 4*AMP_SJ_D;
    if (H % Hkv != 0 || H/Hkv > 16) {
        return false;
    }
    if (H/Hkv > 8 ? !amp_sj_wide_many(fa) : T == 1 ? (amp_sj_wide_mode() & (wide ? 2 : 1)) == 0 : !amp_sj_wide_many(fa) && !(wide && (amp_sj_wide_mode() & 4))) {
        return false;
    }
    if (k->type != GGML_TYPE_Q8_0 /* F16: the generic kernel is faster */ || v->type != k->type || k->ne[0] != D || v->ne[0] != D || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
            v->ne[2] != Hkv || v->ne[1] != k->ne[1] || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != k->nb[0] || Hkv > AMP_SJ_MAX_HKV ||
            m->type != GGML_TYPE_F16 || m->ne[0] < n_kv || m->ne[1] < T || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(half) || q->type != GGML_TYPE_F32 ||
            q->nb[0] != sizeof(float) || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa) || body->type != GGML_TYPE_I8 || !ggml_is_contiguous(body) ||
            desc->type != GGML_TYPE_I32 || desc->ne[1] != 1) {
        return false;
    }
    const uintptr_t al    = (uintptr_t) q->data | (T > 1 ? q->nb[1] : 0) | q->nb[2] | (uintptr_t) fa->data | (uintptr_t) body->data;
    const uintptr_t al_kv = (uintptr_t) k->data | k->nb[1] | k->nb[2] | (uintptr_t) v->data | v->nb[1] | v->nb[2];
    if (al % 16 != 0 || al_kv % 8 != 0 || (uintptr_t) m->data % 4 != 0 || (T > 1 && m->nb[1] % 4 != 0)) {
        return false; // the low bits of body mark records that live elsewhere
    }
    if (ggml_cuda_kv_tier_direct_device(body) != ctx.device && (wide || !ggml_cuda_kv_tier_strips_of(ctx, body, (int) Hkv, nullptr))) {
        return false;
    }
    for (const ggml_tensor * t : { q, k, v, m, desc, fa }) {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        if (ggml_cuda_q8p_buffer_device(base->buffer) != ctx.device) {
            return false;
        }
    }
    return true;
}

template <int SIDES, bool MS>
static void amp_sj_wide_launch(const amp_sj_args & a, const ggml_cuda_kernel_launch_params & lp) {
    if constexpr (SIDES == 2) {
        if (a.tier.map) {
            if (a.act) {
                ggml_cuda_kernel_launch(amp_sj_wide_kernel<SIDES, GGML_CUDA_AMP_FMT_K64,  MS, true>, lp, a);
            } else {
                ggml_cuda_kernel_launch(amp_sj_wide_kernel<SIDES, GGML_CUDA_AMP_FMT_NONE, MS, true>, lp, a);
            }
            return;
        }
    }
    if (a.act) {
        ggml_cuda_kernel_launch(amp_sj_wide_kernel<SIDES, GGML_CUDA_AMP_FMT_K64,  MS>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sj_wide_kernel<SIDES, GGML_CUDA_AMP_FMT_NONE, MS>, lp, a);
    }
}

bool ggml_cuda_amp_sj_wide_fits(const ggml_backend_cuda_context & ctx, const ggml_tensor * const * fa, const int users) {
    if (!ggml_cuda_amp_sj_wide_on(ctx.device) || users > GGML_CUDA_AMP_SJ_USERS) {
        return false;
    }
    const ggml_tensor * f0 = fa[0];
    for (int s = 0; s < users; ++s) {
        const ggml_tensor * f = fa[s];
        if (!amp_sj_wide_fits(ctx, f) || (users > 1 && f->src[0]->ne[1] != 1)) {
            return false;
        }
        // one cache and one set of records, the users' rows and descriptors apart, their queries at equal distances
        if (s > 0 && (memcmp(f->op_params, f0->op_params, sizeof(float)) != 0 || f->src[5] != f0->src[5] || !ggml_are_same_shape(f->src[0], f0->src[0]) ||
                !ggml_are_same_stride(f->src[0], f0->src[0]) || f->src[1]->type != f0->src[1]->type || !ggml_are_same_shape(f->src[1], f0->src[1]) ||
                f->src[1]->nb[1] != f0->src[1]->nb[1] || f->src[1]->nb[2] != f0->src[1]->nb[2] || f->src[2]->nb[1] != f0->src[2]->nb[1] ||
                f->src[2]->nb[2] != f0->src[2]->nb[2] ||
                (const char *) f->src[0]->data - (const char *) f0->src[0]->data != s*((const char *) fa[1]->src[0]->data - (const char *) f0->src[0]->data))) {
            return false;
        }
    }
    return users*f0->src[0]->ne[1]*f0->src[1]->ne[2] <= AMP_SJ_MAX_HKV && (users == 1 || (const char *) fa[1]->src[0]->data > (const char *) f0->src[0]->data);
}

void ggml_cuda_amp_sj_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * const * fa, const int n_fa, ggml_tensor * out, char * act, const size_t act_stride,
        const ggml_cuda_amp_pf & pf) {
    const ggml_tensor * dst = fa[0];
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const int D      = (int) q->ne[0];
    const int tokens = (int) q->ne[1]; // > 1: of one user, who then counts as that many
    const int users  = n_fa*tokens;
    amp_sj_args a{};
    a.q    = (const char *) q->data;
    a.nbq  = q->nb[2];
    a.nbk1 = k->nb[1];
    a.nbk2 = k->nb[2];
    a.nbv1 = v->nb[1];
    a.nbv2 = v->nb[2];
    a.nbqt = tokens > 1 ? q->nb[1] : users > 1 ? (const char *) fa[1]->src[0]->data - (const char *) q->data : 0;
    a.dst  = (float *) out->data;
    a.body = (const char *) dst->src[5]->data;
    ggml_cuda_amp_sj_tier(ctx, dst->src[5], (int) k->ne[2], a);
    for (int s = 0; s < users; ++s) {
        const ggml_tensor * f = fa[tokens > 1 ? 0 : s];
        const half * mask = (const half *) ((const char *) f->src[3]->data + (tokens > 1 ? s*f->src[3]->nb[1] : 0));
        a.user[s] = { (const char *) f->src[1]->data, (const char *) f->src[2]->data, mask, (const int32_t *) f->src[6]->data,
                ggml_get_op_params_i32(f, 6) };
    }
    a.hkv   = (int) k->ne[2];
    a.heads = (int) q->ne[2];
    a.r     = a.heads/a.hkv;
    a.gqa   = a.r;
    a.tokens = 1;
    memcpy(&a.scale, dst->op_params, sizeof(float));
    if (n_fa == 1 ? amp_sj_wide_many(dst) : a.r > 8) {
        amp_sj_args m = a;
        m.tokens      = tokens;
        m.r           = a.r*tokens;
        m.mask_stride = dst->src[3]->nb[1]/sizeof(half);
        m.act         = act;
        m.act_stride  = act_stride;
        m.pf          = pf;
        ggml_cuda_amp_sj_many(ctx, m, D, n_fa);
        return;
    }
    // blocks and the price of a strip that is not sealed, measured (RTX 3090, 300 W) at 4,524, 7,600, 31,500 and 98,304 cells
    const bool deep = a.user[0].n_kv > 48*1024;
    static const int blocks   = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 0;  }();
    static const int ring     = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_RING");   return e && *e ? std::max(atoi(e), 1) : 0;  }();
    const int heads = a.hkv*users;
    const int per_card = blocks ? blocks : deep || D == 512 ? 80 : 64;
    a.blocks    = std::min(std::max((per_card + heads/2)/heads, 2), D != 512 ? amp_sjw_blocks<2>::MOST : blocks ? amp_sjw_blocks<4>::MOST : AMP_SJW_BLOCKS_512);
    a.ring_cost = ring ? ring : deep ? 5 : 3;
    a.act        = act;
    a.act_stride = act_stride;
    a.pf         = pf;
    a.count     = ggml_cuda_amp_attn_counters(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) heads*a.blocks*8*(D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) heads*a.blocks*8*D*sizeof(float));
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, users), dim3(32, AMP_ATTN_WARPS, 1), 0, ctx.stream());
    if (D == 512) {
        users > 1 ? amp_sj_wide_launch<4, true>(a, lp) : amp_sj_wide_launch<4, false>(a, lp);
    } else {
        users > 1 ? amp_sj_wide_launch<2, true>(a, lp) : amp_sj_wide_launch<2, false>(a, lp);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged[2][GGML_CUDA_AMP_SJ_USERS + 1] = {}; // a line for every number of users: that they were joined shows nowhere else
    if (!logged[D == 512][tokens > 1 ? 0 : users].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ_WIDE] one-launch decode attention on an SJ-KVaRN 4/4 cache of %d-wide heads (%d KV heads x %d, %d user(s), %d token(s), %d cells); "
                "GGML_CUDA_AMP_SJ_WIDE=0 turns it off\n", D, a.hkv, a.r, n_fa, tokens, a.user[0].n_kv);
    }
}

bool ggml_cuda_amp_sj_wide_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_amp_sj_wide_fits(ctx, &dst, 1)) {
        return false;
    }
    char * act = nullptr;
    size_t act_stride = 0;
    ggml_cuda_amp_pf pf{};
    ggml_cuda_amp_attn_take(ctx, dst, act, act_stride, pf);
    ggml_cuda_amp_sj_wide(ctx, &dst, 1, dst, act, act_stride, pf);
    return true;
}
