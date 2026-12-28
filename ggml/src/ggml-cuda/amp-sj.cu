// See amp-sj.cuh
#include "amp-sj-kernel.cuh"
#include "amp-sj-many.cuh"
#include "amp-rot.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "ggml-inksjd128.h"
#include "kv-tier-buf.cuh"
#include "q8p.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <type_traits>

template <template <int> class ring, int fmt, bool MT, bool MS, bool MAP = false>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_kernel(const amp_sj_args a) {
    using R = ring<AMP_SJ_D>;
    constexpr int D = AMP_SJ_D;
    constexpr int W = AMP_ATTN_WARPS;
    const int hk   = blockIdx.y;
    const int st   = MS ? (int) blockIdx.z : 0;
    const int side = hk & 1;
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    __shared__ float smax[W][8];
    __shared__ float ssum[W][8];
    using sums = amp_attn_sums<D>;
    __shared__ __align__(16) char mem[sizeof(sums)]; // first the queries as each kind of run wants them, then the sums of the warps
    constexpr int QROWS = 8*D*sizeof(float);
    const amp_sj_user u = amp_sj_pick<MS>(a, st);

    // every warp has a run of cells of its own: sealed ones or the others
    const amp_sj_cut c(a, u, W*a.blocks);
    const int run = W*b + warp;
    amp_attn_team<1> team;

    { // the queries in the basis of the cache, times scale
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (warp < a.r) {
            x = __ldg((const float4 *) (a.q + (size_t) (st*a.tokens + warp/a.gqa)*a.nbqt + (size_t) (hk*a.gqa + warp%a.gqa)*a.nbq) + lane);
        }
        x = amp_rotate<0>(x, lane);
        x = make_float4(x.x*a.scale, x.y*a.scale, x.z*a.scale, x.w*a.scale);
        if (W*b < c.nb) {
            ((float4 *) mem)[warp*(D/4) + lane] = x;
        }
        if (W*(b + 1) > c.nb) {
            R::put_query(mem + QROWS, warp, lane, x);
        }
    }

    float bm = -INFINITY;
    sums & so = *(sums *) mem;
    __syncthreads();
    const auto maximum = [&] {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < W; ++i) {
            bm = fmaxf(bm, smax[i][g]);
        }
    };
    if (run < c.nb) {
        ggml_cuda_mma::tile<16, 8, float> acc[AMP_SJ_TILES];
        float mx[2]  = { -FLT_MAX/2, -FLT_MAX/2 };
        float sum[2] = {};
        const float (* sq)[D] = (const float (*)[D]) mem;
        const char * recs = a.body + (size_t) (hk >> 1)*c.size;
        if constexpr (MAP) {
            const amp_sj_home<2*D> home(a.tier, hk >> 1, c.size, (size_t) (a.hkv/2)*c.size, hk == 0);
            amp_sj_records<MT, 2*D, true>(a, u.mask, sq, nullptr, c.table, 0, c.S, c.G, side, c.body*run/c.nb, c.body*(run + 1)/c.nb, team, acc, mx, sum, &home);
        } else {
            amp_sj_records<MT>(a, u.mask, sq, recs, c.table, (size_t) (a.hkv/2)*c.size, c.S, c.G, side, c.body*run/c.nb, c.body*(run + 1)/c.nb, team, acc, mx, sum);
        }
        if (lane < 4) {
            smax[warp][2*q]     = mx[0];
            smax[warp][2*q + 1] = mx[1];
        }
        maximum();
        float m2[2] = { -INFINITY, -INFINITY };
#pragma unroll
        for (int i = 0; i < W; ++i) {
            m2[0] = fmaxf(m2[0], smax[i][2*q]);
            m2[1] = fmaxf(m2[1], smax[i][2*q + 1]);
        }
        const float f[2] = { __expf(mx[0] - m2[0]), __expf(mx[1] - m2[1]) };
        amp_sj_put<D>(so, acc, f);
        if (lane < 4) {
            ssum[warp][2*q]     = sum[0]*f[0];
            ssum[warp][2*q + 1] = sum[1]*f[1];
        }
    } else {
        const size_t half_k = side*R::ROW;
        const char * kh = u.k + (size_t) (hk >> 1)*a.nbk2 + half_k;
        const char * vh = u.v + (size_t) (hk >> 1)*a.nbv2 + half_k;
        const half * mh = u.mask + (size_t) (g < a.r ? g/a.gqa : 0)*a.mask_stride;
        uint32_t qa[R::NQ][2];
#pragma unroll
        for (int s = 0; s < R::NQ; ++s) {
            R::get_query(qa[s], mem + QROWS, g, s, q);
        }
        float o[R::NO][2] = {};
        float mx  = -INFINITY;
        float sum = 0.0f;
        const int t0 = c.rows*(run - c.nb)/c.nr;
        const int t1 = c.rows*(run - c.nb + 1)/c.nr;
        amp_attn_sum<R>(a, qa, 0, W*(t1 - t0), [&](const int t) { // it goes in steps of W
            const int p   = c.cell(t0 + t/W);
            const int row = c.row(p);
            return amp_attn_strip{ kh + (size_t) row*a.nbk1, vh + (size_t) row*a.nbv1, mh + p };
        }, team, g, q, o, mx, sum);
        if (q == 0) {
            smax[warp][g] = mx;
        }
        maximum();
        const float f = mx == -INFINITY ? 0.0f : expf(mx - bm);
        if constexpr (std::is_same<typename R::sums, sums>::value) {
            R::put(so, warp, o, f, g, q);
        } else {
            R::put_plain(so, warp, o, f, g, q);
        }
        if (q == 0) {
            ssum[warp][g] = sum*f;
        }
    }
    __syncthreads();
    amp_attn_block_out<D>(a, st*a.hkv + hk, b, bm, ssum, so);

    amp_attn_head_out<D>(a, st*a.hkv + hk, [&](const float4 (&v)[1], const int qh, const int d4, const bool mine) { // one warp per query row
        const float4 x = amp_rotate<1>(v[0], d4);
        const int t = qh/a.gqa;
        const int h = hk*a.gqa + qh - t*a.gqa;
        if (mine) {
            *((float4 *) (a.dst + (size_t) ((st*a.tokens + t)*a.heads + h)*D) + d4) = x;
        }
        if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
            amp_act_store<fmt>(x, h*(D/4) + d4, mine, a.act + (st*a.tokens + (mine ? t : 0))*a.act_stride, a.heads*D);
        }
    });
    amp_pf_line(a.pf, ((st*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*W) + warp*32 + lane);
}

bool ggml_cuda_amp_sj_balanced() {
    if ((ggml_sj_kvarn_vcenter_flags() & 1) == 0) {
        return true;
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ] SJ-KVaRN records with a centred V: the one-launch kernels do not know them and stay off\n");
    }
    return false;
}

void ggml_cuda_amp_sj_tier(const ggml_backend_cuda_context & ctx, const ggml_tensor * body, const int heads, amp_sj_args & a) {
    static std::atomic_flag logged = {};
    if (ggml_cuda_kv_tier_strips_of(ctx, body, heads, &a.tier) && !logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ_TIER] one-launch decode attention on an SJ-KVaRN 4/4 cache of which the card holds a part (%d heads per record): the kernel reads the rest in "
                "host memory, and before the next graph that gets a place on the card; GGML_CUDA_AMP_SJ_TIER=0 turns it off\n", heads);
    }
}

bool ggml_cuda_amp_sj_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJ");
        return !e || !*e ? !ggml_defaults_legacy() : atoi(e) != 0;
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return on && ampere_mma_available(cc) && cc >= 800 && cc < 890 && ggml_cuda_amp_sj_balanced();
}

// one user's part of the run
static bool amp_sj_user_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run, const ggml_tensor * fa) {
    const ggml_tensor * q    = run.q;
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
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) fa->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) fa->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) fa->op_params + 2, sizeof(float));
    const int32_t n_kv = ggml_get_op_params_i32(fa, 6);
    if (max_bias != 0.0f || softcap != 0.0f || ggml_get_op_params_i32(fa, 5) != ((4 << 8) | 4) || n_kv <= 0 || n_kv % 16 != 0 || n_kv > (1 << 24) ||
            ggml_get_op_params_i32(fa, 7) != 0) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) {
        int32_t p = ggml_get_op_params_i32(fa, i);
        if (i == GGML_INK_SJ_D128_PARAM && ggml_flash_attn_ext_is_ink_sj_d128(fa)) { // says what this launch is about: pairs of 128 in the basis of the cache
            if (!ggml_flash_attn_ext_is_ink_sj_d128_basis128(fa) || ggml_flash_attn_ext_is_ink_sj_d128_kplain(fa)) {
                return false;
            }
            p &= ~(GGML_INK_SJ_D128_MASK | GGML_INK_SJ_D128_BASIS128_BIT);
        }
        if (p == 0 || i == 5 || i == 6 || i == GGML_INKSJ_PARAM || i == 12 /* users of the rows, a hint */) {
            continue;
        }
        if (i != GGML_FA_MASK_ARBITRARY_PARAM || p != GGML_FA_MASK_ARBITRARY_BIT) {
            return false;
        }
    }
    const int64_t H = run.H, T = run.T, P = k->ne[2], Hkv = 2*P;
    const bool    q8 = k->type == GGML_TYPE_Q8_0;
    const int64_t rows = !q8 || !ggml_cuda_amp_sj_many_pairs() ? 8 : run.users == 1 ? 128 : ggml_cuda_amp_sj_many_users_rows(); // that one KV head may have
    if ((!q8 && k->type != GGML_TYPE_F16) || v->type != k->type || k->ne[0] != 2*AMP_SJ_D || v->ne[0] != 2*AMP_SJ_D || k->ne[3] != 1 || v->ne[3] != 1 ||
            v->ne[2] != P || v->ne[1] != k->ne[1] || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != k->nb[0] || H % Hkv != 0 || H/Hkv*T > rows ||
            run.users*Hkv > AMP_SJ_MAX_HKV || m->type != GGML_TYPE_F16 || m->ne[0] < n_kv || m->ne[1] < T || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(half) ||
            q->type != GGML_TYPE_F32 || q->nb[0] != sizeof(float) || run.dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(run.dst) ||
            body->type != GGML_TYPE_I8 || !ggml_is_contiguous(body) || desc->type != GGML_TYPE_I32 || desc->ne[1] != 1) {
        return false;
    }
    const uintptr_t al    = (uintptr_t) q->data | q->nb[2] | (q->ne[3] > 1 ? q->nb[3] : 0) | (uintptr_t) run.dst->data | (uintptr_t) body->data;
    const uintptr_t al_kv = (uintptr_t) k->data | k->nb[1] | k->nb[2] | (uintptr_t) v->data | v->nb[1] | v->nb[2];
    if (al % 16 != 0 || al_kv % (q8 ? 8 : 16) != 0 || (uintptr_t) m->data % 4 != 0) {
        return false; // the low bits of body mark records that live elsewhere
    }
    if (ggml_cuda_kv_tier_direct_device(body) != ctx.device && (!q8 || ggml_cuda_amp_dec_old() || !ggml_cuda_kv_tier_strips_of(ctx, body, (int) P, nullptr))) {
        return false;
    }
    for (const ggml_tensor * t : { q, k, v, m, desc, (const ggml_tensor *) run.dst }) {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        if (ggml_cuda_q8p_buffer_device(base->buffer) != ctx.device) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_amp_sj_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run) {
    if (!ggml_cuda_amp_sj_on(ctx.device)) {
        return false;
    }
    const ggml_tensor * f0 = run.fa[0];
    for (int s = 0; s < run.users; ++s) {
        const ggml_tensor * fa = run.fa[s];
        if (!amp_sj_user_fits(ctx, run, fa)) {
            return false;
        }
        // one cache and one set of records, the users' rows and descriptors apart
        if (memcmp(fa->op_params, f0->op_params, sizeof(float)) != 0 || fa->src[5] != f0->src[5] || fa->src[1]->type != f0->src[1]->type ||
                !ggml_are_same_shape(fa->src[1], f0->src[1]) || fa->src[1]->nb[1] != f0->src[1]->nb[1] || fa->src[1]->nb[2] != f0->src[1]->nb[2] ||
                fa->src[2]->nb[1] != f0->src[2]->nb[1] || fa->src[2]->nb[2] != f0->src[2]->nb[2] || (run.T > 1 && fa->src[3]->nb[1] != f0->src[3]->nb[1])) {
            return false;
        }
    }
    return true;
}

template <template <int> class ring, bool MT, bool MS>
static void amp_sj_launch_fmt(const amp_sj_args & a, const ggml_cuda_kernel_launch_params & lp) {
    if constexpr (std::is_same<ring<AMP_SJ_D>, amp_cache_q8<AMP_SJ_D>>::value) {
        if (a.tier.map) {
            if (a.act) {
                ggml_cuda_kernel_launch(amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_K64,  MT, MS, true>, lp, a);
            } else {
                ggml_cuda_kernel_launch(amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_NONE, MT, MS, true>, lp, a);
            }
            return;
        }
    }
    if (a.act) {
        ggml_cuda_kernel_launch(amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_K64,  MT, MS>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_NONE, MT, MS>, lp, a);
    }
}

template <template <int> class ring>
static void amp_sj_launch(const amp_sj_args & a, const bool mt, const bool ms, const ggml_cuda_kernel_launch_params & lp) {
    if (mt) {
        ms ? amp_sj_launch_fmt<ring, true,  true>(a, lp) : amp_sj_launch_fmt<ring, true,  false>(a, lp);
    } else {
        ms ? amp_sj_launch_fmt<ring, false, true>(a, lp) : amp_sj_launch_fmt<ring, false, false>(a, lp);
    }
}

void ggml_cuda_amp_sj(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run, char * act, const size_t act_stride, const ggml_cuda_amp_pf & pf) {
    const ggml_tensor * fa = run.fa[0];
    const ggml_tensor * k  = fa->src[1];
    const ggml_tensor * v  = fa->src[2];
    const bool q8 = k->type == GGML_TYPE_Q8_0;
    amp_sj_args a{};
    a.q    = (const char *) run.q->data;
    a.nbq  = run.q->nb[2];
    a.nbqt = run.q->nb[3];
    a.nbk1 = k->nb[1];
    a.nbk2 = k->nb[2];
    a.nbv1 = v->nb[1];
    a.nbv2 = v->nb[2];
    a.mask_stride = fa->src[3]->nb[1]/sizeof(half);
    a.dst  = (float *) run.dst->data;
    a.body = (const char *) fa->src[5]->data;
    ggml_cuda_amp_sj_tier(ctx, fa->src[5], (int) k->ne[2], a);
    for (int s = 0; s < run.users; ++s) {
        const ggml_tensor * f = run.fa[s];
        a.user[s] = { (const char *) f->src[1]->data, (const char *) f->src[2]->data, (const half *) f->src[3]->data, (const int32_t *) f->src[6]->data,
                ggml_get_op_params_i32(f, 6) };
    }
    a.hkv  = (int) (2*k->ne[2]);
    a.gqa  = (int) (run.H/a.hkv);
    a.tokens = (int) run.T;
    a.r    = (int) (a.gqa*run.T);
    a.heads = (int) run.H;
    memcpy(&a.scale, fa->op_params, sizeof(float));
    a.act        = act;
    a.act_stride = act_stride;
    a.pf         = pf;
    if (a.r > 8) {
        ggml_cuda_amp_sj_many(ctx, a, AMP_SJ_D, (int) run.users);
        return;
    }
    static const int per_card = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 64; }();
    static const int ring     = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_RING");   return e && *e ? std::max(atoi(e), 1) : 0;  }();
    const int heads = a.hkv*(int) run.users;
    a.blocks    = std::min(std::max((per_card + heads/2)/heads, 2), AMP_ATTN_BLOCKS);
    a.ring_cost = ring ? ring : (q8 ? 4 : 8);
    a.count      = ggml_cuda_amp_attn_counters(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) heads*a.blocks*8*(AMP_SJ_D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) heads*a.blocks*8*AMP_SJ_D*sizeof(float));
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, run.users), dim3(32, AMP_ATTN_WARPS, 1), 0, ctx.stream());
    if (ggml_cuda_amp_dec_old()) {
        ggml_cuda_amp_sj_launch_old(a, q8, run.T > 1, run.users > 1, lp);
    } else if (q8) {
        amp_sj_launch<amp_cache_q8>(a, run.T > 1, run.users > 1, lp);
    } else {
        amp_sj_launch<amp_cache_f16>(a, run.T > 1, run.users > 1, lp);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged[GGML_CUDA_AMP_SJ_USERS + 1] = {}; // a line for every number of users
    if (!logged[run.users].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ] one-launch decode attention on an SJ-KVaRN 4/4 cache of 128-wide head pairs (%d KV heads x %d, %d user(s), %d token(s), %d cells, %s in "
                "front of the records); GGML_CUDA_AMP_SJ=0 turns it off\n", a.hkv, a.gqa, (int) run.users, (int) run.T, a.user[0].n_kv, ggml_type_name(k->type));
    }
}
