// See amp-mt.cuh.
#include "amp-mt.cuh"
#include "amp-mt-kernel.cuh"
#include "amp-mt-iq4.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static constexpr int AMP_MT_K_LONG = 12288; // values per row

static int amp_mt_min_cols() {
    static const int value = [] {
        const char * e = getenv("GGML_CUDA_AMP_MT");
        if (e && e[0]) {
            const int v = atoi(e);
            return v == 1 ? 2 : v;
        }
        return ggml_defaults_legacy() ? 0 : 2;
    }();
    return value;
}

// a set GGML_CUDA_AMP_MT also overrides the per-type minimum
static bool amp_mt_forced() {
    static const bool value = [] { const char * e = getenv("GGML_CUDA_AMP_MT"); return e && atoi(e) > 1; }();
    return value;
}

// IQ4_XS weights, at most so many rows: GGML_CUDA_AMP_MT_IQ4 (0, the default until measured: the other kernels)
static int amp_mt_iq4_rows() {
    static const int value = [] { const char * e = getenv("GGML_CUDA_AMP_MT_IQ4"); return e && *e && !ggml_defaults_legacy() ? atoi(e) == 1 ? AMP_MT_COLS : atoi(e) : 0; }();
    return value;
}

ggml_cuda_amp_fmt ggml_cuda_amp_mt_fmt(const ggml_type type) {
    return type == GGML_TYPE_IQ4_XS ? GGML_CUDA_AMP_FMT_IQ32 : GGML_CUDA_AMP_FMT_K64;
}

static bool amp_mt_q6_few() {
    static const bool value = [] { const char * e = getenv("GGML_CUDA_AMP_MT_Q6"); return !e || !e[0] || atoi(e) != 0; }();
    return value;
}

bool ggml_cuda_amp_mt_can(int device, const ggml_tensor * w, const ggml_tensor * x) {
    const int min_cols = amp_mt_min_cols();
    const int cc       = ggml_cuda_info().devices[device].cc;
    if (min_cols == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < 800 || cc >= 890) {
        return false;
    }
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K && !(w->type == GGML_TYPE_IQ4_XS && x->ne[1] <= amp_mt_iq4_rows())) {
        return false;
    }
    // Q6_K with 2 to 4 columns: GGML_CUDA_AMP_MT_Q6=0 leaves them to the generic kernel
    if (w->type == GGML_TYPE_Q6_K && x->ne[1] < 5 && !amp_mt_q6_few() && !amp_mt_forced()) {
        return false;
    }
    const size_t align = w->type == GGML_TYPE_Q6_K ? 2 : w->type == GGML_TYPE_IQ4_XS ? 8 : 16;
    return x->type == GGML_TYPE_F32 && x->ne[1] >= min_cols && x->ne[1] <= AMP_MT_COLS && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
        w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0] && w->ne[0] % 256 == 0 && w->ne[0] <= (1 << 20) && w->ne[1] >= 32 &&
        w->ne[1] < (1 << 28) && w->nb[0] == ggml_type_size(w->type) && w->nb[1] % align == 0 && (uintptr_t) w->data % (align == 2 ? 4 : 16) == 0 &&
        (uintptr_t) x->data % 16 == 0;
}

// Blocks of 16 rows and 8 warps. MB = 2: two of them on every SM, so the end of one is covered by the middle of the other.
template <typename T, int MB>
static void amp_mt_launch(const amp_mt_args & a, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((a.m + 15)/16, 1, 1), dim3(32, 8, 1), 0, stream);
    if (a.gate) {
        ggml_cuda_kernel_launch(amp_mt_kernel<T, 8, true,  1, MB>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_mt_kernel<T, 8, false, 1, MB>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Q4_K and Q5_K: with long rows two blocks per SM get in each other's way in L1, one is faster
template <typename C>
static void amp_mt_launch_k(const amp_mt_args & a, cudaStream_t stream) {
    if (a.K > AMP_MT_K_LONG) {
        amp_mt_launch<amp_mt_k<C>, 1>(a, stream);
    } else {
        amp_mt_launch<amp_mt_k<C>, 2>(a, stream);
    }
}

bool ggml_cuda_amp_mt_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion) {
    // borrowed scratch holds what the generic kernels need, not this activation
    if (ctx.scratch_borrowed || !ggml_cuda_amp_mt_can(ctx.device, src0, src1) || dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    amp_mt_args a{};
    a.x          = (const char *) src0->data;
    a.nbx        = src0->nb[1];
    a.dst        = (float *) dst->data;
    a.ld         = dst->nb[1]/sizeof(float);
    a.m          = (int) src0->ne[1];
    a.n          = (int) src1->ne[1];
    a.K          = (int) src0->ne[0];
    if (fusion) {
        if (fusion->x_scale || fusion->gate_scale || fusion->shared_up || fusion->shared_gate) {
            return false;
        }
        for (const ggml_tensor * b : { fusion->x_bias, fusion->gate_bias }) {
            if (b && (b->type != GGML_TYPE_F32 || ggml_nelements(b) != src0->ne[1] || !ggml_is_contiguous(b))) {
                return false;
            }
        }
        a.bias = fusion->x_bias ? (const float *) fusion->x_bias->data : nullptr;
        if (fusion->gate) {
            const ggml_tensor * g = fusion->gate;
            if (g->type != src0->type || !ggml_are_same_shape(g, src0) || !ggml_cuda_amp_mt_can(ctx.device, g, src1) ||
                    (fusion->glu_op != GGML_GLU_OP_SWIGLU && fusion->glu_op != GGML_GLU_OP_GEGLU)) {
                return false;
            }
            a.gate      = (const char *) g->data;
            a.nbg       = g->nb[1];
            a.gate_bias = fusion->gate_bias ? (const float *) fusion->gate_bias->data : nullptr;
            a.glu_op    = fusion->glu_op;
        }
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    a.act        = ggml_cuda_amp_act(ctx, src1, ggml_cuda_amp_mt_fmt(src0->type), local, ggml_cuda_amp_pf_rows(ctx.device, src0, fusion ? fusion->gate : nullptr));
    a.act_stride = ggml_cuda_amp_act_bytes(ggml_cuda_amp_mt_fmt(src0->type), a.K);
    switch (src0->type) {
        case GGML_TYPE_Q4_K: amp_mt_launch_k<amp_q4_k>(a, ctx.stream()); break;
        case GGML_TYPE_Q5_K: amp_mt_launch_k<amp_q5_k>(a, ctx.stream()); break;
        case GGML_TYPE_IQ4_XS: ggml_cuda_amp_mt_launch_iq4_xs(a, a.K > AMP_MT_K_LONG, ctx.stream()); break;
        case GGML_TYPE_Q6_K:
            if (a.n <= 4) {
                amp_mt_launch<amp_mt_q6_k<true>,  2>(a, ctx.stream());
            } else {
                amp_mt_launch<amp_mt_q6_k<false>, 2>(a, ctx.stream());
            }
            break;
        default: GGML_ABORT("amp-mt: unsupported weight type");
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MT] tensor-core mat-mul for 2 to 8 rows (first: %s, %d rows, K %d, %d columns); GGML_CUDA_AMP_MT=0 turns it off\n",
                ggml_type_name(src0->type), a.m, a.K, a.n);
    }
    return true;
}

bool ggml_cuda_amp_mt_group_on() {
    static const bool value = [] { const char * e = getenv("GGML_CUDA_AMP_MT_GROUP"); return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy(); }();
    return value;
}

int ggml_cuda_amp_mt_group_fits(const ggml_cuda_amp_mt_member * it, const int n, const ggml_tensor * x) {
    if (x->ne[0] > AMP_MT_K_LONG) {
        return 0;
    }
    ggml_type second = GGML_TYPE_COUNT;
    int k = 0;
    for (; k < std::min(n, AMP_MT_ITEMS) && it[k].w->type != GGML_TYPE_Q8_0; ++k) { // one type, or Q6_K beside Q4_K or Q5_K (V in the K_M files)
        const ggml_type t = it[k].w->type, t0 = it[0].w->type;
        if (t != t0 && (t == GGML_TYPE_IQ4_XS || t0 == GGML_TYPE_IQ4_XS)) { // another layout of the activation
            break;
        }
        if (t != t0 && t != second) {
            if (second != GGML_TYPE_COUNT || (t == GGML_TYPE_Q6_K) == (t0 == GGML_TYPE_Q6_K)) {
                break;
            }
            second = t;
        }
    }
    return k;
}

template <typename T, typename T2>
static void amp_mt_group_launch(const amp_mt_group_args & s, const int blocks, cudaStream_t stream) {
    ggml_cuda_kernel_launch(amp_mt_group_kernel<T, T2, 8, 2>, ggml_cuda_kernel_launch_params(dim3(blocks, 1, 1), dim3(32, 8, 1), 0, stream), s);
    CUDA_CHECK(cudaGetLastError());
}

template <typename Q6>
static void amp_mt_group_launch_types(const amp_mt_group_args & s, const ggml_type t, const bool mixed, const int blocks, cudaStream_t stream) {
    using Q4 = amp_mt_k<amp_q4_k>;
    using Q5 = amp_mt_k<amp_q5_k>;
    switch (t) {
        case GGML_TYPE_Q4_K: mixed ? amp_mt_group_launch<Q4, Q6>(s, blocks, stream) : amp_mt_group_launch<Q4, Q4>(s, blocks, stream); break;
        case GGML_TYPE_Q5_K: mixed ? amp_mt_group_launch<Q5, Q6>(s, blocks, stream) : amp_mt_group_launch<Q5, Q5>(s, blocks, stream); break;
        case GGML_TYPE_Q6_K: amp_mt_group_launch<Q6, Q6>(s, blocks, stream); break;
        default: GGML_ABORT("amp-mt: unsupported weight type");
    }
}

void ggml_cuda_amp_mt_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, const int n, const ggml_tensor * x) {
    ggml_type type = it[0].w->type; // of the two, the one that is not Q6_K
    bool mixed = false;
    for (int k = 1; k < n; ++k) {
        mixed |= it[k].w->type != it[0].w->type;
        type   = type == GGML_TYPE_Q6_K ? it[k].w->type : type;
    }
    amp_mt_group_args s{};
    s.a.K = (int) x->ne[0];
    s.a.n = (int) x->ne[1];
    int blocks = 0;
    for (int k = 0; k < AMP_MT_ITEMS; ++k) {
        if (k < n) {
            const ggml_tensor * w = it[k].w;
            const int m = (int) w->ne[1];
            blocks += (m + 15)/16;
            s.it[k] = { (const char *) w->data, w->nb[1], it[k].bias ? (const float *) it[k].bias->data : nullptr, (float *) it[k].dst->data, m, blocks, w->type != type };
        } else {
            s.it[k].end = blocks;
        }
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    s.a.act        = ggml_cuda_amp_act(ctx, x, ggml_cuda_amp_mt_fmt(type), local, ggml_cuda_amp_pf_rows(ctx.device, it[0].w));
    s.a.act_stride = ggml_cuda_amp_act_bytes(ggml_cuda_amp_mt_fmt(type), s.a.K);
    if (type == GGML_TYPE_IQ4_XS) {
        ggml_cuda_amp_mt_group_launch_iq4_xs(s, blocks, ctx.stream());
    } else if (s.a.n <= 4) {
        amp_mt_group_launch_types<amp_mt_q6_k<true>>(s, type, mixed, blocks, ctx.stream());
    } else {
        amp_mt_group_launch_types<amp_mt_q6_k<false>>(s, type, mixed, blocks, ctx.stream());
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MT_GROUP] %d mat-muls on the same %d rows in one launch (first: %s%s, %d rows, K %d); GGML_CUDA_AMP_MT_GROUP=0 keeps them apart\n",
                n, s.a.n, ggml_type_name(type), mixed ? " and q6_K" : "", (int) it[0].w->ne[1], s.a.K);
    }
}
