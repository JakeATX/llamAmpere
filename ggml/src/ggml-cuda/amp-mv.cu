// See amp-mv.cuh.
#include "amp-mv-kernel.cuh"
#include "amp-n32-types.cuh"
#include "ggml-defaults.h"
#include "mmvq.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_amp_mv_on(int device) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_MV");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (mode == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return false;
    }
    return mode > 0 || (cc >= 800 && cc < 890);
}

static int amp_bits(const char * name) {
    const char * e = getenv(name); // off until measured
    return e && *e && !ggml_defaults_legacy() ? atoi(e) : 0;
}

bool ggml_cuda_amp_n32_on(const int part) {
    static const int bits = amp_bits("GGML_CUDA_AMP_N32");
    return (bits & part) != 0;
}

bool ggml_cuda_amp_halves_on(const int part) {
    static const int bits = amp_bits("GGML_CUDA_AMP_HALVES");
    return (bits & part) != 0;
}

void ggml_cuda_amp_n32_log(const ggml_type type, const int64_t K, const char * what) {
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if ((type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || (type == GGML_TYPE_Q4_0 && K % 256 != 0)) &&
            !logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_N32] one-launch %s of blocks of 32 values (first: %s, K %lld); GGML_CUDA_AMP_N32=0 turns them off\n", what, ggml_type_name(type), (long long) K);
    }
}

int64_t ggml_cuda_amp_mv_unit(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q8_0: return 32;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: return ggml_cuda_amp_n32_on() ? 32 : 256;
        default:             return 256;
    }
}

ggml_cuda_amp_fmt ggml_cuda_amp_mv_fmt(ggml_type type, int64_t K) {
    static const bool low_bit = [] {
        const char * e = getenv("GGML_CUDA_AMP_MV_LB");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool codebook = [] {
        const char * e = getenv("GGML_CUDA_AMP_MV_CB");
        return e == nullptr || atoi(e) != 0;
    }();
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S: return codebook ? GGML_CUDA_AMP_FMT_B32 : GGML_CUDA_AMP_FMT_NONE;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K: return low_bit ? GGML_CUDA_AMP_FMT_K128 : GGML_CUDA_AMP_FMT_NONE;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K: return GGML_CUDA_AMP_FMT_K64;
        case GGML_TYPE_Q8_0: return K % 256 == 0 ? GGML_CUDA_AMP_FMT_B34 : GGML_CUDA_AMP_FMT_B32;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4: return GGML_CUDA_AMP_FMT_IQ32;
        case GGML_TYPE_Q4_0: return K % 256 == 0 || !ggml_cuda_amp_n32_on() ? GGML_CUDA_AMP_FMT_N18_LH : GGML_CUDA_AMP_FMT_B32;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: return ggml_cuda_amp_n32_on() ? GGML_CUDA_AMP_FMT_B32 : GGML_CUDA_AMP_FMT_NONE;
        case GGML_TYPE_IQ4_NL: return GGML_CUDA_AMP_FMT_N18_IL;
        default:             return GGML_CUDA_AMP_FMT_NONE;
    }
}

size_t ggml_cuda_amp_act_bytes(ggml_cuda_amp_fmt fmt, int64_t K) {
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_K64: return (size_t) K + (size_t) K/64*sizeof(float4);
        case GGML_CUDA_AMP_FMT_B34: return (size_t) K/32*(40 + sizeof(float));
        case GGML_CUDA_AMP_FMT_IQ32: return GGML_PAD((size_t) K + (size_t) K/32*sizeof(float), 16);
        case GGML_CUDA_AMP_FMT_N18_LH: return (size_t) K/32*(48 + sizeof(float2));
        case GGML_CUDA_AMP_FMT_N18_IL: return (size_t) K/32*(48 + sizeof(float));
        case GGML_CUDA_AMP_FMT_K128: return (size_t) K + (size_t) K/256*96;
        case GGML_CUDA_AMP_FMT_B32: return GGML_PAD((size_t) K + (size_t) K/32*sizeof(float2), 16);
        case GGML_CUDA_AMP_FMT_F16: return GGML_PAD((size_t) K*sizeof(uint16_t) + (size_t) K/256*sizeof(float), 16);
        case GGML_CUDA_AMP_FMT_F32: return (size_t) K*sizeof(float);
        default:                    return 0;
    }
}

bool ggml_cuda_amp_mv_can(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x) {
    // borrowed scratch holds what the generic kernels need, not these activations
    if (ctx.scratch_borrowed || !ggml_cuda_amp_mv_on(ctx.device) || ggml_cuda_amp_mv_fmt(w->type, w->ne[0]) == GGML_CUDA_AMP_FMT_NONE) {
        return false;
    }
    // weight rows on 16 bytes (Q4_K, Q5_K) or 8 bytes, 4 for Q2_K; Q3_K, Q6_K, the codebook types and Q8_0 rows of any length take any row, MXFP4 any byte
    const size_t align = w->type == GGML_TYPE_MXFP4 ? 1 : w->type == GGML_TYPE_Q5_1 ? 8 : w->type == GGML_TYPE_Q4_1 ? 4 : w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q3_K || ggml_cuda_amp_mv_fmt(w->type, w->ne[0]) == GGML_CUDA_AMP_FMT_B32 ? 2 : w->type == GGML_TYPE_Q2_K ? 4 : w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ? 16 : 8;
    return x->type == GGML_TYPE_F32 && x->ne[1] == 1 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
        w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0] && w->ne[0] % ggml_cuda_amp_mv_unit(w->type) == 0 && w->ne[0] <= (1 << 20) &&
        w->ne[1] > 0 && w->ne[1] < (1 << 28) && w->nb[0] == ggml_type_size(w->type) && w->nb[1] % align == 0 &&
        (uintptr_t) w->data % (align < 4 ? 4 : align) == 0 && (uintptr_t) x->data % 16 == 0; // the activation is read 4 values at a time
}

static int64_t amp_act_tag(ggml_cuda_amp_fmt fmt, int64_t K, int64_t n) {
    return -(((int64_t) fmt << 40) | (n << 32) | K); // the cache keys other layouts by a positive padded K or by -K
}

char * ggml_cuda_amp_act_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_cuda_amp_fmt fmt) {
    const int64_t n = ggml_nrows(x);
    const size_t bytes = n*ggml_cuda_amp_act_bytes(fmt, x->ne[0]);
    return ggml_cuda_q8_cacheable(ctx, bytes) ?
        ggml_cuda_q8_cache_claim(ctx, x, GGML_TYPE_Q4_K, bytes, amp_act_tag(fmt, x->ne[0], n)) : nullptr;
}

char * ggml_cuda_amp_act(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_cuda_amp_fmt fmt,
                         ggml_cuda_pool_alloc<char> & local, const ggml_cuda_amp_pf & pf) {
    const int64_t n = ggml_nrows(x);
    const size_t bytes = n*ggml_cuda_amp_act_bytes(fmt, x->ne[0]);
    char * act = nullptr;
    if (ggml_cuda_q8_cacheable(ctx, bytes)) {
        act = ggml_cuda_q8_cache_lookup(ctx, x, GGML_TYPE_Q4_K, bytes, amp_act_tag(fmt, x->ne[0], n));
        if (act != nullptr) {
            return act;
        }
        act = ggml_cuda_amp_act_claim(ctx, x, fmt);
    } else {
        act = local.alloc(bytes);
    }
    ggml_cuda_amp_pf_set(pf);
    ggml_cuda_amp_quantize((const float *) x->data, act, fmt, x->ne[0], n, ctx.stream());
    return act;
}

template <typename C>
static void amp_mv_launch(amp_mv_args & a, const char * act, const int64_t K, const size_t row_bytes, const ggml_glu_op glu_op,
                          const float glu_limit, cudaStream_t stream) {
    constexpr int  P  = amp_mv_warps<C>();
    constexpr bool cb = C::fmt == GGML_CUDA_AMP_FMT_B32 && C::qk == 256; // codebook types: four rows, or two with their gate rows, share one copy of the table
    // plain products: two rows per block pay up to about 8K columns; longer rows are limited by the reads alone (RTX 3090, 300 W, under load)
    static const bool pair_on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MV_PAIR");
        return e == nullptr || atoi(e) != 0;
    }();
    constexpr bool lb = C::fmt == GGML_CUDA_AMP_FMT_K128; // Q2_K and Q3_K: also two rows with their gate rows (2 to 5% on gate + up)
    const bool glu  = a.m[0].gate != nullptr;
    const bool pair = !cb && pair_on && (glu ? lb : K <= 8192);
    const int  R    = cb ? (glu ? 2 : 4) : (pair ? 2 : 1);
    uint32_t blk = 0;
    for (int i = 0; i < a.n; ++i) {
        blk += (a.m[i].nrows + R - 1)/R;
        a.m[i].blk_end = blk;
    }
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    GGML_ASSERT(!glu || a.n == 1);
    if constexpr (cb || lb) {
        if (glu && R == 2) {
            if (glu_op == GGML_GLU_OP_SWIGLU) {
                ggml_cuda_kernel_launch(amp_mv_rows_kernel<C, P, 2, 1, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
            } else {
                ggml_cuda_kernel_launch(amp_mv_rows_kernel<C, P, 2, 2, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    // gate + up of Q6_K, and of Q5_K with long rows: two warps per block, 1 to 2.6% faster than four
    if constexpr (C::type == GGML_TYPE_Q5_K || C::type == GGML_TYPE_Q6_K) {
        if (glu && glu_op == GGML_GLU_OP_SWIGLU && pair_on && (C::type == GGML_TYPE_Q6_K || K > 4096)) {
            const ggml_cuda_kernel_launch_params lp2(dim3(blk, 1, 1), dim3(32, 2, 1), 0, stream);
            ggml_cuda_kernel_launch(amp_mv_kernel<C, 2, 1, false>, lp2, a, act, (int) K, row_bytes, glu_op, glu_limit);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (cb) {
        if (a.n == 1) {
            ggml_cuda_kernel_launch(amp_mv_rows_kernel<C, P, 4, 0, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
        } else {
            ggml_cuda_kernel_launch(amp_mv_rows_kernel<C, P, 4, 0, true>,  lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
        }
    } else if (pair) {
        if (a.n == 1) {
            ggml_cuda_kernel_launch(amp_mv_rows_kernel<C, P, 2, 0, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
        } else {
            ggml_cuda_kernel_launch(amp_mv_rows_kernel<C, P, 2, 0, true>,  lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
        }
    } else if (glu) {
        if (glu_op == GGML_GLU_OP_SWIGLU) {
            ggml_cuda_kernel_launch(amp_mv_kernel<C, P, 1, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
        } else {
            ggml_cuda_kernel_launch(amp_mv_kernel<C, P, 2, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
        }
    } else if (a.n == 1) {
        ggml_cuda_kernel_launch(amp_mv_kernel<C, P, 0, false>, lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
    } else {
        ggml_cuda_kernel_launch(amp_mv_kernel<C, P, 0, true>,  lp, a, act, (int) K, row_bytes, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void amp_mv_launch_type(const ggml_type type, amp_mv_args & a, const char * act, const int64_t K, const size_t row_bytes,
                               const ggml_glu_op glu_op, const float glu_limit, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: amp_mv_launch<amp_iq2_xxs>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ2_XS: amp_mv_launch<amp_iq2_xs>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ2_S: amp_mv_launch<amp_iq2_s>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ3_XXS: amp_mv_launch<amp_iq3_xxs>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ3_S: amp_mv_launch<amp_iq3_s>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q2_K: amp_mv_launch<amp_q2_k>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q3_K: amp_mv_launch<amp_q3_k>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q4_K: amp_mv_launch<amp_q4_k>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q5_K: amp_mv_launch<amp_q5_k>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q6_K: amp_mv_launch<amp_q6_k>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_IQ4_XS: amp_mv_launch<amp_iq4_xs>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q8_0:
            if (K % 256 == 0) {
                amp_mv_launch<amp_q8_0>(a, act, K, row_bytes, glu_op, glu_limit, stream);
            } else {
                amp_mv_launch<amp_q8_0u>(a, act, K, row_bytes, glu_op, glu_limit, stream);
            }
            break;
        case GGML_TYPE_MXFP4: amp_mv_launch<amp_mxfp4>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        case GGML_TYPE_Q4_0:
            if (K % 256 == 0) {
                amp_mv_launch<amp_q4_0>(a, act, K, row_bytes, glu_op, glu_limit, stream);
            } else {
                amp_mv_launch<amp_q4_0u>(a, act, K, row_bytes, glu_op, glu_limit, stream);
            }
            break;
#define AMP_MV_CASE(T, C) case T: amp_mv_launch<C>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        AMP_N32_TYPES(AMP_MV_CASE)
#undef AMP_MV_CASE
        case GGML_TYPE_IQ4_NL: amp_mv_launch<amp_iq4_nl>(a, act, K, row_bytes, glu_op, glu_limit, stream); break;
        default: GGML_ABORT("amp-mv: unsupported weight type");
    }
    ggml_cuda_amp_n32_log(type, K, "mat-vecs");
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MV] wide-load one-column mat-vecs (first: %s, K %lld, %d matrices); GGML_CUDA_AMP_MV=0 turns them off\n",
                ggml_type_name(type), (long long) K, a.n);
    }
}

bool ggml_cuda_amp_glu_types(ggml_type up, ggml_type gate, ggml_glu_op glu_op) {
    return up == gate || (glu_op == GGML_GLU_OP_SWIGLU && ggml_cuda_amp_mv_fmt(up, 256) == GGML_CUDA_AMP_FMT_K64 && ggml_cuda_amp_mv_fmt(gate, 256) == GGML_CUDA_AMP_FMT_K64);
}

bool ggml_cuda_amp_mv_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion) {
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_cuda_amp_mv_can(ctx, src0, src1)) {
        return false;
    }
    amp_mv_args a{};
    a.n = 1;
    amp_mv_member & m = a.m[0];
    m.x     = (const char *) src0->data;
    m.dst   = (float *) dst->data;
    m.nrows = (uint32_t) src0->ne[1];
    ggml_glu_op glu_op    = GGML_GLU_OP_SWIGLU;
    float       glu_limit = 0.0f;
    if (fusion) {
        if (fusion->x_scale || fusion->gate_scale || fusion->shared_up || fusion->shared_gate) {
            return false;
        }
        for (const ggml_tensor * b : { fusion->x_bias, fusion->gate_bias }) {
            if (b && (b->type != GGML_TYPE_F32 || ggml_nelements(b) != src0->ne[1] || !ggml_is_contiguous(b))) {
                return false;
            }
        }
        if (fusion->gate) {
            a.gate_row_bytes = fusion->gate->nb[1];
            const ggml_tensor * g = fusion->gate;
            if (!ggml_cuda_amp_glu_types(src0->type, g->type, fusion->glu_op) || !ggml_are_same_shape(g, src0) || !ggml_cuda_amp_mv_can(ctx, g, src1)) {
                return false;
            }
            m.gate      = (const char *) g->data;
            m.gate_bias = fusion->gate_bias ? (const float *) fusion->gate_bias->data : nullptr;
            glu_op      = fusion->glu_op;
            glu_limit   = fusion->glu_limit;
        }
        m.bias = fusion->x_bias ? (const float *) fusion->x_bias->data : nullptr;
        if (!fusion->gate && fusion->gate_bias) {
            m.gate_bias = (const float *) fusion->gate_bias->data;
        }
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    const char * act = ggml_cuda_amp_act(ctx, src1, ggml_cuda_amp_mv_fmt(src0->type, src0->ne[0]), local, ggml_cuda_amp_pf_rows(ctx.device, src0, fusion ? fusion->gate : nullptr));
    if (fusion && fusion->gate && fusion->gate->type != src0->type) {
        ggml_cuda_amp_mv_launch_mix(src0->type, fusion->gate->type, a, act, src0->ne[0], src0->nb[1], ctx.stream());
        return true;
    }
    amp_mv_launch_type(src0->type, a, act, src0->ne[0], src0->nb[1], glu_op, glu_limit, ctx.stream());
    return true;
}

ggml_type ggml_cuda_amp_group_second(const ggml_cuda_amp_qkv_item * it, const bool * done, const int first, const int n) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_GROUP_MIX");
        return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    const ggml_type t = it[first].w->type;
    if (on && ggml_cuda_amp_mv_fmt(t, 256) == GGML_CUDA_AMP_FMT_K64 && it[first].w->ne[0] <= 8192) {
        for (int k = first + 1; k < n; ++k) {
            if (!done[k] && it[k].w->type != t && ggml_cuda_amp_mv_fmt(it[k].w->type, it[k].w->ne[0]) == GGML_CUDA_AMP_FMT_K64) {
                return it[k].w->type;
            }
        }
    }
    return GGML_TYPE_COUNT;
}

void ggml_cuda_amp_mv_group(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_cuda_amp_qkv_item * it, int n) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_AMP_MV_MAX);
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
    bool done[GGML_CUDA_AMP_MV_MAX] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        amp_mv_args a{};
        const auto add = [&](const ggml_type type) {
            size_t row_bytes = 0;
            for (int k = i; k < n; ++k) {
                if (done[k] || it[k].w->type != type || (row_bytes != 0 && it[k].w->nb[1] != row_bytes)) {
                    continue;
                }
                row_bytes = it[k].w->nb[1];
                amp_mv_member & m = a.m[a.n++];
                m.x     = (const char *) it[k].w->data;
                m.bias  = it[k].bias ? (const float *) it[k].bias->data : nullptr;
                m.dst   = (float *) it[k].dst->data;
                m.nrows = (uint32_t) it[k].w->ne[1];
                done[k] = true;
            }
            return row_bytes;
        };
        add(it[i].w->type);
        const ggml_type second = ggml_cuda_amp_group_second(it, done, i, n);
        if (second != GGML_TYPE_COUNT) {
            const int    n1        = a.n;
            const size_t row_bytes = add(second);
            ggml_cuda_amp_mv_launch_group_mix(it[i].w->type, second, a, n1, act[GGML_CUDA_AMP_FMT_K64], it[i].w->ne[0], it[i].w->nb[1], row_bytes, ctx.stream());
            continue;
        }
        amp_mv_launch_type(it[i].w->type, a, act[ggml_cuda_amp_mv_fmt(it[i].w->type, it[i].w->ne[0])], it[i].w->ne[0], it[i].w->nb[1], GGML_GLU_OP_SWIGLU, 0.0f, ctx.stream());
    }
}
