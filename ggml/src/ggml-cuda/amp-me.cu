// See amp-me.cuh.
#include "amp-me.cuh"
#include "amp-me-kernel.cuh"
#include "amp-n32-types.cuh"
#include "ggml-defaults.h"
#include "mmvq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static bool amp_me_flag(const char * name) {
    const char * e = getenv(name);
    return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
}

bool ggml_cuda_amp_me_can(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const int64_t max_tokens) {
    static const bool on = amp_me_flag("GGML_CUDA_AMP_ME");
    // expert banks: slots of experts that live elsewhere point at a zero block
    if (!on || ids->ne[1] > max_tokens || ctx.scratch_borrowed || !ggml_cuda_amp_mv_on(ctx.device) || ggml_cuda_moe_bank_zero_active()) {
        return false;
    }
    switch (w->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4: break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            if (!ggml_cuda_amp_n32_on()) {
                return false;
            }
            break;
        default:
            if (!ggml_cuda_amp_me_iq_takes(w->type, ids->ne[1]) || ggml_cuda_amp_mv_fmt(w->type, w->ne[0]) == GGML_CUDA_AMP_FMT_NONE) {
                return false;
            }
            break;
    }
    const bool   n32   = ggml_cuda_amp_n32_on(); // also rows of any number of 32 values
    const size_t align = w->type == GGML_TYPE_MXFP4 ? 1 : w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q5_0 || (n32 && w->ne[0] % 256 != 0 && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0)) ? 2 :
        w->type == GGML_TYPE_Q3_K || (ggml_cuda_amp_me_iq_takes(w->type, ids->ne[1]) && ggml_cuda_amp_mv_fmt(w->type, 256) == GGML_CUDA_AMP_FMT_B32) ? 2 : w->type == GGML_TYPE_Q4_1 || w->type == GGML_TYPE_Q2_K ? 4 :
        w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q5_1 || w->type == GGML_TYPE_IQ4_XS || w->type == GGML_TYPE_IQ4_NL ? 8 : 16;
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
        ids->nb[1] % sizeof(int32_t) == 0 && ids->ne[0] >= 1 && ids->ne[1] >= 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
        ids->ne[0]*ids->ne[1] <= 65535 && // one grid column per selected expert and token: a draft word list selects 65,536 rows
        (x->ne[1] == 1 || x->ne[1] == ids->ne[0]) && x->ne[2] == ids->ne[1] && x->ne[3] == 1 && x->ne[0] == w->ne[0] &&
        w->ne[0] % (w->type == GGML_TYPE_Q8_0 && !n32 ? 256 : ggml_cuda_amp_mv_unit(w->type)) == 0 && w->ne[0] <= (1 << 20) && w->ne[1] >= 1 && w->ne[1] < 65536 && w->ne[2] >= 1 && w->ne[3] == 1 &&
        w->nb[0] == ggml_type_size(w->type) && w->nb[1] % align == 0 && w->nb[2] % align == 0 && (uintptr_t) w->data % (align < 4 ? 4 : align) == 0 &&
        (uintptr_t) x->data % 16 == 0;
}

static amp_me_args amp_me_mk(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const char * act) {
    const size_t stride = ggml_cuda_amp_act_bytes(ggml_cuda_amp_mv_fmt(w->type, w->ne[0]), w->ne[0]);
    amp_me_args a{};
    a.x          = (const char *) w->data;
    a.nb1        = w->nb[1];
    a.nb2        = w->nb[2];
    a.ids        = (const int32_t *) ids->data;
    a.ids_stride = ids->nb[1]/sizeof(int32_t);
    a.act        = act;
    a.act_e      = x->ne[1] == 1 ? 0 : stride;
    a.act_t      = x->ne[1]*stride;
    a.K          = (int) w->ne[0];
    a.n_used     = (int) ids->ne[0];
    a.nrows      = (int) w->ne[1];
    return a;
}

amp_me_args ggml_cuda_amp_me_args(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * x, const ggml_tensor * ids, const char * act, const ggml_tensor * dst) {
    amp_me_args a = amp_me_mk(up, x, ids, act);
    a.gate = (const char *) gate->data;
    a.gb1  = gate->nb[1];
    a.gb2  = gate->nb[2];
    a.dst  = (float *) dst->data;
    a.ld   = dst->ne[0];
    return a;
}

// the bias of ADD_ID behind the products with w: one row per expert
static bool amp_me_bias_ok(const ggml_tensor * b, const ggml_tensor * w) {
    return b == nullptr || (b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float) && b->ne[0] == w->ne[1] && b->ne[1] == w->ne[2] && b->ne[2] == 1 && b->ne[3] == 1);
}

static void amp_me_log(const ggml_tensor * w, const ggml_tensor * ids, const char * what) {
    GGML_LOG_WARN("[AMP_ME] wide-load %s of the selected experts (first: %s, K %lld, %lld rows, %lld of %lld experts); GGML_CUDA_AMP_ME=0 turns them off\n",
            what, ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1], (long long) ids->ne[0], (long long) w->ne[2]);
}

static void amp_me_iq_log(const ggml_tensor * w, const char * what) {
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_ME_IQ] %s of the selected experts with small weight types (first: %s, K %lld, %lld rows); GGML_CUDA_AMP_ME_IQ=0 turns them off\n",
                what, ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1]);
    }
}

// Blocks per group of rows, see amp-me-kernel.cuh. One token never picks an expert twice: all rows of an expert in one go.
uint32_t ggml_cuda_amp_me_group(const int64_t blocks, const int64_t tokens) {
    static const int group = [] {
        const char * e = getenv("GGML_CUDA_AMP_ME_GROUP"); // 0: one group
        return e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 16;
    }();
    return (uint32_t) (tokens > 1 && group > 0 ? std::min<int64_t>(group, blocks) : blocks);
}

template <typename C>
static void amp_me_launch(const amp_me_args & a, const int64_t rows, const int64_t used, const int64_t tokens, const ggml_glu_op glu_op, const float glu_limit,
                          cudaStream_t stream) {
    constexpr int P = 2;
    const uint32_t group = ggml_cuda_amp_me_group(rows, tokens);
    const ggml_cuda_kernel_launch_params lp(dim3(group, used*tokens, (rows + group - 1)/group), dim3(32, P, 1), 0, stream);
    if (!a.gate) {
        ggml_cuda_kernel_launch(amp_me_kernel<C, P, 0>, lp, a, glu_op, glu_limit);
    } else if (glu_op == GGML_GLU_OP_SWIGLU) {
        ggml_cuda_kernel_launch(amp_me_kernel<C, P, 1>, lp, a, glu_op, glu_limit);
    } else {
        ggml_cuda_kernel_launch(amp_me_kernel<C, P, 2>, lp, a, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename C>
static void amp_me_launch_sum(const amp_me_args & a, const int64_t tokens, cudaStream_t stream) {
    // MXFP4, gpt-oss-20b, us per token with 4x4 / 4x2 / 2x4 / 8x2 warps x rows: 727 / 615 / 639 / 679; K-quants are best or within 2% at 4x4 (RTX 3090, 300 W)
    constexpr int P = 4, R = C::type == GGML_TYPE_MXFP4 ? 2 : 4;
    const uint32_t blocks = (a.nrows + R - 1)/R, group = ggml_cuda_amp_me_group(blocks, tokens);
    const ggml_cuda_kernel_launch_params lp(dim3(group, tokens, (blocks + group - 1)/group), dim3(32, P, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_me_sum_kernel<C, P, R>, lp, a);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_me_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                          ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_amp_me_can(ctx, src0, src1, ids) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != src0->ne[1] ||
            dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    if (fusion && (fusion->x_scale || fusion->gate_scale || fusion->shared_up || fusion->shared_gate || !amp_me_bias_ok(fusion->x_bias, src0) ||
            !amp_me_bias_ok(fusion->gate_bias, src0) || (fusion->gate_bias && !gate))) {
        return false;
    }
    if (!gate && src0->ne[0] < GGML_CUDA_AMP_ME_MIN_COLS) {
        return false; // a short row does not fill two warps: the generic kernel, two rows per block, is faster
    }
    if (gate && (gate->type != src0->type || !ggml_are_same_shape(gate, src0) || !ggml_cuda_amp_me_can(ctx, gate, src1, ids))) {
        return false;
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    const char * act = ggml_cuda_amp_act(ctx, src1, ggml_cuda_amp_mv_fmt(src0->type, src0->ne[0]), local);
    amp_me_args a = amp_me_mk(src0, src1, ids, act);
    a.dst = (float *) dst->data;
    a.ld  = dst->ne[0];
    ggml_glu_op glu_op    = GGML_GLU_OP_SWIGLU;
    float       glu_limit = 0.0f;
    if (fusion && fusion->x_bias) {
        a.bias   = (const float *) fusion->x_bias->data;
        a.bias_n = fusion->x_bias->nb[1]/sizeof(float);
    }
    if (fusion && fusion->gate_bias) {
        a.gate_bias   = (const float *) fusion->gate_bias->data;
        a.gate_bias_n = fusion->gate_bias->nb[1]/sizeof(float);
    }
    if (gate) {
        a.gate    = (const char *) gate->data;
        a.gb1     = gate->nb[1];
        a.gb2     = gate->nb[2];
        glu_op    = fusion->glu_op;
        glu_limit = fusion->glu_limit;
    }
    const int64_t rows = src0->ne[1], used = ids->ne[0], tokens = ids->ne[1];
    switch (src0->type) {
        case GGML_TYPE_Q4_K: amp_me_launch<amp_q4_k>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
        case GGML_TYPE_Q5_K: amp_me_launch<amp_q5_k>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
        case GGML_TYPE_Q6_K: amp_me_launch<amp_q6_k>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
        case GGML_TYPE_Q8_0: src0->ne[0] % 256 == 0 ? amp_me_launch<amp_q8_0>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()) : amp_me_launch<amp_q8_0u>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
        case GGML_TYPE_Q4_0: src0->ne[0] % 256 == 0 ? amp_me_launch<amp_q4_0>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()) : amp_me_launch<amp_q4_0u>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
#define AMP_ME_CASE(T, C) case T: amp_me_launch<C>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
        AMP_N32_TYPES(AMP_ME_CASE)
#undef AMP_ME_CASE
        case GGML_TYPE_MXFP4: amp_me_launch<amp_mxfp4>(a, rows, used, tokens, glu_op, glu_limit, ctx.stream()); break;
        default: ggml_cuda_amp_me_iq_launch(src0->type, a, tokens, glu_op, glu_limit, ctx.stream()); amp_me_iq_log(src0, "products"); break;
    }
    ggml_cuda_amp_n32_log(src0->type, src0->ne[0], "products of the selected experts");
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        amp_me_log(src0, ids, "mat-vecs");
    }
    return true;
}

bool ggml_cuda_amp_me_sum_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                              const ggml_tensor * bias, const ggml_tensor * weights, const ggml_tensor * residual, ggml_tensor * dst,
                              const int64_t max_tokens) {
    static const bool on = amp_me_flag("GGML_CUDA_AMP_ME_SUM");
    if (!on || !ggml_cuda_amp_me_can(ctx, src0, src1, ids, max_tokens) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != src0->ne[1] ||
            !amp_me_bias_ok(bias, src0) || ggml_nrows(dst) != ids->ne[1] || weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) || ggml_nelements(weights) != ids->ne[0]*ids->ne[1]) {
        return false;
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    const char * act = ggml_cuda_amp_act(ctx, src1, ggml_cuda_amp_mv_fmt(src0->type, src0->ne[0]), local);
    amp_me_args a = amp_me_mk(src0, src1, ids, act);
    a.w   = (const float *) weights->data;
    if (bias) {
        a.bias   = (const float *) bias->data;
        a.bias_n = bias->nb[1]/sizeof(float);
    }
    a.res = residual ? (const float *) residual->data : nullptr;
    a.dst = (float *) dst->data;
    a.ld  = dst->ne[0];
    switch (src0->type) {
        case GGML_TYPE_Q4_K: amp_me_launch_sum<amp_q4_k>(a, ids->ne[1], ctx.stream()); break;
        case GGML_TYPE_Q5_K: amp_me_launch_sum<amp_q5_k>(a, ids->ne[1], ctx.stream()); break;
        case GGML_TYPE_Q6_K: amp_me_launch_sum<amp_q6_k>(a, ids->ne[1], ctx.stream()); break;
        case GGML_TYPE_Q8_0: src0->ne[0] % 256 == 0 ? amp_me_launch_sum<amp_q8_0>(a, ids->ne[1], ctx.stream()) : amp_me_launch_sum<amp_q8_0u>(a, ids->ne[1], ctx.stream()); break;
        case GGML_TYPE_Q4_0: src0->ne[0] % 256 == 0 ? amp_me_launch_sum<amp_q4_0>(a, ids->ne[1], ctx.stream()) : amp_me_launch_sum<amp_q4_0u>(a, ids->ne[1], ctx.stream()); break;
#define AMP_ME_CASE(T, C) case T: amp_me_launch_sum<C>(a, ids->ne[1], ctx.stream()); break;
        AMP_N32_TYPES(AMP_ME_CASE)
#undef AMP_ME_CASE
        case GGML_TYPE_MXFP4: amp_me_launch_sum<amp_mxfp4>(a, ids->ne[1], ctx.stream()); break;
        default: ggml_cuda_amp_me_iq_launch(src0->type, a, ids->ne[1], GGML_GLU_OP_SWIGLU, 0.0f, ctx.stream()); amp_me_iq_log(src0, "down projection and weighted sum"); break;
    }
    ggml_cuda_amp_n32_log(src0->type, src0->ne[0], "products of the selected experts");
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        amp_me_log(src0, ids, "down projection and weighted sum");
    }
    return true;
}
