// See amp-mt.cuh.
#include "amp-mt.cuh"
#include "amp-mt-kernel.cuh"
#include "ggml-defaults.h"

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
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) {
        return false;
    }
    // Q6_K with 2 to 4 columns: GGML_CUDA_AMP_MT_Q6=0 leaves them to the generic kernel
    if (w->type == GGML_TYPE_Q6_K && x->ne[1] < 5 && !amp_mt_q6_few() && !amp_mt_forced()) {
        return false;
    }
    const size_t align = w->type == GGML_TYPE_Q6_K ? 2 : 16;
    return x->type == GGML_TYPE_F32 && x->ne[1] >= min_cols && x->ne[1] <= AMP_MT_COLS && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
        w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0] && w->ne[0] % 256 == 0 && w->ne[0] <= (1 << 20) && w->ne[1] >= 32 &&
        w->ne[1] < (1 << 28) && w->nb[0] == ggml_type_size(w->type) && w->nb[1] % align == 0 && (uintptr_t) w->data % (align == 2 ? 4 : 16) == 0;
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
    a.act        = ggml_cuda_amp_act(ctx, src1, GGML_CUDA_AMP_FMT_K64, local, ggml_cuda_amp_pf_rows(ctx.device, src0, fusion ? fusion->gate : nullptr));
    a.act_stride = ggml_cuda_amp_act_bytes(GGML_CUDA_AMP_FMT_K64, a.K);
    switch (src0->type) {
        case GGML_TYPE_Q4_K: amp_mt_launch_k<amp_q4_k>(a, ctx.stream()); break;
        case GGML_TYPE_Q5_K: amp_mt_launch_k<amp_q5_k>(a, ctx.stream()); break;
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
