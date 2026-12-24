// See amp-mt.cuh.
#include "amp-mt.cuh"
#include "amp-mt-kernel.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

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

bool ggml_cuda_amp_mt_can(int device, const ggml_tensor * w, const ggml_tensor * x) {
    const int min_cols = amp_mt_min_cols();
    const int cc       = ggml_cuda_info().devices[device].cc;
    if (min_cols == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < 800 || cc >= 900) {
        return false;
    }
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) {
        return false;
    }
    // Q6_K: two products per 32 values and 2-byte alignment, ahead of the generic kernel (vdr 2) from 5 columns on
    if (w->type == GGML_TYPE_Q6_K && x->ne[1] < std::max(min_cols, 5) && !amp_mt_forced()) {
        return false;
    }
    const size_t align = w->type == GGML_TYPE_Q6_K ? 2 : 16;
    return x->type == GGML_TYPE_F32 && x->ne[1] >= min_cols && x->ne[1] <= AMP_MT_COLS && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
        w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0] && w->ne[0] % 256 == 0 && w->ne[0] <= (1 << 20) && w->ne[1] >= AMP_MT_ROWS &&
        w->ne[1] < (1 << 28) && w->nb[0] == ggml_type_size(w->type) && w->nb[1] % align == 0 && (uintptr_t) w->data % (align == 2 ? 4 : 16) == 0;
}

template <typename T, int P>
static void amp_mt_launch_p(const amp_mt_args & a, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((a.m + AMP_MT_ROWS - 1)/AMP_MT_ROWS, 1, 1), dim3(32, P, 1), 0, stream);
    if (a.gate) {
        ggml_cuda_kernel_launch(amp_mt_kernel<T, P, true>,  lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_mt_kernel<T, P, false>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

// long rows: more warps per block, so a block does not outlive the others by much
template <typename T>
static void amp_mt_launch(const amp_mt_args & a, cudaStream_t stream) {
    if (a.K >= 4608) {
        amp_mt_launch_p<T, 8>(a, stream);
    } else {
        amp_mt_launch_p<T, 4>(a, stream);
    }
}

bool ggml_cuda_amp_mt_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_amp_mt_can(ctx.device, src0, src1) || dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] ||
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
    a.act        = ggml_cuda_amp_act(ctx, src1, GGML_CUDA_AMP_FMT_K64, local);
    a.act_stride = ggml_cuda_amp_act_bytes(GGML_CUDA_AMP_FMT_K64, a.K);
    switch (src0->type) {
        case GGML_TYPE_Q4_K: amp_mt_launch<amp_mt_k<amp_q4_k>>(a, ctx.stream()); break;
        case GGML_TYPE_Q5_K: amp_mt_launch<amp_mt_k<amp_q5_k>>(a, ctx.stream()); break;
        case GGML_TYPE_Q6_K: amp_mt_launch<amp_mt_q6_k>(a, ctx.stream()); break;
        default: GGML_ABORT("amp-mt: unsupported weight type");
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MT] tensor-core mat-mul for 2 to 8 rows (first: %s, %d rows, K %d, %d columns); GGML_CUDA_AMP_MT=0 turns it off\n",
                ggml_type_name(src0->type), a.m, a.K, a.n);
    }
    return true;
}
