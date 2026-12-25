// See amp-mq8.cuh.
#include "amp-mq8.cuh"
#include "amp-mv.cuh"
#include "amp-mq8-kernel.cuh"
#include "ggml-defaults.h"
#include "q8p.cuh"
#include "q8tc.cuh"

#include <atomic>
#include <cstdlib>

// smaller weights lose the gain to the launch that converts the activation (2 us)
static constexpr int64_t AMP_MQ8_MIN_VALUES = 3 << 19;

static int amp_mq8_mode() { // 0 off, 1 default, else the fewest rows
    static const int value = [] {
        const char * e = getenv("GGML_CUDA_AMP_MQ8");
        return e && e[0] ? atoi(e) : ggml_defaults_legacy() ? 0 : 1;
    }();
    return value;
}

bool ggml_cuda_amp_mq8_can(int device, const ggml_tensor * w, const ggml_tensor * x, bool glu) {
    const int mode     = amp_mq8_mode();
    const int min_cols = mode > 1 ? mode : glu ? 2 : 3; // two single products are as fast with an F32 activation
    const int cc       = ggml_cuda_info().devices[device].cc;
    // GGML_CUDA_Q8TC set: these weights have their own tensor-core kernels
    if (mode <= 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < 800 || cc >= 890 || w->type != GGML_TYPE_Q8_0 || ggml_cuda_q8tc_mode() != 0 ||
            !w->buffer || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ggml_cuda_q8p_touches(w)) {
        return false;
    }
    return x->type == GGML_TYPE_F32 && x->ne[1] >= min_cols && x->ne[1] <= AMP_MT_COLS && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
        (uintptr_t) x->data % 16 == 0 && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0] && w->ne[0] % 256 == 0 && w->ne[0] <= (1 << 20) &&
        w->ne[1] >= 32 && w->ne[1] < (1 << 28) && w->ne[0]*w->ne[1] >= AMP_MQ8_MIN_VALUES && w->nb[0] == ggml_type_size(w->type) && w->nb[1] % 8 == 0 && (uintptr_t) w->data % 8 == 0;
}

void ggml_cuda_amp_mq8_quantize(const float * x, char * act, size_t stride, int64_t K, int64_t n, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((K/256*n + 7)/8, 1, 1), dim3(256, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_mq8_act_kernel, lp, x, act, (int) K, (int) n, stride);
    CUDA_CHECK(cudaGetLastError());
}

// P warps, RP*16 rows per block, MB blocks per SM
template <int P, int RP, int MB>
static void amp_mq8_launch(const amp_mt_args & a, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((a.m + 16*RP - 1)/(16*RP), 1, 1), dim3(32, P, 1), 0, stream);
    if (a.gate) {
        ggml_cuda_kernel_launch(amp_mq8_kernel<P, true,  RP, MB>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_mq8_kernel<P, false, RP, MB>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_mq8_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_cuda_mm_fusion_args_host * fusion) {
    if (ctx.scratch_borrowed || !ggml_cuda_amp_mq8_can(ctx.device, src0, src1, fusion && fusion->gate) || dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] ||
            dst->ne[1] != src1->ne[1] || dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    amp_mt_args a{};
    a.x   = (const char *) src0->data;
    a.nbx = src0->nb[1];
    a.dst = (float *) dst->data;
    a.ld  = dst->nb[1]/sizeof(float);
    a.m   = (int) src0->ne[1];
    a.n   = (int) src1->ne[1];
    a.K   = (int) src0->ne[0];
    if (fusion) {
        const ggml_tensor * g = fusion->gate;
        if (!g || fusion->x_scale || fusion->gate_scale || fusion->x_bias || fusion->gate_bias || fusion->shared_up || fusion->shared_gate ||
                !ggml_are_same_shape(g, src0) || !ggml_cuda_amp_mq8_can(ctx.device, g, src1, true) ||
                (fusion->glu_op != GGML_GLU_OP_SWIGLU && fusion->glu_op != GGML_GLU_OP_GEGLU)) {
            return false;
        }
        a.gate   = (const char *) g->data;
        a.nbg    = g->nb[1];
        a.glu_op = fusion->glu_op;
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    a.act        = ggml_cuda_amp_act(ctx, src1, GGML_CUDA_AMP_FMT_F16, local);
    a.act_stride = ggml_cuda_amp_act_bytes(GGML_CUDA_AMP_FMT_F16, a.K);
    // few rows: all blocks run at once, 16 rows each and three per SM, else 32 rows and two per SM. Many rows: 8 warps, so fewer blocks are
    // open at the same time (rows of 16384 values: 124 us against 140)
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    if (a.m <= 16*3*nsm) {
        amp_mq8_launch<4, 1, 3>(a, ctx.stream());
    } else if (a.m <= 32*2*nsm) {
        amp_mq8_launch<4, 2, 2>(a, ctx.stream());
    } else {
        amp_mq8_launch<8, 1, 2>(a, ctx.stream());
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MQ8] tensor-core mat-mul of Q8_0 weights for 2 to 8 rows (first: %d rows, K %d, %d columns%s); GGML_CUDA_AMP_MQ8=0 turns it off\n",
                a.m, a.K, a.n, a.gate ? ", gate and up" : "");
    }
    return true;
}
