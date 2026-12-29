// Several products of Q8_0 weights on the same 3 to 8 rows (Q, K and V of a layer) in one launch, see amp-mq8.cuh.
#include "amp-mq8.cuh"
#include "amp-mt.cuh"
#include "amp-mv.cuh"
#include "ggml-defaults.h"
#include "amp-mq8-kernel.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_amp_mq8_group_on() {
    static const bool value = [] { const char * e = getenv("GGML_CUDA_AMP_MQ8_GROUP"); return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy(); }();
    return value;
}

int ggml_cuda_amp_mq8_group_fits(const ggml_cuda_amp_mt_member * it, const int n) {
    int k = 0;
    while (k < std::min(n, AMP_MT_ITEMS) && it[k].w->type == GGML_TYPE_Q8_0) {
        ++k;
    }
    return ggml_cuda_amp_mq8_group_on() ? k : 0;
}

template <int P, int RP, int MB>
static void amp_mq8_group_launch(amp_mt_group_args & s, cudaStream_t stream) {
    int blocks = 0;
    for (int k = 0; k < AMP_MT_ITEMS; ++k) { // without a matrix: m = 0, the end stays
        blocks += (s.it[k].m + 16*RP - 1)/(16*RP);
        s.it[k].end = blocks;
    }
    ggml_cuda_kernel_launch(amp_mq8_group_kernel<P, RP, MB>, ggml_cuda_kernel_launch_params(dim3(blocks, 1, 1), dim3(32, P, 1), 0, stream), s);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_mq8_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, const int n, const ggml_tensor * x) {
    amp_mt_group_args s{};
    s.a.K = (int) x->ne[0];
    s.a.n = (int) x->ne[1];
    int rows = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * w = it[k].w;
        s.it[k] = { (const char *) w->data, w->nb[1], it[k].bias ? (const float *) it[k].bias->data : nullptr, (float *) it[k].dst->data, (int) w->ne[1], 0, false };
        rows   += (int) w->ne[1];
    }
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    s.a.act        = ggml_cuda_amp_act(ctx, x, GGML_CUDA_AMP_FMT_F16, local);
    s.a.act_stride = ggml_cuda_amp_act_bytes(GGML_CUDA_AMP_FMT_F16, s.a.K);
    // blocks as for one matrix (amp-mq8.cu)
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    if (rows <= 16*3*nsm) {
        amp_mq8_group_launch<4, 1, 3>(s, ctx.stream());
    } else if (rows <= 32*2*nsm) {
        amp_mq8_group_launch<4, 2, 2>(s, ctx.stream());
    } else {
        amp_mq8_group_launch<8, 1, 2>(s, ctx.stream());
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MQ8_GROUP] %d products of Q8_0 weights on the same %d rows in one launch (first: %d rows, K %d); GGML_CUDA_AMP_MQ8_GROUP=0 keeps them apart\n",
                n, s.a.n, (int) it[0].w->ne[1], s.a.K);
    }
}
