// See amp-mq8n.cuh.
#include "amp-mq8n.cuh"
#include "amp-mq8n-kernel.cuh"
#include "ggml-defaults.h"
#include "q8p.cuh"
#include "q8tc.cuh"

#include <atomic>
#include <cstdlib>

static constexpr int64_t AMP_MQ8N_ROWS = 8192;

static int amp_mq8n_mode() {
    static const int value = [] {
        const char * e = getenv("GGML_CUDA_AMP_MQ8N");
        return e && *e && !ggml_defaults_legacy() ? atoi(e) : 0; // off until measured
    }();
    return value;
}

bool ggml_cuda_amp_mq8n_can(const int device, const ggml_tensor * w, const ggml_tensor * x, const bool group) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if ((amp_mq8n_mode() & (group ? 2 : 1)) == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < 800 || cc >= 890 || w->type != GGML_TYPE_Q8_0 || ggml_cuda_q8tc_mode() != 0 ||
            !w->buffer || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ggml_cuda_q8p_touches(w)) {
        return false;
    }
    return x->type == GGML_TYPE_F32 && x->ne[1] >= 2 && x->ne[1] <= AMP_MT_COLS && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
        (uintptr_t) x->data % 16 == 0 && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == x->ne[0] && w->ne[0] % 256 != 0 && w->ne[0] % 32 == 0 && w->ne[0] <= (1 << 20) &&
        w->ne[1] <= AMP_MQ8N_ROWS && w->nb[0] == ggml_type_size(w->type) && w->nb[1] % 2 == 0 && (uintptr_t) w->data % 8 == 0;
}

// T columns at most. 2 rows a block and 2 warps on them: with 1 or 4 warps within 2 us, one row a block is far slower
template <int T>
static void amp_mq8n_launch(amp_mt_group_args & s, cudaStream_t stream) {
    constexpr int R = 2, P = 2, MB = 8;
    int blocks = 0;
    for (int k = 0; k < AMP_MT_ITEMS; ++k) { // without a matrix: m = 0, the end stays
        blocks += (s.it[k].m + R - 1)/R;
        s.it[k].end = blocks;
    }
    ggml_cuda_kernel_launch(amp_mq8n_kernel<T, R, P, MB>, ggml_cuda_kernel_launch_params(dim3(blocks, 1, 1), dim3(32, P, 1), 0, stream), s);
    CUDA_CHECK(cudaGetLastError());
}

static void amp_mq8n(ggml_backend_cuda_context & ctx, amp_mt_group_args & s, const ggml_tensor * x) {
    s.a.K          = (int) x->ne[0];
    s.a.n          = (int) x->ne[1];
    s.a.act        = (const char *) x->data;
    s.a.act_stride = x->nb[1];
    switch (s.a.n) {
        case 2:         amp_mq8n_launch<2>(s, ctx.stream()); break;
        case 3:         amp_mq8n_launch<3>(s, ctx.stream()); break;
        case 4:         amp_mq8n_launch<4>(s, ctx.stream()); break;
        default:        amp_mq8n_launch<8>(s, ctx.stream()); break;
    }
}

bool ggml_cuda_amp_mq8n_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_cuda_amp_mq8n_can(ctx.device, src0, src1, false) || dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst)) {
        return false;
    }
    amp_mt_group_args s{};
    s.it[0] = { (const char *) src0->data, src0->nb[1], nullptr, (float *) dst->data, (int) src0->ne[1], 0, false };
    amp_mq8n(ctx, s, src1);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MQ8N] Q8_0 weights of rows that are no multiple of 256 values, 2 to 8 columns (first: %d rows, K %d, %d columns); GGML_CUDA_AMP_MQ8N=0 turns it off\n",
                (int) src0->ne[1], s.a.K, s.a.n);
    }
    return true;
}

int ggml_cuda_amp_mq8n_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, const int n, const ggml_tensor * x) {
    int k = 0;
    while (k < std::min(n, AMP_MT_ITEMS) && ggml_cuda_amp_mq8n_can(ctx.device, it[k].w, x, true)) {
        ++k;
    }
    if (k < 2) {
        return 0;
    }
    amp_mt_group_args s{};
    for (int i = 0; i < k; ++i) {
        const ggml_tensor * w = it[i].w;
        s.it[i] = { (const char *) w->data, w->nb[1], it[i].bias ? (const float *) it[i].bias->data : nullptr, (float *) it[i].dst->data, (int) w->ne[1], 0, false };
    }
    amp_mq8n(ctx, s, x);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MQ8N] %d products of Q8_0 weights on the same %d rows in one launch (first: %d rows, K %d); GGML_CUDA_AMP_MQ8N=1 keeps them apart\n",
                k, s.a.n, (int) it[0].w->ne[1], s.a.K);
    }
    return k;
}
