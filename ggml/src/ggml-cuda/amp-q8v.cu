// see amp-q8v.cuh
#include "amp-q8v.cuh"
#include "amp-mv-kernel.cuh"
#include "amp-q8f.cuh"
#include "ggml-defaults.h"
#include "q8a16-kern.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_amp_q8v_on(const int device, const int part) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_Q8V");
        return e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 7;
    }();
    return (mode & part) != 0 && ggml_cuda_amp_mv_on(device);
}

// P warps, R rows (and their gate rows) per block. x: the activation, F32
template <int P, int R, int glu, bool grouped>
static void amp_q8v_launch(amp_mv_args & m, const char * x, const int K, const size_t row_bytes, const ggml_glu_op op, const float limit, cudaStream_t stream) {
    uint32_t blk = 0;
    for (int k = 0; k < m.n; ++k) {
        blk += (m.m[k].nrows + R - 1)/R;
        m.m[k].blk_end = blk;
    }
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    if constexpr (R == 1) {
        ggml_cuda_kernel_launch(amp_mv_kernel<amp_q8_0f, P, glu, grouped>, lp, m, x, K, row_bytes, op, limit);
    } else {
        ggml_cuda_kernel_launch(amp_mv_rows_kernel<amp_q8_0f, P, R, glu, grouped>, lp, m, x, K, row_bytes, op, limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Which block is fastest, 14 shapes measured in alternating order (RTX 3090, 300 W): four warps, one row for K from 3072 on, two for shorter rows (up to 15% apart). Only a
// matrix that needs more than half and at most all warps of the card (32 per SM) is better off with two warps and two rows, 2816 x 2048: 11.7 instead of 12.3 us
template <bool grouped>
static void amp_q8v_products(ggml_backend_cuda_context & ctx, amp_mv_args & m, const char * x, const int K, const size_t row_bytes) {
    const uint32_t warps = 32u*ggml_cuda_info().devices[ctx.device].nsm;
    uint32_t rows = 0;
    for (int k = 0; k < m.n; ++k) {
        rows += m.m[k].nrows;
    }
    if (rows > warps/2 && rows <= warps) {
        amp_q8v_launch<2, 2, 0, grouped>(m, x, K, row_bytes, GGML_GLU_OP_SWIGLU, 0.0f, ctx.stream());
    } else if (K < 3072) {
        amp_q8v_launch<4, 2, 0, grouped>(m, x, K, row_bytes, GGML_GLU_OP_SWIGLU, 0.0f, ctx.stream());
    } else {
        amp_q8v_launch<4, 1, 0, grouped>(m, x, K, row_bytes, GGML_GLU_OP_SWIGLU, 0.0f, ctx.stream());
    }
}

static bool amp_q8v_x_ok(const float * x) {
    return (uintptr_t) x % sizeof(float4) == 0;
}

bool ggml_cuda_amp_q8v(ggml_backend_cuda_context & ctx, const q8a16_args & a, const int nb) {
    static_assert(Q8A16_MAX_GROUP <= GGML_CUDA_AMP_MV_MAX, "group");
    if (!ggml_cuda_amp_q8v_on(ctx.device, 1) || a.ids != nullptr || a.n < 1 || !amp_q8v_x_ok(a.x[0])) {
        return false;
    }
    amp_mv_args m{};
    m.n = a.n;
    for (int k = 0; k < a.n; ++k) {
        if (a.x[k] != a.x[0] || a.srow[k] != a.srow[0]) {
            return false;
        }
        m.m[k].x     = a.vx[k];
        m.m[k].dst   = a.dst[k];
        m.m[k].nrows = (uint32_t) a.nrows[k];
    }
    const char * act = (const char *) a.x[0];
    const int    K   = nb*QK8_0;
    if (m.n == 1) {
        amp_q8v_products<false>(ctx, m, act, K, (size_t) a.srow[0]);
    } else {
        amp_q8v_products<true>(ctx, m, act, K, (size_t) a.srow[0]);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_Q8V] Q8_0 products of one token on F32 values with 8-byte loads (first: K %d, %d matrices); GGML_CUDA_AMP_Q8V=0 turns it off\n", K, a.n);
    }
    return true;
}

bool ggml_cuda_amp_q8v_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * x, ggml_tensor * glu) {
    const ggml_glu_op op    = ggml_get_glu_op(glu);
    const float       limit = ggml_get_op_params_f32(glu, 3);
    if (!ggml_cuda_amp_q8v_on(ctx.device, 6) || !amp_q8v_x_ok((const float *) x->data) ||
            (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU && op != GGML_GLU_OP_SWIGLU_CLAMP)) {
        return false;
    }
    amp_mv_args m{};
    m.n              = 1;
    m.gate_row_bytes = gate->nb[1];
    m.m[0].x         = (const char *) up->data;
    m.m[0].gate      = (const char *) gate->data;
    m.m[0].dst       = (float *) glu->data;
    m.m[0].nrows     = (uint32_t) up->ne[1];
    // a block writes its row while others still read x: if the result lies there, they read a copy, which the norm ahead of the product has written along with x
    ggml_cuda_pool_alloc<char> local(ctx.pool());
    const char * act = (const char *) x->data;
    if ((const char *) glu->data < act + ggml_nbytes(x) && act < (const char *) glu->data + ggml_nbytes(glu)) {
        act = ggml_cuda_amp_act(ctx, x, GGML_CUDA_AMP_FMT_F32, local, ggml_cuda_amp_pf_rows(ctx.device, up, gate));
    }
    amp_q8v_launch<4, 1, 2, false>(m, act, (int) up->ne[0], up->nb[1], op, limit, ctx.stream());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_Q8V] Q8_0 gate, up and GLU of one token on F32 values in one launch (first: %s, K %lld, %lld rows); GGML_CUDA_AMP_Q8V=0 turns it off\n",
                up->name, (long long) up->ne[0], (long long) up->ne[1]);
    }
    return true;
}
