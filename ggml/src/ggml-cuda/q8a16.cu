// INKNVFP4K Q8A16: host side of the Q8_0 f32-activation decode matvec (see q8a16-kern.cuh, lanes/INKNVFP4K.md)
#include "q8a16.cuh"
#include "amp-q8v.cuh"
#include "q8p.cuh"
#include "q8tc.cuh"
#include "ggml-defaults.h"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8a16-kern.cuh"
#endif

#include <atomic>
#include <climits>
#include <cstdlib>

// CTA shape per batch width T: RW rows per warp (they share each activation load), NW warps per CTA (tuned on a 3090)
#define Q8A16_RW1 2
#define Q8A16_NW1 1
#define Q8A16_RWN 3
#define Q8A16_NWN 1

bool ggml_cuda_q8a16_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_Q8A16"); return !e || atoi(e) != 0; }();
    return on;
}

int ggml_cuda_q8a16_max_t() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_Q8A16_MAXT");
        const int v = e ? atoi(e) : 8;
        return v < 0 ? 0 : v > 8 ? 8 : v;
    }();
    return m;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static bool q8a16_device_ok(const ggml_backend_cuda_context & ctx) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_info().devices[ctx.device].warp_size == 32;
}

// weights: a plain (non-compute) Q8_0 matrix with contiguous 34-byte blocks
static bool q8a16_weight_ok(const ggml_tensor * w, ggml_cuda_q8p_state * out_q8p = nullptr) {
    if (w->type != GGML_TYPE_Q8_0 || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            w->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || w->ne[0] % QK8_0 != 0 || w->ne[0] <= 0 || w->ne[1] <= 0 ||
            w->ne[1] > INT_MAX || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[1] != (size_t) (w->ne[0]/QK8_0)*sizeof(block_q8_0) || (uintptr_t) w->data % 2 != 0) {
        return false;
    }
    const ggml_cuda_q8p_state st = ggml_cuda_q8p_classify(w);
    if (st == GGML_CUDA_Q8P_INCOMPAT) {
        return false;
    }
    if (out_q8p != nullptr) {
        *out_q8p = st;
    }
    return true;
}

template <int T, int RW, int NW>
static void q8a16_launch(q8a16_args & a, int nb, cudaStream_t stream) {
    uint32_t blk = 0;
    for (int k = 0; k < a.n; ++k) {
        blk += (uint32_t) ((a.nrows[k] + RW*NW - 1) / (RW*NW));
        a.blk_end[k] = blk;
    }
    k_q8a16<T, RW, NW><<<blk, 32*NW, 0, stream>>>(a, nb);
}

static void q8a16_dispatch(q8a16_args & a, int T, int nb, cudaStream_t stream) {
    switch (T) {
        case 1: q8a16_launch<1, Q8A16_RW1, Q8A16_NW1>(a, nb, stream); break;
        case 2: q8a16_launch<2, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        case 3: q8a16_launch<3, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        case 4: q8a16_launch<4, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        case 5: q8a16_launch<5, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        case 6: q8a16_launch<6, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        case 7: q8a16_launch<7, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        case 8: q8a16_launch<8, Q8A16_RWN, Q8A16_NWN>(a, nb, stream); break;
        default: GGML_ABORT("q8a16: batch width");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_q8a16_wanted(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, const int64_t T) {
    static const bool limit = [] {
        const char * e = getenv("GGML_CUDA_Q8A16_MAXT");
        return !(e && *e) && !ggml_defaults_legacy();
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // RTX 3090, held load: 8-bit rows are 1.1 to 1.9 times as fast with 4 to 8 columns on 12M values and more, with 7 or 8 columns from 3M on;
    // with 3 columns, on smaller weights and on the LM head they are not faster
    const int64_t size = ggml_nelements(w);
    const bool large = w->ne[1] < 65536 && ((T >= 4 && size >= (8 << 20)) || (T >= 7 && size >= (3 << 20)));
    if (!limit || !large || cc < 800 || cc >= 890 || ggml_cuda_q8tc_mode() != 0 || ggml_cuda_q8p_touches(w)) {
        return true;
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (T <= ggml_cuda_q8a16_max_t() && !logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q8A16] Q8_0 mat-muls of 4 to 8 rows read 8-bit activations (first: %s, %d rows); GGML_CUDA_Q8A16_MAXT=8 = F32 activations as before\n",
                w->name, (int) T);
    }
    return false;
}

bool ggml_cuda_q8a16_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_q8p_state q8p_st = GGML_CUDA_Q8P_NONE;
    if (!ggml_cuda_q8a16_enabled() || !q8a16_device_ok(ctx) || !q8a16_weight_ok(src0, &q8p_st)) {
        return false;
    }
    const int64_t T = src1->ne[1];
    if (T < 1 || T > ggml_cuda_q8a16_max_t() || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[0] != src0->ne[0] || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[0] != src0->ne[1] || dst->ne[1] != T ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src1->nb[1] % 16 != 0 || dst->nb[1] % sizeof(float) != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    q8a16_args a{};
    a.n = 1;
    a.vx[0]    = (const char *) src0->data;
    a.x[0]     = (const float *) src1->data;
    a.dst[0]   = (float *) dst->data;
    a.srow[0]  = (int64_t) src0->nb[1];
    a.nrows[0] = (int) src0->ne[1];
    a.sx[0] = (int64_t) (src1->nb[1] / sizeof(float));
    a.sd[0] = (int64_t) (dst->nb[1] / sizeof(float));
    if (q8p_st == GGML_CUDA_Q8P_PLANAR) {
        if (!ggml_cuda_q8p_launch_a16(a, (int) T, (int) (src0->ne[0] / QK8_0), ctx.stream())) {
            GGML_ABORT("q8p: planar Q8_0 tensor '%s' failed q8p_launch_a16 (T=%d, nb=%d)",
                src0->name, (int) T, (int) (src0->ne[0] / QK8_0));
        }
        return true;
    }
    if (ggml_cuda_q8tc_try(ctx, a, (int) T, (int) (src0->ne[0] / QK8_0), src0, false)) { // INKNVFP4K Q8TC (GGML_CUDA_Q8TC, set by the defaults table), T = MINT..8
        return true;
    }
    if (T == 1 && ggml_cuda_amp_q8v(ctx, a, (int) (src0->ne[0] / QK8_0))) {
        return true;
    }
    q8a16_dispatch(a, (int) T, (int) (src0->ne[0] / QK8_0), ctx.stream());
    if (T > 1) {
        ctx.fusion_stats.verify_q8a16++;
    }
    return true;
}

bool ggml_cuda_q8a16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    // one token: dst[:, k] = expert ids[k] of src0 x src1 column (k % ne11), k < n_used
    if (!ggml_cuda_q8a16_enabled() || ggml_cuda_q8a16_max_t() < 1 || !q8a16_device_ok(ctx) || src0->type != GGML_TYPE_Q8_0 ||
            !src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            src0->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || src0->ne[0] % QK8_0 != 0 || src0->ne[1] <= 0 || src0->ne[1] > INT_MAX ||
            src0->ne[3] != 1 || src0->nb[1] != (size_t) (src0->ne[0]/QK8_0)*sizeof(block_q8_0) || src0->nb[2] % 2 != 0 ||
            (uintptr_t) src0->data % 2 != 0 || ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || ids->ne[0] < 1 ||
            ids->ne[0] > Q8A16_MAX_GROUP || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[0] != src0->ne[0] || src1->ne[2] != 1 || src1->ne[3] != 1 || (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 ||
            dst->ne[0] != src0->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const ggml_cuda_q8p_state q8p_st = ggml_cuda_q8p_classify(src0);
    if (q8p_st == GGML_CUDA_Q8P_INCOMPAT) {
        return false;
    }
    q8a16_args a{};
    a.n    = (int) ids->ne[0];
    a.ids  = (const int32_t *) ids->data;
    a.sexp = (int64_t) src0->nb[2];
    for (int k = 0; k < a.n; ++k) {
        a.vx[k]    = (const char *) src0->data;
        a.x[k]     = (const float *) ((const char *) src1->data + (src1->ne[1] == 1 ? 0 : k)*src1->nb[1]);
        a.dst[k]   = (float *) ((char *) dst->data + k*dst->nb[1]);
        a.srow[k]  = (int64_t) src0->nb[1];
        a.nrows[k] = (int) src0->ne[1];
    }
    if (q8p_st == GGML_CUDA_Q8P_PLANAR) {
        if (!ggml_cuda_q8p_launch_a16(a, 1, (int) (src0->ne[0] / QK8_0), ctx.stream())) {
            GGML_ABORT("q8p: planar Q8_0 tensor '%s' failed q8p_launch_a16 mul_mat_id (nb=%d)",
                src0->name, (int) (src0->ne[0] / QK8_0));
        }
        return true;
    }
    q8a16_dispatch(a, 1, (int) (src0->ne[0] / QK8_0), ctx.stream());
    return true;
}

bool ggml_cuda_q8a16_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, bool check_only) {
    if (!ggml_cuda_q8a16_enabled() || ggml_cuda_q8a16_max_t() < 1 || n < 1 || n > Q8A16_MAX_GROUP || !q8a16_device_ok(ctx)) {
        return false;
    }
    const int64_t ne10 = dsts[0]->src[0]->ne[0];
    const int64_t T    = dsts[0]->src[1]->ne[1];  // 1 (decode) or a verify width; every member the same
    if (T < 1 || T > ggml_cuda_q8a16_max_t()) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (!ggml_cuda_q8a16_wanted(ctx, dsts[k]->src[0], T)) {
            return false;
        }
    }
    bool is_planar[Q8A16_MAX_GROUP] = {};
    int  n_planar = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * d  = dsts[k];
        const ggml_tensor * w  = d->src[0];
        const ggml_tensor * x  = d->src[1];
        ggml_cuda_q8p_state q8p_st = GGML_CUDA_Q8P_NONE;
        if (!q8a16_weight_ok(w, &q8p_st) || w->ne[0] != ne10 || x->type != GGML_TYPE_F32 || x->ne[0] != ne10 || x->ne[1] != T ||
                x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || (uintptr_t) x->data % 16 != 0 ||
                d->type != GGML_TYPE_F32 || d->ne[0] != w->ne[1] || d->ne[1] != T || d->ne[2] != 1 || d->ne[3] != 1 ||
                d->nb[0] != sizeof(float) || d->nb[1] % sizeof(float) != 0) {
            return false;
        }
        if (q8p_st == GGML_CUDA_Q8P_PLANAR) {
            is_planar[k] = true;
            ++n_planar;
        }
    }
    if (check_only) {
        return true;
    }
    const int nb = (int) (ne10 / QK8_0);
    if (n_planar == 0) {
        q8a16_args a{};
        a.n = n;
        for (int k = 0; k < n; ++k) {
            a.vx[k]    = (const char *) dsts[k]->src[0]->data;
            a.x[k]     = (const float *) dsts[k]->src[1]->data;
            a.dst[k]   = (float *) dsts[k]->data;
            a.srow[k]  = (int64_t) dsts[k]->src[0]->nb[1];
            a.nrows[k] = (int) dsts[k]->src[0]->ne[1];
            a.sx[k]    = (int64_t) (dsts[k]->src[1]->nb[1] / sizeof(float));
            a.sd[k]    = (int64_t) (dsts[k]->nb[1] / sizeof(float));
        }
        if (ggml_cuda_q8tc_try(ctx, a, (int) T, nb, dsts[0]->src[0], true)) { // INKNVFP4K Q8TC (GGML_CUDA_Q8TC, set by the defaults table), T = MINT..8
            return true;
        }
        if (T == 1 && ggml_cuda_amp_q8v(ctx, a, nb)) {
            return true;
        }
        q8a16_dispatch(a, (int) T, nb, ctx.stream());
        return true;
    }
    if (n_planar == n) {
        q8a16_args a{};
        a.n = n;
        for (int k = 0; k < n; ++k) {
            a.vx[k]    = (const char *) dsts[k]->src[0]->data;
            a.x[k]     = (const float *) dsts[k]->src[1]->data;
            a.dst[k]   = (float *) dsts[k]->data;
            a.srow[k]  = (int64_t) dsts[k]->src[0]->nb[1];
            a.nrows[k] = (int) dsts[k]->src[0]->ne[1];
            a.sx[k]    = (int64_t) (dsts[k]->src[1]->nb[1] / sizeof(float));
            a.sd[k]    = (int64_t) (dsts[k]->nb[1] / sizeof(float));
        }
        if (!ggml_cuda_q8p_launch_a16(a, (int) T, nb, ctx.stream())) {
            GGML_ABORT("q8p: planar Q8_0 group failed q8p_launch_a16 (n=%d, T=%d, nb=%d)", n, (int) T, nb);
        }
        return true;
    }
    // Mixed group (e.g. a G1-excluded weight alongside planar weights): split into one planar and one native launch.
    q8a16_args a_p{}, a_n{};
    const ggml_tensor * first_native = nullptr;
    for (int k = 0; k < n; ++k) {
        q8a16_args & dst_a = is_planar[k] ? a_p : a_n;
        if (!is_planar[k] && first_native == nullptr) {
            first_native = dsts[k]->src[0];
        }
        const int j = dst_a.n++;
        dst_a.vx[j]    = (const char *) dsts[k]->src[0]->data;
        dst_a.x[j]     = (const float *) dsts[k]->src[1]->data;
        dst_a.dst[j]   = (float *) dsts[k]->data;
        dst_a.srow[j]  = (int64_t) dsts[k]->src[0]->nb[1];
        dst_a.nrows[j] = (int) dsts[k]->src[0]->ne[1];
        dst_a.sx[j]    = (int64_t) (dsts[k]->src[1]->nb[1] / sizeof(float));
        dst_a.sd[j]    = (int64_t) (dsts[k]->nb[1] / sizeof(float));
    }
    if (!ggml_cuda_q8p_launch_a16(a_p, (int) T, nb, ctx.stream())) {
        GGML_ABORT("q8p: mixed planar Q8_0 group failed q8p_launch_a16 (n_planar=%d, T=%d, nb=%d)", a_p.n, (int) T, nb);
    }
    if (!ggml_cuda_q8tc_try(ctx, a_n, (int) T, nb, first_native, true)) {
        q8a16_dispatch(a_n, (int) T, nb, ctx.stream());
    }
    return true;
}

#else

bool ggml_cuda_q8a16_wanted(const ggml_backend_cuda_context &, const ggml_tensor *, int64_t) { return true; }
bool ggml_cuda_q8a16_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_q8a16_group(ggml_backend_cuda_context &, ggml_tensor * const *, int, bool) { return false; }
bool ggml_cuda_q8a16_mul_mat_id(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }

#endif
