#include "wstable-q8.cuh"
#include "wstable.cuh"
#include "q8tc.cuh"
#include "q8a16.cuh"
#include "nk-dense-tc.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

bool ggml_cuda_wstable_q8_try(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_Q8)) {
        return false;
    }
    if (!src0 || !src1 || !dst || src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int64_t T = src1->ne[1];
    if (T < GGML_CUDA_WSTABLE_MIN_T || T > GGML_CUDA_WSTABLE_MAX_T) {
        return false;
    }
    // Guard 5: plain non-compute weight buffer only.
    if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    // Guard 3: plain 2D single-batch matrix only; rows <= 16384 (disjoint from bit 32 head).
    if (src0->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || src0->ne[0] % QK8_0 != 0 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src0->nb[1] != (size_t) (src0->ne[0] / QK8_0) * sizeof(block_q8_0) ||
            src0->ne[1] < 1 || src0->ne[1] > 16384 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[0] != src0->ne[0] || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != src0->ne[1] || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src1->nb[1] % 16 != 0 || dst->nb[1] % sizeof(float) != 0 ||
            (uintptr_t) src1->data % 16 != 0) {
        return false;
    }

    // Path A: q8tc (default under --preset 24ink: GGML_CUDA_Q8TC=2).
    if (ggml_cuda_q8tc_mode() != 0) {
        ggml_cuda_wstable_plan plan{};
        if (ggml_cuda_wstable_make_plan(T, 8, 4, plan)) {
            const int64_t sx = (int64_t) (src1->nb[1] / sizeof(float));
            const int64_t sd = (int64_t) (dst->nb[1] / sizeof(float));
            const int nb = (int) (src0->ne[0] / QK8_0);

            // Guard 2: pre-validate every slice via ggml_cuda_q8tc_prep before launching any slice.
            q8a16_args args[8];
            GGML_ASSERT(plan.n <= 8);
            bool all_ok = true;
            for (int s = 0; s < plan.n; ++s) {
                q8a16_args & a = args[s];
                a = {};
                a.n        = 1;
                a.vx[0]    = (const char *) src0->data;
                a.x[0]     = (const float *) src1->data + (int64_t) plan.off[s] * sx;
                a.dst[0]   = (float *) dst->data + (int64_t) plan.off[s] * sd;
                a.srow[0]  = (int64_t) src0->nb[1];
                a.nrows[0] = (int) src0->ne[1];
                a.sx[0]    = sx;
                a.sd[0]    = sd;
                if (ggml_cuda_q8tc_prep(ctx, a, plan.len[s], nb, src0, false) == 0) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_DENSE_Q8, "dense-q8tc", T, plan);
                for (int s = 0; s < plan.n; ++s) {
                    const bool ok = ggml_cuda_q8tc_try(ctx, args[s], plan.len[s], nb, src0, false);
                    GGML_ASSERT(ok && "wstable dense-q8tc: slice declined after pre-validation");
                }
                return true;
            }
        }
    }

    // Path B: q8a16 fallback when GGML_CUDA_Q8TC=0 (default without 24ink preset) or q8tc declines shape.
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int max_t     = std::min(8, ggml_cuda_q8a16_max_t());
    if (!ggml_cuda_q8a16_enabled() || max_t < 4 || !GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32 ||
            (uintptr_t) src0->data % 2 != 0) {
        return false;
    }
    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(T, max_t, 4, plan)) {
        return false;
    }

    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_DENSE_Q8, "dense-q8a16", T, plan);
    for (int s = 0; s < plan.n; ++s) {
        const int64_t off = plan.off[s];
        const int64_t len = plan.len[s];
        ggml_tensor x_s = *src1;
        x_s.ne[1]     = len;
        x_s.nb[2]     = x_s.nb[1] * (size_t) len;
        x_s.nb[3]     = x_s.nb[2];
        x_s.data      = (char *) src1->data + (size_t) off * src1->nb[1];
        x_s.view_src  = src1->view_src ? src1->view_src : const_cast<ggml_tensor *>(src1);
        x_s.view_offs = src1->view_offs + (size_t) off * src1->nb[1];

        ggml_tensor d_s = *dst;
        d_s.ne[1]     = len;
        d_s.nb[2]     = d_s.nb[1] * (size_t) len;
        d_s.nb[3]     = d_s.nb[2];
        d_s.data      = (char *) dst->data + (size_t) off * dst->nb[1];
        d_s.view_src  = dst->view_src ? dst->view_src : dst;
        d_s.view_offs = dst->view_offs + (size_t) off * dst->nb[1];

        const bool ok = ggml_cuda_q8a16_mul_mat(ctx, src0, &x_s, &d_s);
        GGML_ASSERT(ok && "wstable dense-q8a16: slice declined after pre-validation");
    }
    return true;
}

bool ggml_cuda_wstable_group_try(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_GROUP) || n < 2 || n > 8 || mms == nullptr || mms[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src1 = mms[0]->src[1];
    if (src1 == nullptr) {
        return false;
    }
    const int64_t T = src1->ne[1];
    if (T < GGML_CUDA_WSTABLE_MIN_T || T > GGML_CUDA_WSTABLE_MAX_T || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * d = mms[k];
        if (d == nullptr || d->src[1] != src1 || d->ne[1] != T || d->ne[2] != 1 || d->ne[3] != 1) {
            return false;
        }
    }
    // 4..8 columns per slice, as bit 1 (the grouped Q8TC launch takes T = MINT (4) .. 8)
    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(T, 8, 4, plan) || plan.n > 8) {
        return false;
    }
    // per slice (T <= 64 at <= 8 columns: at most 8 slices): one src1 view and one dst view per member (their src[1] = that slice's src1 view)
    ggml_tensor xs[8];
    ggml_tensor ds[8][8];
    ggml_tensor * dp[8][8];
    bool use_nk[8];
    for (int s = 0; s < plan.n; ++s) {
        const int64_t off = plan.off[s];
        const int64_t len = plan.len[s];
        ggml_tensor & x = xs[s];
        x = *src1;
        x.ne[1]     = len;
        x.nb[2]     = x.nb[1] * (size_t) len;
        x.nb[3]     = x.nb[2];
        x.data      = (char *) src1->data + (size_t) off * src1->nb[1];
        x.view_src  = src1->view_src ? src1->view_src : const_cast<ggml_tensor *>(src1);
        x.view_offs = src1->view_offs + (size_t) off * src1->nb[1];
        for (int k = 0; k < n; ++k) {
            ggml_tensor & d = ds[s][k];
            d = *mms[k];
            d.ne[1]     = len;
            d.nb[2]     = d.nb[1] * (size_t) len;
            d.nb[3]     = d.nb[2];
            d.data      = (char *) mms[k]->data + (size_t) off * mms[k]->nb[1];
            d.view_src  = mms[k]->view_src ? mms[k]->view_src : mms[k];
            d.view_offs = mms[k]->view_offs + (size_t) off * mms[k]->nb[1];
            d.src[1]    = &x;
            dp[s][k]    = &d;
        }
        // the order ggml_cuda_mul_mat_vec_q_group_nc tries at a <= 8-column verify; its q8_1 MMVQ fallback is not
        // taken here (its q8_1 cache is keyed on the src1 tensor address): no slice launches unless every slice fits
        use_nk[s] = ggml_cuda_nk_dense_tc_group(ctx, dp[s], n, true);
        if (!use_nk[s] && !ggml_cuda_q8a16_group(ctx, dp[s], n, true)) {
            return false;
        }
    }
    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_GROUP, "ink-mmgroup", T, plan);
    for (int s = 0; s < plan.n; ++s) {
        const bool ok = use_nk[s] ? ggml_cuda_nk_dense_tc_group(ctx, dp[s], n, false) : ggml_cuda_q8a16_group(ctx, dp[s], n, false);
        GGML_ASSERT(ok && "wstable ink-mmgroup: slice declined after pre-validation");
    }
    return true;
}
