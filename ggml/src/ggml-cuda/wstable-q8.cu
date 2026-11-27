#include "wstable-q8.cuh"
#include "wstable.cuh"
#include "q8tc.cuh"
#include "q8a16.cuh"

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
