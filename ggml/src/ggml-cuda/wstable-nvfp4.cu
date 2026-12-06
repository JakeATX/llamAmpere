#include "wstable-nvfp4.cuh"
#include "wstable.cuh"
#include "nvfp4mt.cuh"
#include "nk-nvfp4-tc.cuh"
#include "mmvq.cuh"
#include "moe-cache.cuh"

#include <algorithm>
#include <cstdint>

bool ggml_cuda_wstable_nvfp4_moe_accepts(int cc, int64_t K, int64_t F, int64_t n_used, int64_t T) {
    return ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_NVFP4_MOE) &&
        T >= GGML_CUDA_WSTABLE_MIN_T && T <= GGML_CUDA_WSTABLE_MAX_T &&
        ggml_cuda_nvfp4moe_enabled() &&
        ggml_cuda_nvfp4moe_supported(cc, K, F, n_used);
}

static nvfp4moe_params wstable_nvfp4_slice(const nvfp4moe_params & P, int t0, int tc) {
    nvfp4moe_params C = P;
    C.T         = tc;
    C.write_sum = 0;
    C.x         = P.x + (int64_t) t0 * P.x_s2;
    C.ids       = P.ids + (int64_t) t0 * P.ids_s1;
    C.rw        = P.rw ? P.rw + (int64_t) t0 * P.rw_s2 : nullptr;
    // Reuse act and xq scratch across slices (T >= 9 > tc <= 8, so act and xq never overlap).
    C.act       = P.act;
    C.xq        = P.xq;
    C.e_out     = P.e_out + (int64_t) t0 * P.n_used * P.K;
    C.out       = P.out ? P.out + (int64_t) t0 * P.K : nullptr;
    C.actf      = nullptr;
    C.acth      = nullptr;
    return C;
}

bool ggml_cuda_wstable_nvfp4_moe_launch(const nvfp4moe_params & P, cudaStream_t stream) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_NVFP4_MOE) ||
            P.T < GGML_CUDA_WSTABLE_MIN_T || P.T > GGML_CUDA_WSTABLE_MAX_T ||
            P.f32act != 0 || !P.xq) {
        return false;
    }
    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(P.T, 8, 4, plan)) {
        return false;
    }

    nvfp4moe_params slices[8];
    GGML_ASSERT(plan.n <= 8);
    bool all_nk = true;
    bool all_mt = true;
    for (int s = 0; s < plan.n; ++s) {
        slices[s] = wstable_nvfp4_slice(P, plan.off[s], plan.len[s]);
        if (!ggml_cuda_nk_nvfp4_tc_accepts(slices[s])) {
            all_nk = false;
        }
        if (!ggml_cuda_nvfp4mt_accepts(slices[s])) {
            all_mt = false;
        }
    }
    if (!all_nk && !all_mt) {
        return false;
    }

    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_NVFP4_MOE, all_nk ? "nvfp4-moe-tc" : "nvfp4-moe-mt", P.T, plan);
    for (int s = 0; s < plan.n; ++s) {
        const bool ok = all_nk ? ggml_cuda_nk_nvfp4_tc_launch(slices[s], stream)
                               : ggml_cuda_nvfp4mt_launch(slices[s], stream);
        GGML_ASSERT(ok && "wstable nvfp4-moe: slice declined after pre-validation");
    }
    return true;
}

bool ggml_cuda_wstable_nvfp4_mmid_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_NVFP4_MOE) || !dst) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (!src0 || !src1 || !ids || src0->type != GGML_TYPE_NVFP4 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t T = dst->ne[2];
    if (T < GGML_CUDA_WSTABLE_MIN_T || T > GGML_CUDA_WSTABLE_MAX_T) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 ||
            src1->ne[2] != T || ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            src0->nb[0] != ggml_type_size(GGML_TYPE_NVFP4) ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (!src0->buffer || ggml_backend_buffer_get_type(src0->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_cuda_moe_cache_device_supports(dst, ctx.device)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int max_b = std::min<int>(MMVQ_MAX_BATCH_SIZE, get_mmvq_mmid_max_batch(GGML_TYPE_NVFP4, cc));
    if (max_b < 1) {
        return false;
    }
    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(T, max_b, std::min(4, max_b), plan)) {
        return false;
    }

    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_NVFP4_MOE, "nvfp4-mmid", T, plan);
    for (int s = 0; s < plan.n; ++s) {
        const int64_t t0 = plan.off[s];
        const int64_t tc = plan.len[s];
        ggml_tensor src1_s = *src1;
        src1_s.ne[2]     = tc;
        src1_s.nb[3]     = src1_s.nb[2] * (size_t) tc;
        src1_s.data      = (char *) src1->data + (size_t) t0 * src1->nb[2];
        src1_s.view_src  = src1->view_src ? src1->view_src : const_cast<ggml_tensor *>(src1);
        src1_s.view_offs = src1->view_offs + (size_t) t0 * src1->nb[2];

        ggml_tensor ids_s = *ids;
        ids_s.ne[1]     = tc;
        ids_s.nb[2]     = ids_s.nb[1] * (size_t) tc;
        ids_s.nb[3]     = ids_s.nb[2];
        ids_s.data      = (char *) ids->data + (size_t) t0 * ids->nb[1];
        ids_s.view_src  = ids->view_src ? ids->view_src : const_cast<ggml_tensor *>(ids);
        ids_s.view_offs = ids->view_offs + (size_t) t0 * ids->nb[1];

        ggml_tensor dst_s = *dst;
        dst_s.ne[2]     = tc;
        dst_s.nb[3]     = dst_s.nb[2] * (size_t) tc;
        dst_s.data      = (char *) dst->data + (size_t) t0 * dst->nb[2];
        dst_s.view_src  = dst->view_src ? dst->view_src : dst;
        dst_s.view_offs = dst->view_offs + (size_t) t0 * dst->nb[2];
        dst_s.src[1]    = &src1_s;
        dst_s.src[2]    = &ids_s;

        ggml_cuda_mul_mat_vec_q(ctx, src0, &src1_s, &ids_s, &dst_s);
    }
    return true;
}
