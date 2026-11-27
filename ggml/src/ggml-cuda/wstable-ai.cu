// [W-WSTABLE-AI] Width-stable verify for AI+ dense products (GGML_CUDA_WSTABLE bit 64, default off): the unit types
// (AITk_U, ggml_cuda_mul_mat_ai4) and the trellis types (AIT2/3/4/2P, ggml_cuda_mul_mat_ait).
//
// Both entries pick their kernel by token count. ai4: at T <= 8 AIT5_U runs ait5a16 dense<T> (fp32 rotated activations),
// the other unit types decode-fast / mmv; at T 9..64 split-K kernels (ai5_midt_width, ai23_split_width, midt_u). ait: at
// T <= 8 ait_fast_nt<T>; at 9..64 the mid-T token tile with K split over CTAs. Split-K adds its partial planes in another
// fp32 order, so the outputs differ by 1-2 ulp, and the next int8 activation quantization amplifies that (24dense:
// whole-model KLD 2.7e-4 between a 33-token and an 8-token verify). With the bit set, a 9..64-token product runs as
// ceil(T/8) balanced slices of <= 8 columns through the same entry, so every column takes exactly the route and
// summation order of a <= 8-token verify. Host code only: no device code changes. Costs speed (one weight pass, one
// launch and one activation prep per slice).
#include "wstable-ai.cuh"
#include "wstable.cuh"
#include "ai4-mm.cuh"
#include "ait-mm.cuh"

bool ggml_cuda_wstable_ai_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                  ggml_tensor * dst) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI) || src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    const bool unit = ggml_ai4_rate(src0->type) != 0;
    if ((!unit && ggml_ait_rate(src0->type) == 0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // the layout guards both entries assert: decline instead, so the entry keeps its own checks
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t T = src1->ne[1]*src1->ne[2]*src1->ne[3];
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nelements(dst) != M*T) {
        return false;
    }
    ggml_cuda_wstable_plan plan;
    if (!ggml_cuda_wstable_make_plan(T, 8, 1, plan)) {
        return false;   // T outside 9..64
    }
    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_DENSE_AI, unit ? "dense-ai unit" : "dense-ai trellis", T, plan);

    // src1 and dst are contiguous, so token row r sits at r*nb[1] whatever ne[2] / ne[3] are: each slice is a flat
    // [K, len] / [M, len] view. K % 128 == 0 (both entries assert it) keeps every slice start 16-B aligned (ait5a16 /
    // quantize_act float4 loads).
    for (int s = 0; s < plan.n; ++s) {
        const int64_t off = plan.off[s];
        const int64_t len = plan.len[s];

        ggml_tensor x = *src1;
        x.ne[1] = len;
        x.ne[2] = 1;
        x.ne[3] = 1;
        x.nb[2] = x.nb[1]*len;
        x.nb[3] = x.nb[2];
        x.data  = (char *) src1->data + off*src1->nb[1];

        ggml_tensor y = *dst;
        y.ne[1] = len;
        y.ne[2] = 1;
        y.ne[3] = 1;
        y.nb[2] = y.nb[1]*len;
        y.nb[3] = y.nb[2];
        y.data  = (char *) dst->data + off*dst->nb[1];
        // no activation-prep cache key: ggml_cuda_mul_mat_ai4 keys ai_prep_cache on dst->src[1], and a stack copy's
        // address is reused by the next slice / product within the same graph epoch (a stale hit would be wrong data)
        y.src[1] = nullptr;

        if (unit) {
            ggml_cuda_mul_mat_ai4(ctx, src0, &x, &y);
        } else {
            ggml_cuda_mul_mat_ait(ctx, src0, &x, &y);
        }
    }
    return true;
}
