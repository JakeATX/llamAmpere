#include "gumbel-sample.h"

#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "../ggml-gumbel-rng.h"

bool ggml_cpu_gumbel_sample_supports(const struct ggml_tensor * dst) {
    return dst && dst->op == GGML_OP_GUMBEL_SAMPLE && dst->type == GGML_TYPE_I32 &&
           dst->src[0] && dst->src[0]->type == GGML_TYPE_F32 && dst->src[1] && dst->src[1]->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(dst->src[0]) && ggml_is_contiguous(dst->src[1]) && ggml_is_contiguous(dst) &&
           dst->src[0]->ne[0] > 0 && dst->src[0]->ne[0] < INT32_MAX && dst->src[0]->ne[1] > 0 &&
           dst->src[0]->ne[2] == 1 && dst->src[0]->ne[3] == 1 &&
           dst->src[1]->ne[0] == 2 && dst->src[1]->ne[1] == dst->src[0]->ne[1] && dst->src[1]->ne[2] == 1 && dst->src[1]->ne[3] == 1 &&
           dst->ne[0] == 1 && dst->ne[1] == dst->src[0]->ne[1] && dst->ne[2] == 1 && dst->ne[3] == 1;
}

void ggml_cpu_gumbel_sample_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * logits = dst->src[0];
    const struct ggml_tensor * keys   = dst->src[1];
    const int64_t n    = logits->ne[0];
    const int64_t rows = ggml_nrows(logits);
    const int     ith  = params->ith;
    const int     nth  = params->nth;

    for (int64_t r = ith; r < rows; r += nth) {
        const float *   x = (const float *) ((const char *) logits->data + r * logits->nb[1]);
        const int32_t * k = (const int32_t *) ((const char *) keys->data + r * keys->nb[1]);
        double  best = -INFINITY;
        int32_t arg  = -1;
        for (int64_t g = 0; g * 4 < n; ++g) {
            const struct ggml_gumbel_u4 u = ggml_gumbel_philox((uint32_t) g, (uint32_t) k[0], (uint32_t) k[1]);
            for (int l = 0; l < 4 && g * 4 + l < n; ++l) {
                const float v = x[g * 4 + l];
                if (!(v == v)) {
                    continue; // NaN logits never win
                }
                const double s = (double) v + (double) ggml_gumbel_noise(u.v[l]);
                if (s > best || (arg < 0 && s == best)) { // an all -inf row still picks its first non-NaN index, like the CUDA kernel
                    best = s;
                    arg  = (int32_t) (g * 4 + l);
                }
            }
        }
        ((int32_t *) ((char *) dst->data + r * dst->nb[1]))[0] = arg < 0 ? 0 : arg;
    }
}
