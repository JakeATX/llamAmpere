#include "m5-res.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstring>
#include <vector>

bool ggml_cpu_m5_res_supports(const ggml_tensor * dst) {
    return ggml_m5_res_valid(dst);
}

void ggml_cpu_m5_res_compute(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * S = dst->src[0];
    const ggml_tensor * U = dst->src[1];
    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    const int  n_read    = ggml_get_op_params_i32(dst, 1);
    const bool has_up    = ggml_get_op_params_i32(dst, 2) != 0;
    const int  first_rd  = has_up ? 3 : 0;

    const int64_t E = S->ne[0];
    const int64_t T = S->ne[2];

    const float * mix = has_up ? (const float *) dst->src[2]->data : nullptr;
    const float * ws  = has_up ? (const float *) dst->src[3]->data : nullptr;
    const float * rd[2] = { (const float *) dst->src[4]->data, n_read > 1 ? (const float *) dst->src[6]->data : nullptr };
    const float * g [2] = { (const float *) dst->src[5]->data, n_read > 1 ? (const float *) dst->src[7]->data : nullptr };

    // per-thread row buffers: the summed stream of each read
    std::vector<float> sum((size_t) E * (size_t) n_read);

    for (int64_t t = params->ith; t < T; t += params->nth) {
        float * out = (float *) ((char *) dst->data + t*dst->nb[2]);
        for (int64_t c = 0; c < E; ++c) {
            float a[3];
            for (int s = 0; s < 3; ++s) {
                a[s] = *(const float *) ((const char *) S->data + c*S->nb[0] + s*S->nb[1] + t*S->nb[2]);
            }
            float n[3] = { a[0], a[1], a[2] };
            if (has_up) {
                const float u = *(const float *) ((const char *) U->data + c*U->nb[0] + t*U->nb[1]);
                for (int o = 0; o < 3; ++o) {
                    float acc = mix[o*3 + 0]*a[0];
                    acc += mix[o*3 + 1]*a[1];
                    acc += mix[o*3 + 2]*a[2];
                    n[o] = acc + ws[o]*u;
                    out[(size_t) o*E + c] = n[o];
                }
            }
            for (int j = 0; j < n_read; ++j) {
                float v = rd[j][0]*n[0];
                v += rd[j][1]*n[1];
                v += rd[j][2]*n[2];
                sum[(size_t) j*E + c] = v;
            }
        }
        for (int j = 0; j < n_read; ++j) {
            const float * v = sum.data() + (size_t) j*E;
            double ss = 0.0;
            for (int64_t c = 0; c < E; ++c) {
                ss += (double) v[c]*v[c];
            }
            // everything from the sum of squares on in double: finite inputs near FLT_MAX do not overflow the sum or the scale
            const double scale = 1.0/sqrt(ss/(double) E + (double) eps);
            float * o = out + (size_t) (first_rd + j)*E;
            for (int64_t c = 0; c < E; ++c) {
                o[c] = (float) (((double) v[c]*scale)*(double) g[j][c]);
            }
        }
    }
}
