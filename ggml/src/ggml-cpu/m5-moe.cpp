#include "m5-moe.h"

#include "ggml-cpu-impl.h"
#include "ops.h"
#include "ggml-impl.h"
#include "ggml-aif25v3.h"
#include "vec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

// Maths (refs/pr/35028 src/models/nemochonk.cpp build_moe, src/llama-graph.cpp build_relu_clamp / build_moe_ffn):
//   act(z) = relu(limit * tanh(z * (1 / limit)))^2
//   Y[:, r, t] = scale_dn * down_e . act(scale_up * up_e . x[:, t]),   e = ids[r, t]
//   out[:, t]  = rms_norm(sum_r w[r, t] * (y0 + y1)) * norm_w
// The operation order of act is the order of the unfused ops (scale, tanh, scale, relu, sqr).

static float m5_act(float z, float limit, float inv_limit) {
    float v = tanhf(z * inv_limit) * limit;
    v = v > 0.0f ? v : 0.0f;
    return v * v;
}

static bool m5_type_ok(enum ggml_type t) {
    if (t == GGML_TYPE_F32) {
        return true; // rows are used in place: F32 has no to_float callback
    }
    if (ggml_is_aif25_v3(t)) {
        return true; // 16-row slabs, original basis through ggml_aif25_v3_dequantize_slab
    }
    const struct ggml_type_traits * tt = ggml_get_type_traits(t);
    return tt != nullptr && tt->to_float != nullptr;
}

// the weights of one matrix: rows dense (nb[1] is the row size), experts nb[2] apart
static bool m5_mat_ok(const ggml_tensor * w) {
    if (w == nullptr || !m5_type_ok(w->type) || w->ne[3] != 1 || w->nb[0] != ggml_type_size(w->type)) {
        return false;
    }
    if (w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->nb[2] < w->nb[1] * (size_t) w->ne[1]) {
        return false;
    }
    if (ggml_is_aif25_v3(w->type) && (w->ne[1] % 16 != 0 || w->ne[0] % ggml_aif25_v3_span(w->type) != 0)) {
        return false;
    }
    return w->ne[0] % ggml_blck_size(w->type) == 0;
}

static int64_t m5_max(int64_t a, int64_t b) { return a > b ? a : b; }

bool ggml_cpu_m5_moe_supports(const ggml_tensor * dst) {
    if (!ggml_m5_moe_valid(dst)) { // shared validator: also covers graphs that did not come through the constructors (RPC)
        return false;
    }
    const int32_t mode = ggml_m5_moe_mode(dst);
    if (mode == GGML_M5_MOE_ACT) {
        return dst->src[0] != nullptr && dst->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[0]);
    }
    if (mode == GGML_M5_MOE_REDUCE) {
        return dst->src[0] != nullptr && dst->src[1] != nullptr && ggml_is_contiguous(dst->src[0]) && ggml_is_contiguous(dst);
    }
    if (mode != GGML_M5_MOE_EXPERTS) {
        return false;
    }
    for (int g = 0; g < 2; ++g) {
        const ggml_tensor * const * s = dst->src + 1 + 5 * g; // ids, map, up, down, rs
        if (g == 1 && s[0] == nullptr) {
            break;
        }
        if (!m5_mat_ok(s[2]) || !m5_mat_ok(s[3]) || s[0]->ne[0] != dst->ne[1]) {
            return false;
        }
        if (s[1] != nullptr && (s[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(s[1]) || s[1]->ne[1] != 1 || s[1]->ne[2] != 1)) {
            return false;
        }
        // sizes < 2^31 for the int casts below
        if (s[2]->ne[0] > (1 << 20) || s[2]->ne[1] > (1 << 20)) {
            return false;
        }
    }
    return ggml_is_contiguous(dst->src[0]) && ggml_is_contiguous(dst);
}

size_t ggml_cpu_m5_moe_work_size(const ggml_tensor * dst, int n_threads) {
    const int32_t mode = ggml_m5_moe_mode(dst);
    int64_t floats = 0;
    if (mode == GGML_M5_MOE_EXPERTS) {
        const int64_t K1 = dst->src[0]->ne[0];
        const int64_t F  = dst->src[3]->ne[1];
        floats = F + 16 * m5_max(K1, F) + 2 * CACHE_LINE_SIZE_F32;
    } else if (mode == GGML_M5_MOE_REDUCE) {
        floats = dst->ne[0] + 2 * CACHE_LINE_SIZE_F32;
    }
    return (size_t) floats * sizeof(float) * (size_t) n_threads;
}

// y[m] = sum_k W[m, k] * x[k] for expert e of w; rowbuf holds 16 dequantised rows
static void m5_matvec(const ggml_tensor * w, int64_t e, const float * x, float * y, float * rowbuf) {
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    const char * base = (const char *) w->data + e * w->nb[2];
    const bool slab = ggml_is_aif25_v3(w->type);
    const struct ggml_type_traits * tt = ggml_get_type_traits(w->type); // to_float is null for F32 (handled above)
    for (int64_t r0 = 0; r0 < M; r0 += 16) {
        const int64_t n = std::min<int64_t>(16, M - r0);
        if (w->type == GGML_TYPE_F32) {
            for (int64_t i = 0; i < n; ++i) {
                float sum = 0.0f;
                ggml_vec_dot_f32((int) K, &sum, 0, (const float *) (base + (r0 + i) * w->nb[1]), 0, x, 0, 1);
                y[r0 + i] = sum;
            }
            continue;
        }
        if (slab) {
            const bool ok = ggml_aif25_v3_dequantize_slab(w->type, base, K, r0 / 16, rowbuf);
            GGML_ASSERT(ok && n == 16);
            GGML_UNUSED(ok);
        } else {
            for (int64_t i = 0; i < n; ++i) {
                tt->to_float(base + (r0 + i) * w->nb[1], rowbuf + i * K, K);
            }
        }
        for (int64_t i = 0; i < n; ++i) {
            float sum = 0.0f;
            ggml_vec_dot_f32((int) K, &sum, 0, rowbuf + i * K, 0, x, 0, 1);
            y[r0 + i] = sum;
        }
    }
}

static void m5_experts(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const int64_t K1 = x->ne[0];
    const int64_t R  = dst->ne[1];
    const int64_t T  = dst->ne[2];
    const float limit     = ggml_get_op_params_f32(dst, 1);
    const float inv_limit = 1.0f / limit;
    const int ng = dst->src[6] != nullptr ? 2 : 1;
    const int64_t F = dst->src[3]->ne[1];

    const int64_t per_thread = F + 16 * m5_max(K1, F) + 2 * CACHE_LINE_SIZE_F32;
    float * z      = (float *) params->wdata + (size_t) params->ith * per_thread;
    float * rowbuf = z + F;

    for (int64_t q = params->ith; q < R * T; q += params->nth) {
        const int64_t t = q / R;
        const int64_t r = q % R;
        float * y = (float *) dst->data + q * K1;

        int sel = -1;
        int64_t e = -1;
        for (int g = 0; g < ng && sel < 0; ++g) {
            const ggml_tensor * ids = dst->src[1 + 5 * g];
            const ggml_tensor * map = dst->src[2 + 5 * g];
            const ggml_tensor * up  = dst->src[3 + 5 * g];
            int32_t id = *(const int32_t *) ((const char *) ids->data + r * ids->nb[0] + t * ids->nb[1]);
            if (map) { // logical id -> group-local slot, -1 for the other group's experts
                id = (id >= 0 && id < map->ne[0]) ? (int32_t) ((const float *) map->data)[id] : -1;
            }
            if (id >= 0 && id < up->ne[2]) {
                sel = g;
                e   = id;
            }
        }
        if (sel < 0) {
            memset(y, 0, K1 * sizeof(float));
            continue;
        }
        const ggml_tensor * up = dst->src[3 + 5 * sel];
        const ggml_tensor * dn = dst->src[4 + 5 * sel];
        const ggml_tensor * rs = dst->src[5 + 5 * sel];
        const float s_up = rs ? ((const float *) rs->data)[(0 * T + t) * R + r] : 1.0f;
        const float s_dn = rs ? ((const float *) rs->data)[(1 * T + t) * R + r] : 1.0f;

        m5_matvec(up, e, (const float *) x->data + t * K1, z, rowbuf);
        for (int64_t f = 0; f < F; ++f) {
            z[f] = m5_act(z[f] * s_up, limit, inv_limit);
        }
        m5_matvec(dn, e, z, y, rowbuf);
        for (int64_t d = 0; d < K1; ++d) {
            y[d] *= s_dn;
        }
    }
}

static void m5_act_mode(const ggml_compute_params * params, ggml_tensor * dst) {
    const float limit     = ggml_get_op_params_f32(dst, 1);
    const float inv_limit = 1.0f / limit;
    const float * a = (const float *) dst->src[0]->data;
    float * out = (float *) dst->data;
    const int64_t n  = ggml_nelements(dst);
    const int64_t dr = (n + params->nth - 1) / params->nth;
    const int64_t i0 = std::min<int64_t>(n, dr * params->ith);
    const int64_t i1 = std::min<int64_t>(n, i0 + dr);
    for (int64_t i = i0; i < i1; ++i) {
        out[i] = m5_act(a[i], limit, inv_limit);
    }
}

static void m5_reduce(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * y0 = dst->src[0];
    const ggml_tensor * y1 = dst->src[3];
    const float * w  = (const float *) dst->src[1]->data;
    const float * nw = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
    const float eps  = ggml_get_op_params_f32(dst, 2);
    const int64_t K1 = y0->ne[0];
    const int64_t R  = y0->ne[1];
    const int64_t T  = y0->ne[2];
    float * acc = (float *) params->wdata + (size_t) params->ith * (K1 + 2 * CACHE_LINE_SIZE_F32);

    for (int64_t t = params->ith; t < T; t += params->nth) {
        for (int64_t d = 0; d < K1; ++d) {
            acc[d] = 0.0f;
        }
        for (int64_t r = 0; r < R; ++r) {
            const float wr = w[t * R + r];
            const float * a = (const float *) y0->data + (t * R + r) * K1;
            const float * b = y1 ? (const float *) y1->data + (t * R + r) * K1 : nullptr;
            for (int64_t d = 0; d < K1; ++d) {
                acc[d] += wr * (b ? a[d] + b[d] : a[d]);
            }
        }
        float * out = (float *) dst->data + t * K1;
        if (nw) {
            double sum = 0.0;
            for (int64_t d = 0; d < K1; ++d) {
                sum += (double) acc[d] * (double) acc[d];
            }
            const float mean  = (float) (sum / (double) K1);
            const float scale = 1.0f / sqrtf(mean + eps);
            for (int64_t d = 0; d < K1; ++d) {
                out[d] = (acc[d] * scale) * nw[d];
            }
        } else {
            for (int64_t d = 0; d < K1; ++d) {
                out[d] = acc[d];
            }
        }
    }
}

void ggml_cpu_m5_moe_compute(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (ggml_m5_moe_mode(dst)) {
        case GGML_M5_MOE_EXPERTS: m5_experts(params, dst);  break;
        case GGML_M5_MOE_ACT:     m5_act_mode(params, dst); break;
        case GGML_M5_MOE_REDUCE:  m5_reduce(params, dst);   break;
        default: GGML_ABORT("%s: unknown M5_MOE mode", __func__);
    }
}
