#include "gdp-net.h"
#include "gdp-tapefold.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ops.h"
#include "vec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

// per-thread scratch floats: the working state D*Dv, the per-update delta Dv, then a cache line of slack
static int64_t gdp_work_floats(const ggml_tensor * dst) {
    const int64_t D  = dst->src[0]->ne[0];
    const int64_t Dv = dst->src[2]->ne[0];
    return D * Dv + Dv + 2 * CACHE_LINE_SIZE_F32;
}

bool ggml_cpu_gdp_net_supports(const ggml_tensor * dst) {
    if (dst != nullptr && dst->op == GGML_OP_GDP_NET &&
            ggml_get_op_params_i32(dst, 1) == GGML_GDP_MODE_TAPEFOLD) {
        return ggml_cpu_gdp_tapefold_supports(dst);
    }
    return ggml_gdp_net_valid(dst); // the one shared validator (types, shapes, strides, lens, result size)
}

size_t ggml_cpu_gdp_net_work_size(const ggml_tensor * dst, int n_threads) {
    if (dst != nullptr && dst->op == GGML_OP_GDP_NET &&
            ggml_get_op_params_i32(dst, 1) == GGML_GDP_MODE_TAPEFOLD) {
        return ggml_cpu_gdp_tapefold_work_size(dst, n_threads);
    }
    GGML_ASSERT(ggml_gdp_net_valid(dst)); // D, Dv <= 4096 there: the scratch size below cannot overflow
    return (size_t) gdp_work_floats(dst) * sizeof(float) * (size_t) n_threads;
}

void ggml_cpu_gdp_net_compute(const ggml_compute_params * params, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 1) == GGML_GDP_MODE_TAPEFOLD) {
        ggml_cpu_gdp_tapefold_compute(params, dst);
        return;
    }
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_beta  = dst->src[3];
    const ggml_tensor * src_decay = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];
    const ggml_tensor * src_lens  = dst->src[6];

    const int64_t D  = src_q->ne[0];
    const int64_t H  = src_q->ne[1];
    const int64_t N  = src_q->ne[2];
    const int64_t R  = src_k->ne[2];
    const int64_t Dv = src_v->ne[0];
    const int64_t S  = src_state->ne[3];
    const int64_t T  = N / S;
    const int64_t n_snap = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(n_snap >= 1 && N % S == 0);

    const float scale = 1.0f / sqrtf((float) D);

    const float * q     = (const float *) src_q->data;
    const float * k     = (const float *) src_k->data;
    const float * v     = (const float *) src_v->data;
    const float * beta  = (const float *) src_beta->data;
    const float * decay = (const float *) src_decay->data;
    const float * s_in  = (const float *) src_state->data;
    const int32_t * lens = src_lens ? (const int32_t *) src_lens->data : nullptr;

    float * attn  = (float *) dst->data;                       // [Dv, H, N]
    float * snaps = attn + Dv * H * N;                         // n_snap slots of D*Dv*H*S
    const int64_t slot_stride = D * Dv * H * S;

    const int ith = params->ith;
    const int nth = params->nth;

    float * state = (float *) params->wdata + (int64_t) ith * gdp_work_floats(dst) + CACHE_LINE_SIZE_F32; // [Dv][D]
    float * delta = state + D * Dv;

    const int64_t nr  = H * S;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t h   = ir % H;
        const int64_t seq = ir / H;

        int64_t len = lens ? (int64_t) lens[seq] : T;
        GGML_ASSERT(len >= 0 && len <= T);

        const int64_t head = seq * H + h;                       // the state / snapshot block of this (seq, head)
        memcpy(state, s_in + head * D * Dv, D * Dv * sizeof(float));

        for (int64_t t = 0; t < len; ++t) {
            const int64_t n = seq * T + t;

            const float * q_n = (const float *) ((const char *) src_q->data + n * src_q->nb[2] + h * src_q->nb[1]);
            const float   dec = decay[n * H + h];

            // decay on the first update only; the later updates have a decay of exactly 1
            ggml_vec_scale_f32((int) (D * Dv), state, expf(dec));

            for (int64_t a = 0; a < R; ++a) {
                const float * k_a = (const float *) ((const char *) src_k->data + n * src_k->nb[3] + a * src_k->nb[2] + h * src_k->nb[1]);
                const float * v_a = (const float *) ((const char *) src_v->data + n * src_v->nb[3] + a * src_v->nb[2] + h * src_v->nb[1]);
                const float   b_a = beta[(n * R + a) * H + h];

                // delta[j] = (v[j] - sum_i S[i][j] k[i]) * beta ; S[i][j] += k[i] delta[j]   (state[j*D + i] = S[i][j])
                for (int64_t j = 0; j < Dv; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32((int) D, &sum, 0, &state[j * D], 0, k_a, 0, 1);
                    delta[j] = (v_a[j] - sum) * b_a;
                }
                for (int64_t j = 0; j < Dv; ++j) {
                    ggml_vec_mad_f32((int) D, &state[j * D], k_a, delta[j]);
                }
            }

            // the output reads the state after the last update
            float * out = attn + (n * H + h) * Dv;
            for (int64_t j = 0; j < Dv; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32((int) D, &sum, 0, &state[j * D], 0, q_n, 0, 1);
                out[j] = sum * scale;
            }

            const int64_t slot = len - 1 - t;                   // 0 = the sequence's last token
            if (slot < n_snap) {
                memcpy(snaps + slot * slot_stride + head * D * Dv, state, D * Dv * sizeof(float));
            }
        }

        if (len == 0) {                                         // nothing ran: slot 0 is still the final state
            memcpy(snaps + head * D * Dv, state, D * Dv * sizeof(float));
        }
        for (int64_t t = len; t < T; ++t) {                     // padded tokens of a short sequence
            memset(attn + ((seq * T + t) * H + h) * Dv, 0, Dv * sizeof(float));
        }
    }
}
