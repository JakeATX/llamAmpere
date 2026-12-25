#include "ait5v_encode.h"
#include "ggml-ai4.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static inline uint16_t ait5v_cpu_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        uint32_t m = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t) (sign | m);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t round_up = (mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && ((mant >> 13) & 1u));
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if (round_up) ++h;
    return (uint16_t) h;
}

void ait5v_apply_ldlq_feedback_cpu(
        const ai4_v3_hess_plan * plan,
        int64_t bi, int64_t M, int64_t K,
        const float * E_all,
        float * Y_blk) {
    if (!plan || plan->U_rot.empty() || plan->K != K) {
        return;
    }
    const int64_t c0 = bi * AIT5V_BLOCK_K;
    const int64_t c1 = c0 + AIT5V_BLOCK_K;
    if (c1 >= K) return;
    const int64_t rem = K - c1;
    const float * U = plan->U_rot.data();
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < M; ++r) {
        const float * er = E_all + (size_t) r * (size_t) K + (size_t) c1;
        float * yr = Y_blk + (size_t) r * (size_t) AIT5V_BLOCK_K;
        for (int64_t j = 0; j < AIT5V_BLOCK_K; ++j) {
            const float * uj = U + (size_t) (c0 + j) * (size_t) K + (size_t) c1;
            double acc = 0.0;
            for (int64_t k = 0; k < rem; ++k) {
                acc += (double) er[k] * (double) uj[k];
            }
            yr[j] += (float) acc;
        }
    }
}

bool ait5v_cpu_encode_tensor_ex(
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep, int starts) {
    if (!W || !dst || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) {
        return false;
    }
    const size_t slab_b = ggml_ait5v_slab_nbytes(K);
    const int64_t n_slabs = M / AIT5V_SLAB_ROWS;
    if (dst_nbytes < (size_t) n_slabs * slab_b) {
        return false;
    }
    if (keep <= 0) keep = 1024;
    if (starts <= 0) starts = 1;

    std::vector<float> Y((size_t) M * (size_t) K);
    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }
    ai4_v3_rotate_matrix_cpu(W, Y.data(), M, K, 256, pis ? pis_inv.data() : nullptr);

    const bool do_ldlq = (plan != nullptr && !plan->U_rot.empty() && plan->K == K && opts.use_ldlq);
    std::vector<float> E_all(do_ldlq ? (size_t) M * (size_t) K : 0u, 0.0f);
    std::vector<float> Y_blk((size_t) M * (size_t) AIT5V_BLOCK_K);

    std::memset(dst, 0, (size_t) n_slabs * slab_b);
    const int64_t n_blk = K / AIT5V_BLOCK_K;

    for (int64_t bi = n_blk - 1; bi >= 0; --bi) {
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(Y_blk.data() + (size_t) r * AIT5V_BLOCK_K,
                        Y.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                        AIT5V_BLOCK_K * sizeof(float));
        }
        if (do_ldlq) {
            ait5v_apply_ldlq_feedback_cpu(plan, bi, M, K, E_all.data(), Y_blk.data());
        }

#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < M; ++r) {
            const int64_t slab = r / AIT5V_SLAB_ROWS;
            const int64_t sr   = r % AIT5V_SLAB_ROWS;
            uint8_t * blk = dst + (size_t) slab * slab_b + (size_t) bi * AIT5V_BLOCK_BYTES;
            uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
            uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
            uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * AIT5V_FINE_ROW_WORDS;

            const float * yr = Y_blk.data() + (size_t) r * AIT5V_BLOCK_K;
            double ssq = 0.0;
            for (int i = 0; i < AIT5V_BLOCK_K; ++i) ssq += (double) yr[i] * (double) yr[i];
            const double rms = std::sqrt(ssq / (double) AIT5V_BLOCK_K);
            if (rms <= 1e-12) {
                dh[sr] = 0u;
                continue;
            }
            uint16_t d_u16 = ait5v_cpu_f32_to_f16((float) (rms * (double) AIT5V_DEFAULT_UNIT));
            float d_cur    = ai4_fp16_to_fp32(d_u16);
            if (d_cur <= 0.0f) { d_u16 = 0x0001u; d_cur = ai4_fp16_to_fp32(d_u16); }

            float q512[AIT5V_BLOCK_K];
            (void) ggml_ait5v_encode_ring512_rotated(yr, d_cur, keep, starts, cw, fw, q512);

            double num = 0.0, den = 0.0;
            for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                num += (double) q512[i] * (double) yr[i];
                den += (double) q512[i] * (double) q512[i];
            }
            if (den > 1e-18 && num > 0.0) {
                const uint16_t dr = ait5v_cpu_f32_to_f16((float) (num / den));
                if ((dr & 0x7C00u) != 0x7C00u && ai4_fp16_to_fp32(dr) > 0.0f) {
                    d_u16 = dr;
                    d_cur = ai4_fp16_to_fp32(d_u16);
                }
            }
            dh[sr] = d_u16;
            if (do_ldlq) {
                float * er = E_all.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
                for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                    er[i] = yr[i] - d_cur * q512[i];
                }
            }
        }
    }
    return true;
}
