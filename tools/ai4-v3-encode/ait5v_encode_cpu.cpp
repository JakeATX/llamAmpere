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

bool ait5v_build_u512_panel(
        const ai4_v3_hess_plan * plan,
        int64_t bi, int64_t K,
        std::vector<float> & U_panel_out) {
    U_panel_out.clear();
    if (!plan || plan->is_diag_only || plan->U_rot.empty() || plan->K != K || bi <= 0) {
        return false;
    }
    const int64_t c0 = bi * AIT5V_BLOCK_K;
    if (c0 + AIT5V_BLOCK_K > K) {
        return false;
    }
    const int64_t prev_K = c0;
    const float * U = plan->U_rot.data();
    U_panel_out.resize((size_t) prev_K * (size_t) AIT5V_BLOCK_K);

#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < prev_K; ++i) {
        std::memcpy(U_panel_out.data() + (size_t) i * AIT5V_BLOCK_K,
                    U + (size_t) i * (size_t) K + (size_t) c0,
                    AIT5V_BLOCK_K * sizeof(float));
    }

    // Solve F * U_bb = U_panel in-place where U_bb = U_rot[c0:c0+512, c0:c0+512] is 4x4 upper-unit 128-block-triangular.
    for (int q = 1; q < 4; ++q) {
        for (int p = 0; p < q; ++p) {
            float U_pq[128 * 128];
            for (int r = 0; r < 128; ++r) {
                std::memcpy(U_pq + (size_t) r * 128u,
                            U + (size_t) (c0 + p * 128 + r) * (size_t) K + (size_t) (c0 + q * 128),
                            128u * sizeof(float));
            }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < prev_K; ++i) {
                const float * fp = U_panel_out.data() + (size_t) i * AIT5V_BLOCK_K + (size_t) (p * 128);
                float *       fq = U_panel_out.data() + (size_t) i * AIT5V_BLOCK_K + (size_t) (q * 128);
                for (int r = 0; r < 128; ++r) {
                    const float fr = fp[r];
                    if (fr == 0.0f) continue;
                    const float * ur = U_pq + (size_t) r * 128u;
                    for (int c = 0; c < 128; ++c) {
                        fq[c] -= fr * ur[c];
                    }
                }
            }
        }
    }
    return true;
}

bool ait5v_compute_block_col_weights(
        const ai4_v3_hess_plan * plan,
        int64_t bi,
        float col_w_out[AIT5V_BLOCK_K]) {
    for (int j = 0; j < AIT5V_BLOCK_K; ++j) col_w_out[j] = 1.0f;
    if (!plan || plan->S_ch.empty() || bi < 0) {
        return false;
    }
    const int64_t K   = plan->K;
    const int64_t c0  = bi * AIT5V_BLOCK_K;
    const int64_t ch0 = bi * 4;
    if (c0 + AIT5V_BLOCK_K > K || plan->S_ch.size() < (size_t) (ch0 + 4) * 128u * 128u) {
        return false;
    }

    double raw[AIT5V_BLOCK_K];
    double mean_w = 0.0;
    const bool has_full_u = (!plan->is_diag_only && !plan->U_rot.empty());
    const bool has_g01    = (plan->is_diag_only && plan->rb == 256 && !plan->G01_diag.empty());

    for (int p = 0; p < 4; ++p) {
        const float * Sp = plan->S_ch.data() + (size_t) (ch0 + p) * 128u * 128u;
        for (int jl = 0; jl < 128; ++jl) {
            const int j = p * 128 + jl;
            double v = (double) Sp[(size_t) jl * 128u + (size_t) jl];
            if (has_full_u) {
                for (int q = p + 1; q < 4; ++q) {
                    const float * u  = plan->U_rot.data() + (size_t) (c0 + j) * (size_t) K + (size_t) (c0 + q * 128);
                    const float * Sq = plan->S_ch.data() + (size_t) (ch0 + q) * 128u * 128u;
                    double qsum = 0.0;
                    for (int a = 0; a < 128; ++a) {
                        const double ua = (double) u[a];
                        if (ua == 0.0) continue;
                        const float * srow = Sq + (size_t) a * 128u;
                        double inner = 0.0;
                        for (int b = 0; b < 128; ++b) {
                            inner += (double) srow[b] * (double) u[b];
                        }
                        qsum += ua * inner;
                    }
                    v += qsum;
                }
            } else if (has_g01 && (p == 0 || p == 2)) {
                const int64_t pair_idx = (ch0 + p) / 2;
                const float * u  = plan->G01_diag.data() + (size_t) pair_idx * 128u * 128u + (size_t) jl * 128u;
                const float * Sq = plan->S_ch.data() + (size_t) (ch0 + p + 1) * 128u * 128u;
                double qsum = 0.0;
                for (int a = 0; a < 128; ++a) {
                    const double ua = (double) u[a];
                    if (ua == 0.0) continue;
                    const float * srow = Sq + (size_t) a * 128u;
                    double inner = 0.0;
                    for (int b = 0; b < 128; ++b) {
                        inner += (double) srow[b] * (double) u[b];
                    }
                    qsum += ua * inner;
                }
                v += qsum;
            }
            if (!std::isfinite(v) || v < 0.0) v = 0.0;
            raw[j] = v;
            mean_w += v;
        }
    }
    mean_w /= (double) AIT5V_BLOCK_K;
    if (!(mean_w > 1e-30) || !std::isfinite(mean_w)) {
        return false;
    }
    for (int j = 0; j < AIT5V_BLOCK_K; ++j) {
        const double wn = std::clamp(raw[j] / mean_w, 1e-4, 1e4);
        col_w_out[j] = (float) wn;
    }
    return true;
}

bool ait5v_build_all_u512_panels(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        std::vector<std::vector<float>> & panels_out) {
    panels_out.clear();
    if (!plan || plan->is_diag_only || plan->U_rot.empty() || plan->K != K || K <= 0 || (K % AIT5V_BLOCK_K) != 0) {
        return false;
    }
    const int64_t n_blk = K / AIT5V_BLOCK_K;
    panels_out.resize((size_t) n_blk);
    for (int64_t bi = 1; bi < n_blk; ++bi) {
        if (!ait5v_build_u512_panel(plan, bi, K, panels_out[(size_t) bi])) {
            panels_out.clear();
            return false;
        }
    }
    return true;
}

void ait5v_apply_ldlq_feedback_cpu(
        const ai4_v3_hess_plan * plan,
        int64_t bi, int64_t M, int64_t K,
        const float * E_all,
        float * Y_blk,
        const std::vector<float> * U_panel_opt) {
    if (!plan || plan->is_diag_only || plan->U_rot.empty() || plan->K != K || bi <= 0 || !E_all || !Y_blk) {
        return;
    }
    const int64_t prev_K = bi * AIT5V_BLOCK_K;
    std::vector<float> U_local;
    const std::vector<float> * U_src = U_panel_opt;
    if (!U_src || (int64_t) U_src->size() != prev_K * AIT5V_BLOCK_K) {
        if (!ait5v_build_u512_panel(plan, bi, K, U_local)) {
            return;
        }
        U_src = &U_local;
    }
    const std::vector<float> & U_panel = *U_src;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < M; ++r) {
        const float * er = E_all + (size_t) r * (size_t) K;
        float *       yr = Y_blk + (size_t) r * AIT5V_BLOCK_K;
        for (int64_t i = 0; i < prev_K; ++i) {
            const float ei = er[i];
            if (ei == 0.0f) continue;
            const float * ui = U_panel.data() + (size_t) i * AIT5V_BLOCK_K;
            for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                yr[c] += ei * ui[c];
            }
        }
    }
}

namespace {

// Per-format constants for the shared coarse+fine vernier CPU encoder (AIT5V_U2_512 / AIT4V_U2_512).
struct aitv_cpu_fmt {
    size_t (*slab_nbytes)(int64_t K);
    float  (*encode_ring_w)(const float *, const float *, float, int, int, uint32_t *, uint32_t *, float *);
    int    block_bytes;
    int    fine_row_words;
    float  default_unit;
};

const aitv_cpu_fmt aitv_cpu_fmt_5v = {
    ggml_ait5v_slab_nbytes, ggml_ait5v_encode_ring512_rotated_w, AIT5V_BLOCK_BYTES, AIT5V_FINE_ROW_WORDS, AIT5V_DEFAULT_UNIT,
};

const aitv_cpu_fmt aitv_cpu_fmt_4v = {
    ggml_ait4v_slab_nbytes, ggml_ait4v_encode_ring512_rotated_w, AIT4V_BLOCK_BYTES, AIT4V_FINE_ROW_WORDS, AIT4V_DEFAULT_UNIT,
};

bool aitv_cpu_encode_tensor_impl(
        const aitv_cpu_fmt & fmt,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    if (!W || !dst || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) {
        return false;
    }
    const size_t slab_b = fmt.slab_nbytes(K);
    const int64_t n_slabs = M / AIT5V_SLAB_ROWS;
    if (dst_nbytes < (size_t) n_slabs * slab_b) {
        return false;
    }
    if (keep <= 0) keep = 1024;
    if (starts <= 0) starts = 1;

    std::vector<float> W_rot((size_t) M * (size_t) K);
    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, 256, pis ? pis_inv.data() : nullptr);

    const bool do_ldlq = (plan != nullptr && !plan->is_diag_only && !plan->U_rot.empty() && plan->K == K && opts.use_ldlq);
    std::vector<float> E_all(do_ldlq ? (size_t) M * (size_t) K : 0u, 0.0f);
    std::vector<float> Y_blk((size_t) M * (size_t) AIT5V_BLOCK_K);

    std::memset(dst, 0, (size_t) n_slabs * slab_b);
    const int64_t n_blk = K / AIT5V_BLOCK_K;

    for (int64_t bi = 0; bi < n_blk; ++bi) {
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(Y_blk.data() + (size_t) r * AIT5V_BLOCK_K,
                        W_rot.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                        AIT5V_BLOCK_K * sizeof(float));
        }
        if (do_ldlq && bi > 0) {
            const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi) ? &(*u512_panels)[(size_t) bi] : nullptr;
            ait5v_apply_ldlq_feedback_cpu(plan, bi, M, K, E_all.data(), Y_blk.data(), up);
        }

        float col_w[AIT5V_BLOCK_K];
        const bool use_col_w = (plan != nullptr && opts.hess_scale) && ait5v_compute_block_col_weights(plan, bi, col_w);
        double w_sum = 0.0;
        for (int i = 0; i < AIT5V_BLOCK_K; ++i) w_sum += use_col_w ? (double) col_w[i] : 1.0;

#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < M; ++r) {
            const int64_t slab = r / AIT5V_SLAB_ROWS;
            const int64_t sr   = r % AIT5V_SLAB_ROWS;
            uint8_t * blk = dst + (size_t) slab * slab_b + (size_t) bi * (size_t) fmt.block_bytes;
            uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
            uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
            uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * (size_t) fmt.fine_row_words;

            const float * yr = Y_blk.data() + (size_t) r * AIT5V_BLOCK_K;
            double ssq = 0.0;
            for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                const double wv = use_col_w ? (double) col_w[i] : 1.0;
                ssq += wv * (double) yr[i] * (double) yr[i];
            }
            const double rms = std::sqrt(ssq / w_sum);
            if (rms <= 1e-12) {
                dh[sr] = 0u;
                if (do_ldlq) {
                    const float * wr = W_rot.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
                    float *       er = E_all.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
                    std::memcpy(er, wr, AIT5V_BLOCK_K * sizeof(float));
                }
                continue;
            }
            uint16_t d_u16 = ait5v_cpu_f32_to_f16((float) (rms * (double) fmt.default_unit));
            float d_cur    = ai4_fp16_to_fp32(d_u16);
            if (d_cur <= 0.0f) { d_u16 = 0x0001u; d_cur = ai4_fp16_to_fp32(d_u16); }

            float q512[AIT5V_BLOCK_K];
            (void) fmt.encode_ring_w(yr, use_col_w ? col_w : nullptr, d_cur, keep, starts, cw, fw, q512);

            double num = 0.0, den = 0.0;
            for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                const double wv = use_col_w ? (double) col_w[i] : 1.0;
                num += wv * (double) q512[i] * (double) yr[i];
                den += wv * (double) q512[i] * (double) q512[i];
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
                const float * wr = W_rot.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
                float *       er = E_all.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
                for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                    er[i] = wr[i] - d_cur * q512[i];
                }
            }
        }
    }
    return true;
}

} // namespace

bool ait5v_cpu_encode_tensor_ex(
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    return aitv_cpu_encode_tensor_impl(aitv_cpu_fmt_5v, W, M, K, plan, pis, opts, dst, dst_nbytes, keep, starts, u512_panels);
}

bool ait4v_cpu_encode_tensor_ex(
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep, int starts) {
    return aitv_cpu_encode_tensor_impl(aitv_cpu_fmt_4v, W, M, K, plan, pis, opts, dst, dst_nbytes, keep, starts, nullptr);
}
