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
    constexpr int width = AIT5V_BLOCK_K;
    if (!plan || plan->is_diag_only || plan->K != K || bi <= 0 || bi >= K / width ||
        plan->blk_w != 128 || plan->U_rot.size() != (size_t) K * K) return false;

    const int64_t c0 = bi * width;
    U_panel_out.resize((size_t) c0 * width);

    // Solve F U_bb = U_<b,b. Keep all four chunks in double until the last substitution.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < c0; ++i) {
        double f[width];
        const float * src = plan->U_rot.data() + i * K + c0;
        std::copy_n(src, width, f);
        for (int j = 0; j < width - 128; ++j) {
            if (f[j] == 0.0) continue;
            const float * u = plan->U_rot.data() + (c0 + j) * K + c0;
            for (int k = (j / 128 + 1) * 128; k < width; ++k) f[k] -= f[j] * u[k];
        }
        std::copy_n(f, width, U_panel_out.data() + i * width);
    }
    return true;
}

bool ait5v_compute_block_col_weights(
        const ai4_v3_hess_plan * plan,
        int64_t bi,
        float col_w_out[AIT5V_BLOCK_K]) {
    constexpr int width = AIT5V_BLOCK_K;
    if (!plan || !col_w_out || bi < 0 || bi >= plan->K / width ||
        plan->S_512.size() != (size_t) plan->K * width) return false;

    const double * m = plan->S_512.data() + bi * width * width;
    double sum = 0.0;
    for (int i = 0; i < width; ++i) {
        const double d = m[i * (width + 1)];
        if (!(d > 0.0)) return false;
        sum += d;
    }
    if (!std::isfinite(sum)) return false;
    for (int i = 0; i < width; ++i) {
        col_w_out[i] = (float) (width * (m[i * (width + 1)] / sum));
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < M; ++r) {
        const float * er = E_all + (size_t) r * (size_t) K;
        float *       yr = Y_blk + (size_t) r * AIT5V_BLOCK_K;
        float acc[AIT5V_BLOCK_K] = {};
        for (int64_t i = 0; i < prev_K; ++i) {
            const float ei = er[i];
            if (ei == 0.0f) continue;
            const float * ui = U_panel.data() + (size_t) i * AIT5V_BLOCK_K;
            for (int c = 0; c < AIT5V_BLOCK_K; ++c) acc[c] = std::fma(ei, ui[c], acc[c]);
        }
        for (int c = 0; c < AIT5V_BLOCK_K; ++c) yr[c] += acc[c];
    }
}

float ait5v_initial_scale(const float * y, const float * col_w, float default_unit) {
    double ssq = 0.0, w_sum = 0.0;
    for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
        const double w = col_w ? col_w[i] : 1.0;
        ssq += w * y[i] * y[i];
        w_sum += w;
    }
    const double rms = std::sqrt(ssq / w_sum);
    if (!std::isfinite(rms) || rms * (double) default_unit > 65504.0) return -1.0f;
    if (rms <= 1e-12) return 0.0f;
    const uint16_t bits = ait5v_cpu_f32_to_f16((float) (rms * (double) default_unit));
    return ai4_fp16_to_fp32(std::max<uint16_t>(1, bits));
}

bool ait5v_finish_row(const float * y, const double * metric, float scale, const uint32_t * coarse,
                      uint32_t * fine, uint16_t & scale_bits, const float * raw, float * error, int f_bits) {
    constexpr int width = AIT5V_BLOCK_K;
    const bool is_4v      = (f_bits == 2);
    const int  n_fine     = is_4v ? 4 : 8;
    const int  step_delta = is_4v ? AIT4V_DELTA : AIT5V_DELTA;
    const int  centre_i   = is_4v ? (int) AIT4V_CENTRE : (int) AIT5V_CENTRE;
    const int  fine_words = is_4v ? AIT4V_FINE_ROW_WORDS : AIT5V_FINE_ROW_WORDS;
    if (!std::isfinite(scale) || scale < 0.0f) return false;
    if (scale == 0.0f) {
        scale_bits = 0;
        std::fill_n(fine, fine_words, 0u);
        if (error) std::copy_n(raw, width, error);
        return true;
    }

    int f[width];
    double q[width], my[width] = {}, mq[width] = {};
    for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
        const uint32_t cw = ait5v_coarse_u32(ait5v_get_state(coarse, s), s & 3);
        for (int e = 0; e < 4; ++e) {
            const int i = 4 * s + e;
            const int base = AIT5V_SC * (int) ((cw >> (8 * e)) & 255) - centre_i;
            double best = INFINITY;
            for (int j = 0; j < n_fine; ++j) {
                const int val = base + j * step_delta;
                const double diff = y[i] - val * (double) scale;
                if (diff * diff < best) {
                    best = diff * diff;
                    f[i] = j;
                    q[i] = val;
                }
            }
        }
    }

    // Maintain M y and M q so each fine-code change costs one column update.
    for (int i = 0; i < width; ++i) {
        if (metric) {
            const double * row = metric + i * width;
            for (int j = 0; j < width; ++j) {
                my[j] += row[j] * y[i];
                mq[j] += row[j] * q[i];
            }
        } else {
            my[i] = y[i];
            mq[i] = q[i];
        }
    }
    scale_bits = ait5v_cpu_f32_to_f16(scale);
    // Start from the diagonal fit. Resolve the strongest residuals one fine step at a time before moving the whole row scale.
    for (int pass = 0; pass < 3; ++pass) {
        if (pass > 0) {
            const double step = (double) scale * step_delta;
            for (int move = 0; move < width; ++move) {
                int best = -1;
                double gain = 0.0;
                for (int i = 0; i < width; ++i) {
                    const double g = my[i] - scale * mq[i];
                    const double improvement = 2 * std::abs(g) - step * metric[i * (width + 1)];
                    if (improvement > gain && (g > 0 ? f[i] < (n_fine - 1) : f[i] > 0)) {
                        gain = improvement;
                        best = i;
                    }
                }
                if (best < 0) break;
                const int shift = my[best] > scale * mq[best] ? 1 : -1;
                f[best] += shift;
                const int delta = step_delta * shift;
                q[best] += delta;
                const double * row = metric + best * width;
                for (int j = 0; j < width; ++j) mq[j] += delta * row[j];
            }
        }

        double num = 0.0, den = 0.0;
        for (int i = 0; i < width; ++i) {
            if (metric && pass == 0) {
                const double w = metric[i * (width + 1)];
                num += w * q[i] * y[i];
                den += w * q[i] * q[i];
            } else {
                num += q[i] * my[i];
                den += q[i] * mq[i];
            }
        }
        if (!std::isfinite(num) || !std::isfinite(den)) return false;
        if (den > 0.0 && num > 0.0) {
            // Check the adjacent half as well, since a float intermediate can round to an exact midpoint.
            const double optimum = std::min(num / den, 65504.0);
            const int nearest = ait5v_cpu_f32_to_f16((float) optimum);
            const int neighbor = nearest + (ai4_fp16_to_fp32(nearest) < optimum ? 1 : -1);
            for (int bits : { nearest, neighbor }) {
                if (bits <= 0 || bits > 0x7bff) continue;
                const double d = ai4_fp16_to_fp32((uint16_t) bits);
                if ((d - scale) * ((d + scale) * den - 2.0 * num) < 0.0) {
                    scale_bits = (uint16_t) bits;
                    scale = (float) d;
                }
            }
        }
        if (!metric) break;
    }
    for (int g = 0; g < AIT5V_GROUPS_PER_BLOCK; ++g) {
        uint32_t steps[8] = {};
        for (int i = 0; i < 32; ++i) steps[i / 4] |= (uint32_t) f[32 * g + i] << (8 * (i % 4));
        if (is_4v) {
            ait4v_pack_fine8(steps, fine + 2 * g);
        } else {
            ait5v_pack_fine8(steps, fine + 3 * g);
        }
    }
    if (error) {
        for (int i = 0; i < width; ++i) error[i] = raw[i] - scale * (float) q[i];
    }
    return true;
}

namespace {

// Per-format constants for the shared coarse+fine vernier CPU encoder (AIT5V_U2_512 / AIT4V_U2_512).
struct aitv_cpu_fmt {
    size_t (*slab_nbytes)(int64_t K);
    float  (*encode_ring_w)(const float *, const float *, float, int, int, uint32_t *, uint32_t *, float *);
    int    block_bytes;
    int    fine_row_words;
    float  default_unit;
    int    f_bits;
};

const aitv_cpu_fmt aitv_cpu_fmt_5v = {
    ggml_ait5v_slab_nbytes, ggml_ait5v_encode_ring512_rotated_w, AIT5V_BLOCK_BYTES, AIT5V_FINE_ROW_WORDS, AIT5V_DEFAULT_UNIT, 3,
};

const aitv_cpu_fmt aitv_cpu_fmt_4v = {
    ggml_ait4v_slab_nbytes, ggml_ait4v_encode_ring512_rotated_w, AIT4V_BLOCK_BYTES, AIT4V_FINE_ROW_WORDS, AIT4V_DEFAULT_UNIT, 2,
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
    keep = std::min(keep, 1024);
    if (starts <= 0) starts = 1;
    if (plan && (plan->K != K || plan->rb != 256 || plan->blk_w != 128 || (!plan->is_diag_only && plan->U_rot.size() != (size_t) K * K))) return false;

    std::vector<float> W_rot((size_t) M * (size_t) K);
    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, 256, pis ? pis_inv.data() : nullptr);

    for (float v : W_rot) if (!std::isfinite(v)) return false;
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
        const bool use_col_w = plan && opts.hess_scale;
        if (use_col_w && !ait5v_compute_block_col_weights(plan, bi, col_w)) return false;
        const double * metric = use_col_w ? plan->S_512.data() + bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K : nullptr;
        const bool do_sink = (opts.dead_col_mask != nullptr && opts.sink_cap > 0.0f && opts.sink_n_obs >= opts.sink_min_obs);
        const float * row_w = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;
        uint64_t local_sink_cols = 0u;
        int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed) reduction(+:local_sink_cols)
#endif
        for (int64_t r = 0; r < M; ++r) {
            const int64_t slab = r / AIT5V_SLAB_ROWS;
            const int64_t sr   = r % AIT5V_SLAB_ROWS;
            uint8_t * blk = dst + (size_t) slab * slab_b + (size_t) bi * (size_t) fmt.block_bytes;
            uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
            uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
            uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * (size_t) fmt.fine_row_words;

            const size_t off = (size_t) r * K + bi * AIT5V_BLOCK_K;
            const float * yr = Y_blk.data() + (size_t) r * AIT5V_BLOCK_K;
            const bool dead_row = (row_w != nullptr && row_w[(size_t) r] >= 0.0f && row_w[(size_t) r] <= opts.dead_row_eps);
            float scale = ait5v_initial_scale(yr, use_col_w ? col_w : nullptr, fmt.default_unit);
            if (scale < 0.0f) {
                failed = 1;
                continue;
            }
            if (scale > 0.0f) {
                if (dead_row) {
                    // Mechanism A: dead ReLU^2 row skips beam/scale refit overhead; clean fast quantization only.
                    fmt.encode_ring_w(yr, nullptr, scale, std::min(keep, 16), 1, cw, fw, nullptr);
                } else {
                    fmt.encode_ring_w(yr, use_col_w ? col_w : nullptr, scale, keep, starts, cw, fw, nullptr);
                }
            }
            float y_sink_buf[AIT5V_BLOCK_K];
            const float * yr_fit = yr;
            if (do_sink && scale > 0.0f && !dead_row) {
                const uint8_t * dc_blk = opts.dead_col_mask + (size_t) bi * AIT5V_BLOCK_K;
                bool any_dead = false;
                for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                    if (dc_blk[c]) { any_dead = true; break; }
                }
                if (any_dead) {
                    double e2 = 0.0;
                    for (int c = 0; c < AIT5V_BLOCK_K; ++c) e2 += (double) yr[c] * (double) yr[c];
                    const float abs_cap = opts.sink_cap * (float) std::sqrt(e2 / (double) AIT5V_BLOCK_K);
                    if (abs_cap > 0.0f && std::isfinite(abs_cap)) {
                        std::memcpy(y_sink_buf, yr, sizeof(y_sink_buf));
                        uint16_t tmp_dh = 0u;
                        const int f_bits = fmt.f_bits;
                        const int n_fine = (f_bits == 2) ? 4 : 8;
                        const int step_delta = (f_bits == 2) ? AIT4V_DELTA : AIT5V_DELTA;
                        const int centre_i = (f_bits == 2) ? (int) AIT4V_CENTRE : (int) AIT5V_CENTRE;
                        for (int sit = 0; sit < 2; ++sit) {
                            if (!ait5v_finish_row(y_sink_buf, metric, scale, cw, fw, tmp_dh, W_rot.data() + off, nullptr, f_bits)) {
                                failed = 1;
                                break;
                            }
                            const float sc_cur = ai4_fp16_to_fp32(tmp_dh);
                            float q_cur[AIT5V_BLOCK_K];
                            for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
                                const uint32_t cword = ait5v_coarse_u32(ait5v_get_state(cw, s), s & 3);
                                for (int e = 0; e < 4; ++e) {
                                    const int idx = 4 * s + e;
                                    const int base = AIT5V_SC * (int) ((cword >> (8 * e)) & 255) - centre_i;
                                    int best_j = 0;
                                    double best_d = INFINITY;
                                    for (int j = 0; j < n_fine; ++j) {
                                        const double d = (double) y_sink_buf[idx] - (double) (base + j * step_delta) * (double) sc_cur;
                                        if (d * d < best_d) { best_d = d * d; best_j = j; }
                                    }
                                    q_cur[idx] = (float) (base + best_j * step_delta) * sc_cur;
                                }
                            }
                            for (int sub = 0; sub < 2; ++sub) {
                                ai4_v3_nullspace_sink_step_cpu(
                                    yr + sub * 256, q_cur + sub * 256, 256,
                                    dc_blk + sub * 256, abs_cap, y_sink_buf + sub * 256, nullptr);
                            }
                        }
                        if (!failed) {
                            yr_fit = y_sink_buf;
                            for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                                if (dc_blk[c]) ++local_sink_cols;
                            }
                        }
                    }
                }
            }
            if (!failed && !ait5v_finish_row(yr_fit, metric, scale, cw, fw, dh[sr], W_rot.data() + off, do_ldlq ? E_all.data() + off : nullptr, fmt.f_bits)) failed = 1;
        }
        if (opts.sink_count_out) *opts.sink_count_out += local_sink_cols;
        if (failed) return false;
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
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    return aitv_cpu_encode_tensor_impl(aitv_cpu_fmt_4v, W, M, K, plan, pis, opts, dst, dst_nbytes, keep, starts, u512_panels);
}
