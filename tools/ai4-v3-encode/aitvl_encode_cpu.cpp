#include "aitvl_encode.h"
#include "../../ggml/src/ggml-ai4.h"
#include "../../ggml/src/ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static inline void aitvl_enc_rot256(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    ai4_fwht256(dst);
}

static inline uint16_t aitvl_enc_f32_to_f16(float f) { return GGML_FP32_TO_FP16(f); }
static inline float    aitvl_enc_f16_to_f32(uint16_t h) { return GGML_FP16_TO_FP32(h); }
static inline bool     aitvl_enc_f16_fin(uint16_t h) { return (h & 0x7C00u) != 0x7C00u; }

bool aitvl_extract_col_weights(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        std::vector<float> & col_w_out) {
    col_w_out.assign((size_t) K, 1.0f);
    if (!plan || plan->S_ch.empty() || K <= 0 || (K % 128) != 0) {
        return false;
    }
    const int64_t n_ch = K / 128;
    if ((int64_t) plan->S_ch.size() < n_ch * 128 * 128) {
        return false;
    }
    double sum = 0.0;
    for (int64_t ch = 0; ch < n_ch; ++ch) {
        const float * S = plan->S_ch.data() + (size_t) ch * 128u * 128u;
        for (int i = 0; i < 128; ++i) {
            const float d = std::max(0.0f, S[(size_t) i * 128u + (size_t) i]);
            col_w_out[(size_t) ch * 128u + (size_t) i] = d;
            sum += (double) d;
        }
    }
    const double mean = sum / (double) K;
    if (mean <= 1e-18 || !std::isfinite(mean)) {
        col_w_out.assign((size_t) K, 1.0f);
        return false;
    }
    const double inv = 1.0 / mean;
    for (int64_t i = 0; i < K; ++i) {
        // Clamp extreme weights to keep trellis dynamic range healthy.
        const float v = (float) std::clamp((double) col_w_out[(size_t) i] * inv, 0.05, 64.0);
        col_w_out[(size_t) i] = v;
    }
    return true;
}

bool aitvl_build_h_blocks(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        int B,
        std::vector<float> & h_blocks_out) {
    h_blocks_out.clear();
    if (!plan || K <= 0 || B <= 0 || (B % 128) != 0 || (K % B) != 0) {
        return false;
    }
    const int64_t n_ch  = K / 128;
    const int64_t n_blk = K / B;
    const int     c_per = B / 128;
    if ((int64_t) plan->S_ch.size() < n_ch * 128 * 128) {
        return false;
    }
    const bool has_full_U = (!plan->is_diag_only && (int64_t) plan->U_rot.size() == K * K);
    const bool has_g01    = (plan->is_diag_only && plan->rb == 256 &&
                             (int64_t) plan->G01_diag.size() >= (K / 256) * 128 * 128);

    h_blocks_out.assign((size_t) n_blk * (size_t) B * (size_t) B, 0.0f);
    std::vector<double> U((size_t) B * (size_t) B, 0.0);
    std::vector<double> US((size_t) B * (size_t) B, 0.0);
    std::vector<double> H((size_t) B * (size_t) B, 0.0);

    for (int64_t b = 0; b < n_blk; ++b) {
        const int64_t c0 = b * B;
        std::fill(U.begin(), U.end(), 0.0);
        for (int i = 0; i < B; ++i) U[(size_t) i * B + i] = 1.0;

        if (has_full_U) {
            for (int ci = 0; ci < c_per; ++ci) {
                for (int cj = ci + 1; cj < c_per; ++cj) {
                    const int64_t ri0 = c0 + (int64_t) ci * 128;
                    const int64_t rj0 = c0 + (int64_t) cj * 128;
                    for (int r = 0; r < 128; ++r) {
                        const float * src = plan->U_rot.data() + (size_t) (ri0 + r) * K + rj0;
                        double * dst = U.data() + (size_t) (ci * 128 + r) * B + cj * 128;
                        for (int c = 0; c < 128; ++c) dst[c] = (double) src[c];
                    }
                }
            }
        } else if (has_g01) {
            for (int ci = 0; ci < c_per; ++ci) {
                const int64_t gch = b * c_per + ci;
                if ((gch & 1) == 0 && ci + 1 < c_per) {
                    const float * G01 = plan->G01_diag.data() + (size_t) (gch / 2) * 128u * 128u;
                    for (int r = 0; r < 128; ++r) {
                        double * dst = U.data() + (size_t) (ci * 128 + r) * B + (ci + 1) * 128;
                        for (int c = 0; c < 128; ++c) dst[c] = (double) G01[(size_t) r * 128u + c];
                    }
                }
            }
        }

        // US = U * blockdiag(S_ch), exploiting block-upper-triangular U.
        std::fill(US.begin(), US.end(), 0.0);
        for (int cj = 0; cj < c_per; ++cj) {
            const float * S = plan->S_ch.data() + (size_t) (b * c_per + cj) * 128u * 128u;
            for (int ci = 0; ci <= cj; ++ci) {
                for (int r = 0; r < 128; ++r) {
                    const double * urow = U.data() + (size_t) (ci * 128 + r) * B + cj * 128;
                    double * dst = US.data() + (size_t) (ci * 128 + r) * B + cj * 128;
                    if (ci == cj) {
                        for (int c = 0; c < 128; ++c) dst[c] = (double) S[(size_t) r * 128u + c];
                    } else {
                        for (int k = 0; k < 128; ++k) {
                            const double uk = urow[k];
                            if (uk == 0.0) continue;
                            const float * Sk = S + (size_t) k * 128u;
                            for (int c = 0; c < 128; ++c) dst[c] += uk * (double) Sk[c];
                        }
                    }
                }
            }
        }

        // H = US * U^T (symmetrized to FP32).
        std::fill(H.begin(), H.end(), 0.0);
        for (int i = 0; i < B; ++i) {
            const int ci = i >> 7;
            for (int j = i; j < B; ++j) {
                const int cj = j >> 7;
                double acc = 0.0;
                // U[j, k] != 0 only for k >= cj * 128.
                const int k0 = cj * 128;
                const double * usi = US.data() + (size_t) i * B;
                const double * uj  = U.data()  + (size_t) j * B;
                for (int k = k0; k < B; ++k) acc += usi[k] * uj[k];
                (void) ci;
                H[(size_t) i * B + j] = acc;
                H[(size_t) j * B + i] = acc;
            }
        }
        float * out = h_blocks_out.data() + (size_t) b * (size_t) B * (size_t) B;
        for (size_t idx = 0; idx < (size_t) B * (size_t) B; ++idx) out[idx] = (float) H[idx];
    }
    return true;
}

static float refit_w_f32(const float * q, const float * x, const float * cw, int64_t n, float fallback) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double w = cw ? (double) cw[i] : 1.0;
        num += w * (double) q[i] * (double) x[i];
        den += w * (double) q[i] * (double) q[i];
    }
    return (den > 1e-18 && num > 0.0) ? (float) (num / den) : fallback;
}

static uint16_t refit_w_f16(const float * q, const float * x, const float * cw, int64_t n, uint16_t fallback) {
    const float f = refit_w_f32(q, x, cw, n, aitvl_enc_f16_to_f32(fallback));
    const uint16_t h = aitvl_enc_f32_to_f16(f);
    return (aitvl_enc_f16_fin(h) && aitvl_enc_f16_to_f32(h) > 0.0f) ? h : fallback;
}

static float row_w_rms(const float * x, const float * cw, int64_t n) {
    double ss = 0.0, ws = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double w = cw ? (double) cw[i] : 1.0;
        ss += w * (double) x[i] * (double) x[i];
        ws += w;
    }
    return (ws > 0.0) ? (float) std::sqrt(ss / ws) : 0.0f;
}

bool ai4_v3_format_supports_sink(enum ggml_type type) {
    return type == GGML_TYPE_AIT5V_U2_512 || type == GGML_TYPE_AIT4V_U2_512;
}

const char * aitvl_encoder_revision(void) {
    return "aitvl-enc-rev-3-v097";
}

bool aitvl_cpu_encode_tensor_ex(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    if (opts.sink_cap > 0.0f && !ai4_v3_format_supports_sink(type)) {
        fprintf(stderr, "[aitvl-cpu] ERROR: dead-column error sink requested (sink_cap=%g) on unsupported format %s\n",
                (double) opts.sink_cap, ggml_type_name(type));
        return false;
    }
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!W || !dst || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return false;
    if (dst_nbytes != (size_t) (M / AITVL_SLAB_ROWS) * sb) return false;
    memset(dst, 0, dst_nbytes);

    std::vector<float> col_w;
    const bool has_cw = aitvl_extract_col_weights(plan, K, col_w);
    const float * cw_base = has_cw ? col_w.data() : nullptr;

    std::vector<float> row_s((size_t) K), x_rot((size_t) K), q_rot((size_t) K);
    int keep175 = 64, keep2 = 64, keep3 = 64;
    if (const char * e = std::getenv("AMP_AIT175V_KEEP")) { const int v = std::atoi(e); if (v > 0) keep175 = v; }
    if (const char * e = std::getenv("AMP_AIT2V_KEEP")) { const int v = std::atoi(e); if (v > 0) keep2 = v; }
    if (const char * e = std::getenv("AMP_AIT3V_KEEP")) { const int v = std::atoi(e); if (v > 0) keep3 = v; }

    const int64_t n_slabs = M / AITVL_SLAB_ROWS;
    for (int64_t g = 0; g < n_slabs; ++g) {
        uint8_t * slab = dst + (size_t) g * sb;
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const int64_t gr = g * AITVL_SLAB_ROWS + r;
            const float * wr = W + (size_t) gr * (size_t) K;
            for (int64_t c = 0; c < K; ++c) {
                row_s[c] = pis ? wr[c] * ((pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f) : wr[c];
            }
            for (int64_t b = 0; b < K / 256; ++b) {
                aitvl_enc_rot256(row_s.data() + b * 256, x_rot.data() + b * 256);
            }
            // NOTE: All 4 Vernier formats use independent per-row scales, so multiplying a single row's objective
            // by a positive scalar opts.row_w[gr] cancels identically inside rms/refit and leaves the argmin unchanged.
            // Cross-row weighting enters strictly through two-sided row_plan->U_O feedback (see aitvl_cpu_encode_twosided).
            const float * cw = cw_base;

            bool ok = false;
            if (type == GGML_TYPE_AIT2V) {
                const int64_t n_steps = K / 4;
                const size_t pay_b = (size_t) AITVL_SLAB_ROWS * (size_t) n_steps;
                uint32_t * tails = (uint32_t *) (slab + pay_b);
                uint16_t * d_row = (uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0; continue; }
                uint16_t dh = aitvl_enc_f32_to_f16(rms * AIT2V_DEFAULT_UNIT);
                if (!aitvl_enc_f16_fin(dh) || aitvl_enc_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
                ok = ggml_ait2v_encode_row_rotated_cpu(x_rot.data(), K, cw, aitvl_enc_f16_to_f32(dh), keep2,
                                                       slab + (size_t) r * (size_t) n_steps, &tails[r], q_rot.data());
                d_row[r] = refit_w_f16(q_rot.data(), x_rot.data(), cw, K, dh);
            } else if (type == GGML_TYPE_AIT25V) {
                const int R = ggml_aitvl_ring_k(K);
                const int n_blk = (int) (K / R);
                const int n_words = (R == 512) ? 40 : 20;
                const int blk_w = n_words * AITVL_SLAB_ROWS;
                const int n_seg = ggml_ait25v_n_seg(K);
                uint32_t * W_soa = (uint32_t *) slab;
                uint16_t * scales = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_w * 4u);
                uint32_t w_row[40];
                ok = true;
                for (int seg = 0; seg < n_seg && ok; ++seg) {
                    const int64_t k0 = (int64_t) seg * AIT25V_K_SEG;
                    const int64_t k1 = std::min<int64_t>(k0 + AIT25V_K_SEG, K);
                    const float * cws = cw ? (cw + k0) : nullptr;
                    const float rms = row_w_rms(x_rot.data() + k0, cws, k1 - k0);
                    if (rms <= 1e-12f) { scales[(size_t) r * n_seg + seg] = 0; continue; }
                    uint16_t dh = aitvl_enc_f32_to_f16(rms * AIT25V_DEFAULT_UNIT);
                    if (!aitvl_enc_f16_fin(dh) || aitvl_enc_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
                    const float df = aitvl_enc_f16_to_f32(dh);
                    for (int blk = (int) (k0 / R); blk * R < k1 && ok; ++blk) {
                        ok = ggml_ait25v_encode_ring_rotated_cpu(x_rot.data() + blk * R, R, cw ? (cw + blk * R) : nullptr, df, w_row, q_rot.data() + blk * R);
                        uint32_t * dst_b = W_soa + (size_t) blk * (size_t) blk_w;
                        for (int w = 0; w < n_words; ++w) dst_b[w * AITVL_SLAB_ROWS + r] = w_row[w];
                    }
                    scales[(size_t) r * n_seg + seg] = refit_w_f16(q_rot.data() + k0, x_rot.data() + k0, cws, k1 - k0, dh);
                }
            } else if (type == GGML_TYPE_AIT3V) {
                const int R = ggml_aitvl_ring_k(K);
                const int n_blk = (int) (K / R);
                const int cw_words = R / 16, fw_words = R / 32;
                const int cw_bytes = AITVL_SLAB_ROWS * cw_words * 4;
                const int blk_b = (R / 256) * 1536;
                uint16_t * d_row = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0; continue; }
                uint16_t dh = aitvl_enc_f32_to_f16(rms * AIT3V_DEFAULT_UNIT);
                if (!aitvl_enc_f16_fin(dh) || aitvl_enc_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
                const float df = aitvl_enc_f16_to_f32(dh);
                ok = true;
                for (int blk = 0; blk < n_blk && ok; ++blk) {
                    uint8_t * bp = slab + (size_t) blk * (size_t) blk_b;
                    uint32_t * cw_p = (uint32_t *) bp + (size_t) r * (size_t) cw_words;
                    uint32_t * fw_p = (uint32_t *) (bp + cw_bytes) + (size_t) r * (size_t) fw_words;
                    ok = ggml_ait3v_encode_ring_rotated_cpu(x_rot.data() + blk * R, R, cw ? (cw + blk * R) : nullptr, df, keep3, cw_p, fw_p, q_rot.data() + blk * R);
                }
                d_row[r] = refit_w_f16(q_rot.data(), x_rot.data(), cw, K, dh);
            } else if (type == GGML_TYPE_AIT35V) {
                const int R = ggml_aitvl_ring_k(K);
                const int n_blk = (int) (K / R);
                const int row_bytes = (R == 512) ? 224 : 112;
                const int blk_b = AITVL_SLAB_ROWS * row_bytes;
                float * d_row = (float *) (slab + (size_t) n_blk * (size_t) blk_b);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0.0f; continue; }
                const float df = rms * AIT35V_DEFAULT_UNIT;
                ok = true;
                for (int blk = 0; blk < n_blk && ok; ++blk) {
                    uint32_t * rw_p = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b + (size_t) r * (size_t) row_bytes);
                    ok = ggml_ait35v_encode_ring_rotated_cpu(x_rot.data() + blk * R, R, cw ? (cw + blk * R) : nullptr, df, rw_p, q_rot.data() + blk * R);
                }
                d_row[r] = refit_w_f32(q_rot.data(), x_rot.data(), cw, K, df);
            } else if (type == GGML_TYPE_AIT175V) {
                const int n_blk = (int) (K / 256);
                const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES;
                uint32_t * tails = (uint32_t *) (slab + pay_b);
                uint16_t * d_row = (uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0; tails[r] = 0; continue; }
                uint16_t dh = aitvl_enc_f32_to_f16(rms * AIT175V_DEFAULT_UNIT);
                if (!aitvl_enc_f16_fin(dh) || aitvl_enc_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
                ok = ggml_ait175v_encode_row_rotated_cpu(x_rot.data(), K, cw, aitvl_enc_f16_to_f32(dh), keep175,
                                                         slab, r, &tails[r], q_rot.data());
                d_row[r] = refit_w_f16(q_rot.data(), x_rot.data(), cw, K, dh);
            } else if (type == GGML_TYPE_AIT3V2) {
                const int R = ggml_aitvl_ring_k(K);
                const int n_blk = (int) (K / R);
                const int n_words = (R == 512) ? 48 : 24;
                const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
                uint16_t * d_row = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0; continue; }
                uint16_t dh = aitvl_enc_f32_to_f16(rms * AIT3V2_DEFAULT_UNIT);
                if (!aitvl_enc_f16_fin(dh) || aitvl_enc_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
                const float df = aitvl_enc_f16_to_f32(dh);
                ok = true;
                uint32_t tmp_w[48];
                for (int blk = 0; blk < n_blk && ok; ++blk) {
                    ok = ggml_ait3v2_encode_ring_rotated_cpu(x_rot.data() + blk * R, R, cw ? (cw + blk * R) : nullptr, df, tmp_w, q_rot.data() + blk * R);
                    if (ok) {
                        uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                        for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                    }
                }
                d_row[r] = refit_w_f16(q_rot.data(), x_rot.data(), cw, K, dh);
            } else if (type == GGML_TYPE_AIT35V2) {
                const int R = ggml_aitvl_ring_k(K);
                const int n_blk = (int) (K / R);
                const int n_words = (R == 512) ? 56 : 28;
                const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
                float * d_row = (float *) (slab + (size_t) n_blk * (size_t) blk_b);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0.0f; continue; }
                const float df = rms * AIT35V2_DEFAULT_UNIT;
                ok = true;
                uint32_t tmp_w[56];
                for (int blk = 0; blk < n_blk && ok; ++blk) {
                    ok = ggml_ait35v2_encode_ring_rotated_cpu(x_rot.data() + blk * R, R, cw ? (cw + blk * R) : nullptr, df, tmp_w, q_rot.data() + blk * R);
                    if (ok) {
                        uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                        for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                    }
                }
                d_row[r] = refit_w_f32(q_rot.data(), x_rot.data(), cw, K, df);
            } else if (type == GGML_TYPE_AIT25V2) {
                const int R = ggml_aitvl_ring_k(K);
                const int n_blk = (int) (K / R);
                const int n_words = (R == 512) ? 40 : 20;
                const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
                float * d_row = (float *) (slab + (size_t) n_blk * (size_t) blk_b);
                const float rms = row_w_rms(x_rot.data(), cw, K);
                if (rms <= 1e-12f) { d_row[r] = 0.0f; continue; }
                const float df = rms * AIT25V2_DEFAULT_UNIT;
                ok = true;
                uint32_t tmp_w[40];
                for (int blk = 0; blk < n_blk && ok; ++blk) {
                    ok = ggml_ait25v2_encode_ring_rotated_cpu(x_rot.data() + blk * R, R, cw ? (cw + blk * R) : nullptr, df, tmp_w, q_rot.data() + blk * R);
                    if (ok) {
                        uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                        for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                    }
                }
                d_row[r] = refit_w_f32(q_rot.data(), x_rot.data(), cw, K, df);
            }
            if (!ok) return false;
        }
    }
    return true;
}

bool aitvl_cpu_encode_twosided(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    if (opts.sink_cap > 0.0f && !ai4_v3_format_supports_sink(type)) {
        fprintf(stderr, "[aitvl-cpu] ERROR: dead-column error sink requested (sink_cap=%g) on unsupported format %s\n",
                (double) opts.sink_cap, ggml_type_name(type));
        return false;
    }
    if (!row_plan) {
        return aitvl_cpu_encode_tensor_ex(type, W, M, K, col_plan, pis, opts, dst, dst_nbytes);
    }
    if (M <= 0 || row_plan->M != M || row_plan->U_O.size() < (size_t) M * (size_t) M) {
        fprintf(stderr, "[aitvl-cpu] ERROR: malformed non-null row_plan (plan->M=%lld expected=%lld U_O.size()=%zu need=%zu)\n",
                (long long) row_plan->M, (long long) M, row_plan->U_O.size(),
                (M > 0) ? (size_t) M * (size_t) M : (size_t) 0);
        return false;
    }
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!W || !dst || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return false;
    if (dst_nbytes != (size_t) (M / AITVL_SLAB_ROWS) * sb) return false;

    std::vector<float> W_s((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W + (size_t) r * (size_t) K;
        float * xr = W_s.data() + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            xr[c] = pis ? wr[c] * ((pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f) : wr[c];
        }
    }
    std::vector<float> X = W_s;
    const int64_t br = std::max<int64_t>(AITVL_SLAB_ROWS, (row_plan->br / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS);
    std::vector<float> Q;
    for (int64_t r0 = 0; r0 < M; r0 += br) {
        const int64_t nr = std::min<int64_t>(br, M - r0);
        uint8_t * dst_blk = dst + (size_t) (r0 / AITVL_SLAB_ROWS) * sb;
        ai4_v3_encode_opts sub_opts = opts;
        if (opts.row_w && opts.row_w_len >= r0 + nr) {
            sub_opts.row_w = opts.row_w + r0;
            sub_opts.row_w_len = nr;
        } else {
            sub_opts.row_w = nullptr;
            sub_opts.row_w_len = 0;
        }
        if (!aitvl_cpu_encode_tensor_ex(type, X.data() + (size_t) r0 * (size_t) K, nr, K, col_plan, nullptr,
                                        sub_opts, dst_blk, (size_t) (nr / AITVL_SLAB_ROWS) * sb)) {
            return false;
        }
        const int64_t r_next = r0 + nr;
        if (r_next >= M) break;
        Q.resize((size_t) nr * (size_t) K);
        for (int64_t g = 0; g < nr / AITVL_SLAB_ROWS; ++g) {
            if (!ggml_aitvl_dequantize_slab(type, dst_blk, K, g, Q.data() + (size_t) g * AITVL_SLAB_ROWS * (size_t) K)) {
                return false;
            }
        }
        const float * ws_blk = W_s.data() + (size_t) r0 * (size_t) K;
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = ws_blk[i] - Q[i];
        for (int64_t j = 0; j < nr; ++j) {
            const float * uo_row = row_plan->U_O.data() + (size_t) (r0 + j) * (size_t) M;
            const float * ej     = Q.data() + (size_t) j * (size_t) K;
            for (int64_t dst_r = r_next; dst_r < M; ++dst_r) {
                const float coef = uo_row[dst_r];
                if (coef == 0.0f) continue;
                float * xr = X.data() + (size_t) dst_r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) xr[c] = std::fma(coef, ej[c], xr[c]);
            }
        }
    }
    return true;
}
