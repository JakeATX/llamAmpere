#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "aitvl_encode.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ai8h.h"
#include "../../ggml/src/ggml-ai4.h"
#include "../../ggml/src/ggml-ai65nl.h"
#include "../../ggml/src/ggml-ai8h-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>
#if defined(_WIN32)
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif
#include <vector>

ggml_type ai4_v3_parse_type(const char * name) {
    if (!name) return GGML_TYPE_COUNT;
    if (strcasecmp(name, "aif175_u2") == 0 || strcasecmp(name, "aif175u2") == 0)       return GGML_TYPE_AIF175_U2;
    if (strcasecmp(name, "ait2_u2") == 0 || strcasecmp(name, "ait2u2") == 0)           return GGML_TYPE_AIT2_U2;
    if (strcasecmp(name, "ait2_u2_512") == 0 || strcasecmp(name, "ait2u2_512") == 0)   return GGML_TYPE_AIT2_U2_512;
    if (strcasecmp(name, "ait2_u") == 0 || strcasecmp(name, "ait2u") == 0)             return GGML_TYPE_AIT2_U;
    if (strcasecmp(name, "aif25_v3") == 0 || strcasecmp(name, "aif25_v3_ih3") == 0 ||
        strcasecmp(name, "aif25v3") == 0)                                             return GGML_TYPE_AIF25_V3;
    if (strcasecmp(name, "aif25_v3_128") == 0 || strcasecmp(name, "aif25_v3_ih3_128") == 0 ||
        strcasecmp(name, "aif25v3_128") == 0)                                         return GGML_TYPE_AIF25_V3_128;
    if (strcasecmp(name, "aif35_v3") == 0 || strcasecmp(name, "aif35_v3_ih4") == 0 ||
        strcasecmp(name, "aif35v3") == 0)                                             return GGML_TYPE_AIF35_V3;
    if (strcasecmp(name, "aif35_v3_128") == 0 || strcasecmp(name, "aif35_v3_ih4_128") == 0 ||
        strcasecmp(name, "aif35v3_128") == 0)                                         return GGML_TYPE_AIF35_V3_128;
    if (strcasecmp(name, "ait3_u2") == 0 || strcasecmp(name, "ait3u2") == 0)           return GGML_TYPE_AIT3_U2;
    if (strcasecmp(name, "ait3_u2_512") == 0 || strcasecmp(name, "ait3u2_512") == 0)   return GGML_TYPE_AIT3_U2_512;
    if (strcasecmp(name, "ait3_u") == 0 || strcasecmp(name, "ait3u") == 0)             return GGML_TYPE_AIT3_U;
    if (strcasecmp(name, "ait4_u2") == 0 || strcasecmp(name, "ait4u2") == 0)           return GGML_TYPE_AIT4_U2;
    if (strcasecmp(name, "ait4_u2_512") == 0 || strcasecmp(name, "ait4u2_512") == 0)   return GGML_TYPE_AIT4_U2_512;
    if (strcasecmp(name, "ait4_u") == 0 || strcasecmp(name, "ait4u") == 0)             return GGML_TYPE_AIT4_U;
    if (strcasecmp(name, "ait5_u") == 0 || strcasecmp(name, "ait5u") == 0)             return GGML_TYPE_AIT5_U;
    if (strcasecmp(name, "ait5v_u2_512") == 0 || strcasecmp(name, "ait5vu2_512") == 0 ||
        strcasecmp(name, "ait5v") == 0)                                              return GGML_TYPE_AIT5V_U2_512;
    if (strcasecmp(name, "ait4v_u2_512") == 0 || strcasecmp(name, "ait4vu2_512") == 0 ||
        strcasecmp(name, "ait4v") == 0)                                              return GGML_TYPE_AIT4V_U2_512;
    if (strcasecmp(name, "ait175v") == 0 || strcasecmp(name, "ait1.75v") == 0)       return GGML_TYPE_AIT175V;
    if (strcasecmp(name, "ait2v") == 0)                                              return GGML_TYPE_AIT2V;
    if (strcasecmp(name, "ait25v") == 0 || strcasecmp(name, "ait2.5v") == 0)         return GGML_TYPE_AIT25V;
    if (strcasecmp(name, "ait3v") == 0)                                              return GGML_TYPE_AIT3V;
    if (strcasecmp(name, "ait35v") == 0 || strcasecmp(name, "ait3.5v") == 0)         return GGML_TYPE_AIT35V;
    if (strcasecmp(name, "ait3v2") == 0)                                             return GGML_TYPE_AIT3V2;
    if (strcasecmp(name, "ait35v2") == 0 || strcasecmp(name, "ait3.5v2") == 0)       return GGML_TYPE_AIT35V2;
    if (strcasecmp(name, "ait25v2") == 0 || strcasecmp(name, "ait2.5v2") == 0)       return GGML_TYPE_AIT25V2;
    if (strcasecmp(name, "ai65nl") == 0 || strcasecmp(name, "ai6.5nl") == 0)          return GGML_TYPE_AI65NL;
    if (strcasecmp(name, "ai8h") == 0)                                                return GGML_TYPE_AI8H;
    if (strcasecmp(name, "q8_0") == 0)                                                return GGML_TYPE_Q8_0;
    if (strcasecmp(name, "q6_k") == 0)                                                return GGML_TYPE_Q6_K;
    return GGML_TYPE_COUNT;
}

bool ai4_v3_is_aitk_type(ggml_type type) {
    return type == GGML_TYPE_AIT2_U2 || type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT2_U ||
           type == GGML_TYPE_AIT3_U2 || type == GGML_TYPE_AIT3_U2_512 || type == GGML_TYPE_AIT3_U ||
           type == GGML_TYPE_AIT4_U2 || type == GGML_TYPE_AIT4_U2_512 || type == GGML_TYPE_AIT4_U ||
           type == GGML_TYPE_AIT5_U;
}

bool ai4_v3_supports_row_w(ggml_type type) {
    return ai4_v3_is_aitk_type(type);
}

int ai4_v3_aitk_k(ggml_type type) {
    if (type == GGML_TYPE_AIT2_U2 || type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT2_U) return 2;
    if (type == GGML_TYPE_AIT3_U2 || type == GGML_TYPE_AIT3_U2_512 || type == GGML_TYPE_AIT3_U) return 3;
    if (type == GGML_TYPE_AIT4_U2 || type == GGML_TYPE_AIT4_U2_512 || type == GGML_TYPE_AIT4_U) return 4;
    if (type == GGML_TYPE_AIT5_U) return 5;
    return 0;
}

int ai4_v3_aitk_units(ggml_type type) {
    if (type == GGML_TYPE_AIT2_U2     || type == GGML_TYPE_AIT3_U2     || type == GGML_TYPE_AIT4_U2)     return 5;
    if (type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT3_U2_512 || type == GGML_TYPE_AIT4_U2_512) return 4;
    if (type == GGML_TYPE_AIT2_U || type == GGML_TYPE_AIT3_U || type == GGML_TYPE_AIT4_U || type == GGML_TYPE_AIT5_U) return 1;
    return 0;
}

int ai4_v3_aitk_cta_cap(int kbits, int sm_count, int requested) {
    int cap = 0;
    if (requested > 0) {
        cap = requested;
    } else {
        const char * e = std::getenv("AI4_V3_AITK_CTA_CAP");
        if (!(e && e[0]) && kbits == 2) e = std::getenv("AI4_V3_AIT2_CTA_CAP");
        if (e && e[0]) cap = std::atoi(e);
    }
    if (cap <= 0) {
        if (kbits == 2)      cap = 256;
        else if (kbits == 3) cap = 164;
        else                 cap = (sm_count > 0) ? sm_count : 82;
    }
    return std::clamp(cap, 1, 1024);
}

uint32_t ai4_v3_aitk_mul(ggml_type type) {
    const int k = ai4_v3_aitk_k(type);
    if (k == 2) return 0xC3CCD12Du;
    if (k == 3) return 0x87D8D12Du;
    if (k == 4 || k == 5) return 0xAA73876Bu;
    return 0u;
}

bool ai4_v3_is_v3_type(ggml_type type) {
    return type == GGML_TYPE_AIF25_V3 ||
           type == GGML_TYPE_AIF25_V3_128 ||
           type == GGML_TYPE_AIF35_V3 ||
           type == GGML_TYPE_AIF35_V3_128 ||
           ai4_v3_is_aitk_type(type) ||
           type == GGML_TYPE_AIT5V_U2_512 ||
           type == GGML_TYPE_AIT4V_U2_512 ||
           ggml_is_aitvl(type) ||
           type == GGML_TYPE_AI65NL ||
           type == GGML_TYPE_AI8H;
}

int ai4_v3_rot_size(ggml_type type, int64_t K) {
    if (type == GGML_TYPE_AIF25_V3_128 || type == GGML_TYPE_AIF35_V3_128) return 128;
    if (type == GGML_TYPE_AIF25_V3     || type == GGML_TYPE_AIF35_V3)     return 256;
    return (K % 256 == 0) ? 256 : 128;
}

size_t ai4_v3_tensor_nbytes(ggml_type type, int64_t M, int64_t K) {
    if (M <= 0 || K <= 0) return 0;
    if (ai4_v3_is_v3_type(type)) {
        if (M % 16 != 0) return 0;
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        return (sb == 0) ? 0 : (size_t) (M / 16) * sb;
    }
    const int64_t bs = ggml_blck_size(type);
    if (bs <= 0 || (K % bs) != 0) return 0;
    return (size_t) M * ggml_row_size(type, K);
}

void ai4_v3_rotate_matrix_cpu(const float * W, float * Y, int64_t M, int64_t K, int rb, const float * pis_inv) {
    const float norm = ai4_rot_norm(rb);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W + (size_t) r * (size_t) K;
        float *       yr = Y + (size_t) r * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) {
                float v = wr[b + j];
                if (pis_inv) v *= pis_inv[b + j];
                yr[b + j] = ai4_sign_neg(j) ? -v : v;
            }
            ai4_fwht_n(yr + b, rb);
            for (int j = 0; j < rb; ++j) {
                yr[b + j] *= norm;
            }
        }
    }
}

void ai4_v3_unrotate_matrix_cpu(const float * Y, float * W, int64_t M, int64_t K, int rb) {
    const float norm = ai4_rot_norm(rb);
    for (int64_t r = 0; r < M; ++r) {
        const float * yr = Y + (size_t) r * (size_t) K;
        float *       wr = W + (size_t) r * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            memcpy(wr + b, yr + b, (size_t) rb * sizeof(float));
            ai4_fwht_n(wr + b, rb);
            for (int j = 0; j < rb; ++j) {
                wr[b + j] *= ai4_sign_neg(j) ? -norm : norm;
            }
        }
    }
}

size_t ai4_v3_build_dead_neuron_mask(
        const float * W_up, int64_t M_up, int64_t K_up,
        const double * H_down_diag, int64_t K_down,
        int64_t n_obs, int64_t min_obs,
        std::vector<uint8_t> & mask_out,
        double tau_w) {
    mask_out.assign((size_t) std::max<int64_t>(0, K_down), 0u);
    if (!H_down_diag || K_down <= 0 || n_obs < std::max<int64_t>(1, min_obs)) {
        return 0u;
    }
    double med_w_norm = 0.0;
    const bool check_w = (W_up != nullptr && M_up == K_down && K_up > 0 && tau_w > 0.0);
    std::vector<double> w_norms;
    if (check_w) {
        w_norms.resize((size_t) M_up, 0.0);
        for (int64_t r = 0; r < M_up; ++r) {
            const float * wr = W_up + (size_t) r * (size_t) K_up;
            double s2 = 0.0;
            for (int64_t c = 0; c < K_up; ++c) s2 += (double) wr[c] * (double) wr[c];
            w_norms[(size_t) r] = std::sqrt(s2);
        }
        std::vector<double> sorted = w_norms;
        std::sort(sorted.begin(), sorted.end());
        med_w_norm = sorted[sorted.size() / 2];
    }
    size_t n_dead = 0u;
    for (int64_t c = 0; c < K_down; ++c) {
        if (!std::isfinite(H_down_diag[(size_t) c]) || H_down_diag[(size_t) c] != 0.0) continue;
        if (check_w && med_w_norm > 0.0 && w_norms[(size_t) c] >= tau_w * med_w_norm) continue;
        mask_out[(size_t) c] = 1u;
        ++n_dead;
    }
    return n_dead;
}

bool ai4_v3_nullspace_sink_step_cpu(
        const float * y_orig,
        const float * q_cur,
        int rb,
        const uint8_t * dead_col,
        float abs_cap,
        float * y_new_out,
        float * delta_out) {
    if (!y_orig || !q_cur || !dead_col || !y_new_out || rb <= 0 || !(abs_cap > 0.0f) || !std::isfinite(abs_cap)) {
        return false;
    }
    bool any_dead = false;
    for (int j = 0; j < rb; ++j) {
        if (dead_col[j]) { any_dead = true; break; }
    }
    if (!any_dead) {
        std::memcpy(y_new_out, y_orig, (size_t) rb * sizeof(float));
        if (delta_out) std::memset(delta_out, 0, (size_t) rb * sizeof(float));
        return false;
    }
    std::vector<float> res((size_t) rb), delta((size_t) rb), delta_rot((size_t) rb);
    for (int j = 0; j < rb; ++j) {
        const float d = q_cur[j] - y_orig[j];
        res[(size_t) j] = std::isfinite(d) ? d : 0.0f;
    }
    ai4_v3_unrotate_matrix_cpu(res.data(), delta.data(), 1, rb, rb);
    for (int j = 0; j < rb; ++j) {
        if (!dead_col[j]) {
            delta[(size_t) j] = 0.0f;
        } else {
            delta[(size_t) j] = std::max(-abs_cap, std::min(abs_cap, delta[(size_t) j]));
        }
    }
    ai4_v3_rotate_matrix_cpu(delta.data(), delta_rot.data(), 1, rb, rb, nullptr);
    for (int j = 0; j < rb; ++j) {
        const float yn = y_orig[j] + delta_rot[(size_t) j];
        y_new_out[j] = std::isfinite(yn) ? yn : y_orig[j];
    }
    if (delta_out) {
        std::memcpy(delta_out, delta.data(), (size_t) rb * sizeof(float));
    }
    return true;
}

bool ai4_v3_compute_pis(
        const float * W, int64_t M, int64_t K,
        const float * h_I_diag, const float * h_O_diag,
        float * pis_out) {
    if (!W || !pis_out || M <= 0 || K <= 0 || (K % 128) != 0) {
        return false;
    }
    const int rb = (K % 256 == 0) ? 256 : 128;
    std::vector<double> A((size_t) K, 0.0);
    for (int64_t r = 0; r < M; ++r) {
        const double ho = h_O_diag ? std::max(0.0, (double) h_O_diag[r]) : 1.0;
        const float * wr = W + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            const double wv = (double) wr[c];
            A[(size_t) c] += ho * wv * wv;
        }
    }
    double mean_A = 0.0;
    for (int64_t c = 0; c < K; ++c) mean_A += A[(size_t) c];
    mean_A /= (double) K;
    const double inv_mean_A = (mean_A > 1e-30) ? (1.0 / mean_A) : 1.0;

    double mean_h = 0.0;
    if (h_I_diag) {
        for (int64_t c = 0; c < K; ++c) mean_h += std::max(0.0, (double) h_I_diag[c]);
        mean_h /= (double) K;
    } else {
        mean_h = 1.0;
    }
    const double inv_mean_h = (mean_h > 1e-30) ? (1.0 / mean_h) : 1.0;
    const double eps = 1e-6;

    for (int64_t c = 0; c < K; ++c) {
        const double a_norm  = A[(size_t) c] * inv_mean_A;
        const double hi_norm = h_I_diag ? (std::max(0.0, (double) h_I_diag[c]) * inv_mean_h) : 1.0;
        const double ratio   = (a_norm + 1e-18) / (hi_norm + eps);
        double s = std::pow(ratio, 0.25);
        if (s < 0.1)  s = 0.1;
        if (s > 10.0) s = 10.0;
        pis_out[c] = (float) s;
    }
    for (int64_t b = 0; b < K; b += rb) {
        double log_sum = 0.0;
        for (int j = 0; j < rb; ++j) log_sum += std::log((double) pis_out[b + j]);
        const double inv_gmean = std::exp(-log_sum / (double) rb);
        for (int j = 0; j < rb; ++j) {
            double v = (double) pis_out[b + j] * inv_gmean;
            if (v < 0.1)  v = 0.1;
            if (v > 10.0) v = 10.0;
            pis_out[b + j] = (float) v;
        }
    }
    return true;
}

static void fwht_f64_inplace(double * a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const double u = a[i + j];
                const double v = a[i + j + h];
                a[i + j]     = u + v;
                a[i + j + h] = u - v;
            }
        }
    }
}

static inline int aif25_pair_to_colpair_cpu(int p) {
    const int t  = p >> 4;
    const int kg = (p >> 2) & 3;
    const int h  = (p >> 1) & 1;
    const int q  = p & 1;
    return kg * 16 + h * 8 + t * 2 + q;
}

// Solve S * X = B in-place (S is n x n SPD, B is n x m) via FP64 Cholesky (LL^T).
static bool cholesky_solve_spd_f64(const std::vector<double> & S, int64_t n, std::vector<double> & B, int64_t m) {
    std::vector<double> L((size_t) n * (size_t) n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            double sum = S[(size_t) i * (size_t) n + (size_t) j];
            for (int64_t k = 0; k < j; ++k) {
                sum -= L[(size_t) i * (size_t) n + (size_t) k] * L[(size_t) j * (size_t) n + (size_t) k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                L[(size_t) i * (size_t) n + (size_t) j] = std::sqrt(sum);
            } else {
                L[(size_t) i * (size_t) n + (size_t) j] = sum / L[(size_t) j * (size_t) n + (size_t) j];
            }
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        const double inv_lii = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int64_t col = 0; col < m; ++col) {
            double s = B[(size_t) i * (size_t) m + (size_t) col];
            for (int64_t k = 0; k < i; ++k) {
                s -= L[(size_t) i * (size_t) n + (size_t) k] * B[(size_t) k * (size_t) m + (size_t) col];
            }
            B[(size_t) i * (size_t) m + (size_t) col] = s * inv_lii;
        }
    }
    for (int64_t i = n - 1; i >= 0; --i) {
        const double inv_lii = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int64_t col = 0; col < m; ++col) {
            double s = B[(size_t) i * (size_t) m + (size_t) col];
            for (int64_t k = i + 1; k < n; ++k) {
                s -= L[(size_t) k * (size_t) n + (size_t) i] * B[(size_t) k * (size_t) m + (size_t) col];
            }
            B[(size_t) i * (size_t) m + (size_t) col] = s * inv_lii;
        }
    }
    return true;
}

static double max_eig_spd_128(const double * S) {
    // Deterministic two-start power iteration + Gershgorin upper bound.
    // Avoids constant-vector initialization, which is an exact eigenvector (s_0) of Walsh-diagonalizable S.
    double gersh = 0.0;
    int max_diag_idx = 0;
    double max_diag = S[0];
    for (int i = 0; i < 128; ++i) {
        const double * Si = S + (size_t) i * 128u;
        const double di = Si[i];
        if (di > max_diag) { max_diag = di; max_diag_idx = i; }
        double row_sum = std::fabs(di);
        for (int j = 0; j < 128; ++j) {
            if (j != i) row_sum += std::fabs(Si[j]);
        }
        if (row_sum > gersh) gersh = row_sum;
    }

    auto run_start = [&](const double * v0) -> double {
        double v[128], w[128];
        double n0 = 0.0;
        for (int i = 0; i < 128; ++i) n0 += v0[i] * v0[i];
        if (!(n0 > 0.0) || !std::isfinite(n0)) return 0.0;
        const double inv0 = 1.0 / std::sqrt(n0);
        for (int i = 0; i < 128; ++i) v[i] = v0[i] * inv0;
        double rq = 0.0;
        for (int it = 0; it < 60; ++it) {
            double nrm2 = 0.0;
            double vSv = 0.0;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const double * Si = S + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += Si[j] * v[j];
                w[i] = s;
                vSv += v[i] * s;
                nrm2 += s * s;
            }
            if (std::isfinite(vSv) && vSv > rq) rq = vSv;
            const double lam = std::sqrt(nrm2);
            if (!(lam > 1e-30) || !std::isfinite(lam)) break;
            const double inv = 1.0 / lam;
            for (int i = 0; i < 128; ++i) v[i] = w[i] * inv;
        }
        return rq;
    };

    double v_nonconst[128], v_diag[128] = {};
    for (int i = 0; i < 128; ++i) {
        // Golden-angle phase vector has energy spread across non-constant Walsh modes.
        v_nonconst[i] = std::sin(1.0 + (double) i * 2.399963229728653) + 0.35 * std::cos(0.5 + (double) (i * 7));
    }
    v_diag[max_diag_idx] = 1.0;

    const double rq = std::max(run_start(v_nonconst), run_start(v_diag));
    double est = (gersh > 0.0 && std::isfinite(gersh)) ? std::min(gersh, rq * (1.0 + 1e-6)) : rq;
    est = std::max(est, rq);
    return std::max(est, 1e-12);
}

double ai4_v3_max_eig_spd_128_cpu(const double * S) {
    if (!S) return 1e-12;
    return max_eig_spd_128(S);
}

// Exact 1x1 reverse Cholesky factor on an n_dim x n_dim symmetric submatrix of Sk (stride = sk_ld):
// Sk_sub = G * diag(D) * G^T, where G is upper unit-triangular.
static void reverse_scalar_cholesky_sub(
        const double * Sk, int sk_ld, int n_dim, double lam_fallback, float * G_out, float * D_out) {
    std::vector<double> A((size_t) n_dim * (size_t) n_dim);
    for (int i = 0; i < n_dim; ++i) {
        for (int j = 0; j < n_dim; ++j) {
            A[(size_t) i * (size_t) n_dim + (size_t) j] =
                0.5 * (Sk[(size_t) i * (size_t) sk_ld + (size_t) j] +
                       Sk[(size_t) j * (size_t) sk_ld + (size_t) i]);
        }
    }
    std::vector<double> G((size_t) n_dim * (size_t) n_dim, 0.0);
    for (int i = 0; i < n_dim; ++i) G[(size_t) i * (size_t) n_dim + (size_t) i] = 1.0;

    for (int c = n_dim - 1; c >= 0; --c) {
        double dc = A[(size_t) c * (size_t) n_dim + (size_t) c];
        if (!(dc > 1e-18)) {
            dc = std::max(lam_fallback, 1e-18);
        }
        D_out[c] = (float) dc;
        if (c == 0) break;

        const double inv_dc = 1.0 / dc;
        for (int i = 0; i < c; ++i) {
            G[(size_t) i * (size_t) n_dim + (size_t) c] = A[(size_t) i * (size_t) n_dim + (size_t) c] * inv_dc;
        }
        const double * rc = A.data() + (size_t) c * (size_t) n_dim;
        for (int i = 0; i < c; ++i) {
            const double gic = G[(size_t) i * (size_t) n_dim + (size_t) c];
            double * Ai = A.data() + (size_t) i * (size_t) n_dim;
            for (int j = i; j < c; ++j) {
                Ai[j] -= gic * rc[j];
            }
        }
        for (int i = 0; i < c; ++i) {
            for (int j = i + 1; j < c; ++j) {
                A[(size_t) j * (size_t) n_dim + (size_t) i] = A[(size_t) i * (size_t) n_dim + (size_t) j];
            }
        }
    }
    for (size_t idx = 0; idx < (size_t) n_dim * (size_t) n_dim; ++idx) G_out[idx] = (float) G[idx];
}

// Compute one 8x8 reverse Cholesky factor U_tile8, D_tile8; optionally normalize D_tile8 per 8-col tile (AITk).
static void normalize_psp_tile8(
        const double * mat8, int ld, double lam_fallback, float * u_dst, float * d_dst,
        bool norm_per_tile = true) {
    reverse_scalar_cholesky_sub(mat8, ld, 8, lam_fallback, u_dst, d_dst);
    if (!norm_per_tile) return;
    double dsum = 0.0;
    for (int c = 0; c < 8; ++c) dsum += std::max(0.0, (double) d_dst[c]);
    const double mean_d = dsum / 8.0;
    if (mean_d > 1e-30 && std::isfinite(mean_d)) {
        const float inv_mean = (float) (1.0 / mean_d);
        for (int c = 0; c < 8; ++c) d_dst[c] = std::max(0.0f, d_dst[c] * inv_mean);
    } else {
        for (int c = 0; c < 8; ++c) d_dst[c] = 1.0f;
    }
}

// Normalize all 128 entries of D_tile8 across a 128-col chunk once so inter-tile Schur ratios survive (AIF25_V3).
static void normalize_psp_chunk128(float * d128) {
    double dsum = 0.0;
    for (int c = 0; c < 128; ++c) dsum += std::max(0.0, (double) d128[c]);
    const double mean_d = dsum / 128.0;
    if (mean_d > 1e-30 && std::isfinite(mean_d)) {
        const float inv_mean = (float) (1.0 / mean_d);
        for (int c = 0; c < 128; ++c) d128[c] = std::max(0.0f, d128[c] * inv_mean);
    } else {
        for (int c = 0; c < 128; ++c) d128[c] = 1.0f;
    }
}

// Exact 1x1 scalar reverse Cholesky on 128x128 SPD Sk_f64 for AI8H intra-128 scalar LDLQ:
// Sk = G_scalar1 * diag(D_scalar1) * G_scalar1^T, where G_scalar1 is upper unit-triangular.
static void build_intra128_scalar1_g(
        const double * Sk_f64, double lam_fallback, float * G_out, float * D_out) {
    reverse_scalar_cholesky_sub(Sk_f64, 128, 128, lam_fallback, G_out, D_out);
}

// Compute exact intra-128 block reverse Cholesky G_sub (for bw = 8, 16 or 32) on 128x128 SPD Schur complement S_ch,
// permuted into Viterbi step order if perm != nullptr. Returns false if any block Cholesky fails even after lam_fallback retry.
static bool build_intra128_subblock_g(
        const double * S_ch, const int * perm, int bw, double lam_fallback, float * G_out,
        double * gain_db_out = nullptr,
        float * U_tile8_blk8_out = nullptr, float * D_tile8_blk8_out = nullptr,
        bool norm_per_tile = true) {
    if (gain_db_out) *gain_db_out = 0.0;
    std::vector<double> A(128u * 128u);
    double tr_orig = 0.0;
    for (int i = 0; i < 128; ++i) {
        const int ci = perm ? perm[i] : i;
        for (int j = 0; j < 128; ++j) {
            const int cj = perm ? perm[j] : j;
            A[(size_t) i * 128u + (size_t) j] = 0.5 * (S_ch[(size_t) ci * 128u + (size_t) cj] +
                                                       S_ch[(size_t) cj * 128u + (size_t) ci]);
        }
        tr_orig += A[(size_t) i * 128u + (size_t) i];
    }

    const int B = 128 / bw;
    std::vector<double> G(128u * 128u, 0.0);
    for (int i = 0; i < 128; ++i) G[(size_t) i * 128u + (size_t) i] = 1.0;

    std::vector<double> Sk((size_t) bw * (size_t) bw);
    std::vector<double> empty_rhs;
    double tr_schur = 0.0;
    for (int bk = B - 1; bk >= 0; --bk) {
        const int k0 = bk * bw;
        for (int r = 0; r < bw; ++r) {
            for (int c = 0; c < bw; ++c) {
                Sk[(size_t) r * (size_t) bw + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * 128u + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * 128u + (size_t) (k0 + r)]);
            }
        }
        if (k0 == 0) {
            if (!cholesky_solve_spd_f64(Sk, bw, empty_rhs, 0)) {
                for (int r = 0; r < bw; ++r) Sk[(size_t) r * (size_t) bw + (size_t) r] += lam_fallback;
                if (!cholesky_solve_spd_f64(Sk, bw, empty_rhs, 0)) return false;
            }
            for (int r = 0; r < bw; ++r) tr_schur += std::max(1e-18, Sk[(size_t) r * (size_t) bw + (size_t) r]);
            if (bw == 8 && U_tile8_blk8_out && D_tile8_blk8_out) {
                normalize_psp_tile8(Sk.data(), 8, lam_fallback, U_tile8_blk8_out, D_tile8_blk8_out, norm_per_tile);
            } else if (bw == 16 && U_tile8_blk8_out && D_tile8_blk8_out) {
                normalize_psp_tile8(Sk.data(), 16, lam_fallback, U_tile8_blk8_out, D_tile8_blk8_out, norm_per_tile);
                normalize_psp_tile8(Sk.data() + 8 * 16 + 8, 16, lam_fallback,
                                    U_tile8_blk8_out + 64u, D_tile8_blk8_out + 8u, norm_per_tile);
            }
            break;
        }
        std::vector<double> RHS((size_t) bw * (size_t) k0);
        for (int r = 0; r < bw; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   A.data() + (size_t) (k0 + r) * (size_t) 128u,
                   (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_spd_f64(Sk, bw, RHS, k0)) {
            for (int r = 0; r < bw; ++r) Sk[(size_t) r * (size_t) bw + (size_t) r] += lam_fallback;
            if (!cholesky_solve_spd_f64(Sk, bw, RHS, k0)) return false;
        }
        for (int r = 0; r < bw; ++r) tr_schur += std::max(1e-18, Sk[(size_t) r * (size_t) bw + (size_t) r]);
        if (bw == 8 && U_tile8_blk8_out && D_tile8_blk8_out) {
            normalize_psp_tile8(Sk.data(), 8, lam_fallback,
                                U_tile8_blk8_out + (size_t) bk * 64u,
                                D_tile8_blk8_out + (size_t) bk * 8u, norm_per_tile);
        } else if (bw == 16 && U_tile8_blk8_out && D_tile8_blk8_out) {
            normalize_psp_tile8(Sk.data(), 16, lam_fallback,
                                U_tile8_blk8_out + (size_t) (bk * 2 + 0) * 64u,
                                D_tile8_blk8_out + (size_t) (bk * 2 + 0) * 8u, norm_per_tile);
            normalize_psp_tile8(Sk.data() + 8 * 16 + 8, 16, lam_fallback,
                                U_tile8_blk8_out + (size_t) (bk * 2 + 1) * 64u,
                                D_tile8_blk8_out + (size_t) (bk * 2 + 1) * 8u, norm_per_tile);
        }
        for (int i = 0; i < k0; ++i) {
            for (int r = 0; r < bw; ++r) {
                G[(size_t) i * 128u + (size_t) (k0 + r)] = RHS[(size_t) r * (size_t) k0 + (size_t) i];
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int r = 0; r < bw; ++r) {
                const double gir = G[(size_t) i * 128u + (size_t) (k0 + r)];
                for (int j = i; j < k0; ++j) {
                    A[(size_t) i * 128u + (size_t) j] -= gir * A[(size_t) (k0 + r) * 128u + (size_t) j];
                }
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int j = i + 1; j < k0; ++j) {
                A[(size_t) j * 128u + (size_t) i] = A[(size_t) i * 128u + (size_t) j];
            }
        }
    }
    for (size_t idx = 0; idx < 128u * 128u; ++idx) G_out[idx] = (float) G[idx];
    if (gain_db_out) {
        *gain_db_out = (tr_schur > 1e-30 && tr_orig > 0.0) ? (10.0 * std::log10(tr_orig / tr_schur)) : 0.0;
    }
    return true;
}

// Exact 2x2 block reverse Cholesky on 128x128 SPD Sk_f64 for AI65NL intra-128 pairwise LDLQ:
// Sk = G_pair2 * S_2x2 * G_pair2^T, where G_pair2 is upper-block-triangular with 2x2 identity on diag.
// Forward pass (p = 0..63): after quantizing pair p = (2p, 2p+1), propagate error to c >= 2p+2 via G_pair2!
static void build_intra128_pair2_g(
        const double * Sk_f64, double lam_fallback, float * G_out, float * D_out) {
    std::vector<double> A(128u * 128u);
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            A[(size_t) i * 128u + (size_t) j] =
                0.5 * (Sk_f64[(size_t) i * 128u + (size_t) j] + Sk_f64[(size_t) j * 128u + (size_t) i]);
        }
    }
    std::vector<double> G(128u * 128u, 0.0);
    for (int i = 0; i < 128; ++i) G[(size_t) i * 128u + (size_t) i] = 1.0;

    for (int p = 63; p >= 0; --p) {
        const int k0 = 2 * p;
        double a00 = std::max(1e-18, A[(size_t) (k0 + 0) * 128u + (size_t) (k0 + 0)]);
        double a01 = A[(size_t) (k0 + 0) * 128u + (size_t) (k0 + 1)];
        double a11 = std::max(1e-18, A[(size_t) (k0 + 1) * 128u + (size_t) (k0 + 1)]);
        double det = a00 * a11 - a01 * a01;
        if (det <= 1e-18 * a00 * a11) {
            a00 += lam_fallback;
            a11 += lam_fallback;
            det = std::max(1e-30, a00 * a11 - a01 * a01);
        }
        D_out[k0 + 0] = (float) a00;
        D_out[k0 + 1] = (float) a11;
        if (k0 == 0) break;

        const double inv_det = 1.0 / det;
        const double s00 =  a11 * inv_det;
        const double s01 = -a01 * inv_det;
        const double s11 =  a00 * inv_det;

        for (int i = 0; i < k0; ++i) {
            const double b0 = A[(size_t) i * 128u + (size_t) (k0 + 0)];
            const double b1 = A[(size_t) i * 128u + (size_t) (k0 + 1)];
            G[(size_t) i * 128u + (size_t) (k0 + 0)] = b0 * s00 + b1 * s01;
            G[(size_t) i * 128u + (size_t) (k0 + 1)] = b0 * s01 + b1 * s11;
        }
        for (int i = 0; i < k0; ++i) {
            const double g0 = G[(size_t) i * 128u + (size_t) (k0 + 0)];
            const double g1 = G[(size_t) i * 128u + (size_t) (k0 + 1)];
            const double * r0 = A.data() + (size_t) (k0 + 0) * 128u;
            const double * r1 = A.data() + (size_t) (k0 + 1) * 128u;
            double * Ai = A.data() + (size_t) i * 128u;
            for (int j = i; j < k0; ++j) {
                Ai[j] -= g0 * r0[j] + g1 * r1[j];
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int j = i + 1; j < k0; ++j) {
                A[(size_t) j * 128u + (size_t) i] = A[(size_t) i * 128u + (size_t) j];
            }
        }
    }
    for (size_t idx = 0; idx < 128u * 128u; ++idx) G_out[idx] = (float) G[idx];
}

// Per-tile 8x8 reverse Cholesky for unconditioned full-tile PSP on independent-tile AITk modes (blk128 / AUTO).
static void build_intra8_tile_psp(
        const double * Sk_f64, double lam_fallback, float * U_tile8_out, float * D_tile8_out,
        bool norm_per_tile = true) {
    for (int ct = 0; ct < 16; ++ct) {
        const double * Sk_ct = Sk_f64 + (size_t) (ct * 8) * 128u + (size_t) (ct * 8);
        normalize_psp_tile8(Sk_ct, 128, lam_fallback,
                            U_tile8_out + (size_t) ct * 64u,
                            D_tile8_out + (size_t) ct * 8u,
                            norm_per_tile);
    }
    if (!norm_per_tile) {
        normalize_psp_chunk128(D_tile8_out);
    }
}

double ai4_v3_input_damp_reference(const double * diag, int64_t n, int64_t stride, bool bound, double * max_over_med) {
    if (!diag || n <= 0 || stride <= 0) return -1.0;
    std::vector<double> pos;
    pos.reserve((size_t) n);
    double sum = 0.0, mx = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = diag[i * stride];
        if (!std::isfinite(v) || v < 0.0) return -1.0;
        if (v > 0.0) pos.push_back(v);
        sum += v;
        mx = std::max(mx, v);
    }
    if (max_over_med) *max_over_med = 1.0;
    if (pos.empty()) return 0.0;
    std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
    const double med = pos[pos.size() / 2];
    if (max_over_med) *max_over_med = mx / med;
    // Keep trace damping for ordinary inputs. Bound the ridge, never the curvature of the outlier itself.
    // The bound lowers the trace ridge by at most 16x. When most channels are nearly dead, the median sits among them.
    const double mean = sum / (double) n;
    return bound ? std::max(std::min(mean, 2.0 * med), mean / 16.0) : mean;
}

bool ai4_v3_plan_prefers_aitk_blk8(const ai4_v3_hess_plan * plan, const ai4_v3_encode_opts & opts) {
    if (!plan || !plan->for_aitk || plan->G_sub8.empty()) return false;
    if (opts.ldlq_mode == AI4_V3_LDLQ_BLK8) return true;
    if (opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) {
        if (plan->h_diag_max_over_med > 500.0) return true;
        for (float g8 : plan->intra_gain_blk8_db) {
            if (g8 > 1.5f) return true;
        }
    }
    return false;
}

// Helper: populate per-chunk S_ch, S_lam_max, intra_gain_db, G_sub8/16/32 (+ G_pair2/D_pair2 for AI65NL) from S_ch_f64.
bool ai4_v3_finalize_chunk_schur_checked_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan,
        double lam_max_override) {
    int perm128[128];
    const int * use_perm = nullptr;
    if (plan.for_aif25) {
        for (int p = 0; p < 64; ++p) {
            const int cp = aif25_pair_to_colpair_cpu(p);
            perm128[2 * p + 0] = 2 * cp + 0;
            perm128[2 * p + 1] = 2 * cp + 1;
        }
        use_perm = perm128;
    }
    float * s_dst = plan.S_ch.data() + (size_t) bk * 128u * 128u;
    for (size_t i = 0; i < 128u * 128u; ++i) s_dst[i] = (float) Sk_f64[i];
    const double lam_max_val = (lam_max_override > 0.0 && std::isfinite(lam_max_override))
        ? std::max(lam_max_override, 1e-12)
        : max_eig_spd_128(Sk_f64);
    plan.S_lam_max[(size_t) bk] = (float) lam_max_val;
    float * u8_b16 = (plan.for_aif25 && !plan.U_tile8_blk8.empty()) ? (plan.U_tile8_blk8.data() + (size_t) bk * 16u * 64u) : nullptr;
    float * d8_b16 = (plan.for_aif25 && !plan.D_tile8_blk8.empty()) ? (plan.D_tile8_blk8.data() + (size_t) bk * 16u * 8u) : nullptr;
    double g16 = 0.0;
    if (!build_intra128_subblock_g(
            Sk_f64, use_perm, 16, lam_fallback, plan.G_sub16.data() + (size_t) bk * 128u * 128u, &g16, u8_b16, d8_b16,
            /*norm_per_tile=*/!plan.for_aif25)) {
        return false;
    }
    if (plan.for_aif25 && d8_b16) {
        normalize_psp_chunk128(d8_b16);
    }
    if (plan.for_aif25 && !plan.G_sub8.empty()) {
        float * u8_s8 = !plan.U_tile8_sub8.empty() ? (plan.U_tile8_sub8.data() + (size_t) bk * 16u * 64u) : nullptr;
        float * d8_s8 = !plan.D_tile8_sub8.empty() ? (plan.D_tile8_sub8.data() + (size_t) bk * 16u * 8u) : nullptr;
        if (!build_intra128_subblock_g(
                Sk_f64, use_perm, 8, lam_fallback, plan.G_sub8.data() + (size_t) bk * 128u * 128u, nullptr, u8_s8, d8_s8,
                /*norm_per_tile=*/false)) {
            return false;
        }
        if (d8_s8) {
            normalize_psp_chunk128(d8_s8);
        }
    }
    if (!build_intra128_subblock_g(
            Sk_f64, use_perm, 32, lam_fallback, plan.G_sub32.data() + (size_t) bk * 128u * 128u)) {
        return false;
    }
    plan.intra_gain_db[(size_t) bk] = (float) g16;
    if (plan.for_aif25 && !plan.U_tile8.empty() && !plan.D_tile8.empty()) {
        std::vector<double> Sk_perm(128u * 128u);
        for (int i = 0; i < 128; ++i) {
            const int ci = perm128[i];
            for (int j = 0; j < 128; ++j) {
                Sk_perm[(size_t) i * 128u + (size_t) j] = Sk_f64[(size_t) ci * 128u + (size_t) perm128[j]];
            }
        }
        build_intra8_tile_psp(
            Sk_perm.data(), lam_fallback,
            plan.U_tile8.data() + (size_t) bk * 16u * 64u,
            plan.D_tile8.data() + (size_t) bk * 16u * 8u,
            /*norm_per_tile=*/false);
    }
    if (plan.for_aitk && !plan.G_sub8.empty()) {
        float * u8_b8 = !plan.U_tile8_blk8.empty() ? (plan.U_tile8_blk8.data() + (size_t) bk * 16u * 64u) : nullptr;
        float * d8_b8 = !plan.D_tile8_blk8.empty() ? (plan.D_tile8_blk8.data() + (size_t) bk * 16u * 8u) : nullptr;
        double g8 = 0.0;
        if (!build_intra128_subblock_g(
                Sk_f64, nullptr, 8, lam_fallback, plan.G_sub8.data() + (size_t) bk * 128u * 128u, &g8, u8_b8, d8_b8)) {
            return false;
        }
        if ((size_t) bk < plan.intra_gain_blk8_db.size()) {
            plan.intra_gain_blk8_db[(size_t) bk] = (float) g8;
        }
        if (!plan.U_tile8.empty() && !plan.D_tile8.empty()) {
            build_intra8_tile_psp(
                Sk_f64, lam_fallback,
                plan.U_tile8.data() + (size_t) bk * 16u * 64u,
                plan.D_tile8.data() + (size_t) bk * 16u * 8u);
        }
    }
    if (plan.for_ai65nl && !plan.G_pair2.empty() && !plan.D_pair2.empty()) {
        build_intra128_pair2_g(
            Sk_f64, lam_fallback,
            plan.G_pair2.data() + (size_t) bk * 128u * 128u,
            plan.D_pair2.data() + (size_t) bk * 128u);
    }
    if (plan.for_ai8h && !plan.G_scalar1.empty() && !plan.D_scalar1.empty()) {
        build_intra128_scalar1_g(
            Sk_f64, lam_fallback,
            plan.G_scalar1.data() + (size_t) bk * 128u * 128u,
            plan.D_scalar1.data() + (size_t) bk * 128u);
    }
    return true;
}

void ai4_v3_finalize_chunk_schur_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan) {
    (void) ai4_v3_finalize_chunk_schur_checked_cpu(bk, Sk_f64, lam_fallback, plan);
}

bool ai4_v3_build_hess_plan_diag_fp64(
        const double * h_I_diag, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out,
        const uint8_t * dead_col_mask,
        bool live_only_ridge) {
    if (!h_I_diag || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) {
        return false;
    }
    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = true;
    plan_out.for_aif25 = ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
    plan_out.for_aitk = ai4_v3_is_aitk_type(type);
    plan_out.for_ai65nl = (type == GGML_TYPE_AI65NL);
    plan_out.for_ai8h = (type == GGML_TYPE_AI8H);
    std::vector<double> h_sc((size_t) K);
    for (int64_t i = 0; i < K; ++i) {
        const double p = pis ? (double) pis[i] : 1.0;
        h_sc[(size_t) i] = p * p * h_I_diag[i];
    }
    const double global_mean = ai4_v3_input_damp_reference(h_sc.data(), K, 1, ggml_is_aitv(type), &plan_out.h_diag_max_over_med);
    if (global_mean < 0.0 || !std::isfinite(damp) || damp < 0.0) return false;

    const int64_t nch = K / 128;
    const int64_t nblk = K / rb;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    if (plan_out.for_aitk || plan_out.for_aif25) {
        plan_out.G_sub8.resize((size_t) nch * 128u * 128u);
        if (plan_out.for_aitk) {
            plan_out.intra_gain_blk8_db.resize((size_t) nch, 0.0f);
        }
        plan_out.U_tile8.resize((size_t) nch * 16u * 64u);
        plan_out.D_tile8.resize((size_t) nch * 16u * 8u);
        plan_out.U_tile8_blk8.resize((size_t) nch * 16u * 64u);
        plan_out.D_tile8_blk8.resize((size_t) nch * 16u * 8u);
        if (plan_out.for_aif25) {
            plan_out.U_tile8_sub8.resize((size_t) nch * 16u * 64u);
            plan_out.D_tile8_sub8.resize((size_t) nch * 16u * 8u);
        }
    }
    if (plan_out.for_ai65nl) {
        plan_out.G_pair2.resize((size_t) nch * 128u * 128u);
        plan_out.D_pair2.resize((size_t) nch * 128u);
    }
    if (plan_out.for_ai8h) {
        plan_out.G_scalar1.resize((size_t) nch * 128u * 128u);
        plan_out.D_scalar1.resize((size_t) nch * 128u);
    }
    if (rb == 256) {
        plan_out.G01_diag.resize((size_t) nblk * 128u * 128u);
    }

    if (ggml_is_aitv(type)) {
        if (rb != 256 || K % AIT5V_BLOCK_K != 0) return false;
        plan_out.S_512.resize((size_t) K * AIT5V_BLOCK_K);
    }

    std::vector<double> fh;
    std::vector<double> h_eff((size_t) rb);
    std::vector<double> A;
    if (rb == 128) {
        fh.resize(128u);
        A.resize(128u * 128u);
    }
    for (int64_t b = 0; b < nblk; ++b) {
        double trace = 0.0;
        bool has_live_col = false;
        for (int j = 0; j < rb; ++j) {
            const int64_t c = b * (int64_t) rb + (int64_t) j;
            trace += h_sc[(size_t) c];
            if (!dead_col_mask || dead_col_mask[(size_t) c] == 0u) has_live_col = true;
        }
        const double block_mean = plan_out.S_512.empty() ? trace / rb : ai4_v3_input_damp_reference(h_sc.data() + b * rb, rb, 1, true);
        const double ref_mean = std::max(block_mean, 0.01 * global_mean);
        const double lam = std::max(1e-12, damp * ref_mean);
        const bool use_live_ridge = live_only_ridge && (dead_col_mask != nullptr) && has_live_col;
        if (use_live_ridge) {
            // The numerical floor must track the actual matrix scale even when the statistical ridge is capped.
            const double eps_dead = std::max(1e-18, 1e-8 * std::max(trace / rb, ref_mean));
            for (int j = 0; j < rb; ++j) {
                const int64_t c = b * (int64_t) rb + (int64_t) j;
                const bool is_dead = (dead_col_mask[(size_t) c] != 0u);
                h_eff[(size_t) j] = is_dead ? std::max(h_sc[(size_t) c], eps_dead) : (h_sc[(size_t) c] + lam);
            }
        } else {
            for (int j = 0; j < rb; ++j) {
                const int64_t c = b * (int64_t) rb + (int64_t) j;
                h_eff[(size_t) j] = h_sc[(size_t) c] + lam;
            }
        }

        if (rb == 128) {
            if (use_live_ridge) {
                for (int j = 0; j < 128; ++j) fh[(size_t) j] = h_eff[(size_t) j];
                fwht_f64_inplace(fh.data(), 128);
                const double inv_rb = 1.0 / 128.0;
                for (int j = 0; j < 128; ++j) fh[(size_t) j] *= inv_rb;
                for (int i = 0; i < 128; ++i) {
                    for (int j = 0; j < 128; ++j) {
                        A[(size_t) i * 128u + (size_t) j] = fh[(size_t) (i ^ j)];
                    }
                }
            } else {
                for (int j = 0; j < 128; ++j) fh[(size_t) j] = h_sc[(size_t) (b * 128 + j)];
                fwht_f64_inplace(fh.data(), 128);
                const double inv_rb = 1.0 / 128.0;
                for (int j = 0; j < 128; ++j) fh[(size_t) j] *= inv_rb;
                for (int i = 0; i < 128; ++i) {
                    for (int j = 0; j < 128; ++j) {
                        A[(size_t) i * 128u + (size_t) j] = fh[(size_t) (i ^ j)];
                    }
                }
                for (int i = 0; i < 128; ++i) A[(size_t) i * 128u + (size_t) i] += lam;
            }
            double lam_retry = 0.0;
            std::vector<double> empty_rhs;
            if (!cholesky_solve_spd_f64(A, 128, empty_rhs, 0)) {
                lam_retry = lam;
                for (int r = 0; r < 128; ++r) A[(size_t) r * 128u + (size_t) r] += lam;
                if (!cholesky_solve_spd_f64(A, 128, empty_rhs, 0)) return false;
            }
            double lam_max_exact = 0.0;
            for (int j = 0; j < 128; ++j) lam_max_exact = std::max(lam_max_exact, h_eff[(size_t) j] + lam_retry);
            if (!ai4_v3_finalize_chunk_schur_checked_cpu(b, A.data(), lam, plan_out, lam_max_exact)) return false;
        } else {
            if (!plan_out.S_512.empty()) {
                fh = h_eff;
                fwht_f64_inplace(fh.data(), rb);
                double * metric = plan_out.S_512.data() + b * rb * AIT5V_BLOCK_K + (b % 2) * rb;
                for (int i = 0; i < rb; ++i) {
                    for (int j = 0; j < rb; ++j) metric[i * AIT5V_BLOCK_K + j] = fh[i ^ j] / rb;
                }
            }
            // Closed-form Walsh 2-block (128 + 128) reverse Cholesky inside this 256-block:
            //   With a_j = h_eff[j], b_j = h_eff[128+j], Q = H_128 / sqrt(128):
            //     m_j = (a_j + b_j) / 2,  v_j = (a_j - b_j) / 2
            //     S1  = Q diag(m_j + lam_retry_s1) Q
            //     G01 = Q diag(v_j / s1_j) Q
            //     S0  = Q diag((a_j * b_j + m_j * lam_retry_s1) / s1_j + lam_retry_s0) Q
            //   Exact in FP64 (zero 128^3 Cholesky/matmul and no FP32 truncation of G01 before S0).
            double m_vec[128], v_vec[128], s1_eig[128], r_eig[128], s0_eig[128];
            bool s1_ok = true;
            for (int j = 0; j < 128; ++j) {
                const double aj = h_eff[(size_t) j];
                const double bj = h_eff[(size_t) (128 + j)];
                const double mj = 0.5 * (aj + bj);
                const double vj = 0.5 * (aj - bj);
                m_vec[j] = mj;
                v_vec[j] = vj;
                s1_eig[j] = mj;
                if (!(mj > 0.0) || !std::isfinite(mj)) s1_ok = false;
            }
            double lam_retry_s1 = 0.0;
            if (!s1_ok) {
                lam_retry_s1 = lam;
                for (int j = 0; j < 128; ++j) {
                    s1_eig[j] = m_vec[j] + lam_retry_s1;
                    if (!(s1_eig[j] > 0.0) || !std::isfinite(s1_eig[j])) return false;
                }
            }
            bool s0_ok = true;
            for (int j = 0; j < 128; ++j) {
                const double aj = h_eff[(size_t) j];
                const double bj = h_eff[(size_t) (128 + j)];
                const double s1j = s1_eig[j];
                r_eig[j] = v_vec[j] / s1j;
                const double s0j = (lam_retry_s1 == 0.0)
                    ? ((aj * bj) / m_vec[j])
                    : ((aj * bj + m_vec[j] * lam_retry_s1) / s1j);
                s0_eig[j] = s0j;
                if (!(s0j > 0.0) || !std::isfinite(s0j)) s0_ok = false;
            }
            double lam_retry_s0 = 0.0;
            if (!s0_ok) {
                lam_retry_s0 = lam;
                for (int j = 0; j < 128; ++j) {
                    s0_eig[j] += lam_retry_s0;
                    if (!(s0_eig[j] > 0.0) || !std::isfinite(s0_eig[j])) return false;
                }
            }
            double lam_max_0 = 0.0, lam_max_1 = 0.0;
            for (int j = 0; j < 128; ++j) {
                lam_max_1 = std::max(lam_max_1, s1_eig[j]);
                lam_max_0 = std::max(lam_max_0, s0_eig[j]);
            }

            fwht_f64_inplace(r_eig, 128);
            fwht_f64_inplace(s0_eig, 128);
            fwht_f64_inplace(s1_eig, 128);
            const double inv128 = 1.0 / 128.0;
            for (int j = 0; j < 128; ++j) {
                r_eig[j]  *= inv128;
                s0_eig[j] *= inv128;
                s1_eig[j] *= inv128;
            }
            float * g01 = plan_out.G01_diag.data() + (size_t) b * 128u * 128u;
            std::vector<double> S0(128u * 128u), S1(128u * 128u);
            for (int i = 0; i < 128; ++i) {
                float * g_row = g01 + (size_t) i * 128u;
                double * s0_row = S0.data() + (size_t) i * 128u;
                double * s1_row = S1.data() + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) {
                    const int x = i ^ j;
                    g_row[j]  = (float) r_eig[x];
                    s0_row[j] = s0_eig[x];
                    s1_row[j] = s1_eig[x];
                }
            }
            if (!ai4_v3_finalize_chunk_schur_checked_cpu(b * 2 + 0, S0.data(), lam, plan_out, lam_max_0)) return false;
            if (!ai4_v3_finalize_chunk_schur_checked_cpu(b * 2 + 1, S1.data(), lam, plan_out, lam_max_1)) return false;
        }
    }
    return true;
}

bool ai4_v3_build_hess_plan_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out) {
    if (!H_orig || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) {
        return false;
    }
    const double norm = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));

    // Step 1: Copy H_orig (symmetrized) with optional pis scaling & compute pre-rotation H_diag anisotropy
    std::vector<double> A((size_t) K * (size_t) K);
    for (int64_t i = 0; i < K; ++i) {
        const double pi = pis ? (double) pis[i] : 1.0;
        for (int64_t j = 0; j < K; ++j) {
            const double pj = pis ? (double) pis[j] : 1.0;
            const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                      H_orig[(size_t) j * (size_t) K + (size_t) i]);
            A[(size_t) i * (size_t) K + (size_t) j] = pi * hij * pj;
        }
    }
    double h_diag_ratio;
    const double mean_diag = ai4_v3_input_damp_reference(A.data(), K, K + 1, ggml_is_aitv(type), &h_diag_ratio);
    if (mean_diag < 0.0 || !std::isfinite(damp) || damp < 0.0) return false;

    // Step 2: Rotate columns: A <- A * diag(su) * R_in
    for (int64_t i = 0; i < K; ++i) {
        double * row = A.data() + (size_t) i * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) if (ai4_sign_neg(j)) row[b + j] = -row[b + j];
            fwht_f64_inplace(row + b, rb);
            for (int j = 0; j < rb; ++j) row[b + j] *= norm;
        }
    }
    // Step 3: Rotate rows: A <- R_in^T * diag(su) * A
    std::vector<double> col_buf((size_t) rb);
    for (int64_t j = 0; j < K; ++j) {
        for (int64_t b = 0; b < K; b += rb) {
            for (int i = 0; i < rb; ++i) {
                const double v = A[(size_t) (b + i) * (size_t) K + (size_t) j];
                col_buf[(size_t) i] = ai4_sign_neg(i) ? -v : v;
            }
            fwht_f64_inplace(col_buf.data(), rb);
            for (int i = 0; i < rb; ++i) {
                A[(size_t) (b + i) * (size_t) K + (size_t) j] = col_buf[(size_t) i] * norm;
            }
        }
    }

    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = false;
    plan_out.for_aif25 = ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
    plan_out.for_aitk = ai4_v3_is_aitk_type(type);
    plan_out.for_ai65nl = (type == GGML_TYPE_AI65NL);
    plan_out.for_ai8h = (type == GGML_TYPE_AI8H);
    plan_out.h_diag_max_over_med = h_diag_ratio;

    const int64_t nch = K / 128;

    if (ggml_is_aitv(type)) {
        if (rb != 256 || K % AIT5V_BLOCK_K != 0) return false;
        plan_out.S_512.resize((size_t) K * AIT5V_BLOCK_K);
    }
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
        A[(size_t) i * (size_t) K + (size_t) i] += std::max(lambda, 0.01 * damp * d_i);
    }

    // Step 5: Exact FP64 Block Reverse Cholesky at blk_w = 128
    plan_out.U_rot.assign((size_t) K * (size_t) K, 0.0f);
    for (int64_t i = 0; i < K; ++i) plan_out.U_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0f;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    if (plan_out.for_aitk || plan_out.for_aif25) {
        plan_out.G_sub8.resize((size_t) nch * 128u * 128u);
        if (plan_out.for_aitk) {
            plan_out.intra_gain_blk8_db.resize((size_t) nch, 0.0f);
        }
        plan_out.U_tile8.resize((size_t) nch * 16u * 64u);
        plan_out.D_tile8.resize((size_t) nch * 16u * 8u);
        plan_out.U_tile8_blk8.resize((size_t) nch * 16u * 64u);
        plan_out.D_tile8_blk8.resize((size_t) nch * 16u * 8u);
        if (plan_out.for_aif25) {
            plan_out.U_tile8_sub8.resize((size_t) nch * 16u * 64u);
            plan_out.D_tile8_sub8.resize((size_t) nch * 16u * 8u);
        }
    }
    if (plan_out.for_ai65nl) {
        plan_out.G_pair2.resize((size_t) nch * 128u * 128u);
        plan_out.D_pair2.resize((size_t) nch * 128u);
    }
    if (plan_out.for_ai8h) {
        plan_out.G_scalar1.resize((size_t) nch * 128u * 128u);
        plan_out.D_scalar1.resize((size_t) nch * 128u);
    }

    std::vector<double> Sk(128u * 128u);
    std::vector<double> empty_rhs;
    for (int64_t bk = nch - 1; bk >= 0; --bk) {
        const int64_t k0 = bk * 128;
        if (!plan_out.S_512.empty() && (k0 + 128) % AIT5V_BLOCK_K == 0) {
            const int width = AIT5V_BLOCK_K;
            const int64_t c0 = k0 + 128 - width;
            double * metric = plan_out.S_512.data() + c0 * width;
            for (int r = 0; r < width; ++r) {
                std::memcpy(metric + r * width, A.data() + (c0 + r) * K + c0, width * sizeof(double));
            }
        }
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                Sk[(size_t) r * 128u + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * (size_t) K + (size_t) (k0 + r)]);
            }
        }
        auto retry_ridge = [&]() {
            for (int r = 0; r < 128; ++r) {
                Sk[r * 128 + r] += lambda;
                if (!plan_out.S_512.empty()) plan_out.S_512[(k0 + r) * AIT5V_BLOCK_K + (k0 + r) % AIT5V_BLOCK_K] += lambda;
            }
        };
        if (k0 == 0) {
            if (!cholesky_solve_spd_f64(Sk, 128, empty_rhs, 0)) {
                retry_ridge();
                if (!cholesky_solve_spd_f64(Sk, 128, empty_rhs, 0)) return false;
            }
            if (!ai4_v3_finalize_chunk_schur_checked_cpu(bk, Sk.data(), lambda, plan_out)) return false;
            break;
        }

        std::vector<double> RHS(128u * (size_t) k0);
        for (int r = 0; r < 128; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   A.data() + (size_t) (k0 + r) * (size_t) K,
                   (size_t) k0 * sizeof(double));
        }
        // Complete any Cholesky regularization retry BEFORE deriving dependent intra-block factors or cross-block feedback.
        if (!cholesky_solve_spd_f64(Sk, 128, RHS, k0)) {
            retry_ridge();
            if (!cholesky_solve_spd_f64(Sk, 128, RHS, k0)) return false;
        }
        if (!ai4_v3_finalize_chunk_schur_checked_cpu(bk, Sk.data(), lambda, plan_out)) return false;
        std::vector<double> G_panel((size_t) k0 * 128u);
        for (int64_t i = 0; i < k0; ++i) {
            for (int r = 0; r < 128; ++r) {
                const double v = RHS[(size_t) r * (size_t) k0 + (size_t) i];
                G_panel[(size_t) i * 128u + (size_t) r] = v;
                plan_out.U_rot[(size_t) i * (size_t) K + (size_t) (k0 + r)] = (float) v;
            }
        }
        for (int64_t i = 0; i < k0; ++i) {
            const double * Gi = G_panel.data() + (size_t) i * 128u;
            double * Ai = A.data() + (size_t) i * (size_t) K;
            for (int r = 0; r < 128; ++r) {
                const double gir = Gi[r];
                const double * Akr = A.data() + (size_t) (k0 + r) * (size_t) K;
                for (int64_t j = i; j < k0; ++j) Ai[j] -= gir * Akr[j];
            }
        }
        for (int64_t i = 0; i < k0; ++i) {
            for (int64_t j = i + 1; j < k0; ++j) {
                A[(size_t) j * (size_t) K + (size_t) i] = A[(size_t) i * (size_t) K + (size_t) j];
            }
        }
    }
    return true;
}

bool ai4_v3_compute_ldlq_u_fp64(
        const double * H_orig, int64_t K, int rb, int64_t blk_w, double damp,
        const float * pis, float * U_rot_out) {
    if (!H_orig || !U_rot_out || K <= 0 || (rb != 128 && rb != 256) || blk_w <= 0 || (K % blk_w) != 0 || (K % rb) != 0) {
        return false;
    }
    if (blk_w == 128) {
        ai4_v3_hess_plan plan;
        if (!ai4_v3_build_hess_plan_fp64(H_orig, K, rb, GGML_TYPE_AIT4_U, damp, pis, plan)) return false;
        memcpy(U_rot_out, plan.U_rot.data(), (size_t) K * (size_t) K * sizeof(float));
        return true;
    }
    // General blk_w fallback
    const double norm = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));
    std::vector<double> A((size_t) K * (size_t) K);
    for (int64_t i = 0; i < K; ++i) {
        const double pi = pis ? (double) pis[i] : 1.0;
        for (int64_t j = 0; j < K; ++j) {
            const double pj = pis ? (double) pis[j] : 1.0;
            const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                      H_orig[(size_t) j * (size_t) K + (size_t) i]);
            A[(size_t) i * (size_t) K + (size_t) j] = pi * hij * pj;
        }
    }
    const double mean_diag = ai4_v3_input_damp_reference(A.data(), K, K + 1, blk_w == AIT5V_BLOCK_K);
    if (mean_diag < 0.0 || !std::isfinite(damp) || damp < 0.0) return false;
    for (int64_t i = 0; i < K; ++i) {
        double * row = A.data() + (size_t) i * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) if (ai4_sign_neg(j)) row[b + j] = -row[b + j];
            fwht_f64_inplace(row + b, rb);
            for (int j = 0; j < rb; ++j) row[b + j] *= norm;
        }
    }
    std::vector<double> col_buf((size_t) rb);
    for (int64_t j = 0; j < K; ++j) {
        for (int64_t b = 0; b < K; b += rb) {
            for (int i = 0; i < rb; ++i) {
                const double v = A[(size_t) (b + i) * (size_t) K + (size_t) j];
                col_buf[(size_t) i] = ai4_sign_neg(i) ? -v : v;
            }
            fwht_f64_inplace(col_buf.data(), rb);
            for (int i = 0; i < rb; ++i) A[(size_t) (b + i) * (size_t) K + (size_t) j] = col_buf[(size_t) i] * norm;
        }
    }
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
        A[(size_t) i * (size_t) K + (size_t) i] += std::max(lambda, 0.01 * damp * d_i);
    }

    const int64_t B = K / blk_w;
    std::vector<double> G((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) G[(size_t) i * (size_t) K + (size_t) i] = 1.0;
    std::vector<double> Sk((size_t) blk_w * (size_t) blk_w);
    for (int64_t bk = B - 1; bk >= 0; --bk) {
        const int64_t k0 = bk * blk_w;
        if (k0 == 0) break;
        for (int64_t r = 0; r < blk_w; ++r)
            for (int64_t c = 0; c < blk_w; ++c)
                Sk[(size_t) r * (size_t) blk_w + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * (size_t) K + (size_t) (k0 + r)]);
        std::vector<double> RHS((size_t) blk_w * (size_t) k0);
        for (int64_t r = 0; r < blk_w; ++r)
            memcpy(RHS.data() + (size_t) r * (size_t) k0, A.data() + (size_t) (k0 + r) * (size_t) K, (size_t) k0 * sizeof(double));
        if (!cholesky_solve_spd_f64(Sk, blk_w, RHS, k0)) {
            for (int64_t r = 0; r < blk_w; ++r) Sk[(size_t) r * (size_t) blk_w + (size_t) r] += lambda;
            if (!cholesky_solve_spd_f64(Sk, blk_w, RHS, k0)) return false;
        }
        for (int64_t i = 0; i < k0; ++i)
            for (int64_t r = 0; r < blk_w; ++r)
                G[(size_t) i * (size_t) K + (size_t) (k0 + r)] = RHS[(size_t) r * (size_t) k0 + (size_t) i];
        for (int64_t i = 0; i < k0; ++i) {
            const double * Gi = G.data() + (size_t) i * (size_t) K + (size_t) k0;
            double * Ai = A.data() + (size_t) i * (size_t) K;
            for (int64_t r = 0; r < blk_w; ++r) {
                const double gir = Gi[r];
                const double * Akr = A.data() + (size_t) (k0 + r) * (size_t) K;
                for (int64_t j = i; j < k0; ++j) Ai[j] -= gir * Akr[j];
            }
        }
        for (int64_t i = 0; i < k0; ++i)
            for (int64_t j = i + 1; j < k0; ++j)
                A[(size_t) j * (size_t) K + (size_t) i] = A[(size_t) i * (size_t) K + (size_t) j];
    }
    for (size_t idx = 0; idx < (size_t) K * (size_t) K; ++idx) U_rot_out[idx] = (float) G[idx];
    return true;
}

static bool ends_with_str(const char * s, const char * suffix) {
    if (!s || !suffix) return false;
    const size_t ls = strlen(s);
    const size_t lf = strlen(suffix);
    return ls >= lf && strcmp(s + ls - lf, suffix) == 0;
}

bool ai4_v3_permute_qwen35_gdn_f32(const char * tensor_name, const float * src, float * dst, int64_t M, int64_t K) {
    if (!tensor_name || !src || !dst || M <= 0 || K <= 0) return false;
    std::vector<float> tmp;
    const float * in = src;
    if (src == dst) {
        tmp.assign(src, src + (size_t) M * (size_t) K);
        in = tmp.data();
    }
    if (ends_with_str(tensor_name, "ssm_out.weight")) {
        if (K != 6144) return false;
        for (int64_t r = 0; r < M; ++r) {
            const float * sr = in  + (size_t) r * 6144u;
            float *       dr = dst + (size_t) r * 6144u;
            for (int h = 0; h < 3; ++h)
                for (int g = 0; g < 16; ++g)
                    memcpy(dr + (size_t) (h * 16 + g) * 128u, sr + (size_t) (g * 3 + h) * 128u, 128u * sizeof(float));
        }
        return true;
    }
    if (ends_with_str(tensor_name, "attn_gate.weight")) {
        if (M != 6144) return false;
        for (int h = 0; h < 3; ++h)
            for (int g = 0; g < 16; ++g)
                memcpy(dst + (size_t) (h * 16 + g) * 128u * (size_t) K,
                       in  + (size_t) (g * 3 + h) * 128u * (size_t) K,
                       128u * (size_t) K * sizeof(float));
        return true;
    }
    if (ends_with_str(tensor_name, "attn_qkv.weight")) {
        if (M != 10240) return false;
        if (dst != in) memcpy(dst, in, 4096u * (size_t) K * sizeof(float));
        const float * v_in  = in  + 4096u * (size_t) K;
        float *       v_dst = dst + 4096u * (size_t) K;
        for (int h = 0; h < 3; ++h)
            for (int g = 0; g < 16; ++g)
                memcpy(v_dst + (size_t) (h * 16 + g) * 128u * (size_t) K,
                       v_in  + (size_t) (g * 3 + h) * 128u * (size_t) K,
                       128u * (size_t) K * sizeof(float));
        return true;
    }
    if (dst != in) memcpy(dst, in, (size_t) M * (size_t) K * sizeof(float));
    return true;
}

// =================================================================================================
// Pure-CPU Windowed / MM-Viterbi Helpers for AIF25_V3
// =================================================================================================
static constexpr float CPU_IH3_RMS_Q = 7.984359711335656f;

struct cpu_aif25_ws {
    uint8_t  idx0[65536];
    uint8_t  idx1[65536];
    float    lev_q[46];
    float    mscr0[2048];
    float    mscr1[2048];
    uint64_t qp0[2048];
    uint64_t qp1[2048];
    float    adj0[2048];
    float    adj1[2048];
    uint8_t  arg[64 * 2048];

    cpu_aif25_ws() {
        for (uint32_t s = 0; s < 65536u; ++s) {
            uint8_t u0, u1;
            ggml_aif25_v3_decode_state_u8(s, &u0, &u1);
            idx0[s] = u0;
            idx1[s] = u1;
        }
        for (int i = 0; i < 46; ++i) lev_q[i] = (float) i - 22.5f;
    }
};

static inline uint16_t cpu_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int sh = 14 - exp;
        const uint32_t rem  = mant & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        uint32_t q = mant >> sh;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t) (sign | q);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    int e = exp;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) { q = 0; e++; if (e >= 31) return (uint16_t) (sign | 0x7BFFu); }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | q);
}

uint16_t ai4_v3_conditional_refit_fp16_row(
        const float * Q_eff_row,
        const float * Y_eff_row,
        const float * S_ch_base,
        int sc_n,
        uint16_t cur_du_fallback,
        double * out_best_j) {
    if (!Q_eff_row || !Y_eff_row || sc_n <= 0) {
        if (out_best_j) *out_best_j = 0.0;
        return cur_du_fallback;
    }
    double num = 0.0, den = 0.0;
    if (S_ch_base) {
        for (int u = 0; u < sc_n; ++u) {
            const float * S128 = S_ch_base + (size_t) u * 128u * 128u;
            const float * qc   = Q_eff_row + (size_t) u * 128u;
            const float * yc   = Y_eff_row + (size_t) u * 128u;
            for (int i = 0; i < 128; ++i) {
                double sy = 0.0, sq = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) {
                    sy += (double) Si[j] * (double) yc[j];
                    sq += (double) Si[j] * (double) qc[j];
                }
                num += (double) qc[i] * sy;
                den += (double) qc[i] * sq;
            }
        }
    } else {
        const int span = sc_n * 128;
        for (int i = 0; i < span; ++i) {
            num += (double) Y_eff_row[i] * (double) Q_eff_row[i];
            den += (double) Q_eff_row[i] * (double) Q_eff_row[i];
        }
    }

    const uint16_t safe_fb = ((cur_du_fallback & 0x7FFFu) < 0x7C00u) ? cur_du_fallback : 0u;
    const double d_fb = (double) ai4_fp16_to_fp32(safe_fb);
    const double d_cont = (den > 1e-30) ? ((num > 0.0) ? (num / den) : 0.0) : d_fb;
    uint16_t dh_star = (d_cont > 0.0 && std::isfinite(d_cont)) ? cpu_f32_to_f16((float) d_cont) : 0u;
    if ((dh_star & 0x7FFFu) >= 0x7C00u) dh_star = 0x7BFFu;

    uint16_t best_du = safe_fb;
    double best_j = 1e300;
    auto try_du = [&](uint16_t cand) {
        if ((cand & 0x7FFFu) >= 0x7C00u) return;
        const double d = (double) ai4_fp16_to_fp32(cand);
        if (!std::isfinite(d)) return;
        const double jv = d * d * den - 2.0 * d * num;
        if (jv < best_j) {
            best_j = jv;
            best_du = cand;
        }
    };
    try_du(safe_fb);
    try_du(0u);
    try_du(1u);
    try_du(2u);
    for (int delta = -2; delta <= 2; ++delta) {
        const int ci = (int) dh_star + delta;
        if (ci >= 0 && ci <= 0x7BFF) try_du((uint16_t) ci);
    }
    if (out_best_j) *out_best_j = best_j;
    return best_du;
}

static inline void cpu_aif25_pack_10w(const uint16_t st[64], uint8_t * dst40) {
    uint32_t w10[10] = {0};
    for (int k = 0; k < 64; ++k) {
        const uint32_t b5 = ((uint32_t) st[k] >> 11) & 31u;
        const int bit0 = (5 * k + 11) % 320;
        for (int b = 0; b < 5; ++b) {
            const int pos = (bit0 + b) % 320;
            if ((b5 >> b) & 1u) w10[pos >> 5] |= (1u << (pos & 31));
        }
    }
    memcpy(dst40, w10, 40u);
}

static void cpu_aif25_viterbi_window(
        cpu_aif25_ws & ws, const float * y_pair128, float d_scale,
        int p_lo, int p_end, int st_in, int st_out,
        const float * U_tile8, const float * D_tile8, uint16_t * out_st) {
    const int L = p_end - p_lo;
    const float INF = 1e30f;
    float * cur = ws.mscr0;
    float * nxt = ws.mscr1;
    for (int t = 0; t < 2048; ++t) cur[t] = (st_in >= 0 && t != st_in) ? INF : 0.0f;

    bool tile_psp[16] = {};
    bool any_psp = false;
    if (U_tile8) {
        for (int ct = 0; ct < 16; ++ct) {
            const float * U8 = U_tile8 + (size_t) ct * 64u;
            bool psp = false;
            for (int k = 0; k < 8 && !psp; ++k) {
                for (int c = k + 1; c < 8; ++c) {
                    if (std::fabs(U8[k * 8 + c]) > 0.05f) { psp = true; break; }
                }
            }
            tile_psp[ct] = psp;
            if (psp) any_psp = true;
        }
    }

    uint64_t * qp_cur = ws.qp0;
    uint64_t * qp_nxt = ws.qp1;
    if (any_psp) memset(qp_cur, 0, sizeof(ws.qp0));

    float sq_scaled[46];
    for (int i = 0; i < 46; ++i) sq_scaled[i] = d_scale * ws.lev_q[i];

    float em0[46], em1[46], intra_u0[46];
    float diff_k[6][46];
    auto prepare_step = [&](int s, int p, int & ct_out, int & m_out, bool & use_psp_out,
                            float & wc0_out, float & wc1_out) {
        const int ct = p >> 2;
        const int m  = p & 3;
        ct_out = ct;
        m_out  = m;
        use_psp_out = tile_psp[ct];
        wc0_out = D_tile8 ? D_tile8[ct * 8 + 2 * m + 0] : 1.0f;
        wc1_out = D_tile8 ? D_tile8[ct * 8 + 2 * m + 1] : 1.0f;
        const float y0 = y_pair128[2 * p + 0], y1 = y_pair128[2 * p + 1];
        if (!use_psp_out) {
            for (int i = 0; i < 46; ++i) {
                const float e0 = sq_scaled[i] - y0;
                const float e1 = sq_scaled[i] - y1;
                em0[i] = wc0_out * e0 * e0;
                em1[i] = wc1_out * e1 * e1;
            }
            return;
        }
        const float * U8 = U_tile8 + (size_t) ct * 64u;
        const int c0 = 2 * m, c1 = 2 * m + 1;
        const float u01 = U8[c0 * 8 + c1];
        for (int i = 0; i < 46; ++i) intra_u0[i] = (y0 - sq_scaled[i]) * u01;

        const int k_hist_lo = (s >= m) ? 0 : 2 * (m - s);
        const int k_hist_hi = 2 * m;
        if (k_hist_lo >= k_hist_hi) {
            for (int idx = 0; idx < 2048; ++idx) {
                ws.adj0[idx] = y0;
                ws.adj1[idx] = y1;
            }
        } else {
            for (int k = k_hist_lo; k < k_hist_hi; ++k) {
                const float yk = y_pair128[ct * 8 + k];
                for (int i = 0; i < 46; ++i) diff_k[k][i] = yk - sq_scaled[i];
            }
            for (int idx = 0; idx < 2048; ++idx) {
                const uint64_t qp = qp_cur[idx];
                float a0 = y0, a1 = y1;
                for (int k = k_hist_lo; k < k_hist_hi; ++k) {
                    const uint32_t qk = (uint32_t) ((qp >> (8 * k)) & 0xFFu);
                    const float ek = diff_k[k][qk];
                    a0 = std::fma(ek, U8[k * 8 + c0], a0);
                    a1 = std::fma(ek, U8[k * 8 + c1], a1);
                }
                ws.adj0[idx] = a0;
                ws.adj1[idx] = a1;
            }
        }
    };

    for (int s = 0; s < L - 1; ++s) {
        const int p = (p_lo + s) & 63;
        int ct = 0, m = 0;
        bool use_psp = false;
        float wc0 = 1.0f, wc1 = 1.0f;
        prepare_step(s, p, ct, m, use_psp, wc0, wc1);
        uint8_t * as = ws.arg + (size_t) s * 2048u;
        const bool keep_pack = any_psp && use_psp && (m < 3);
        const int sh_pack = 16 * m;

        for (int t = 0; t < 2048; ++t) {
            float bc = INF;
            uint8_t blo = 0;
            uint32_t b_st = 0u;
            int b_prev = 0;
            const uint32_t base = (uint32_t) t << 5;
            const int mbase = (t & 63) << 5;
            if (!use_psp) {
                for (int lo = 0; lo < 32; ++lo) {
                    const uint32_t st = base | (uint32_t) lo;
                    const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
                    if (c < bc) { bc = c; blo = (uint8_t) lo; }
                }
            } else {
                for (int lo = 0; lo < 32; ++lo) {
                    const uint32_t st = base | (uint32_t) lo;
                    const int pidx = mbase + lo;
                    const uint8_t u0 = ws.idx0[st];
                    const uint8_t u1 = ws.idx1[st];
                    const float d0 = sq_scaled[u0] - ws.adj0[pidx];
                    const float d1 = sq_scaled[u1] - (ws.adj1[pidx] + intra_u0[u0]);
                    const float c = cur[pidx] + wc0 * (d0 * d0) + wc1 * (d1 * d1);
                    if (c < bc) { bc = c; blo = (uint8_t) lo; b_st = st; b_prev = pidx; }
                }
            }
            nxt[t] = bc;
            as[t]  = blo;
            if (any_psp) {
                if (keep_pack) {
                    const uint64_t pack_pair = ((uint64_t) ws.idx0[b_st] | ((uint64_t) ws.idx1[b_st] << 8)) << sh_pack;
                    qp_nxt[t] = (m == 0) ? pack_pair : (qp_cur[b_prev] | pack_pair);
                } else {
                    qp_nxt[t] = 0ULL;
                }
            }
        }
        std::swap(cur, nxt);
        if (any_psp) std::swap(qp_cur, qp_nxt);
    }

    const int p_last = (p_lo + L - 1) & 63;
    int ct_last = 0, m_last = 0;
    bool use_psp_last = false;
    float wc0_last = 1.0f, wc1_last = 1.0f;
    prepare_step(L - 1, p_last, ct_last, m_last, use_psp_last, wc0_last, wc1_last);

    float bc = INF;
    int bs = 0;
    const int t0 = (st_out >= 0) ? st_out : 0;
    const int t1 = (st_out >= 0) ? (st_out + 1) : 2048;
    for (int t = t0; t < t1; ++t) {
        const uint32_t base = (uint32_t) t << 5;
        const int mbase = (t & 63) << 5;
        if (!use_psp_last) {
            for (int lo = 0; lo < 32; ++lo) {
                const uint32_t st = base | (uint32_t) lo;
                const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
                if (c < bc) { bc = c; bs = (int) st; }
            }
        } else {
            for (int lo = 0; lo < 32; ++lo) {
                const uint32_t st = base | (uint32_t) lo;
                const int pidx = mbase + lo;
                const uint8_t u0 = ws.idx0[st];
                const uint8_t u1 = ws.idx1[st];
                const float d0 = sq_scaled[u0] - ws.adj0[pidx];
                const float d1 = sq_scaled[u1] - (ws.adj1[pidx] + intra_u0[u0]);
                const float c = cur[pidx] + wc0_last * (d0 * d0) + wc1_last * (d1 * d1);
                if (c < bc) { bc = c; bs = (int) st; }
            }
        }
    }
    int cs = bs;
    for (int s = L - 1; s >= 0; --s) {
        out_st[s] = (uint16_t) cs;
        if (s > 0) {
            const int t = cs & 2047;
            cs = (t << 5) | (int) ws.arg[(size_t) (s - 1) * 2048u + (size_t) t];
        }
    }
}

static inline double quad_loss_128_f32(const float * e, const float * S128) {
    double tot = 0.0;
    for (int i = 0; i < 128; ++i) {
        double s = 0.0;
        const float * Si = S128 + (size_t) i * 128u;
        for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) e[j];
        tot += (double) e[i] * s;
    }
    return tot;
}

static void cpu_aif25_encode_chunk128(
        cpu_aif25_ws & ws,
        const float * y_rot128,
        float d_scale,
        const ai4_v3_hess_plan * plan,
        int64_t ch,
        const ai4_v3_encode_opts & opts,
        uint16_t st_out[64],
        float q_rot128_out[128]) {
    // Convert y_rot128 to Viterbi pair order
    float yp[128];
    for (int p = 0; p < 64; ++p) {
        const int cp = aif25_pair_to_colpair_cpu(p);
        yp[2 * p + 0] = y_rot128[2 * cp + 0];
        yp[2 * p + 1] = y_rot128[2 * cp + 1];
    }

    int use_subblk = 0;
    if (plan) {
        if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 && !plan->G_sub8.empty()) use_subblk = 8;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) use_subblk = 16;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) use_subblk = 32;
        else if ((opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) &&
                 plan->intra_gain_db[(size_t) ch] > 0.45f) use_subblk = 16;
    }

    const bool use_diag_w = opts.use_ldlq && plan != nullptr;
    const bool can_psp    = opts.use_psp && use_diag_w;
    const float * U_t8 = (can_psp && use_subblk == 0 && !plan->U_tile8.empty()) ? (plan->U_tile8.data() + (size_t) ch * 16u * 64u)
                       : (can_psp && use_subblk == 16 && !plan->U_tile8_blk8.empty()) ? (plan->U_tile8_blk8.data() + (size_t) ch * 16u * 64u)
                       : (can_psp && use_subblk == 8 && !plan->U_tile8_sub8.empty()) ? (plan->U_tile8_sub8.data() + (size_t) ch * 16u * 64u) : nullptr;
    const float * D_t8 = (use_diag_w && use_subblk == 0 && !plan->D_tile8.empty()) ? (plan->D_tile8.data() + (size_t) ch * 16u * 8u)
                       : (use_diag_w && use_subblk == 16 && !plan->D_tile8_blk8.empty()) ? (plan->D_tile8_blk8.data() + (size_t) ch * 16u * 8u)
                       : (use_diag_w && use_subblk == 8 && !plan->D_tile8_sub8.empty()) ? (plan->D_tile8_sub8.data() + (size_t) ch * 16u * 8u) : nullptr;

    uint16_t st_roll[64];
    cpu_aif25_viterbi_window(ws, yp, d_scale, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, U_t8, D_t8, st_roll);
    const int ring = (int) (st_roll[63 - AIF25_V3_ROLL] >> 5);

    if (use_subblk > 0 && plan) {
        const float * G_sub = (use_subblk == 8)
            ? (plan->G_sub8.data() + (size_t) ch * 128u * 128u)
            : (use_subblk == 16)
            ? (plan->G_sub16.data() + (size_t) ch * 128u * 128u)
            : (plan->G_sub32.data() + (size_t) ch * 128u * 128u);
        float y_work[128];
        memcpy(y_work, yp, sizeof(yp));
        const int spb = use_subblk / 2;
        const int nsb = 128 / use_subblk;
        int cur_in = ring;
        uint16_t win[64];
        float q_p[128];
        const int lookahead = std::max(1, std::min(64, opts.sub16_lookahead));
        for (int sb = 0; sb < nsb; ++sb) {
            const int p_lo  = sb * spb;
            const int p_hi  = p_lo + spb;
            const int p_end = std::min(64, p_hi + lookahead);
            const int s_out = (p_end == 64) ? ring : -1;
            cpu_aif25_viterbi_window(ws, y_work, d_scale, p_lo, p_end, cur_in, s_out, U_t8, D_t8, win);
            for (int s = 0; s < spb; ++s) {
                const int p = p_lo + s;
                st_out[p] = win[s];
                q_p[2 * p + 0] = ws.lev_q[ws.idx0[win[s]]];
                q_p[2 * p + 1] = ws.lev_q[ws.idx1[win[s]]];
            }
            cur_in = (int) (win[spb - 1] >> 5);
            const int c_lo = sb * use_subblk;
            const int c_hi = c_lo + use_subblk;
            if (c_hi < 128) {
                for (int b = c_lo; b < c_hi; ++b) {
                    const float err = yp[b] - d_scale * q_p[b];
                    const float * gb = G_sub + (size_t) b * 128u;
                    for (int c = c_hi; c < 128; ++c) y_work[c] += err * gb[c];
                }
            }
        }
        for (int p = 0; p < 64; ++p) {
            const int cp = aif25_pair_to_colpair_cpu(p);
            q_rot128_out[2 * cp + 0] = q_p[2 * p + 0];
            q_rot128_out[2 * cp + 1] = q_p[2 * p + 1];
        }
    } else {
        // Unbroken circular ring pass
        cpu_aif25_viterbi_window(ws, yp, d_scale, 0, 64, ring, ring, U_t8, D_t8, st_out);
        for (int p = 0; p < 64; ++p) {
            const int cp = aif25_pair_to_colpair_cpu(p);
            q_rot128_out[2 * cp + 0] = ws.lev_q[ws.idx0[st_out[p]]];
            q_rot128_out[2 * cp + 1] = ws.lev_q[ws.idx1[st_out[p]]];
        }
    }

    // Optional MM-Viterbi proximal polish on exact S_ch (ZERO broken boundaries, strictly monotonic!)
    // Opt-in opts.mm_on_subblk allows running this polish on sub8/sub16/sub32 chunks too.
    const bool allow_mm_mode =
        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO ||
         opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) ||
        (opts.mm_on_subblk && (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 ||
                               opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16 ||
                               opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32));
    if (plan && opts.mm_iters > 0 && allow_mm_mode && (use_subblk == 0 || opts.mm_on_subblk)) {
        const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
        const double lam_max = (double) plan->S_lam_max[(size_t) ch];
        float e[128], g[128], z[128], zp[128], qc[128], ec[128];
        for (int i = 0; i < 128; ++i) e[i] = d_scale * q_rot128_out[i] - y_rot128[i];
        double best_loss = quad_loss_128_f32(e, S128);

        for (int it = 0; it < opts.mm_iters; ++it) {
            double gg = 0.0, gSg = 0.0;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) e[j];
                g[i] = (float) s;
                gg += s * s;
            }
            if (gg < 1e-30) break;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) g[j];
                gSg += (double) g[i] * s;
            }
            double alpha = (gSg > 1e-30) ? (gg / gSg) : (1.0 / lam_max);
            if (it == 0) alpha = std::min(alpha, 1.0 / (0.85 * lam_max));

            for (int i = 0; i < 128; ++i) z[i] = d_scale * q_rot128_out[i] - (float) alpha * g[i];
            for (int p = 0; p < 64; ++p) {
                const int cp = aif25_pair_to_colpair_cpu(p);
                zp[2 * p + 0] = z[2 * cp + 0];
                zp[2 * p + 1] = z[2 * cp + 1];
            }
            uint16_t st_r2[64], st_c[64];
            int r2 = ring;
            if (!opts.mm_reuse_seam) {
                cpu_aif25_viterbi_window(ws, zp, d_scale, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, nullptr, nullptr, st_r2);
                r2 = (int) (st_r2[63 - AIF25_V3_ROLL] >> 5);
            }
            cpu_aif25_viterbi_window(ws, zp, d_scale, 0, 64, r2, r2, nullptr, nullptr, st_c);
            for (int p = 0; p < 64; ++p) {
                const int cp = aif25_pair_to_colpair_cpu(p);
                qc[2 * cp + 0] = ws.lev_q[ws.idx0[st_c[p]]];
                qc[2 * cp + 1] = ws.lev_q[ws.idx1[st_c[p]]];
            }
            for (int i = 0; i < 128; ++i) ec[i] = d_scale * qc[i] - y_rot128[i];
            const double cand_loss = quad_loss_128_f32(ec, S128);
            if (cand_loss < best_loss) {
                best_loss = cand_loss;
                memcpy(st_out, st_c, sizeof(st_c));
                memcpy(q_rot128_out, qc, sizeof(qc));
                memcpy(e, ec, sizeof(ec));
            } else if (it > 0) {
                break;
            }
        }
    }
}

#ifdef AI4_V3_TEST
void ai4_v3_test_aif25_reference(const float * y, float scale, const ai4_v3_hess_plan & plan, uint32_t * words, float * q) {
    if (scale <= 0.0f) {
        memset(words, 0, 40);
        memset(q, 0, 128 * sizeof(float));
        return;
    }
    cpu_aif25_ws ws;
    uint16_t st[64];
    ai4_v3_encode_opts opts;
    opts.ldlq_mode = AI4_V3_LDLQ_BLK128;
    cpu_aif25_encode_chunk128(ws, y, scale, &plan, 0, opts, st, q);
    cpu_aif25_pack_10w(st, (uint8_t *) words);
}
#endif

// =================================================================================================
// Pure-CPU Windowed / MM-Viterbi Helpers for AIF35_V3 (7-bit/pair, 512 tails x 128 branches, IH4-4b)
// =================================================================================================
static constexpr float CPU_IH4_RMS_Q = 9.218779793384060f;

struct cpu_aif35_ws {
    uint8_t idx0[65536];
    uint8_t idx1[65536];
    float   lev_q[AIF35_V3_IH4_LEVELS];
    float   mscr0[512];
    float   mscr1[512];
    uint8_t arg[64 * 512];

    cpu_aif35_ws() {
        for (uint32_t s = 0; s < 65536u; ++s) {
            uint8_t u0, u1;
            ggml_aif35_v3_decode_state_u8(s, &u0, &u1);
            idx0[s] = u0;
            idx1[s] = u1;
        }
        for (int i = 0; i < AIF35_V3_IH4_LEVELS; ++i) lev_q[i] = (float) i - AIF35_V3_IH4_BIAS;
    }
};

static inline void cpu_aif35_pack_14w(const uint16_t st[64], uint8_t * dst56) {
    uint32_t w14[14] = {0};
    for (int k = 0; k < 64; ++k) {
        const uint32_t b7 = ((uint32_t) st[k] >> 9) & 127u;
        const int bit0 = (7 * k + 9) % 448;
        for (int b = 0; b < 7; ++b) {
            const int pos = (bit0 + b) % 448;
            if ((b7 >> b) & 1u) w14[pos >> 5] |= (1u << (pos & 31));
        }
    }
    memcpy(dst56, w14, 56u);
}

static void cpu_aif35_viterbi_window(
        cpu_aif35_ws & ws, const float * y_pair128, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, uint16_t * out_st) {
    const int L = p_end - p_lo;
    const float INF = 1e30f;
    float * cur = ws.mscr0;
    float * nxt = ws.mscr1;
    for (int t = 0; t < 512; ++t) cur[t] = (st_in >= 0 && t != st_in) ? INF : 0.0f;

    float em0[AIF35_V3_IH4_LEVELS], em1[AIF35_V3_IH4_LEVELS];
    for (int s = 0; s < L - 1; ++s) {
        const int p = (p_lo + s) & 63;
        const float y0 = y_pair128[2 * p + 0], y1 = y_pair128[2 * p + 1];
        for (int i = 0; i < AIF35_V3_IH4_LEVELS; ++i) {
            const float e0 = d_scale * ws.lev_q[i] - y0;
            const float e1 = d_scale * ws.lev_q[i] - y1;
            em0[i] = e0 * e0;
            em1[i] = e1 * e1;
        }
        uint8_t * as = ws.arg + (size_t) s * 512u;
        for (int t = 0; t < 512; ++t) {
            float bc = INF;
            uint8_t blo = 0;
            const uint32_t base = (uint32_t) t << 7;
            const int mbase = (t & 3) << 7;
            for (int lo = 0; lo < 128; ++lo) {
                const uint32_t st = base | (uint32_t) lo;
                const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
                if (c < bc) { bc = c; blo = (uint8_t) lo; }
            }
            nxt[t] = bc;
            as[t]  = blo;
        }
        std::swap(cur, nxt);
    }

    const int p_last = (p_lo + L - 1) & 63;
    const float y0 = y_pair128[2 * p_last + 0], y1 = y_pair128[2 * p_last + 1];
    for (int i = 0; i < AIF35_V3_IH4_LEVELS; ++i) {
        const float e0 = d_scale * ws.lev_q[i] - y0;
        const float e1 = d_scale * ws.lev_q[i] - y1;
        em0[i] = e0 * e0;
        em1[i] = e1 * e1;
    }
    float bc = INF;
    int bs = 0;
    const int t0 = (st_out >= 0) ? st_out : 0;
    const int t1 = (st_out >= 0) ? (st_out + 1) : 512;
    for (int t = t0; t < t1; ++t) {
        const uint32_t base = (uint32_t) t << 7;
        const int mbase = (t & 3) << 7;
        for (int lo = 0; lo < 128; ++lo) {
            const uint32_t st = base | (uint32_t) lo;
            const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
            if (c < bc) { bc = c; bs = (int) st; }
        }
    }
    int cs = bs;
    for (int s = L - 1; s >= 0; --s) {
        out_st[s] = (uint16_t) cs;
        if (s > 0) {
            const int t = cs & 511;
            cs = (t << 7) | (int) ws.arg[(size_t) (s - 1) * 512u + (size_t) t];
        }
    }
}

static void cpu_aif35_encode_chunk128(
        cpu_aif35_ws & ws,
        const float * y_rot128,
        float d_scale,
        const ai4_v3_hess_plan * plan,
        int64_t ch,
        const ai4_v3_encode_opts & opts,
        uint16_t st_out[64],
        float q_rot128_out[128]) {
    float yp[128];
    for (int p = 0; p < 64; ++p) {
        const int cp = ggml_aif35_v3_pair_to_colpair(p);
        yp[2 * p + 0] = y_rot128[2 * cp + 0];
        yp[2 * p + 1] = y_rot128[2 * cp + 1];
    }

    int use_subblk = 0;
    if (plan) {
        if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 && !plan->G_sub8.empty()) use_subblk = 8;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) use_subblk = 16;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) use_subblk = 32;
        else if ((opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) &&
                 plan->intra_gain_db[(size_t) ch] > 0.45f) use_subblk = 16;
    }

    uint16_t st_roll[64];
    cpu_aif35_viterbi_window(ws, yp, d_scale, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, st_roll);
    const int ring = (int) (st_roll[63 - AIF35_V3_ROLL] >> 7);

    if (use_subblk > 0 && plan) {
        const float * G_sub = (use_subblk == 8)
            ? (plan->G_sub8.data() + (size_t) ch * 128u * 128u)
            : (use_subblk == 16)
            ? (plan->G_sub16.data() + (size_t) ch * 128u * 128u)
            : (plan->G_sub32.data() + (size_t) ch * 128u * 128u);
        float y_work[128];
        memcpy(y_work, yp, sizeof(yp));
        const int spb = use_subblk / 2;
        const int nsb = 128 / use_subblk;
        int cur_in = ring;
        uint16_t win[64];
        float q_p[128];
        const int lookahead = std::max(1, std::min(64, opts.sub16_lookahead));
        for (int sb = 0; sb < nsb; ++sb) {
            const int p_lo  = sb * spb;
            const int p_hi  = p_lo + spb;
            const int p_end = std::min(64, p_hi + lookahead);
            const int s_out = (p_end == 64) ? ring : -1;
            cpu_aif35_viterbi_window(ws, y_work, d_scale, p_lo, p_end, cur_in, s_out, win);
            for (int s = 0; s < spb; ++s) {
                const int p = p_lo + s;
                st_out[p] = win[s];
                q_p[2 * p + 0] = ws.lev_q[ws.idx0[win[s]]];
                q_p[2 * p + 1] = ws.lev_q[ws.idx1[win[s]]];
            }
            cur_in = (int) (win[spb - 1] >> 7);
            const int c_lo = sb * use_subblk;
            const int c_hi = c_lo + use_subblk;
            if (c_hi < 128) {
                for (int b = c_lo; b < c_hi; ++b) {
                    const float err = yp[b] - d_scale * q_p[b];
                    const float * gb = G_sub + (size_t) b * 128u;
                    for (int c = c_hi; c < 128; ++c) y_work[c] += err * gb[c];
                }
            }
        }
        for (int p = 0; p < 64; ++p) {
            const int cp = ggml_aif35_v3_pair_to_colpair(p);
            q_rot128_out[2 * cp + 0] = q_p[2 * p + 0];
            q_rot128_out[2 * cp + 1] = q_p[2 * p + 1];
        }
    } else {
        cpu_aif35_viterbi_window(ws, yp, d_scale, 0, 64, ring, ring, st_out);
        for (int p = 0; p < 64; ++p) {
            const int cp = ggml_aif35_v3_pair_to_colpair(p);
            q_rot128_out[2 * cp + 0] = ws.lev_q[ws.idx0[st_out[p]]];
            q_rot128_out[2 * cp + 1] = ws.lev_q[ws.idx1[st_out[p]]];
        }
    }

    const bool allow_mm_mode =
        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO ||
         opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || opts.ldlq_mode == AI4_V3_LDLQ_BLK8) ||
        (opts.mm_on_subblk && (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK8 ||
                               opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16 ||
                               opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32));
    if (plan && opts.mm_iters > 0 && allow_mm_mode && (use_subblk == 0 || opts.mm_on_subblk)) {
        const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
        const double lam_max = (double) plan->S_lam_max[(size_t) ch];
        float e[128], g[128], z[128], zp[128], qc[128], ec[128];
        for (int i = 0; i < 128; ++i) e[i] = d_scale * q_rot128_out[i] - y_rot128[i];
        double best_loss = quad_loss_128_f32(e, S128);

        for (int it = 0; it < opts.mm_iters; ++it) {
            double gg = 0.0, gSg = 0.0;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) e[j];
                g[i] = (float) s;
                gg += s * s;
            }
            if (gg < 1e-30) break;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) g[j];
                gSg += (double) g[i] * s;
            }
            double alpha = (gSg > 1e-30) ? (gg / gSg) : (1.0 / lam_max);
            if (it == 0) alpha = std::min(alpha, 1.0 / (0.85 * lam_max));

            for (int i = 0; i < 128; ++i) z[i] = d_scale * q_rot128_out[i] - (float) alpha * g[i];
            for (int p = 0; p < 64; ++p) {
                const int cp = ggml_aif35_v3_pair_to_colpair(p);
                zp[2 * p + 0] = z[2 * cp + 0];
                zp[2 * p + 1] = z[2 * cp + 1];
            }
            uint16_t st_r2[64], st_c[64];
            cpu_aif35_viterbi_window(ws, zp, d_scale, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, st_r2);
            const int r2 = (int) (st_r2[63 - AIF35_V3_ROLL] >> 7);
            cpu_aif35_viterbi_window(ws, zp, d_scale, 0, 64, r2, r2, st_c);
            for (int p = 0; p < 64; ++p) {
                const int cp = ggml_aif35_v3_pair_to_colpair(p);
                qc[2 * cp + 0] = ws.lev_q[ws.idx0[st_c[p]]];
                qc[2 * cp + 1] = ws.lev_q[ws.idx1[st_c[p]]];
            }
            for (int i = 0; i < 128; ++i) ec[i] = d_scale * qc[i] - y_rot128[i];
            const double cand_loss = quad_loss_128_f32(ec, S128);
            if (cand_loss < best_loss) {
                best_loss = cand_loss;
                memcpy(st_out, st_c, sizeof(st_c));
                memcpy(q_rot128_out, qc, sizeof(qc));
                memcpy(e, ec, sizeof(ec));
            } else if (it > 0) {
                break;
            }
        }
    }
}

static bool cpu_encode_rotated_ex(
        ggml_type type,
        const float * W_rot, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * U_rot_legacy,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        const float * P_row_bias = nullptr) {
    const size_t sb = ggml_ai4_slab_nbytes(type, K);
    const int64_t n_slabs = M / 16;
    if (sb == 0 || dst_nbytes != (size_t) n_slabs * sb) return false;
    memset(dst, 0, dst_nbytes);

    std::vector<float> Y(W_rot, W_rot + (size_t) M * (size_t) K);
    if (P_row_bias) {
        for (size_t i = 0; i < Y.size(); ++i) Y[i] += P_row_bias[i];
    }

    auto propagate_ldlq_matrix_range = [&](
            int64_t ch,
            const float * src_mat, int64_t src_ld, int64_t src_col0,
            const float * sub_mat, int64_t sub_ld, int64_t sub_col0,
            float * dst_mat, int64_t dst_ld, int64_t dst_K_offset,
            int64_t dst_col0_K, int64_t dst_col_end_K) {
        const int64_t col0 = ch * 128;
        const int64_t col_next = col0 + 128;
        const int64_t dst_start = std::max(col_next, dst_col0_K);
        const int64_t dst_lim = std::min(K, dst_col_end_K);
        if (dst_start >= dst_lim) return;

        if (plan && plan->is_diag_only) {
            if (plan->rb == 256 && (ch & 1) == 0 && col_next >= dst_start && col_next + 128 <= dst_lim) {
                const float * G01 = plan->G01_diag.data() + (size_t) (ch / 2) * 128u * 128u;
                const int64_t dst_rel = col_next - dst_K_offset;
                for (int64_t r = 0; r < M; ++r) {
                    const float * sr = src_mat + (size_t) r * (size_t) src_ld + (size_t) src_col0;
                    const float * br = sub_mat ? (sub_mat + (size_t) r * (size_t) sub_ld + (size_t) sub_col0) : nullptr;
                    float *       dr = dst_mat + (size_t) r * (size_t) dst_ld + (size_t) dst_rel;
                    for (int b = 0; b < 128; ++b) {
                        const float err = sr[b] - (br ? br[b] : 0.0f);
                        if (err == 0.0f) continue;
                        const float * gb = G01 + (size_t) b * 128u;
                        for (int c = 0; c < 128; ++c) dr[c] += err * gb[c];
                    }
                }
            }
            return;
        }

        const float * U = (plan && !plan->U_rot.empty()) ? plan->U_rot.data() : U_rot_legacy;
        if (!U) return;
        const int64_t rem = dst_lim - dst_start;
        const int64_t dst_rel = dst_start - dst_K_offset;
        for (int64_t r = 0; r < M; ++r) {
            const float * sr = src_mat + (size_t) r * (size_t) src_ld + (size_t) src_col0;
            const float * br = sub_mat ? (sub_mat + (size_t) r * (size_t) sub_ld + (size_t) sub_col0) : nullptr;
            float *       dr = dst_mat + (size_t) r * (size_t) dst_ld + (size_t) dst_rel;
            for (int b = 0; b < 128; ++b) {
                const float err = sr[b] - (br ? br[b] : 0.0f);
                if (err == 0.0f) continue;
                const float * ub = U + (size_t) (col0 + b) * (size_t) K + (size_t) dst_start;
                for (int64_t c = 0; c < rem; ++c) dr[c] += err * ub[c];
            }
        }
    };

    auto propagate_ldlq_128_range = [&](int64_t ch, const std::vector<float> & W_hat_blk, int64_t dst_col0, int64_t dst_col_end) {
        propagate_ldlq_matrix_range(
            ch, W_rot, K, ch * 128,
            W_hat_blk.data(), 128, 0,
            Y.data(), K, 0,
            dst_col0, dst_col_end);
    };

    auto propagate_ldlq_128 = [&](int64_t ch, const std::vector<float> & W_hat_blk) {
        propagate_ldlq_128_range(ch, W_hat_blk, ch * 128 + 128, K);
    };

    auto build_span_eff = [&](
            int64_t sp, int sc_n,
            const float * base_span,
            const float * src_full,
            std::vector<float> & eff_out) {
        const int span = sc_n * 128;
        const int64_t sp_col0 = sp * (int64_t) span;
        const int64_t sp_col_end = sp_col0 + (int64_t) span;
        eff_out.assign(base_span, base_span + (size_t) M * (size_t) span);
        if (!src_full || sc_n <= 1) return;
        for (int u = 0; u < sc_n - 1; ++u) {
            const int64_t ch = sp * (int64_t) sc_n + (int64_t) u;
            propagate_ldlq_matrix_range(
                ch, src_full, K, ch * 128,
                nullptr, 0, 0,
                eff_out.data(), span, sp_col0,
                (ch + 1) * 128, sp_col_end);
        }
    };

    // Exact AI65NL intra-128 pairwise LDLQ encoder (matches GPU k_v3_ai65nl_encode_chunk_ldlq bit-for-bit!)
    auto cpu_ai65nl_encode_row128_ldlq = [&](
            const float * y_in, const float * G_pair, const float * D_pair,
            uint32_t * w_lo, uint32_t * w_hi, int stride, float * wh_out) -> uint16_t {
        float y[128], y0[128];
        float sum2 = 0.0f, amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            y[i] = y0[i] = y_in[i];
            const float a = std::fabs(y[i]);
            sum2 += a * a;
            if (a > amax) amax = a;
        }
        if (!(sum2 > 0.0f)) {
            for (int wi = 0; wi < AI65NL_WORDS_PER_HALF; ++wi) {
                w_lo[wi * stride] = 0u;
                w_hi[wi * stride] = 0u;
            }
            for (int i = 0; i < 128; ++i) wh_out[i] = 0.0f;
            return 0u;
        }
        auto quant_pair_w = [&](float v0, float v1, float inv_d, float wt0, float wt1, int & q0_s, int & q1_s) -> uint32_t {
            const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u;
            const uint32_t s1 = (v1 < 0.0f) ? 1u : 0u;
            const float x0 = std::fabs(v0) * inv_d, x1 = std::fabs(v1) * inv_d;
            const int i0 = std::max(0, std::min(255, (int) (x0 * 2.0f)));
            const int i1 = std::max(0, std::min(255, (int) (x1 * 2.0f)));
            const int m0 = (int) ai65nl_nearest_lut256[i0];
            const int m1 = (int) ai65nl_nearest_lut256[i1];
            int q0 = (int) ai65nl_mag45[m0], q1 = (int) ai65nl_mag45[m1];
            uint32_t u11 = (uint32_t) (m1 * 45 + m0);
            if (x0 >= 124.0f || x1 >= 124.0f) {
                float best_e = wt0 * (x0 - (float) q0) * (x0 - (float) q0) + wt1 * (x1 - (float) q1) * (x1 - (float) q1);
                if (x0 >= 124.0f) {
                    int bj = 0; float bd = std::fabs(x1 - (float) ai65nl_bonus11[0]);
                    for (int j = 1; j < 11; ++j) { float d = std::fabs(x1 - (float) ai65nl_bonus11[j]); if (d < bd) { bd = d; bj = j; } }
                    const int c1 = (int) ai65nl_bonus11[bj];
                    const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - (float) c1) * (x1 - (float) c1);
                    if (e < best_e) { best_e = e; q0 = 127; q1 = c1; u11 = 2025u + (uint32_t) bj; }
                }
                if (x1 >= 124.0f) {
                    int bj = 0; float bd = std::fabs(x0 - (float) ai65nl_bonus11[0]);
                    for (int j = 1; j < 11; ++j) { float d = std::fabs(x0 - (float) ai65nl_bonus11[j]); if (d < bd) { bd = d; bj = j; } }
                    const int c0 = (int) ai65nl_bonus11[bj];
                    const float e = wt0 * (x0 - (float) c0) * (x0 - (float) c0) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
                    if (e < best_e) { best_e = e; q0 = c0; q1 = 127; u11 = 2036u + (uint32_t) bj; }
                }
                if (x0 >= 124.0f && x1 >= 124.0f) {
                    const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
                    if (e < best_e) { q0 = 127; q1 = 127; u11 = 2047u; }
                }
            }
            q0_s = s0 ? -q0 : q0;
            q1_s = s1 ? -q1 : q1;
            return (s1 << 12) | (s0 << 11) | u11;
        };

        // Weighted 21-step + +-4 FP16 scale search on D_pair
        const float rms = std::sqrt(sum2 * (1.0f / 128.0f));
        const float s_init = rms / 42.3610f, s_max = amax / 127.0f;
        const float lo = std::min(s_init * 0.72f, s_max * 0.85f);
        const float hi = std::max(s_init * 1.32f, s_max * 1.05f);
        uint16_t best_dh = 0u;
        float best_df = 0.0f;
        double best_err = 1e38;
        auto eval_scale = [&](uint16_t dh, double & num_out, double & den_out) -> double {
            const float d = ai4_fp16_to_fp32(dh);
            if (!(d > 0.0f)) { num_out = den_out = 0.0; return 1e38; }
            const float inv_d = 1.0f / d;
            double err = 0.0, num = 0.0, den = 0.0;
            for (int p = 0; p < 64; ++p) {
                const float wt0 = D_pair ? D_pair[2 * p + 0] : 1.0f;
                const float wt1 = D_pair ? D_pair[2 * p + 1] : 1.0f;
                int q0, q1;
                (void) quant_pair_w(y0[2 * p + 0], y0[2 * p + 1], inv_d, wt0, wt1, q0, q1);
                const double e0 = (double) y0[2 * p + 0] - (double) q0 * (double) d;
                const double e1 = (double) y0[2 * p + 1] - (double) q1 * (double) d;
                err += (double) wt0 * e0 * e0 + (double) wt1 * e1 * e1;
                num += (double) wt0 * (double) y0[2 * p + 0] * (double) q0 + (double) wt1 * (double) y0[2 * p + 1] * (double) q1;
                den += (double) wt0 * (double) q0 * (double) q0 + (double) wt1 * (double) q1 * (double) q1;
            }
            num_out = num; den_out = den;
            return err;
        };
        for (int step = 0; step < 21; ++step) {
            uint16_t dh = cpu_f32_to_f16(lo + (hi - lo) * ((float) step * (1.0f / 20.0f)));
            if ((dh & 0x7FFFu) >= 0x7C00u) dh = 0x7BFFu;
            for (int it = 0; it < 2; ++it) {
                double num = 0.0, den = 0.0;
                const double err = eval_scale(dh, num, den);
                if (err < best_err) { best_err = err; best_dh = dh; best_df = ai4_fp16_to_fp32(dh); }
                if (!(den > 0.0) || !(num > 0.0)) break;
                uint16_t dh2 = cpu_f32_to_f16((float) (num / den));
                if ((dh2 & 0x7FFFu) >= 0x7C00u) dh2 = 0x7BFFu;
                if (dh2 == dh) break;
                dh = dh2;
            }
        }
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) continue;
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) continue;
            double n0, d0;
            const double err = eval_scale((uint16_t) ci, n0, d0);
            if (err < best_err) { best_err = err; best_dh = (uint16_t) ci; best_df = ai4_fp16_to_fp32(best_dh); }
        }
        if (!(best_df > 0.0f)) {
            best_dh = cpu_f32_to_f16(amax / 127.0f);
            if ((best_dh & 0x7FFFu) >= 0x7C00u) best_dh = 0x7BFFu;
            best_df = ai4_fp16_to_fp32(best_dh);
        }

        // Exact 64-step forward pairwise LDLQ inside the 128-col chunk!
        uint32_t codes[64];
        const float inv_d = (best_df > 0.0f) ? (1.0f / best_df) : 0.0f;
        for (int p = 0; p < 64; ++p) {
            const int c0 = 2 * p, c1 = 2 * p + 1;
            const float wt0 = D_pair ? D_pair[c0] : 1.0f;
            const float wt1 = D_pair ? D_pair[c1] : 1.0f;
            int q0, q1;
            codes[p] = quant_pair_w(y[c0], y[c1], inv_d, wt0, wt1, q0, q1);
            const float wh0 = (float) q0 * best_df;
            const float wh1 = (float) q1 * best_df;
            wh_out[c0] = wh0;
            wh_out[c1] = wh1;
            if (G_pair && c1 + 1 < 128) {
                const float e0 = y0[c0] - wh0;
                const float e1 = y0[c1] - wh1;
                const float * g0 = G_pair + (size_t) c0 * 128u;
                const float * g1 = G_pair + (size_t) c1 * 128u;
                for (int c = c1 + 1; c < 128; ++c) {
                    y[c] += e0 * g0[c] + e1 * g1[c];
                }
            }
        }
        for (int h = 0; h < 2; ++h) {
            uint32_t * hw = (h == 0) ? w_lo : w_hi;
            for (int wi = 0; wi < AI65NL_WORDS_PER_HALF; ++wi) hw[wi * stride] = 0u;
            for (int p = 0; p < 32; ++p) {
                const uint32_t code = codes[h * 32 + p];
                const int bpos = p * 13, wi = bpos >> 5, sh = bpos & 31;
                hw[wi * stride] |= (code << sh);
                if (sh + 13 > 32) hw[(wi + 1) * stride] |= (code >> (32 - sh));
            }
        }
        return best_dh;
    };

    if (type == GGML_TYPE_AI65NL) {
        const int64_t nch = K / 128;
        std::vector<float> wh_blk((size_t) M * 128u);
        const bool use_intra_pair = (plan != nullptr) && plan->for_ai65nl && !plan->G_pair2.empty() && !plan->D_pair2.empty();
        for (int64_t ch = 0; ch < nch; ++ch) {
            const float * G_pair = use_intra_pair ? (plan->G_pair2.data() + (size_t) ch * 128u * 128u) : nullptr;
            const float * D_pair = use_intra_pair ? (plan->D_pair2.data() + (size_t) ch * 128u) : nullptr;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * unit = dst + (size_t) g * sb + (size_t) ch * AI65NL_UNIT_BYTES;
                uint16_t * dh = (uint16_t *) (unit + ai65nl_unit_d_off(ch));
                uint32_t * words = (uint32_t *) (unit + ai65nl_unit_words_off(ch));
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                    float * wh = wh_blk.data() + (size_t) row * 128u;
                    if (use_intra_pair) {
                        dh[r] = cpu_ai65nl_encode_row128_ldlq(
                            y128, G_pair, D_pair,
                            words + r, words + AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r, AI65NL_SLAB_ROWS, wh);
                    } else {
                        dh[r] = ai65nl_quantize_block128(
                            y128, words + r, words + AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r, AI65NL_SLAB_ROWS);
                        const float dr = ai4_fp16_to_fp32(dh[r]);
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
                            for (int p = 0; p < 32; ++p) {
                                const int bpos = p * 13, wi = bpos >> 5, sh = bpos & 31;
                                uint32_t code = hw[wi * AI65NL_SLAB_ROWS] >> sh;
                                if (sh + 13 > 32) code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
                                code &= 0x1FFFu;
                                int v0, v1;
                                ai65nl_decode_pair_i(code, &v0, &v1);
                                wh[h * 64 + 2 * p + 0] = (float) v0 * dr;
                                wh[h * 64 + 2 * p + 1] = (float) v1 * dr;
                            }
                        }
                    }
                }
            }
            propagate_ldlq_128(ch, wh_blk);
        }
        return true;
    }

    if (type == GGML_TYPE_AI8H) {
        const int64_t nch = K / 128;
        std::vector<float> wh_blk((size_t) M * 128u);
        const bool use_intra_scalar = (plan != nullptr) && plan->for_ai8h && !plan->G_scalar1.empty() && !plan->D_scalar1.empty() && opts.use_ldlq;

        auto cpu_ai8h_encode_row128_ldlq = [&](
                const float * y_in, const float * G_s1, const float * wt,
                uint32_t * ds_out, uint8_t * unit, int r, float * wh_out) {
            float y0[AI8H_SPAN];
            for (int c = 0; c < AI8H_SPAN; ++c) y0[c] = y_in[c];

            uint16_t dh1 = 0u;
            int m1[4] = { 16, 16, 16, 16 };
            ai8h_select_group128_scales_w(y0, wt, &dh1, m1, nullptr);
            if (dh1 == 0u) {
                *ds_out = ai8h_pack_ds(0u, m1);
                for (int k16 = 0; k16 < 8; ++k16) {
                    memset(unit + ai8h_q_offset(k16, r, 0), 0, 16);
                }
                memset(wh_out, 0, AI8H_SPAN * sizeof(float));
                return;
            }

            if (!G_s1) {
                const float df = ai4_fp16_to_fp32(dh1);
                int8_t q128[AI8H_SPAN];
                for (int c = 0; c < AI8H_SPAN; ++c) {
                    const float d_sub = df * ((float) m1[c >> 5] * 0.0625f);
                    const int8_t qv = (d_sub > 0.0f) ? ai8h_round_clamp_i8(y0[c] / d_sub) : 0;
                    q128[c] = qv;
                    wh_out[c] = d_sub * (float) qv;
                }
                *ds_out = ai8h_pack_ds(dh1, m1);
                for (int k16 = 0; k16 < 8; ++k16) memcpy(unit + ai8h_q_offset(k16, r, 0), q128 + k16 * 16, 16);
                return;
            }

            double y0G[AI8H_SPAN];
            for (int c = 0; c < AI8H_SPAN; ++c) {
                double s = 0.0;
                for (int i = 0; i <= c; ++i) s += (double) y0[i] * (double) G_s1[(size_t) i * AI8H_SPAN + (size_t) c];
                y0G[c] = s;
            }

            auto run_scalar_ldlq = [&](uint16_t dh_use, const int m_use[4], int8_t q_out[AI8H_SPAN],
                                       float & max_need_top_out, bool & clipped_out) {
                float y[AI8H_SPAN];
                for (int c = 0; c < AI8H_SPAN; ++c) y[c] = y0[c];
                const float df = ai4_fp16_to_fp32(dh_use);
                float max_need = 0.0f;
                bool clipped = false;
                for (int c = 0; c < AI8H_SPAN; ++c) {
                    const float sm = (float) m_use[c >> 5] * 0.0625f;
                    const float d_sub = df * sm;
                    const int8_t qv = (d_sub > 0.0f) ? ai8h_round_clamp_i8(y[c] / d_sub) : 0;
                    if (d_sub > 0.0f && std::fabs(y[c]) > 127.0f * d_sub) clipped = true;
                    const float need_top = (sm > 0.0f) ? (std::fabs(y[c]) / (127.0f * sm)) : 0.0f;
                    if (need_top > max_need) max_need = need_top;
                    q_out[c] = qv;
                    const float wh = d_sub * (float) qv;
                    if (c + 1 < AI8H_SPAN) {
                        const float err = y0[c] - wh;
                        const float * gc = G_s1 + (size_t) c * AI8H_SPAN;
                        for (int k = c + 1; k < AI8H_SPAN; ++k) y[k] += err * gc[k];
                    }
                }
                max_need_top_out = max_need;
                clipped_out = clipped;
            };

            auto eval_schur_refit = [&](uint16_t dh_in, const int m_use[4], const int8_t q_in[AI8H_SPAN],
                                        uint16_t & dh_out, double & loss_out) {
                double fG[AI8H_SPAN];
                for (int c = 0; c < AI8H_SPAN; ++c) {
                    double s = 0.0;
                    for (int i = 0; i <= c; ++i) {
                        const double fi = ((double) m_use[i >> 5] * 0.0625) * (double) q_in[i];
                        s += fi * (double) G_s1[(size_t) i * AI8H_SPAN + (size_t) c];
                    }
                    fG[c] = s;
                }
                double num = 0.0, den = 0.0;
                for (int c = 0; c < AI8H_SPAN; ++c) {
                    const double w = wt ? (double) wt[c] : 1.0;
                    num += w * y0G[c] * fG[c];
                    den += w * fG[c] * fG[c];
                }
                uint16_t dh_opt = (den > 1e-30)
                    ? ((num > 0.0) ? cpu_f32_to_f16((float) (num / den)) : 0u)
                    : dh_in;
                if ((dh_opt & 0x7FFFu) >= 0x7C00u) dh_opt = 0x7BFFu;
                dh_out = dh_in;
                loss_out = 1e300;
                auto try_dh = [&](uint16_t cand) {
                    if ((cand & 0x7FFFu) >= 0x7C00u) return;
                    const double d = (double) ai4_fp16_to_fp32(cand);
                    if (!(d >= 0.0) || !std::isfinite(d)) return;
                    double l = 0.0;
                    for (int c = 0; c < AI8H_SPAN; ++c) {
                        const double w = wt ? (double) wt[c] : 1.0;
                        const double rdiff = y0G[c] - d * fG[c];
                        l += w * rdiff * rdiff;
                    }
                    if (l < loss_out) { loss_out = l; dh_out = cand; }
                };
                try_dh(dh_in);
                try_dh(0u);
                try_dh(1u);
                try_dh(2u);
                for (int delta = -1; delta <= 1; ++delta) {
                    const int ci = (int) dh_opt + delta;
                    if (ci >= 0 && ci <= 0x7BFF) try_dh((uint16_t) ci);
                }
            };

            int8_t win_q[AI8H_SPAN], cand_q[AI8H_SPAN];
            float need_top1 = 0.0f;
            bool clipped1 = false;
            run_scalar_ldlq(dh1, m1, win_q, need_top1, clipped1);
            uint16_t win_dh = dh1;
            double win_loss = 1e300;
            eval_schur_refit(dh1, m1, win_q, win_dh, win_loss);

            const uint16_t dh_refit1 = win_dh;
            if (dh_refit1 != dh1 && dh_refit1 != 0u) {
                float dummy_need = 0.0f; bool dummy_clip = false;
                run_scalar_ldlq(dh_refit1, m1, cand_q, dummy_need, dummy_clip);
                uint16_t dh2 = dh_refit1;
                double loss2 = 1e300;
                eval_schur_refit(dh_refit1, m1, cand_q, dh2, loss2);
                if (loss2 < win_loss) {
                    win_loss = loss2;
                    win_dh = dh2;
                    memcpy(win_q, cand_q, sizeof(cand_q));
                }
            }
            if (clipped1 && need_top1 > 0.0f) {
                uint16_t dh_nc = cpu_f32_to_f16(need_top1 * 1.002f);
                if ((dh_nc & 0x7FFFu) >= 0x7C00u) dh_nc = 0x7BFFu;
                if (dh_nc > 0u && dh_nc != dh1 && dh_nc != dh_refit1) {
                    float dummy_need = 0.0f; bool dummy_clip = false;
                    run_scalar_ldlq(dh_nc, m1, cand_q, dummy_need, dummy_clip);
                    uint16_t dh3 = dh_nc;
                    double loss3 = 1e300;
                    eval_schur_refit(dh_nc, m1, cand_q, dh3, loss3);
                    if (loss3 < win_loss) {
                        win_loss = loss3;
                        win_dh = dh3;
                        memcpy(win_q, cand_q, sizeof(cand_q));
                    }
                }
            }

            const float win_df = ai4_fp16_to_fp32(win_dh);
            for (int c = 0; c < AI8H_SPAN; ++c) {
                wh_out[c] = (win_df * ((float) m1[c >> 5] * 0.0625f)) * (float) win_q[c];
            }
            *ds_out = ai8h_pack_ds(win_dh, m1);
            for (int k16 = 0; k16 < 8; ++k16) {
                memcpy(unit + ai8h_q_offset(k16, r, 0), win_q + k16 * 16, 16);
            }
        };

        for (int64_t ch = 0; ch < nch; ++ch) {
            const float * G_s1 = use_intra_scalar ? (plan->G_scalar1.data() + (size_t) ch * 128u * 128u) : nullptr;
            const float * D_s1 = use_intra_scalar ? (plan->D_scalar1.data() + (size_t) ch * 128u) : nullptr;
            float wt_norm[AI8H_SPAN];
            const float * wt_ptr = nullptr;
            if (D_s1) {
                double d_sum = 0.0;
                for (int c = 0; c < AI8H_SPAN; ++c) {
                    const float dv = std::isfinite(D_s1[c]) ? std::max(0.0f, D_s1[c]) : 1.0f;
                    wt_norm[c] = dv;
                    d_sum += (double) dv;
                }
                if (d_sum > 0.0) {
                    const float sc = (float) (128.0 / d_sum);
                    for (int c = 0; c < AI8H_SPAN; ++c) wt_norm[c] *= sc;
                    wt_ptr = wt_norm;
                }
            }
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * unit = dst + (size_t) g * sb + (size_t) ch * AI8H_UNIT_BYTES;
                uint32_t * ds = reinterpret_cast<uint32_t *>(unit);
                for (int r = 0; r < AI8H_SLAB_ROWS; ++r) {
                    const int64_t row = g * 16 + r;
                    const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                    float * wh = wh_blk.data() + (size_t) row * 128u;
                    cpu_ai8h_encode_row128_ldlq(y128, G_s1, wt_ptr, &ds[r], unit, r, wh);
                }
            }
            propagate_ldlq_128(ch, wh_blk);
        }
        return true;
    }

    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        const int sc_n = span / 128; // 2 for AIF25_V3, 1 for AIF25_V3_128
        const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
        const int64_t n_span = K / span;
        const float * row_w_aif25 = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;

        cpu_aif25_ws ws;
        std::vector<float>    q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float>    wh_blk((size_t) M * 128u, 0.0f);

        const bool has_hess = (plan != nullptr) || (U_rot_legacy != nullptr);
        const int n_passes = std::max(1, std::min(2, opts.refine_passes));

        std::vector<float> Y_span_in((size_t) M * (size_t) span);
        std::vector<float> Y_eff_span((size_t) M * (size_t) span);
        std::vector<float> Q_eff_span((size_t) M * (size_t) span);
        std::vector<float> d_row((size_t) M, 0.0f);
        std::vector<uint16_t> d_du_row((size_t) M, 0u);
        std::vector<double> best_j_row((size_t) M, 1e300);
        std::vector<uint16_t> best_du_row((size_t) M, 0u);
        std::vector<float> best_q_span;
        std::vector<uint8_t> best_w40_span;
        if (n_passes > 1) {
            best_q_span.assign((size_t) M * (size_t) span, 0.0f);
            best_w40_span.assign((size_t) M * (size_t) sc_n * 40u, 0u);
        }

        for (int64_t sp = 0; sp < n_span; ++sp) {
            const int64_t sp_col0 = sp * (int64_t) span;
            const int64_t sp_col_end = sp_col0 + (int64_t) span;
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_in.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                       (size_t) span * sizeof(float));
                const float * ys = Y_span_in.data() + (size_t) r * (size_t) span;
                double e2 = 0.0;
                for (int i = 0; i < span; ++i) e2 += (double) ys[i] * (double) ys[i];
                const float rrms = (float) std::sqrt(e2 / (double) span);
                uint16_t du_init = (rrms > 1e-18f && std::isfinite(rrms))
                    ? cpu_f32_to_f16((rrms * 1.05f) / CPU_IH3_RMS_Q) : 0u;
                if ((du_init & 0x7FFFu) >= 0x7C00u) du_init = 0x7BFFu;
                d_du_row[(size_t) r] = du_init;
                d_row[(size_t) r] = ai4_fp16_to_fp32(du_init);
                best_j_row[(size_t) r] = 1e300;
                best_du_row[(size_t) r] = du_init;
            }
            build_span_eff(sp, sc_n, Y_span_in.data(), has_hess ? W_rot : nullptr, Y_eff_span);

            for (int pass = 0; pass < n_passes; ++pass) {
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                           Y_span_in.data() + (size_t) r * (size_t) span,
                           (size_t) span * sizeof(float));
                }

                for (int c_in = 0; c_in < sc_n; ++c_in) {
                    const int64_t ch = sp * sc_n + c_in;
                    for (int64_t g = 0; g < n_slabs; ++g) {
                        uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                        for (int r = 0; r < 16; ++r) {
                            const int64_t row = g * 16 + r;
                            const float dc = d_row[(size_t) row];
                            float * q_dst = q_all.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            float * wh = wh_blk.data() + (size_t) row * 128u;
                            if (dc <= 0.0f) {
                                memset(q_dst, 0, 128 * sizeof(float));
                                memset(wh, 0, 128 * sizeof(float));
                                memset(blk + 32u + (size_t) c_in * 640u + (size_t) r * 40u, 0, 40u);
                                continue;
                            }
                            const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            uint16_t st64[64];
                            cpu_aif25_encode_chunk128(ws, y128, dc, plan, ch, opts, st64, q_dst);
                            cpu_aif25_pack_10w(st64, blk + 32u + (size_t) c_in * 640u + (size_t) r * 40u);
                            for (int i = 0; i < 128; ++i) wh[i] = dc * q_dst[i];
                        }
                    }

                    // Propagate intra-span error strictly WITHIN the current span during passes!
                    if (has_hess && c_in < sc_n - 1) {
                        propagate_ldlq_128_range(ch, wh_blk, (ch + 1) * 128, sp_col_end);
                    }
                }

                // Exact conditional Schur-weighted span scale refit on Q_eff = Q(I+N), Y_eff = Y_in + WN
                std::vector<float> Q_span_base((size_t) M * (size_t) span);
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Q_span_base.data() + (size_t) r * (size_t) span,
                           q_all.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                           (size_t) span * sizeof(float));
                }
                build_span_eff(sp, sc_n, Q_span_base.data(), has_hess ? q_all.data() : nullptr, Q_eff_span);
                const float * S_span = (plan && opts.hess_scale && !plan->S_ch.empty())
                    ? (plan->S_ch.data() + (size_t) (sp * sc_n) * 128u * 128u) : nullptr;

                for (int64_t r = 0; r < M; ++r) {
                    const bool dead_rw = (row_w_aif25 != nullptr && row_w_aif25[(size_t) r] >= 0.0f && row_w_aif25[(size_t) r] <= opts.dead_row_eps);
                    if (d_row[(size_t) r] <= 0.0f || (pass > 0 && dead_rw)) {
                        if (d_row[(size_t) r] <= 0.0f) {
                            d_all[(size_t) r * (size_t) n_span + (size_t) sp] = 0u;
                            d_du_row[(size_t) r] = 0u;
                            best_du_row[(size_t) r] = 0u;
                        }
                        continue;
                    }
                    double cur_j = 0.0;
                    const uint16_t cand_du = ai4_v3_conditional_refit_fp16_row(
                        Q_eff_span.data() + (size_t) r * (size_t) span,
                        Y_eff_span.data() + (size_t) r * (size_t) span,
                        S_span, sc_n, d_du_row[(size_t) r], &cur_j);

                    if (n_passes == 1 || cur_j < best_j_row[(size_t) r]) {
                        best_j_row[(size_t) r] = cur_j;
                        best_du_row[(size_t) r] = cand_du;
                        if (n_passes > 1) {
                            memcpy(best_q_span.data() + (size_t) r * (size_t) span,
                                   q_all.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                                   (size_t) span * sizeof(float));
                            const int64_t g = r >> 4;
                            const int rr = (int) (r & 15);
                            const uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                            for (int u = 0; u < sc_n; ++u) {
                                memcpy(best_w40_span.data() + ((size_t) r * (size_t) sc_n + (size_t) u) * 40u,
                                       blk + 32u + (size_t) u * 640u + (size_t) rr * 40u, 40u);
                            }
                        }
                    }
                    d_du_row[(size_t) r] = cand_du;
                    d_row[(size_t) r] = ai4_fp16_to_fp32(cand_du);
                    d_all[(size_t) r * (size_t) n_span + (size_t) sp] = cand_du;
                }
            }

            // Finalize winning pass per row, serialize scale + packed bits, and replay ALL chunks to [sp_col_end .. K)!
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    const uint16_t win_du = best_du_row[(size_t) row];
                    d_all[(size_t) row * (size_t) n_span + (size_t) sp] = win_du;
                    d_row[(size_t) row] = ai4_fp16_to_fp32(win_du);
                    dh[r] = win_du;
                    if (n_passes > 1) {
                        memcpy(q_all.data() + (size_t) row * (size_t) K + (size_t) sp_col0,
                               best_q_span.data() + (size_t) row * (size_t) span,
                               (size_t) span * sizeof(float));
                        for (int u = 0; u < sc_n; ++u) {
                            memcpy(blk + 32u + (size_t) u * 640u + (size_t) r * 40u,
                                   best_w40_span.data() + ((size_t) row * (size_t) sc_n + (size_t) u) * 40u, 40u);
                        }
                    }
                }
            }
            if (has_hess && sp_col_end < K) {
                for (int u = 0; u < sc_n; ++u) {
                    const int64_t ch_u = sp * sc_n + u;
                    for (int64_t row = 0; row < M; ++row) {
                        const float df = d_row[(size_t) row];
                        const float * qu = q_all.data() + (size_t) row * (size_t) K + (size_t) ch_u * 128u;
                        float * wh = wh_blk.data() + (size_t) row * 128u;
                        for (int i = 0; i < 128; ++i) wh[i] = df * qu[i];
                    }
                    propagate_ldlq_128_range(ch_u, wh_blk, sp_col_end, K);
                }
            }
        }
        return true;
    }

    if (ggml_is_aif35_v3(type)) {
        const int span = ggml_aif35_v3_span(type);
        const int sc_n = span / 128; // 2 for AIF35_V3, 1 for AIF35_V3_128
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        const int64_t n_span = K / span;
        const float * row_w_aif35 = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;

        cpu_aif35_ws ws;
        std::vector<float>    q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float>    wh_blk((size_t) M * 128u, 0.0f);

        const bool has_hess = (plan != nullptr) || (U_rot_legacy != nullptr);
        const int n_passes = std::max(1, std::min(2, opts.refine_passes));

        std::vector<float> Y_span_in((size_t) M * (size_t) span);
        std::vector<float> Y_eff_span((size_t) M * (size_t) span);
        std::vector<float> Q_eff_span((size_t) M * (size_t) span);
        std::vector<float> d_row((size_t) M, 0.0f);
        std::vector<uint16_t> d_du_row((size_t) M, 0u);
        std::vector<double> best_j_row((size_t) M, 1e300);
        std::vector<uint16_t> best_du_row((size_t) M, 0u);
        std::vector<float> best_q_span;
        std::vector<uint8_t> best_w56_span;
        if (n_passes > 1) {
            best_q_span.assign((size_t) M * (size_t) span, 0.0f);
            best_w56_span.assign((size_t) M * (size_t) sc_n * 56u, 0u);
        }

        for (int64_t sp = 0; sp < n_span; ++sp) {
            const int64_t sp_col0 = sp * (int64_t) span;
            const int64_t sp_col_end = sp_col0 + (int64_t) span;
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_in.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                       (size_t) span * sizeof(float));
                const float * ys = Y_span_in.data() + (size_t) r * (size_t) span;
                double e2 = 0.0;
                for (int i = 0; i < span; ++i) e2 += (double) ys[i] * (double) ys[i];
                const float rrms = (float) std::sqrt(e2 / (double) span);
                uint16_t du_init = (rrms > 1e-18f && std::isfinite(rrms))
                    ? cpu_f32_to_f16((rrms * 1.05f) / CPU_IH4_RMS_Q) : 0u;
                if ((du_init & 0x7FFFu) >= 0x7C00u) du_init = 0x7BFFu;
                d_du_row[(size_t) r] = du_init;
                d_row[(size_t) r] = ai4_fp16_to_fp32(du_init);
                best_j_row[(size_t) r] = 1e300;
                best_du_row[(size_t) r] = du_init;
            }
            build_span_eff(sp, sc_n, Y_span_in.data(), has_hess ? W_rot : nullptr, Y_eff_span);

            for (int pass = 0; pass < n_passes; ++pass) {
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                           Y_span_in.data() + (size_t) r * (size_t) span,
                           (size_t) span * sizeof(float));
                }

                for (int c_in = 0; c_in < sc_n; ++c_in) {
                    const int64_t ch = sp * sc_n + c_in;
                    for (int64_t g = 0; g < n_slabs; ++g) {
                        uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                        for (int r = 0; r < 16; ++r) {
                            const int64_t row = g * 16 + r;
                            const float dc = d_row[(size_t) row];
                            float * q_dst = q_all.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            float * wh = wh_blk.data() + (size_t) row * 128u;
                            if (dc <= 0.0f) {
                                memset(q_dst, 0, 128 * sizeof(float));
                                memset(wh, 0, 128 * sizeof(float));
                                memset(blk + 32u + (size_t) c_in * 896u + (size_t) r * 56u, 0, 56u);
                                continue;
                            }
                            const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            uint16_t st64[64];
                            cpu_aif35_encode_chunk128(ws, y128, dc, plan, ch, opts, st64, q_dst);
                            cpu_aif35_pack_14w(st64, blk + 32u + (size_t) c_in * 896u + (size_t) r * 56u);
                            for (int i = 0; i < 128; ++i) wh[i] = dc * q_dst[i];
                        }
                    }

                    if (has_hess && c_in < sc_n - 1) {
                        propagate_ldlq_128_range(ch, wh_blk, (ch + 1) * 128, sp_col_end);
                    }
                }

                std::vector<float> Q_span_base((size_t) M * (size_t) span);
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Q_span_base.data() + (size_t) r * (size_t) span,
                           q_all.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                           (size_t) span * sizeof(float));
                }
                build_span_eff(sp, sc_n, Q_span_base.data(), has_hess ? q_all.data() : nullptr, Q_eff_span);
                const float * S_span = (plan && opts.hess_scale && !plan->S_ch.empty())
                    ? (plan->S_ch.data() + (size_t) (sp * sc_n) * 128u * 128u) : nullptr;

                for (int64_t r = 0; r < M; ++r) {
                    const bool dead_rw = (row_w_aif35 != nullptr && row_w_aif35[(size_t) r] >= 0.0f && row_w_aif35[(size_t) r] <= opts.dead_row_eps);
                    if (d_row[(size_t) r] <= 0.0f || (pass > 0 && dead_rw)) {
                        if (d_row[(size_t) r] <= 0.0f) {
                            d_all[(size_t) r * (size_t) n_span + (size_t) sp] = 0u;
                            d_du_row[(size_t) r] = 0u;
                            best_du_row[(size_t) r] = 0u;
                        }
                        continue;
                    }
                    double cur_j = 0.0;
                    const uint16_t cand_du = ai4_v3_conditional_refit_fp16_row(
                        Q_eff_span.data() + (size_t) r * (size_t) span,
                        Y_eff_span.data() + (size_t) r * (size_t) span,
                        S_span, sc_n, d_du_row[(size_t) r], &cur_j);

                    if (n_passes == 1 || cur_j < best_j_row[(size_t) r]) {
                        best_j_row[(size_t) r] = cur_j;
                        best_du_row[(size_t) r] = cand_du;
                        if (n_passes > 1) {
                            memcpy(best_q_span.data() + (size_t) r * (size_t) span,
                                   q_all.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                                   (size_t) span * sizeof(float));
                            const int64_t g = r >> 4;
                            const int rr = (int) (r & 15);
                            const uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                            for (int u = 0; u < sc_n; ++u) {
                                memcpy(best_w56_span.data() + ((size_t) r * (size_t) sc_n + (size_t) u) * 56u,
                                       blk + 32u + (size_t) u * 896u + (size_t) rr * 56u, 56u);
                            }
                        }
                    }
                    d_du_row[(size_t) r] = cand_du;
                    d_row[(size_t) r] = ai4_fp16_to_fp32(cand_du);
                    d_all[(size_t) r * (size_t) n_span + (size_t) sp] = cand_du;
                }
            }

            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    const uint16_t win_du = best_du_row[(size_t) row];
                    d_all[(size_t) row * (size_t) n_span + (size_t) sp] = win_du;
                    d_row[(size_t) row] = ai4_fp16_to_fp32(win_du);
                    dh[r] = win_du;
                    if (n_passes > 1) {
                        memcpy(q_all.data() + (size_t) row * (size_t) K + (size_t) sp_col0,
                               best_q_span.data() + (size_t) row * (size_t) span,
                               (size_t) span * sizeof(float));
                        for (int u = 0; u < sc_n; ++u) {
                            memcpy(blk + 32u + (size_t) u * 896u + (size_t) r * 56u,
                                   best_w56_span.data() + ((size_t) row * (size_t) sc_n + (size_t) u) * 56u, 56u);
                        }
                    }
                }
            }
            if (has_hess && sp_col_end < K) {
                for (int u = 0; u < sc_n; ++u) {
                    const int64_t ch_u = sp * sc_n + u;
                    for (int64_t row = 0; row < M; ++row) {
                        const float df = d_row[(size_t) row];
                        const float * qu = q_all.data() + (size_t) row * (size_t) K + (size_t) ch_u * 128u;
                        float * wh = wh_blk.data() + (size_t) row * 128u;
                        for (int i = 0; i < 128; ++i) wh[i] = df * qu[i];
                    }
                    propagate_ldlq_128_range(ch_u, wh_blk, sp_col_end, K);
                }
            }
        }
        return true;
    }

    if (ai4_v3_is_aitk_type(type)) {
        const int kbits = ai4_v3_aitk_k(type);
        const int units = ai4_v3_aitk_units(type);
        const uint32_t C_mul = ai4_v3_aitk_mul(type);
        const int span = units * 128;
        if (kbits == 0 || units == 0 || (K % span) != 0) return false;

        const int64_t n_span = K / span;
        const size_t blk_b = (size_t) AI4V2_BLOCK_BYTES_N(kbits, units);
        const int tw = AIK_TILE_WORDS(kbits);
        const int G = 1 << (16 - kbits);
        const int n_trans = 1 << kbits;
        const uint32_t sym_mask = (uint32_t) (n_trans - 1);
        const float rms_1mad = 37.018f;

        // Precompute aik_level_u8[65536] (in 0..255, value = lv - 128) for fast CPU encode!
        std::vector<uint8_t> lv_u8(65536u);
        for (uint32_t s = 0; s < 65536u; ++s) {
            lv_u8[s] = (uint8_t) (aik_level_c(s, C_mul) + 128);
        }

        struct AitkTileScratch {
            std::vector<float> cur, nxt, adj_prev;
            std::vector<uint64_t> qp_cur, qp_nxt;
            std::vector<uint8_t> arg;
            void init(int G_sz) {
                cur.resize((size_t) G_sz);
                nxt.resize((size_t) G_sz);
                adj_prev.resize((size_t) G_sz);
                qp_cur.assign((size_t) G_sz, 0u);
                qp_nxt.assign((size_t) G_sz, 0u);
                arg.resize(128u * (size_t) G_sz);
            }
        };
        const int hw_t = std::max(1, (int) std::thread::hardware_concurrency());
        const int enc_threads = (opts.n_threads > 0) ? std::min(opts.n_threads, hw_t) : std::min(8, hw_t);
        std::vector<AitkTileScratch> tile_scr((size_t) std::max(1, enc_threads));
        for (auto & ts : tile_scr) ts.init(G);

        const float * row_w = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;

        // Exact ROLL=64 2-pass circular pinned Viterbi for one 16x8 tile (with optional Per-Survivor Processing!)
        auto encode_tile128 = [&](AitkTileScratch & ws,
                                  const float tgt128[128], const float d16[16],
                                  const float * u_tile8, const float * wd_tile8, const float * rw16,
                                  float q128_out[128], uint32_t wd_out[20]) {
            const float INF = 1e30f;
            bool do_psp = false;
            if (u_tile8) {
                for (int k = 0; k < 8 && !do_psp; ++k) {
                    for (int c = k + 1; c < 8; ++c) {
                        if (std::fabs(u_tile8[k * 8 + c]) > 0.05f) { do_psp = true; break; }
                    }
                }
            }
            auto & cur = ws.cur;
            auto & nxt = ws.nxt;
            auto & adj_prev = ws.adj_prev;
            auto & qp_cur = ws.qp_cur;
            auto & qp_nxt = ws.qp_nxt;
            auto & arg = ws.arg;
            float lv_val_row[16][256];
            for (int rr = 0; rr < 16; ++rr) {
                const float dr = d16[rr];
                for (int lv = 0; lv < 256; ++lv) lv_val_row[rr][lv] = dr * (float) (lv - 128);
            }
            auto run_step = [&](int n, uint8_t * arg_row) {
                const int r = n >> 3;
                const int c = n & 7;
                const float tv = tgt128[n];
                const float wc = (wd_tile8 ? wd_tile8[c] : 1.0f) * (rw16 ? rw16[r] : 1.0f);
                const float * lv_val = lv_val_row[r];
                if (!do_psp || c == 0) {
                    float em[256];
                    for (int lv = 0; lv < 256; ++lv) {
                        const float diff = lv_val[lv] - tv;
                        em[lv] = wc * (diff * diff);
                    }
                    for (int gn = 0; gn < G; ++gn) {
                        float best = INF;
                        uint8_t b_hi = 0;
                        uint8_t b_lv = 0;
                        for (int hi = 0; hi < n_trans; ++hi) {
                            const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) gn;
                            const uint8_t lv = lv_u8[s];
                            const float cost = cur[s >> kbits] + em[lv];
                            if (cost < best) { best = cost; b_hi = (uint8_t) hi; b_lv = lv; }
                        }
                        nxt[(size_t) gn] = best;
                        if (arg_row) arg_row[(size_t) gn] = b_hi;
                        if (do_psp) qp_nxt[(size_t) gn] = (uint64_t) b_lv;
                    }
                } else {
                    const int row_base = r * 8;
                    float lv_diff[7][256];
                    float uc[7];
                    for (int k = 0; k < c; ++k) {
                        const float tk = tgt128[row_base + k];
                        uc[k] = u_tile8[k * 8 + c];
                        for (int lv = 0; lv < 256; ++lv) {
                            lv_diff[k][lv] = tk - lv_val[lv];
                        }
                    }
                    const uint64_t * qp_p = qp_cur.data();
                    float * adj_p = adj_prev.data();
                    switch (c) {
                        case 1:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                adj_p[p] = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                            }
                            break;
                        case 2:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                float acc = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                                adj_p[p] = std::fma(lv_diff[1][(qp >> 8) & 0xFFu], uc[1], acc);
                            }
                            break;
                        case 3:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                float acc = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                                acc = std::fma(lv_diff[1][(qp >> 8) & 0xFFu], uc[1], acc);
                                adj_p[p] = std::fma(lv_diff[2][(qp >> 16) & 0xFFu], uc[2], acc);
                            }
                            break;
                        case 4:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                float acc = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                                acc = std::fma(lv_diff[1][(qp >> 8) & 0xFFu], uc[1], acc);
                                acc = std::fma(lv_diff[2][(qp >> 16) & 0xFFu], uc[2], acc);
                                adj_p[p] = std::fma(lv_diff[3][(qp >> 24) & 0xFFu], uc[3], acc);
                            }
                            break;
                        case 5:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                float acc = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                                acc = std::fma(lv_diff[1][(qp >> 8) & 0xFFu], uc[1], acc);
                                acc = std::fma(lv_diff[2][(qp >> 16) & 0xFFu], uc[2], acc);
                                acc = std::fma(lv_diff[3][(qp >> 24) & 0xFFu], uc[3], acc);
                                adj_p[p] = std::fma(lv_diff[4][(qp >> 32) & 0xFFu], uc[4], acc);
                            }
                            break;
                        case 6:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                float acc = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                                acc = std::fma(lv_diff[1][(qp >> 8) & 0xFFu], uc[1], acc);
                                acc = std::fma(lv_diff[2][(qp >> 16) & 0xFFu], uc[2], acc);
                                acc = std::fma(lv_diff[3][(qp >> 24) & 0xFFu], uc[3], acc);
                                acc = std::fma(lv_diff[4][(qp >> 32) & 0xFFu], uc[4], acc);
                                adj_p[p] = std::fma(lv_diff[5][(qp >> 40) & 0xFFu], uc[5], acc);
                            }
                            break;
                        default:
                            for (int p = 0; p < G; ++p) {
                                const uint64_t qp = qp_p[p];
                                float acc = std::fma(lv_diff[0][qp & 0xFFu], uc[0], tv);
                                acc = std::fma(lv_diff[1][(qp >> 8) & 0xFFu], uc[1], acc);
                                acc = std::fma(lv_diff[2][(qp >> 16) & 0xFFu], uc[2], acc);
                                acc = std::fma(lv_diff[3][(qp >> 24) & 0xFFu], uc[3], acc);
                                acc = std::fma(lv_diff[4][(qp >> 32) & 0xFFu], uc[4], acc);
                                acc = std::fma(lv_diff[5][(qp >> 40) & 0xFFu], uc[5], acc);
                                adj_p[p] = std::fma(lv_diff[6][(qp >> 48) & 0xFFu], uc[6], acc);
                            }
                            break;
                    }
                    const float * cur_p = cur.data();
                    float * nxt_p = nxt.data();
                    if (c < 7) {
                        const int sh = 8 * c;
                        uint64_t * qpn_p = qp_nxt.data();
                        for (int gn = 0; gn < G; ++gn) {
                            float best = INF;
                            uint8_t b_hi = 0;
                            uint32_t b_pg = (uint32_t) gn >> kbits;
                            uint8_t b_lv = 0;
                            for (int hi = 0; hi < n_trans; ++hi) {
                                const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) gn;
                                const uint32_t pg = s >> kbits;
                                const uint8_t lv = lv_u8[s];
                                const float diff = lv_val[lv] - adj_p[pg];
                                const float cost = cur_p[pg] + wc * (diff * diff);
                                if (cost < best) { best = cost; b_hi = (uint8_t) hi; b_pg = pg; b_lv = lv; }
                            }
                            nxt_p[gn] = best;
                            if (arg_row) arg_row[(size_t) gn] = b_hi;
                            qpn_p[gn] = qp_p[b_pg] | ((uint64_t) b_lv << sh);
                        }
                    } else {
                        for (int gn = 0; gn < G; ++gn) {
                            float best = INF;
                            uint8_t b_hi = 0;
                            for (int hi = 0; hi < n_trans; ++hi) {
                                const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) gn;
                                const uint32_t pg = s >> kbits;
                                const uint8_t lv = lv_u8[s];
                                const float diff = lv_val[lv] - adj_p[pg];
                                const float cost = cur_p[pg] + wc * (diff * diff);
                                if (cost < best) { best = cost; b_hi = (uint8_t) hi; }
                            }
                            nxt_p[gn] = best;
                            if (arg_row) arg_row[(size_t) gn] = b_hi;
                        }
                    }
                }
                cur.swap(nxt);
                if (do_psp && c < 7) qp_cur.swap(qp_nxt);
                // Deterministic rebase every 16 steps (identical on CPU & GPU!)
                if ((n & 15) == 15) {
                    const float ref = cur[0];
                    if (ref < 1e20f && ref > -1e20f) {
                        for (int gn = 0; gn < G; ++gn) cur[(size_t) gn] -= ref;
                    }
                }
            };

            // Pass 1: 192 steps (128 + ROLL=64 lookahead), store arg for t in [128..191] -> backtrack to exact bnd_g at n=0
            std::fill(cur.begin(), cur.end(), 0.0f);
            for (int t = 0; t < 192; ++t) {
                uint8_t * arow = (t >= 128) ? (arg.data() + (size_t) (t - 128) * (size_t) G) : nullptr;
                run_step(t & 127, arow);
            }
            int g_best = 0;
            float best_v = cur[0];
            for (int gn = 1; gn < G; ++gn) {
                if (cur[(size_t) gn] < best_v) { best_v = cur[(size_t) gn]; g_best = gn; }
            }
            int g_cur = g_best;
            for (int t = 63; t >= 0; --t) {
                const uint8_t hi = arg[(size_t) t * (size_t) G + (size_t) g_cur];
                const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) g_cur;
                g_cur = (int) (s >> kbits);
            }
            const int bnd_g = g_cur;

            // Pass 2: 128 steps pinned at st_in = bnd_g and st_out = bnd_g (100% exact circular wrap!)
            std::fill(cur.begin(), cur.end(), INF);
            cur[(size_t) bnd_g] = 0.0f;
            for (int t = 0; t < 128; ++t) {
                run_step(t, arg.data() + (size_t) t * (size_t) G);
            }
            uint8_t sym[128];
            g_cur = bnd_g;
            for (int t = 127; t >= 0; --t) {
                const uint8_t hi = arg[(size_t) t * (size_t) G + (size_t) g_cur];
                const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) g_cur;
                sym[t] = (uint8_t) (s & sym_mask);
                q128_out[t] = (float) ((int) lv_u8[s] - 128);
                g_cur = (int) (s >> kbits);
            }
            // Pack MSB-first into wd_out[0..tw-1] matching aik_get_state() bit-for-bit!
            memset(wd_out, 0, (size_t) tw * sizeof(uint32_t));
            for (int n = 0; n < 128; ++n) {
                const uint32_t sy = (uint32_t) sym[n];
                for (int b = 0; b < kbits; ++b) {
                    if ((sy >> (kbits - 1 - b)) & 1u) {
                        const int pos = n * kbits + b;
                        wd_out[pos >> 5] |= (1u << (31 - (pos & 31)));
                    }
                }
            }
        };

        auto encode_chunk_slabs = [&](const float * src_mat, int64_t src_stride, int64_t src_col0,
                                      const std::vector<float> & d_row,
                                      const float * G_sub8_ch,
                                      const float * U_tile8_ch,
                                      const float * D_tile8_ch,
                                      std::vector<float> & q_out, std::vector<uint32_t> & wd_out) {
            q_out.assign((size_t) M * 128u, 0.0f);
            wd_out.assign((size_t) n_slabs * 16u * (size_t) tw, 0u);
            if (G_sub8_ch) {
                auto run_slab = [&](int64_t g, int tid) {
                    AitkTileScratch & ws = tile_scr[(size_t) tid];
                    float d16[16];
                    for (int r = 0; r < 16; ++r) d16[r] = d_row[(size_t) (g * 16 + r)];
                    float y_work[16 * 128];
                    float w_orig[16 * 128];
                    for (int r = 0; r < 16; ++r) {
                        const float * srow = src_mat + (size_t) (g * 16 + r) * (size_t) src_stride + (size_t) src_col0;
                        memcpy(y_work + r * 128, srow, 128u * sizeof(float));
                        memcpy(w_orig + r * 128, srow, 128u * sizeof(float));
                    }
                    for (int ct = 0; ct < 16; ++ct) {
                        float tgt128[128], q128[128];
                        for (int n = 0; n < 128; ++n) {
                            const int r = n >> 3, c = ct * 8 + (n & 7);
                            tgt128[n] = y_work[r * 128 + c];
                        }
                        const float * ut8 = U_tile8_ch ? (U_tile8_ch + (size_t) ct * 64u) : nullptr;
                        const float * wt8 = D_tile8_ch ? (D_tile8_ch + (size_t) ct * 8u) : nullptr;
                        const float * rw16 = row_w ? (row_w + (size_t) g * 16u) : nullptr;
                        uint32_t wtmp[20];
                        encode_tile128(ws, tgt128, d16, ut8, wt8, rw16, q128, wtmp);
                        memcpy(wd_out.data() + ((size_t) g * 16u + (size_t) ct) * (size_t) tw, wtmp, (size_t) tw * sizeof(uint32_t));
                        for (int n = 0; n < 128; ++n) {
                            const int r = n >> 3, c = ct * 8 + (n & 7);
                            q_out[(size_t) (g * 16 + r) * 128u + (size_t) c] = q128[n];
                        }
                        if (ct < 15) {
                            const int c_next = (ct + 1) * 8;
                            for (int r = 0; r < 16; ++r) {
                                const float dr = d16[r];
                                float e8[8];
                                for (int a = 0; a < 8; ++a) {
                                    e8[a] = w_orig[r * 128 + ct * 8 + a] - dr * q128[r * 8 + a];
                                }
                                float * yr = y_work + r * 128;
                                for (int c = c_next; c < 128; ++c) {
                                    float acc = yr[c];
                                    for (int a = 0; a < 8; ++a) {
                                        acc = std::fma(e8[a], G_sub8_ch[(size_t) (ct * 8 + a) * 128u + (size_t) c], acc);
                                    }
                                    yr[c] = acc;
                                }
                            }
                        }
                    }
                };
                const int use_t = (enc_threads > 1 && n_slabs > 1) ? std::min<int>(enc_threads, (int) n_slabs) : 1;
                if (use_t <= 1) {
                    for (int64_t g = 0; g < n_slabs; ++g) run_slab(g, 0);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve((size_t) use_t);
                    for (int tid = 0; tid < use_t; ++tid) {
                        pool.emplace_back([&, tid]() {
                            for (int64_t g = tid; g < n_slabs; g += use_t) run_slab(g, tid);
                        });
                    }
                    for (auto & th : pool) th.join();
                }
            } else {
                const int64_t total_tiles = n_slabs * 16;
                auto run_tile = [&](int64_t tile_idx, int tid) {
                    AitkTileScratch & ws = tile_scr[(size_t) tid];
                    const int64_t g  = tile_idx >> 4;
                    const int     ct = (int) (tile_idx & 15);
                    float d16[16];
                    for (int r = 0; r < 16; ++r) d16[r] = d_row[(size_t) (g * 16 + r)];
                    float tgt128[128], q128[128];
                    for (int n = 0; n < 128; ++n) {
                        const int r = n >> 3, c = ct * 8 + (n & 7);
                        tgt128[n] = src_mat[(size_t) (g * 16 + r) * (size_t) src_stride + (size_t) (src_col0 + c)];
                    }
                    const float * ut8 = U_tile8_ch ? (U_tile8_ch + (size_t) ct * 64u) : nullptr;
                    const float * wt8 = D_tile8_ch ? (D_tile8_ch + (size_t) ct * 8u) : nullptr;
                    const float * rw16 = row_w ? (row_w + (size_t) g * 16u) : nullptr;
                    uint32_t wtmp[20];
                    encode_tile128(ws, tgt128, d16, ut8, wt8, rw16, q128, wtmp);
                    memcpy(wd_out.data() + (size_t) tile_idx * (size_t) tw, wtmp, (size_t) tw * sizeof(uint32_t));
                    for (int n = 0; n < 128; ++n) {
                        const int r = n >> 3, c = ct * 8 + (n & 7);
                        q_out[(size_t) (g * 16 + r) * 128u + (size_t) c] = q128[n];
                    }
                };
                const int use_t = (enc_threads > 1 && total_tiles >= 4) ? std::min<int>(enc_threads, (int) total_tiles) : 1;
                if (use_t <= 1) {
                    for (int64_t t = 0; t < total_tiles; ++t) run_tile(t, 0);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve((size_t) use_t);
                    for (int tid = 0; tid < use_t; ++tid) {
                        pool.emplace_back([&, tid]() {
                            for (int64_t t = tid; t < total_tiles; t += use_t) run_tile(t, tid);
                        });
                    }
                    for (auto & th : pool) th.join();
                }
            }
        };

        std::vector<float> q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float> d_row((size_t) M, 0.0f);
        std::vector<uint16_t> d_du_row((size_t) M, 0u);
        std::vector<float> wh_blk((size_t) M * 128u, 0.0f);
        std::vector<float> Y_span_save((size_t) M * (size_t) span, 0.0f);
        std::vector<float> Y_eff_span((size_t) M * (size_t) span, 0.0f);
        std::vector<float> Q_eff_span((size_t) M * (size_t) span, 0.0f);
        std::vector<double> best_j_slab((size_t) n_slabs, 1e300);
        std::vector<uint16_t> cand_du_row((size_t) M, 0u);
        std::vector<double> cur_j_row((size_t) M, 0.0);
        std::vector<uint16_t> best_du_row((size_t) M, 0u);
        std::vector<float> best_q_span;
        std::vector<uint32_t> best_wd_span;
        std::vector<float> q_best, q_cand;
        std::vector<uint32_t> wd_best, wd_cand;

        const bool has_hess = (plan != nullptr) || (U_rot_legacy != nullptr);
        const bool use_blk8 = ai4_v3_plan_prefers_aitk_blk8(plan, opts);
        const int n_passes = std::max(1, std::min(2, opts.refine_passes));
        if (n_passes > 1) {
            best_q_span.assign((size_t) M * (size_t) span, 0.0f);
            best_wd_span.assign((size_t) n_slabs * (size_t) units * 16u * (size_t) tw, 0u);
        }

        for (int64_t sp = 0; sp < n_span; ++sp) {
            const int64_t sp_col0 = sp * span;
            const int64_t sp_col_end = sp_col0 + span;
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_save.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                       (size_t) span * sizeof(float));
                double s2 = 0.0;
                for (int i = 0; i < span; ++i) {
                    const double v = (double) Y_span_save[(size_t) r * (size_t) span + (size_t) i];
                    s2 += v * v;
                }
                const float rms = (float) std::sqrt(s2 / (double) span);
                const float smul_init = (kbits == 5) ? 1.12f : 1.0f;
                uint16_t du = (rms > 1e-12f) ? cpu_f32_to_f16((rms * smul_init) / rms_1mad) : 0u;
                if ((du & 0x7FFFu) >= 0x7C00u) du = 0x7BFFu;
                d_du_row[(size_t) r] = du;
                d_row[(size_t) r] = ai4_fp16_to_fp32(du);
                best_du_row[(size_t) r] = du;
            }
            std::fill(best_j_slab.begin(), best_j_slab.end(), 1e300);
            build_span_eff(sp, units, Y_span_save.data(), has_hess ? W_rot : nullptr, Y_eff_span);

            for (int pass = 0; pass < n_passes; ++pass) {
                if (pass > 0) {
                    for (int64_t r = 0; r < M; ++r) {
                        memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                               Y_span_save.data() + (size_t) r * (size_t) span,
                               (size_t) span * sizeof(float));
                    }
                }

                for (int c_in = 0; c_in < units; ++c_in) {
                    const int64_t ch = sp * units + c_in;
                    const float * G_sub8_ch = use_blk8 ? (plan->G_sub8.data() + (size_t) ch * 128u * 128u) : nullptr;
                    const bool use_dw_ch = opts.use_ldlq && plan &&
                        (use_blk8 ? !plan->D_tile8_blk8.empty() : !plan->D_tile8.empty());
                    const bool use_psp_ch = opts.use_psp && opts.use_ldlq && plan &&
                        (use_blk8 ? (!plan->U_tile8_blk8.empty() && !plan->D_tile8_blk8.empty())
                                  : (!plan->U_tile8.empty() && !plan->D_tile8.empty()));
                    const float * U_t8_ch = use_psp_ch
                        ? ((use_blk8 ? plan->U_tile8_blk8.data() : plan->U_tile8.data()) + (size_t) ch * 16u * 64u)
                        : nullptr;
                    const float * D_t8_ch = use_dw_ch
                        ? ((use_blk8 ? plan->D_tile8_blk8.data() : plan->D_tile8.data()) + (size_t) ch * 16u * 8u)
                        : nullptr;
                    encode_chunk_slabs(Y.data(), K, ch * 128, d_row, G_sub8_ch, U_t8_ch, D_t8_ch, q_best, wd_best);

                    // Optional intra-128 MM-Viterbi proximal polish on exact S_ch (runs on blk8 only with opt-in mm_on_subblk)
                    if ((!use_blk8 || opts.mm_on_subblk) && plan && !plan->S_ch.empty() && opts.mm_iters > 0 &&
                        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8 || (opts.mm_on_subblk && opts.ldlq_mode == AI4_V3_LDLQ_BLK8))) {
                        const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
                        const float inv_lam = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch]);
                        std::vector<float> E_best((size_t) M * 128u), G_best((size_t) M * 128u), Z((size_t) M * 128u);
                        for (int it = 0; it < opts.mm_iters; ++it) {
                            const float cap = (it == 0) ? (inv_lam / 0.85f) : (inv_lam * 4.0f);
                            for (int64_t r = 0; r < M; ++r) {
                                const float dr = d_row[(size_t) r];
                                const float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) ch * 128u;
                                const float * qb = q_best.data() + (size_t) r * 128u;
                                float * er = E_best.data() + (size_t) r * 128u;
                                for (int i = 0; i < 128; ++i) er[i] = dr * qb[i] - yr[i];
                                float * gr = G_best.data() + (size_t) r * 128u;
                                for (int i = 0; i < 128; ++i) {
                                    double s = 0.0;
                                    const float * Si = S128 + (size_t) i * 128u;
                                    for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) er[j];
                                    gr[i] = (float) s;
                                }
                                double gg = 0.0, gsg = 0.0;
                                for (int i = 0; i < 128; ++i) {
                                    double s = 0.0;
                                    const float * Si = S128 + (size_t) i * 128u;
                                    for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) gr[j];
                                    gg += (double) gr[i] * (double) gr[i];
                                    gsg += (double) gr[i] * s;
                                }
                                float eta = (gsg > 1e-24 && gg > 0.0) ? (float) (gg / gsg) : inv_lam;
                                if (eta > cap) eta = cap;
                                float * zr = Z.data() + (size_t) r * 128u;
                                for (int i = 0; i < 128; ++i) zr[i] = dr * qb[i] - eta * gr[i];
                            }
                            encode_chunk_slabs(Z.data(), 128, 0, d_row, nullptr, nullptr, nullptr, q_cand, wd_cand);
                            // Accept per 16-row slab strictly if quadratic Schur error decreases!
                            for (int64_t g = 0; g < n_slabs; ++g) {
                                double loss_b = 0.0, loss_c = 0.0;
                                for (int rr = 0; rr < 16; ++rr) {
                                    const int64_t r = g * 16 + rr;
                                    const double rw = row_w ? (double) row_w[(size_t) r] : 1.0;
                                    const float dr = d_row[(size_t) r];
                                    const float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) ch * 128u;
                                    const float * er = E_best.data() + (size_t) r * 128u;
                                    const float * gr = G_best.data() + (size_t) r * 128u;
                                    const float * qc = q_cand.data() + (size_t) r * 128u;
                                    float ec[128];
                                    double rb = 0.0, rc = 0.0;
                                    for (int i = 0; i < 128; ++i) {
                                        rb += (double) er[i] * (double) gr[i];
                                        ec[i] = dr * qc[i] - yr[i];
                                    }
                                    for (int i = 0; i < 128; ++i) {
                                        double s = 0.0;
                                        const float * Si = S128 + (size_t) i * 128u;
                                        for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) ec[j];
                                        rc += (double) ec[i] * s;
                                    }
                                    loss_b += rw * rb;
                                    loss_c += rw * rc;
                                }
                                if (loss_c < loss_b) {
                                    memcpy(q_best.data() + (size_t) g * 16u * 128u,
                                           q_cand.data() + (size_t) g * 16u * 128u,
                                           16u * 128u * sizeof(float));
                                    memcpy(wd_best.data() + (size_t) g * 16u * (size_t) tw,
                                           wd_cand.data() + (size_t) g * 16u * (size_t) tw,
                                           16u * (size_t) tw * sizeof(uint32_t));
                                }
                            }
                        }
                    }

                    // Store q_best into q_all and wd_best into dst
                    for (int64_t g = 0; g < n_slabs; ++g) {
                        uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                        uint32_t * wdst = reinterpret_cast<uint32_t *>(blk + AI4U_SCALE_BYTES + (size_t) c_in * 16u * (size_t) AI4U_TILE_BYTES(kbits));
                        memcpy(wdst, wd_best.data() + (size_t) g * 16u * (size_t) tw, 16u * (size_t) tw * sizeof(uint32_t));
                        for (int rr = 0; rr < 16; ++rr) {
                            const int64_t row = g * 16 + rr;
                            const float * qb = q_best.data() + (size_t) row * 128u;
                            memcpy(q_all.data() + (size_t) row * (size_t) K + (size_t) ch * 128u, qb, 128u * sizeof(float));
                            const float df = d_row[(size_t) row];
                            float * wh = wh_blk.data() + (size_t) row * 128u;
                            for (int i = 0; i < 128; ++i) wh[i] = df * qb[i];
                        }
                    }

                    // Propagate inter-128 LDLQ strictly WITHIN the current span [ch*128+128 .. sp_col_end) during passes!
                    if (has_hess && c_in < units - 1) {
                        propagate_ldlq_128_range(ch, wh_blk, (ch + 1) * 128, sp_col_end);
                    }
                }

                // Exact conditional Schur refit across all `units` chunks on Q_eff = Q(I+N), Y_eff = Y_in + WN
                std::vector<float> Q_span_base((size_t) M * (size_t) span);
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Q_span_base.data() + (size_t) r * (size_t) span,
                           q_all.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                           (size_t) span * sizeof(float));
                }
                build_span_eff(sp, units, Q_span_base.data(), has_hess ? q_all.data() : nullptr, Q_eff_span);
                const float * S_span = (plan && opts.hess_scale && !plan->S_ch.empty())
                    ? (plan->S_ch.data() + (size_t) (sp * units) * 128u * 128u) : nullptr;

                for (int64_t r = 0; r < M; ++r) {
                    if (d_row[(size_t) r] <= 0.0f) {
                        cand_du_row[(size_t) r] = 0u;
                        cur_j_row[(size_t) r] = 0.0;
                        d_du_row[(size_t) r] = 0u;
                        d_row[(size_t) r] = 0.0f;
                        d_all[(size_t) r * (size_t) n_span + (size_t) sp] = 0u;
                        continue;
                    }
                    double cur_j = 0.0;
                    const uint16_t cand_du = ai4_v3_conditional_refit_fp16_row(
                        Q_eff_span.data() + (size_t) r * (size_t) span,
                        Y_eff_span.data() + (size_t) r * (size_t) span,
                        S_span, units, d_du_row[(size_t) r], &cur_j);
                    cand_du_row[(size_t) r] = cand_du;
                    cur_j_row[(size_t) r] = cur_j;
                    d_du_row[(size_t) r] = cand_du;
                    d_row[(size_t) r] = ai4_fp16_to_fp32(cand_du);
                    d_all[(size_t) r * (size_t) n_span + (size_t) sp] = cand_du;
                }

                // AITk 16x8 tiles couple all 16 rows of slab `g` via a shared circular trellis bitstream:
                // best-of-passes retention MUST accept/revert all 16 rows of slab `g` atomically (never split rows!).
                for (int64_t g = 0; g < n_slabs; ++g) {
                    double cur_slab_j = 0.0;
                    for (int rr = 0; rr < 16; ++rr) {
                        const int64_t row = g * 16 + rr;
                        const double rw = row_w ? (double) row_w[(size_t) row] : 1.0;
                        cur_slab_j += rw * cur_j_row[(size_t) row];
                    }
                    uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                    if (n_passes == 1 || cur_slab_j < best_j_slab[(size_t) g]) {
                        best_j_slab[(size_t) g] = cur_slab_j;
                        for (int rr = 0; rr < 16; ++rr) {
                            const int64_t row = g * 16 + rr;
                            best_du_row[(size_t) row] = cand_du_row[(size_t) row];
                        }
                        if (n_passes > 1 && pass + 1 < n_passes) {
                            for (int rr = 0; rr < 16; ++rr) {
                                const int64_t row = g * 16 + rr;
                                memcpy(best_q_span.data() + (size_t) row * (size_t) span,
                                       q_all.data() + (size_t) row * (size_t) K + (size_t) sp_col0,
                                       (size_t) span * sizeof(float));
                            }
                            for (int c_in = 0; c_in < units; ++c_in) {
                                const uint32_t * wcur = reinterpret_cast<const uint32_t *>(blk + AI4U_SCALE_BYTES + (size_t) c_in * 16u * (size_t) AI4U_TILE_BYTES(kbits));
                                uint32_t * wsave = best_wd_span.data() + ((size_t) g * (size_t) units + (size_t) c_in) * 16u * (size_t) tw;
                                memcpy(wsave, wcur, 16u * (size_t) tw * sizeof(uint32_t));
                            }
                        }
                    } else if (n_passes > 1 && pass > 0) {
                        for (int rr = 0; rr < 16; ++rr) {
                            const int64_t row = g * 16 + rr;
                            memcpy(q_all.data() + (size_t) row * (size_t) K + (size_t) sp_col0,
                                   best_q_span.data() + (size_t) row * (size_t) span,
                                   (size_t) span * sizeof(float));
                        }
                        for (int c_in = 0; c_in < units; ++c_in) {
                            uint32_t * wdst = reinterpret_cast<uint32_t *>(blk + AI4U_SCALE_BYTES + (size_t) c_in * 16u * (size_t) AI4U_TILE_BYTES(kbits));
                            const uint32_t * wsrc = best_wd_span.data() + ((size_t) g * (size_t) units + (size_t) c_in) * 16u * (size_t) tw;
                            memcpy(wdst, wsrc, 16u * (size_t) tw * sizeof(uint32_t));
                        }
                    }
                }
            }

            // Write final winning FP16 span scales & propagate ALL `units` chunks of this span using the FINAL scale to [sp_col_end .. K)!
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int rr = 0; rr < 16; ++rr) {
                    const int64_t row = g * 16 + rr;
                    const uint16_t win_du = best_du_row[(size_t) row];
                    d_all[(size_t) row * (size_t) n_span + (size_t) sp] = win_du;
                    d_row[(size_t) row] = ai4_fp16_to_fp32(win_du);
                    dh[rr] = win_du;
                }
            }
            if (has_hess && sp_col_end < K) {
                for (int u = 0; u < units; ++u) {
                    const int64_t ch_u = sp * units + u;
                    for (int64_t row = 0; row < M; ++row) {
                        const float df = d_row[(size_t) row];
                        const float * qu = q_all.data() + (size_t) row * (size_t) K + (size_t) ch_u * 128u;
                        float * wh = wh_blk.data() + (size_t) row * 128u;
                        for (int i = 0; i < 128; ++i) wh[i] = df * qu[i];
                    }
                    propagate_ldlq_128_range(ch_u, wh_blk, sp_col_end, K);
                }
            }
        }
        return true;
    }
    return false;
}

bool ai4_v3_cpu_encode_tensor_ex(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    if (!W || !dst || M <= 0 || K <= 0) return false;
    const size_t need = ai4_v3_tensor_nbytes(type, M, K);
    if (need == 0 || dst_nbytes != need) return false;

    if (type == GGML_TYPE_AIT5V_U2_512) {
        const bool is_ultra = (opts.ldlq_mode == AI4_V3_LDLQ_BLK8);
        const bool is_fast  = (opts.mm_iters == 0 && opts.refine_passes <= 1);
        int keep   = is_ultra ? 1024 : (is_fast ? 64 : 384);
        int starts = is_ultra ? 2 : 1;
        if (const char * ek = std::getenv("AMP_AIT5V_KEEP"))   { const int v = std::atoi(ek); if (v > 0) keep   = v; }
        if (const char * es = std::getenv("AMP_AIT5V_STARTS")) { const int v = std::atoi(es); if (v > 0) starts = v; }
        return ait5v_cpu_encode_tensor_ex(W, M, K, plan, pis, opts, dst, dst_nbytes, keep, starts);
    }
    if (type == GGML_TYPE_AIT4V_U2_512) {
        const bool is_ultra = (opts.ldlq_mode == AI4_V3_LDLQ_BLK8);
        const bool is_fast  = (opts.mm_iters == 0 && opts.refine_passes <= 1);
        int keep   = is_ultra ? 1024 : (is_fast ? 64 : 384);
        int starts = is_ultra ? 2 : 1;
        if (const char * ek = std::getenv("AMP_AIT4V_KEEP"))   { const int v = std::atoi(ek); if (v > 0) keep   = v; }
        if (const char * es = std::getenv("AMP_AIT4V_STARTS")) { const int v = std::atoi(es); if (v > 0) starts = v; }
        return ait4v_cpu_encode_tensor_ex(W, M, K, plan, pis, opts, dst, dst_nbytes, keep, starts);
    }
    if (ggml_is_aitvl(type)) {
        return aitvl_cpu_encode_tensor_ex(type, W, M, K, plan, pis, opts, dst, dst_nbytes);
    }

    if (!ai4_v3_is_v3_type(type)) {
        const struct ggml_type_traits * tt = ggml_get_type_traits(type);
        if (!tt || (ggml_is_quantized(type) && !tt->from_float_ref)) {
            return false;
        }
        std::vector<float> W_scaled;
        const float * src = W;
        if (pis) {
            W_scaled.resize((size_t) M * (size_t) K);
            for (int64_t r = 0; r < M; ++r)
                for (int64_t c = 0; c < K; ++c)
                    W_scaled[(size_t) r * (size_t) K + (size_t) c] = W[(size_t) r * (size_t) K + (size_t) c] / pis[c];
            src = W_scaled.data();
        }
        return ggml_quantize_chunk(type, src, dst, 0, M, K, nullptr) == dst_nbytes;
    }

    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }

    if (!plan && !ai4_v3_is_aitk_type(type)) {
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        const int64_t n_slabs = M / 16;
        // Slabs are independent (the per-slab encoders keep no shared state), so they run on a
        // thread pool: before this the plain path ignored opts.n_threads and a 512-row expert
        // slice of AIF25_V3 took ~6 s single-threaded (plain encode path previously looked stalled).
        const int hw_t = std::max(1, (int) std::thread::hardware_concurrency());
        const int nt = (int) std::max<int64_t>(1, std::min<int64_t>(n_slabs, (opts.n_threads > 0) ? std::min(opts.n_threads, hw_t) : std::min(8, hw_t)));
        std::atomic<int64_t> next_slab{0};
        std::atomic<bool> all_ok{true};
        auto worker = [&]() {
            std::vector<float> slab_buf;
            if (pis) slab_buf.resize((size_t) 16 * (size_t) K);
            for (;;) {
                const int64_t g = next_slab.fetch_add(1);
                if (g >= n_slabs || !all_ok.load()) return;
                const float * wslab = W + (size_t) g * 16u * (size_t) K;
                const float * use_w = wslab;
                if (pis) {
                    for (int r = 0; r < 16; ++r)
                        for (int64_t c = 0; c < K; ++c)
                            slab_buf[(size_t) r * (size_t) K + (size_t) c] = wslab[(size_t) r * (size_t) K + (size_t) c] * pis_inv[(size_t) c];
                    use_w = slab_buf.data();
                }
                uint8_t * dslab = dst + (size_t) g * sb;
                bool ok = false;
                if (ggml_is_aif25_v3(type))            ok = ggml_aif25_v3_quantize_slab(type, use_w, K, dslab, sb);
                else if (ggml_is_aif35_v3(type))       ok = ggml_aif35_v3_quantize_slab(type, use_w, K, dslab, sb);
                else if (type == GGML_TYPE_AI65NL)     ok = ggml_ai65nl_quantize_slab(use_w, K, dslab, sb);
                else if (type == GGML_TYPE_AI8H)       ok = ggml_ai8h_quantize_slab(use_w, K, dslab, sb);
                if (!ok) { all_ok.store(false); return; }
            }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < nt; ++t) pool.emplace_back(worker);
        worker();
        for (auto & th : pool) th.join();
        return all_ok.load();
    }

    std::vector<float> W_rot((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, ai4_v3_rot_size(type, K), pis ? pis_inv.data() : nullptr);
    return cpu_encode_rotated_ex(type, W_rot.data(), M, K, plan, nullptr, opts, dst, dst_nbytes);
}

bool ai4_v3_build_row_hess_plan_fp64(
        const double * H_O_orig, int64_t M, int64_t br, double damp_out,
        ai4_v3_row_hess_plan & plan_out) {
    plan_out = ai4_v3_row_hess_plan{};
    if (!H_O_orig || M <= 0 || (M % 16) != 0) return false;
    if (br <= 0) br = 128;
    br = std::min<int64_t>(M, std::max<int64_t>(16, (br / 16) * 16));

    std::vector<double> A((size_t) M * (size_t) M);
    double mean_diag = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < M; ++j) {
            const double v = 0.5 * (H_O_orig[(size_t) i * (size_t) M + (size_t) j] +
                                    H_O_orig[(size_t) j * (size_t) M + (size_t) i]);
            if (!std::isfinite(v)) return false;
            A[(size_t) i * (size_t) M + (size_t) j] = v;
        }
        mean_diag += std::max(0.0, A[(size_t) i * (size_t) M + (size_t) i]);
    }
    mean_diag /= (double) M;
    if (!(mean_diag > 0.0) || !std::isfinite(mean_diag)) return false;

    const double eff_damp = std::max(1e-6, damp_out);
    const double lambda = std::max(1e-12, eff_damp * mean_diag);
    for (int64_t i = 0; i < M; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) M + (size_t) i]);
        A[(size_t) i * (size_t) M + (size_t) i] += std::max(lambda, 0.01 * eff_damp * d_i);
    }

    plan_out.M         = M;
    plan_out.br        = br;
    plan_out.damp_used = eff_damp;
    plan_out.U_O.assign((size_t) M * (size_t) M, 0.0f);
    for (int64_t i = 0; i < M; ++i) plan_out.U_O[(size_t) i * (size_t) M + (size_t) i] = 1.0f;
    plan_out.S_O_diag.assign((size_t) M, 0.0f);
    const int64_t nblk = (M + br - 1) / br;
    plan_out.S_O.assign((size_t) (nblk - 1) * (size_t) br * (size_t) br +
                        (size_t) (M - (nblk - 1) * br) * (size_t) (M - (nblk - 1) * br), 0.0f);
    auto record_block = [&](int64_t r0, int64_t nr, const std::vector<double> & Sk) {
        float * dstb = plan_out.S_O.data() + (size_t) (r0 / br) * (size_t) br * (size_t) br;
        for (int64_t r = 0; r < nr; ++r) {
            for (int64_t c = 0; c < nr; ++c) dstb[(size_t) r * (size_t) nr + (size_t) c] = (float) Sk[(size_t) r * (size_t) nr + (size_t) c];
            plan_out.S_O_diag[(size_t) (r0 + r)] = (float) Sk[(size_t) r * (size_t) nr + (size_t) r];
        }
    };

    // Exact FP64 Block Reverse Cholesky at block size br (tail block may be < br if M % br != 0):
    // H_O_damped = U_O * S_O * U_O^T with U_O upper block-unit-triangular.
    for (int64_t bk = nblk - 1; bk >= 0; --bk) {
        const int64_t r0 = bk * br;
        const int64_t nr = std::min<int64_t>(br, M - r0);
        if (r0 == 0) break;

        std::vector<double> Sk((size_t) nr * (size_t) nr);
        for (int64_t r = 0; r < nr; ++r) {
            for (int64_t c = 0; c < nr; ++c) {
                Sk[(size_t) r * (size_t) nr + (size_t) c] =
                    0.5 * (A[(size_t) (r0 + r) * (size_t) M + (size_t) (r0 + c)] +
                           A[(size_t) (r0 + c) * (size_t) M + (size_t) (r0 + r)]);
            }
        }
        std::vector<double> RHS((size_t) nr * (size_t) r0);
        for (int64_t r = 0; r < nr; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) r0,
                   A.data() + (size_t) (r0 + r) * (size_t) M,
                   (size_t) r0 * sizeof(double));
        }
        if (!cholesky_solve_spd_f64(Sk, nr, RHS, r0)) {
            for (int64_t r = 0; r < nr; ++r) Sk[(size_t) r * (size_t) nr + (size_t) r] += lambda;
            if (!cholesky_solve_spd_f64(Sk, nr, RHS, r0)) return false;
        }
        record_block(r0, nr, Sk); // the metric U_O was solved against, retry ridge included
        std::vector<double> G_panel((size_t) r0 * (size_t) nr);
        for (int64_t i = 0; i < r0; ++i) {
            for (int64_t r = 0; r < nr; ++r) {
                const double v = RHS[(size_t) r * (size_t) r0 + (size_t) i];
                G_panel[(size_t) i * (size_t) nr + (size_t) r] = v;
                plan_out.U_O[(size_t) i * (size_t) M + (size_t) (r0 + r)] = (float) v;
            }
        }
        for (int64_t i = 0; i < r0; ++i) {
            const double * Gi = G_panel.data() + (size_t) i * (size_t) nr;
            double * Ai = A.data() + (size_t) i * (size_t) M;
            for (int64_t r = 0; r < nr; ++r) {
                const double gir = Gi[r];
                const double * Akr = A.data() + (size_t) (r0 + r) * (size_t) M;
                for (int64_t j = i; j < r0; ++j) Ai[j] -= gir * Akr[j];
            }
        }
        for (int64_t i = 0; i < r0; ++i) {
            for (int64_t j = i + 1; j < r0; ++j) {
                A[(size_t) j * (size_t) M + (size_t) i] = A[(size_t) i * (size_t) M + (size_t) j];
            }
        }
    }
    // Block 0 metric: what is left of the leading block after every later block was eliminated. It must stay SPD
    // (ridge once like the other blocks), else the plan is rejected.
    {
        const int64_t nr0 = std::min<int64_t>(br, M);
        std::vector<double> S0((size_t) nr0 * (size_t) nr0);
        for (int64_t r = 0; r < nr0; ++r) {
            for (int64_t c = 0; c < nr0; ++c) {
                S0[(size_t) r * (size_t) nr0 + (size_t) c] =
                    0.5 * (A[(size_t) r * (size_t) M + (size_t) c] + A[(size_t) c * (size_t) M + (size_t) r]);
            }
        }
        std::vector<double> probe((size_t) nr0, 1.0);
        if (!cholesky_solve_spd_f64(S0, nr0, probe, 1)) {
            for (int64_t r = 0; r < nr0; ++r) S0[(size_t) r * (size_t) nr0 + (size_t) r] += lambda;
            probe.assign((size_t) nr0, 1.0);
            if (!cholesky_solve_spd_f64(S0, nr0, probe, 1)) return false;
        }
        record_block(0, nr0, S0);
    }
    return true;
}

bool ai4_v3_row_plan_row_weights(const ai4_v3_row_hess_plan & plan, std::vector<float> & w) {
    w.clear();
    const int64_t M = plan.M;
    if (M <= 0 || (int64_t) plan.S_O_diag.size() != M) return false;
    double sum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double v = (double) plan.S_O_diag[(size_t) r];
        if (!std::isfinite(v)) return false;
        sum += std::max(0.0, v);
    }
    const double mean = sum / (double) M;
    if (!(mean > 1e-30) || !std::isfinite(mean)) return false;
    std::vector<double> raw((size_t) M);
    double csum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        raw[(size_t) r] = std::clamp(std::max(0.0, (double) plan.S_O_diag[(size_t) r]) / mean, 1e-3, 1000.0);
        csum += raw[(size_t) r];
    }
    const double inv = (csum > 0.0) ? ((double) M / csum) : 1.0;
    w.resize((size_t) M);
    for (int64_t r = 0; r < M; ++r) w[(size_t) r] = (float) (raw[(size_t) r] * inv);
    return true;
}

double ai4_v3_eval_twosided_werr_cpu(
        const float * W, const float * W_hat,
        const double * H_I, const double * H_O,
        int64_t M, int64_t K) {
    if (!W || !W_hat || !H_I || !H_O || M <= 0 || K <= 0) return -1.0;
    auto quad = [&](const std::vector<double> & A) -> double {
        // Compute tr(A^T H_O A H_I) = <H_O A, A H_I>_F
        std::vector<double> T1((size_t) M * (size_t) K, 0.0);
        std::vector<double> T2((size_t) M * (size_t) K, 0.0);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t k = 0; k < K; ++k) {
                const double ark = A[(size_t) r * (size_t) K + (size_t) k];
                if (ark == 0.0) continue;
                const double * hk = H_I + (size_t) k * (size_t) K;
                double * t1r = T1.data() + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) t1r[c] += ark * hk[c];
            }
        }
        for (int64_t r = 0; r < M; ++r) {
            const double * hor = H_O + (size_t) r * (size_t) M;
            double * t2r = T2.data() + (size_t) r * (size_t) K;
            for (int64_t j = 0; j < M; ++j) {
                const double hrj = hor[j];
                if (hrj == 0.0) continue;
                const double * aj = A.data() + (size_t) j * (size_t) K;
                for (int64_t c = 0; c < K; ++c) t2r[c] += hrj * aj[c];
            }
        }
        double acc = 0.0;
        for (size_t i = 0; i < (size_t) M * (size_t) K; ++i) acc += T1[i] * T2[i];
        return acc;
    };
    std::vector<double> W64((size_t) M * (size_t) K), E64((size_t) M * (size_t) K);
    for (size_t i = 0; i < (size_t) M * (size_t) K; ++i) {
        W64[i] = (double) W[i];
        E64[i] = (double) W[i] - (double) W_hat[i];
    }
    const double num = quad(E64);
    const double den = quad(W64);
    return (den > 1e-30) ? (num / den) : 0.0;
}

// Two-sided wavefront for AIT5V_U2_512 and AIT4V_U2_512 in weight space. Row block b is encoded one-sided from
// X_b = W_b + sum_{a<b} U_O[a, b]^T (W_a - Q_a), so (U_O^T E)_b = X_b - Q_b and tr(E^T H_O E H_I) splits into per-block
// one-sided terms (within-block S_O off-diagonals aside). Rows are not rotated, so the pis scaling is applied up front
// (bit-identical to the encoder's own) and the encoder runs with pis = nullptr.
static bool aitv_cpu_encode_twosided(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    if (!W || !dst || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) return false;
    const bool is_4v    = (type == GGML_TYPE_AIT4V_U2_512);
    const size_t slab_b = is_4v ? ggml_ait4v_slab_nbytes(K) : ggml_ait5v_slab_nbytes(K);
    if (slab_b == 0 || dst_nbytes != (size_t) (M / AIT5V_SLAB_ROWS) * slab_b) return false;
    const bool is_ultra = (opts.ldlq_mode == AI4_V3_LDLQ_BLK8);
    const bool is_fast  = (opts.mm_iters == 0 && opts.refine_passes <= 1);
    int keep   = is_ultra ? 1024 : (is_fast ? 64 : 384);
    int starts = is_ultra ? 2 : 1;
    const char * ek = std::getenv(is_4v ? "AMP_AIT4V_KEEP" : "AMP_AIT5V_KEEP");
    const char * es = std::getenv(is_4v ? "AMP_AIT4V_STARTS" : "AMP_AIT5V_STARTS");
    if (ek) { const int v = std::atoi(ek); if (v > 0) keep   = v; }
    if (es) { const int v = std::atoi(es); if (v > 0) starts = v; }

    std::vector<float> W_s((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W + (size_t) r * (size_t) K;
        float *       xr = W_s.data() + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            xr[c] = pis ? wr[c] * ((pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f) : wr[c];
        }
    }
    std::vector<float> X = W_s;
    std::vector<std::vector<float>> panels;
    if (opts.use_ldlq) (void) ait5v_build_all_u512_panels(col_plan, K, panels);
    const std::vector<std::vector<float>> * pp = panels.empty() ? nullptr : &panels;

    const int64_t br = std::max<int64_t>(AIT5V_SLAB_ROWS, (row_plan->br / AIT5V_SLAB_ROWS) * AIT5V_SLAB_ROWS);
    std::vector<float> Q;
    for (int64_t r0 = 0; r0 < M; r0 += br) {
        const int64_t nr = std::min<int64_t>(br, M - r0);
        uint8_t * dst_blk = dst + (size_t) (r0 / AIT5V_SLAB_ROWS) * slab_b;
        const bool ok = is_4v
            ? ait4v_cpu_encode_tensor_ex(X.data() + (size_t) r0 * (size_t) K, nr, K, col_plan, nullptr, opts,
                                         dst_blk, (size_t) (nr / AIT5V_SLAB_ROWS) * slab_b, keep, starts, pp)
            : ait5v_cpu_encode_tensor_ex(X.data() + (size_t) r0 * (size_t) K, nr, K, col_plan, nullptr, opts,
                                         dst_blk, (size_t) (nr / AIT5V_SLAB_ROWS) * slab_b, keep, starts, pp);
        if (!ok) return false;
        const int64_t r_next = r0 + nr;
        if (r_next >= M) break;
        Q.resize((size_t) nr * (size_t) K);
        for (int64_t g = 0; g < nr / AIT5V_SLAB_ROWS; ++g) {
            const bool dq = is_4v
                ? ggml_ait4v_dequantize_slab(dst_blk, K, g, Q.data() + (size_t) g * AIT5V_SLAB_ROWS * (size_t) K)
                : ggml_ait5v_dequantize_slab(dst_blk, K, g, Q.data() + (size_t) g * AIT5V_SLAB_ROWS * (size_t) K);
            if (!dq) return false;
        }
        // E = W_s - Q in place, then X[r_next:, :] += U_O[r0:r0+nr, r_next:]^T E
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

bool ai4_v3_cpu_encode_tensor_twosided(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    if (!row_plan || !ai4_v3_is_v3_type(type)) {
        return ai4_v3_cpu_encode_tensor_ex(type, W, M, K, col_plan, pis, opts, dst, dst_nbytes);
    }
    if (M <= 0 || row_plan->M != M || row_plan->U_O.size() < (size_t) M * (size_t) M) {
        fprintf(stderr, "[ai4-v3-cpu] ERROR: malformed non-null row_plan (plan->M=%lld expected=%lld U_O.size()=%zu need=%zu)\n",
                (long long) row_plan->M, (long long) M, row_plan->U_O.size(),
                (M > 0) ? (size_t) M * (size_t) M : (size_t) 0);
        return false;
    }
    if (type == GGML_TYPE_AIT5V_U2_512 || type == GGML_TYPE_AIT4V_U2_512) {
        return aitv_cpu_encode_twosided(type, W, M, K, col_plan, row_plan, pis, opts, dst, dst_nbytes);
    }
    if (ggml_is_aitvl(type)) {
        return aitvl_cpu_encode_twosided(type, W, M, K, col_plan, row_plan, pis, opts, dst, dst_nbytes);
    }
    if (!W || !dst || M <= 0 || K <= 0 || (M % 16) != 0) return false;
    const size_t need = ai4_v3_tensor_nbytes(type, M, K);
    if (need == 0 || dst_nbytes != need) return false;

    const int rb = ai4_v3_rot_size(type, K);
    const size_t slab_b = ggml_ai4_slab_nbytes(type, K);
    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }

    std::vector<float> W_rot((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, rb, pis ? pis_inv.data() : nullptr);

    std::vector<float> P((size_t) M * (size_t) K, 0.0f);
    const int64_t br = std::max<int64_t>(16, (row_plan->br / 16) * 16);
    std::vector<float> deq_blk, Q_rot_blk, E_blk, D_blk;

    for (int64_t r0 = 0; r0 < M; r0 += br) {
        const int64_t nr = std::min<int64_t>(br, M - r0);
        const size_t blk_bytes = (size_t) (nr / 16) * slab_b;
        uint8_t * dst_blk = dst + (size_t) (r0 / 16) * slab_b;

        ai4_v3_encode_opts sub_opts = opts;
        if (opts.row_w && opts.row_w_len >= r0 + nr) {
            sub_opts.row_w     = opts.row_w + r0;
            sub_opts.row_w_len = nr;
        } else {
            sub_opts.row_w     = nullptr;
            sub_opts.row_w_len = 0;
        }
        if (!cpu_encode_rotated_ex(
                type,
                W_rot.data() + (size_t) r0 * (size_t) K,
                nr, K,
                col_plan, nullptr, sub_opts,
                dst_blk, blk_bytes,
                P.data() + (size_t) r0 * (size_t) K)) {
            return false;
        }

        const int64_t r_next = r0 + nr;
        if (r_next >= M) break;

        // Reconstruct exact quantized rotated block Q_rot_blk and true error E_blk = Y_0 - Q_rot
        deq_blk.resize((size_t) nr * (size_t) K);
        for (int64_t g = 0; g < nr / 16; ++g) {
            if (!ggml_ai4_dequantize_slab(type, dst_blk, K, g, deq_blk.data() + (size_t) g * 16u * (size_t) K)) {
                return false;
            }
        }
        Q_rot_blk.resize((size_t) nr * (size_t) K);
        ai4_v3_rotate_matrix_cpu(deq_blk.data(), Q_rot_blk.data(), nr, K, rb, nullptr);

        E_blk.resize((size_t) nr * (size_t) K);
        const float * y0_blk = W_rot.data() + (size_t) r0 * (size_t) K;
        for (size_t i = 0; i < E_blk.size(); ++i) E_blk[i] = y0_blk[i] - Q_rot_blk[i];

        // D_blk = E_blk @ U_I (exact column-compensated residual!)
        D_blk.assign((size_t) nr * (size_t) K, 0.0f);
        if (col_plan && !col_plan->is_diag_only && !col_plan->U_rot.empty()) {
            const float * U = col_plan->U_rot.data();
            for (int64_t r = 0; r < nr; ++r) {
                const float * er = E_blk.data() + (size_t) r * (size_t) K;
                float *       dr = D_blk.data() + (size_t) r * (size_t) K;
                for (int64_t j = 0; j < K; ++j) {
                    const float ev = er[j];
                    if (ev == 0.0f) continue;
                    const float * uj = U + (size_t) j * (size_t) K;
                    for (int64_t c = j; c < K; ++c) dr[c] += ev * uj[c];
                }
            }
        } else if (col_plan && col_plan->is_diag_only && col_plan->rb == 256 && !col_plan->G01_diag.empty()) {
            D_blk = E_blk;
            for (int64_t b = 0; b < K / 256; ++b) {
                const float * G01 = col_plan->G01_diag.data() + (size_t) b * 128u * 128u;
                const int64_t c0 = b * 256;
                for (int64_t r = 0; r < nr; ++r) {
                    const float * er = E_blk.data() + (size_t) r * (size_t) K + (size_t) c0;
                    float *       dr = D_blk.data() + (size_t) r * (size_t) K + (size_t) (c0 + 128);
                    for (int j = 0; j < 128; ++j) {
                        const float ev = er[j];
                        if (ev == 0.0f) continue;
                        const float * gj = G01 + (size_t) j * 128u;
                        for (int c = 0; c < 128; ++c) dr[c] += ev * gj[c];
                    }
                }
            }
        } else {
            D_blk = E_blk;
        }

        // Downward row feedback: P[r_next..M, :] += U_O[r0..r0+nr, r_next..M]^T @ D_blk
        for (int64_t j = 0; j < nr; ++j) {
            const float * uo_row = row_plan->U_O.data() + (size_t) (r0 + j) * (size_t) M;
            const float * dj     = D_blk.data() + (size_t) j * (size_t) K;
            for (int64_t dst_r = r_next; dst_r < M; ++dst_r) {
                const float coef = uo_row[dst_r];
                if (coef == 0.0f) continue;
                float * pr = P.data() + (size_t) dst_r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) pr[c] += coef * dj[c];
            }
        }
    }
    return true;
}

bool ai4_v3_cpu_encode_tensor(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const float * U_rot,
        const float * pis,
        uint8_t * dst, size_t dst_nbytes) {
    if (!U_rot) {
        ai4_v3_encode_opts opts;
        return ai4_v3_cpu_encode_tensor_ex(type, W, M, K, nullptr, pis, opts, dst, dst_nbytes);
    }
    if (!W || !dst || M <= 0 || K <= 0 || !ai4_v3_is_v3_type(type)) return false;
    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }
    std::vector<float> W_rot((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, ai4_v3_rot_size(type, K), pis ? pis_inv.data() : nullptr);
    ai4_v3_encode_opts opts;
    opts.ldlq_mode = AI4_V3_LDLQ_BLK128;
    opts.mm_iters = 0;
    opts.hess_scale = false;
    opts.refine_passes = 1;
    return cpu_encode_rotated_ex(type, W_rot.data(), M, K, nullptr, U_rot, opts, dst, dst_nbytes);
}

ai4_v3_verify_stats ai4_v3_verify_dequant_cpu(
        ggml_type type,
        const float * W_ref,
        const uint8_t * encoded, size_t encoded_nbytes,
        int64_t M, int64_t K,
        double min_cos_thresh,
        bool check_all_slabs,
        const double * h_diag,
        double tiny_row_norm_eps,
        double unwt_cos_floor) {
    ai4_v3_verify_stats st;
    st.nbytes = encoded_nbytes;
    const size_t expected = ai4_v3_tensor_nbytes(type, M, K);
    if (!W_ref || !encoded || expected == 0 || encoded_nbytes != expected) return st;

    std::vector<double> hw;
    bool use_weighted = false;
    if (h_diag) {
        hw.resize((size_t) K, 0.0);
        double h_sum = 0.0;
        for (int64_t c = 0; c < K; ++c) {
            const double hv = h_diag[c];
            if (!std::isfinite(hv) || hv < 0.0) return st;
            hw[(size_t) c] = hv;
            h_sum += hv;
        }
        if (!std::isfinite(h_sum) || h_sum <= 0.0) return st;
        use_weighted = true;
    }
    st.used_weighted_verify = use_weighted;

    const double eff_unwt_floor = use_weighted ? std::min(min_cos_thresh, std::max(0.0, unwt_cos_floor)) : min_cos_thresh;
    const double max_rel_rmse_unwt = use_weighted ? 0.90 : std::min(
        0.90,
        std::max(0.55, 1.6 * std::sqrt(std::max(0.0, 1.0 - std::max(0.0, min_cos_thresh) * std::max(0.0, min_cos_thresh)))));
    const double max_rel_rmse_wt = std::min(
        0.90,
        std::max(0.55, 1.6 * std::sqrt(std::max(0.0, 1.0 - std::max(0.0, min_cos_thresh) * std::max(0.0, min_cos_thresh)))));
    const double tiny_e2 = (tiny_row_norm_eps > 0.0 && std::isfinite(tiny_row_norm_eps))
        ? (tiny_row_norm_eps * tiny_row_norm_eps) : 0.0;
    // Upper bound on permissible decoded row energy when a tiny (< tiny_row_norm_eps) reference row does not underflow to zero.
    const double tiny_deq_blowup_e2 = std::max(1e-10, 100.0 * tiny_e2);

    if (ai4_v3_is_v3_type(type)) {
        if (ggml_is_aif25_v3(type)) {
            if (!ggml_aif25_v3_validate_data(type, encoded, encoded_nbytes)) return st;
        } else if (ggml_is_aif35_v3(type)) {
            if (!ggml_aif35_v3_validate_data(type, encoded, encoded_nbytes)) return st;
        } else if (ggml_is_aitvl(type)) {
            if (!ggml_aitvl_validate_data(type, encoded, encoded_nbytes, K)) return st;
        } else {
            if (!ggml_validate_row_data(type, encoded, encoded_nbytes)) return st;
        }

        const int64_t n_slabs = M / 16;
        std::vector<int64_t> slabs;
        if (check_all_slabs || n_slabs <= 6) {
            for (int64_t g = 0; g < n_slabs; ++g) slabs.push_back(g);
        } else {
            slabs.push_back(0);
            slabs.push_back(n_slabs / 2);
            slabs.push_back(n_slabs - 1);
        }

        std::vector<float> deq((size_t) 16 * (size_t) K);
        double total_sig = 0.0, total_err = 0.0;
        double total_wsig = 0.0, total_werr = 0.0;
        double worst_cos = 1.0;
        double worst_wcos = 1.0;
        // Per-row cosine floor catches dead/corrupted single rows without rejecting normal per-row
        // quantization variance below the 16-row slab threshold.
        const double row_cos_floor = std::min(eff_unwt_floor, std::max(0.0, eff_unwt_floor - 0.08));
        const double w_row_cos_floor = std::min(min_cos_thresh, std::max(0.0, min_cos_thresh - 0.08));
        bool has_asym_zero = false;
        bool has_bad_row = false;
        bool has_bad_wrow = false;
        std::vector<double> row_norms;
        std::vector<double> slab_norms;
        row_norms.reserve((size_t) slabs.size() * 16u);
        slab_norms.reserve((size_t) slabs.size());
        for (int64_t g : slabs) {
            const float * ref = W_ref + (size_t) g * 16u * (size_t) K;
            double s_sig_ref = 0.0;
            for (int r_idx = 0; r_idx < 16; ++r_idx) {
                const float * ref_r = ref + (size_t) r_idx * (size_t) K;
                double r_sig = 0.0;
                for (int64_t c = 0; c < K; ++c) {
                    if (!std::isfinite(ref_r[c])) continue;
                    const double rv = (double) ref_r[c];
                    r_sig += rv * rv;
                }
                s_sig_ref += r_sig;
                if (r_sig >= tiny_e2 && r_sig > 0.0) row_norms.push_back(std::sqrt(r_sig));
            }
            if (s_sig_ref >= tiny_e2 && s_sig_ref > 0.0) slab_norms.push_back(std::sqrt(s_sig_ref));
        }
        double med_row_norm = 0.0;
        if (!row_norms.empty()) {
            std::nth_element(row_norms.begin(), row_norms.begin() + (ptrdiff_t) (row_norms.size() / 2), row_norms.end());
            med_row_norm = row_norms[row_norms.size() / 2];
        }
        double med_slab_norm = 0.0;
        if (!slab_norms.empty()) {
            std::nth_element(slab_norms.begin(), slab_norms.begin() + (ptrdiff_t) (slab_norms.size() / 2), slab_norms.end());
            med_slab_norm = slab_norms[slab_norms.size() / 2];
        }
        const bool allow_near_dead = (tiny_e2 > 0.0);
        const double inv_sqrt_k = std::sqrt((double) K);
        const double inv_sqrt_sk = std::sqrt((double) 16 * (double) K);
        const double near_dead_abs_row = allow_near_dead ? (1e-5 * inv_sqrt_k) : 0.0;
        const double near_dead_abs_slab = allow_near_dead ? (1e-5 * inv_sqrt_sk) : 0.0;
        const double near_dead_norm = (allow_near_dead && med_row_norm > 0.0) ? (1e-3 * med_row_norm) : 0.0;
        const double near_dead_err_cap = allow_near_dead ? std::max(2e-3 * med_row_norm, near_dead_abs_row) : 0.0;
        const double near_dead_slab_norm = (allow_near_dead && med_slab_norm > 0.0) ? (1e-3 * med_slab_norm) : 0.0;
        const double near_dead_slab_err_cap = allow_near_dead ? std::max(2e-3 * med_slab_norm, near_dead_abs_slab) : 0.0;
        int64_t near_dead_ok_count = 0;
        int64_t near_dead_slab_ok_count = 0;

        for (int64_t g : slabs) {
            if (!ggml_ai4_dequantize_slab(type, encoded, K, g, deq.data())) return st;
            const float * ref = W_ref + (size_t) g * 16u * (size_t) K;
            double s_sig = 0.0, s_err = 0.0, s_dot = 0.0, s_deq = 0.0;
            double s_wsig = 0.0, s_werr = 0.0, s_wdot = 0.0, s_wdeq = 0.0;
            bool slab_has_nontiny_ref = false;
            double slab_ref_e2 = 0.0;
            for (int r_idx = 0; r_idx < 16; ++r_idx) {
                const float * ref_r = ref + (size_t) r_idx * (size_t) K;
                for (int64_t c = 0; c < K; ++c) {
                    if (!std::isfinite(ref_r[c])) continue;
                    const double rv = (double) ref_r[c];
                    slab_ref_e2 += rv * rv;
                }
            }
            const double slab_ref_norm = std::sqrt(slab_ref_e2);
            for (int r_idx = 0; r_idx < 16; ++r_idx) {
                const float * ref_r = ref + (size_t) r_idx * (size_t) K;
                const float * deq_r = deq.data() + (size_t) r_idx * (size_t) K;
                double r_sig = 0.0, r_deq = 0.0, r_dot = 0.0, r_err = 0.0;
                double r_wsig = 0.0, r_wdeq = 0.0, r_wdot = 0.0;
                for (int64_t c = 0; c < K; ++c) {
                    if (!std::isfinite(ref_r[c]) || !std::isfinite(deq_r[c])) { ++st.nan_count; continue; }
                    const double rv = (double) ref_r[c];
                    const double dv = (double) deq_r[c];
                    const double ev = rv - dv;
                    const double rv2 = rv * rv, dv2 = dv * dv, rd = rv * dv, ev2 = ev * ev;
                    r_sig += rv2; r_deq += dv2; r_dot += rd; r_err += ev2;
                    s_err += ev2;
                    if (use_weighted) {
                        const double wc = hw[(size_t) c];
                        r_wsig += wc * rv2; r_wdeq += wc * dv2; r_wdot += wc * rd;
                        s_werr += wc * ev2;
                    }
                }
                s_sig += r_sig; s_deq += r_deq; s_dot += r_dot;
                s_wsig += r_wsig; s_wdeq += r_wdeq; s_wdot += r_wdot;
                const int64_t row_id = g * 16 + r_idx;
                const double r_norm = std::sqrt(r_sig);
                const double r_err_norm = std::sqrt(r_err);
                const bool is_near_dead = (allow_near_dead && r_sig > 0.0 &&
                                           (r_norm < near_dead_norm ||
                                            r_norm < 1e-2 * slab_ref_norm ||
                                            r_norm < near_dead_abs_row));
                if (r_sig > 0.0 && r_deq > 0.0) {
                    const double rc = r_dot / std::sqrt(r_sig * r_deq);
                    if (std::isfinite(rc) && rc < st.worst_row_cos) { st.worst_row_cos = rc; st.worst_row = row_id; st.worst_row_rel_norm = r_norm; }
                    if (use_weighted && r_wsig > 0.0 && r_wdeq > 0.0) {
                        const double rwc = r_wdot / std::sqrt(r_wsig * r_wdeq);
                        if (std::isfinite(rwc) && rwc < st.worst_wrow_cos) { st.worst_wrow_cos = rwc; st.worst_wrow = row_id; }
                    }
                }
                const bool is_tiny_ref = (r_sig > 0.0 && r_sig < tiny_e2);
                if (r_sig >= tiny_e2 && r_sig > 0.0 && !is_near_dead) slab_has_nontiny_ref = true;
                if (r_sig == 0.0 && r_deq > 0.0) {
                    has_asym_zero = true;
                    worst_cos = 0.0;
                } else if (is_tiny_ref) {
                    if (r_deq > tiny_deq_blowup_e2) {
                        has_bad_row = true;
                        worst_cos = 0.0;
                    }
                } else if (is_near_dead) {
                    const double this_row_cap = std::max(near_dead_err_cap, 2.0 * r_norm);
                    if (r_err_norm <= this_row_cap && std::sqrt(r_deq) <= this_row_cap) {
                        ++near_dead_ok_count;
                        if (near_dead_ok_count <= 16) {
                            fprintf(stderr,
                                    "[ai4-v3-verify] near-dead row %lld skipped cos/zero check (norm=%.3e x median, err=%.3e x median, deq=%.3e x median, zero_deq=%d)\n",
                                    (long long) row_id,
                                    med_row_norm > 0.0 ? r_norm / med_row_norm : 0.0,
                                    med_row_norm > 0.0 ? r_err_norm / med_row_norm : 0.0,
                                    med_row_norm > 0.0 ? std::sqrt(r_deq) / med_row_norm : 0.0,
                                    r_deq == 0.0 ? 1 : 0);
                        }
                    } else {
                        has_bad_row = true;
                        worst_cos = 0.0;
                    }
                } else if (r_sig > 0.0 && r_deq == 0.0) {
                    has_asym_zero = true;
                    worst_cos = 0.0;
                } else if (r_sig > 0.0 && r_deq > 0.0) {
                    const double r_cos = r_dot / std::sqrt(r_sig * r_deq);
                    if (!std::isfinite(r_cos)) { ++st.nan_count; worst_cos = 0.0; }
                    else if (r_cos < row_cos_floor) {
                        has_bad_row = true;
                        if (r_cos < worst_cos) worst_cos = r_cos;
                    }
                    if (use_weighted && r_wsig > 0.0) {
                        if (r_wdeq == 0.0) {
                            if (r_wsig >= tiny_e2) { has_bad_wrow = true; worst_wcos = 0.0; }
                        } else {
                            const double rw_cos = r_wdot / std::sqrt(r_wsig * r_wdeq);
                            if (!std::isfinite(rw_cos)) { ++st.nan_count; worst_wcos = 0.0; }
                            else if (rw_cos < w_row_cos_floor) {
                                has_bad_wrow = true;
                                if (rw_cos < worst_wcos) worst_wcos = rw_cos;
                            }
                        }
                    }
                }
            }
            total_sig += s_sig;
            total_err += s_err;
            total_wsig += s_wsig;
            total_werr += s_werr;
            const double s_norm = std::sqrt(s_sig);
            const double s_err_norm = std::sqrt(s_err);
            const double s_deq_norm = std::sqrt(s_deq);
            const bool is_near_dead_slab = (allow_near_dead && s_sig > 0.0 &&
                                            (s_norm < near_dead_slab_norm || s_norm < near_dead_abs_slab));
            if (is_near_dead_slab) {
                const double this_slab_cap = std::max(near_dead_slab_err_cap, 2.0 * s_norm);
                if (s_err_norm <= this_slab_cap && s_deq_norm <= this_slab_cap) {
                    ++near_dead_slab_ok_count;
                    if (near_dead_slab_ok_count <= 8) {
                        fprintf(stderr,
                                "[ai4-v3-verify] near-dead slab %lld skipped cos/zero check (norm=%.3e x median, err=%.3e x median, deq=%.3e x median)\n",
                                (long long) g,
                                s_norm / med_slab_norm,
                                s_err_norm / med_slab_norm,
                                s_deq_norm / med_slab_norm);
                    }
                } else {
                    has_bad_row = true;
                    worst_cos = 0.0;
                }
                continue;
            }
            double cos_s = 0.0;
            if (s_sig == 0.0 && s_deq == 0.0) {
                cos_s = 1.0;
            } else if (s_sig > 0.0 && s_deq > 0.0) {
                cos_s = s_dot / std::sqrt(s_sig * s_deq);
            } else if (s_sig > 0.0 && s_deq == 0.0 && !slab_has_nontiny_ref) {
                cos_s = 1.0;
            } else {
                cos_s = 0.0;
                has_asym_zero = true;
            }
            if (!std::isfinite(cos_s)) { ++st.nan_count; cos_s = 0.0; }
            if (cos_s < worst_cos) worst_cos = cos_s;

            if (use_weighted) {
                double wcos_s = 1.0;
                if (s_wsig == 0.0 && s_wdeq == 0.0) {
                    wcos_s = 1.0;
                } else if (s_wsig > 0.0 && s_wdeq > 0.0) {
                    wcos_s = s_wdot / std::sqrt(s_wsig * s_wdeq);
                } else if (s_wsig > 0.0 && s_wdeq == 0.0) {
                    wcos_s = slab_has_nontiny_ref ? 0.0 : 1.0;
                } else {
                    wcos_s = 1.0;
                }
                if (!std::isfinite(wcos_s)) { ++st.nan_count; wcos_s = 0.0; }
                if (wcos_s < worst_wcos) worst_wcos = wcos_s;
            }
        }
        st.min_cos  = worst_cos;
        st.rel_rmse = (total_sig > 0.0) ? std::sqrt(total_err / total_sig) : ((total_err > 0.0) ? INFINITY : 0.0);
        st.sqnr_db  = (total_err > 1e-30 && total_sig > 0.0) ? 10.0 * std::log10(total_sig / total_err) : ((total_err == 0.0) ? 99.0 : -99.0);
        if (use_weighted) {
            st.w_min_cos  = worst_wcos;
            st.w_rel_rmse = (total_wsig > 0.0) ? std::sqrt(total_werr / total_wsig) : ((total_werr > 0.0) ? INFINITY : 0.0);
            st.w_sqnr_db  = (total_werr > 1e-30 && total_wsig > 0.0) ? 10.0 * std::log10(total_wsig / total_werr) : ((total_werr == 0.0) ? 99.0 : -99.0);
        } else {
            st.w_min_cos  = st.min_cos;
            st.w_rel_rmse = st.rel_rmse;
            st.w_sqnr_db  = st.sqnr_db;
        }
        if (st.worst_row >= 0 && !row_norms.empty()) {
            std::nth_element(row_norms.begin(), row_norms.begin() + (ptrdiff_t) (row_norms.size() / 2), row_norms.end());
            const double med = row_norms[row_norms.size() / 2];
            st.worst_row_rel_norm = med > 0.0 ? st.worst_row_rel_norm / med : 0.0;
        }
        const bool unwt_ok = !has_bad_row && (st.min_cos >= eff_unwt_floor) && (st.rel_rmse <= max_rel_rmse_unwt);
        const bool wt_ok   = !use_weighted || (!has_bad_wrow && std::isfinite(st.w_min_cos) && std::isfinite(st.w_rel_rmse) &&
                                               (st.w_min_cos >= min_cos_thresh) && (st.w_rel_rmse <= max_rel_rmse_wt));
        st.ok = (st.nan_count == 0) && !has_asym_zero &&
                std::isfinite(st.min_cos) && std::isfinite(st.rel_rmse) &&
                unwt_ok && wt_ok;
        if (!st.ok) {
            if (st.nan_count != 0)                      st.fail_reason = "non-finite values";
            else if (has_asym_zero)                     st.fail_reason = "row decoded to zero (or zero row decoded non-zero)";
            else if (has_bad_row)                       st.fail_reason = "unweighted row cosine below floor";
            else if (st.min_cos < eff_unwt_floor)       st.fail_reason = "unweighted slab cosine below floor";
            else if (st.rel_rmse > max_rel_rmse_unwt)   st.fail_reason = "unweighted rel-RMSE above cap";
            else if (has_bad_wrow)                      st.fail_reason = "H-weighted row cosine below floor";
            else if (st.w_min_cos < min_cos_thresh)     st.fail_reason = "H-weighted slab cosine below floor";
            else                                        st.fail_reason = "H-weighted rel-RMSE above cap";
        }
        return st;
    }

    const ggml_type_traits * tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) return st;
    const size_t row_b = ggml_row_size(type, K);
    std::vector<float> deq((size_t) K);
    double total_sig = 0.0, total_err = 0.0, total_dot = 0.0, total_deq = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        tr->to_float(encoded + (size_t) r * row_b, deq.data(), K);
        const float * ref = W_ref + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            if (!std::isfinite(ref[c]) || !std::isfinite(deq[(size_t) c])) { ++st.nan_count; continue; }
            const double rv = (double) ref[c], dv = (double) deq[(size_t) c];
            total_sig += rv * rv; total_deq += dv * dv; total_dot += rv * dv; total_err += (rv - dv) * (rv - dv);
        }
    }
    bool has_asym_zero = false;
    if (total_sig == 0.0 && total_deq == 0.0) {
        st.min_cos = 1.0;
    } else if (total_sig > 0.0 && total_deq > 0.0) {
        st.min_cos = total_dot / std::sqrt(total_sig * total_deq);
    } else {
        st.min_cos = 0.0;
        has_asym_zero = true;
    }
    st.rel_rmse = (total_sig > 0.0) ? std::sqrt(total_err / total_sig) : ((total_err > 0.0) ? INFINITY : 0.0);
    st.sqnr_db  = (total_err > 1e-30 && total_sig > 0.0) ? 10.0 * std::log10(total_sig / total_err) : ((total_err == 0.0) ? 99.0 : -99.0);
    st.w_min_cos  = st.min_cos;
    st.w_rel_rmse = st.rel_rmse;
    st.w_sqnr_db  = st.sqnr_db;
    st.ok       = (st.nan_count == 0) && !has_asym_zero &&
                  std::isfinite(st.min_cos) && std::isfinite(st.rel_rmse) &&
                  (st.min_cos >= eff_unwt_floor) && (st.rel_rmse <= max_rel_rmse_unwt);
    return st;
}
