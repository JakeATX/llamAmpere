#include "ai4_v3_encode.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "../../ggml/src/ggml-ai4.h"
#include "../../ggml/src/ggml-ai65nl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <vector>

ggml_type ai4_v3_parse_type(const char * name) {
    if (!name) return GGML_TYPE_COUNT;
    if (strcasecmp(name, "aif25_v3") == 0 || strcasecmp(name, "aif25_v3_ih3") == 0 ||
        strcasecmp(name, "aif25v3") == 0)                                             return GGML_TYPE_AIF25_V3;
    if (strcasecmp(name, "aif25_v3_128") == 0 || strcasecmp(name, "aif25_v3_ih3_128") == 0 ||
        strcasecmp(name, "aif25v3_128") == 0)                                         return GGML_TYPE_AIF25_V3_128;
    if (strcasecmp(name, "ai65nl") == 0 || strcasecmp(name, "ai6.5nl") == 0)          return GGML_TYPE_AI65NL;
    if (strcasecmp(name, "q8_0") == 0)                                                return GGML_TYPE_Q8_0;
    if (strcasecmp(name, "q6_k") == 0)                                                return GGML_TYPE_Q6_K;
    return GGML_TYPE_COUNT;
}

bool ai4_v3_is_v3_type(ggml_type type) {
    return type == GGML_TYPE_AIF25_V3 ||
           type == GGML_TYPE_AIF25_V3_128 ||
           type == GGML_TYPE_AI65NL;
}

int ai4_v3_rot_size(ggml_type type, int64_t K) {
    if (type == GGML_TYPE_AIF25_V3_128) return 128;
    if (type == GGML_TYPE_AIF25_V3)     return 256;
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
    double mean_h = 0.0;
    if (h_I_diag) {
        for (int64_t c = 0; c < K; ++c) mean_h += std::max(0.0, (double) h_I_diag[c]);
        mean_h /= (double) K;
    } else {
        mean_h = 1.0;
    }
    const double eps = std::max(1e-12, 1e-6 * mean_h);

    for (int64_t c = 0; c < K; ++c) {
        const double hi = h_I_diag ? std::max(0.0, (double) h_I_diag[c]) : 1.0;
        const double ratio = (A[(size_t) c] + 1e-18) / (hi + eps);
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
                if (!(sum > 0.0)) return false;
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
    double v[128], w[128];
    const double init = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] = init;
    double lam = 1e-12;
    for (int it = 0; it < 25; ++it) {
        double nrm = 0.0;
        for (int i = 0; i < 128; ++i) {
            double s = 0.0;
            const double * Si = S + (size_t) i * 128u;
            for (int j = 0; j < 128; ++j) s += Si[j] * v[j];
            w[i] = s;
            nrm += s * s;
        }
        lam = std::sqrt(nrm);
        if (lam < 1e-30) break;
        const double inv = 1.0 / lam;
        for (int i = 0; i < 128; ++i) v[i] = w[i] * inv;
    }
    return std::max(lam, 1e-12);
}

// Compute exact intra-128 block reverse Cholesky G_sub (for bw = 16 or 32) on 128x128 SPD Schur complement S_ch,
// permuted into Viterbi step order if perm != nullptr. Returns theoretical intra-128 gain in dB: 10*log10(tr(S)/sum tr(S_b)).
static double build_intra128_subblock_g(
        const double * S_ch, const int * perm, int bw, double lam_fallback, float * G_out) {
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
    double tr_schur = 0.0;
    for (int bk = B - 1; bk >= 0; --bk) {
        const int k0 = bk * bw;
        for (int r = 0; r < bw; ++r) {
            tr_schur += std::max(1e-18, A[(size_t) (k0 + r) * 128u + (size_t) (k0 + r)]);
            for (int c = 0; c < bw; ++c) {
                Sk[(size_t) r * (size_t) bw + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * 128u + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * 128u + (size_t) (k0 + r)]);
            }
        }
        if (k0 == 0) break;
        std::vector<double> RHS((size_t) bw * (size_t) k0);
        for (int r = 0; r < bw; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   A.data() + (size_t) (k0 + r) * 128u,
                   (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_spd_f64(Sk, bw, RHS, k0)) {
            for (int r = 0; r < bw; ++r) Sk[(size_t) r * (size_t) bw + (size_t) r] += lam_fallback;
            cholesky_solve_spd_f64(Sk, bw, RHS, k0);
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
    return (tr_schur > 1e-30 && tr_orig > 0.0) ? (10.0 * std::log10(tr_orig / tr_schur)) : 0.0;
}

// Helper: populate per-chunk S_ch, S_lam_max, intra_gain_db, G_sub16, G_sub32 from S_ch_f64.
void ai4_v3_finalize_chunk_schur_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan) {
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
    plan.S_lam_max[(size_t) bk] = (float) max_eig_spd_128(Sk_f64);
    const double g16 = build_intra128_subblock_g(
        Sk_f64, use_perm, 16, lam_fallback, plan.G_sub16.data() + (size_t) bk * 128u * 128u);
    (void) build_intra128_subblock_g(
        Sk_f64, use_perm, 32, lam_fallback, plan.G_sub32.data() + (size_t) bk * 128u * 128u);
    plan.intra_gain_db[(size_t) bk] = (float) g16;
}

bool ai4_v3_build_hess_plan_diag_fp64(
        const double * h_I_diag, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out) {
    if (!h_I_diag || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) {
        return false;
    }
    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = true;
    plan_out.for_aif25 = ggml_is_aif25_v3(type);

    const int64_t nch = K / 128;
    const int64_t nblk = K / rb;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    plan_out.H_rot_blk.resize((size_t) nblk * (size_t) rb * (size_t) rb);
    if (rb == 256) {
        plan_out.G01_diag.resize((size_t) nblk * 128u * 128u);
    }

    // Global mean diag for safe relative trace damping (prevents quiet blocks from under-damping)
    double global_mean = 0.0;
    std::vector<double> h_sc((size_t) K);
    for (int64_t c = 0; c < K; ++c) {
        const double p = pis ? (double) pis[c] : 1.0;
        h_sc[(size_t) c] = std::max(0.0, h_I_diag[c]) * p * p;
        global_mean += h_sc[(size_t) c];
    }
    global_mean /= (double) K;

    std::vector<double> fh((size_t) rb);
    std::vector<double> A((size_t) rb * (size_t) rb);
    for (int64_t b = 0; b < nblk; ++b) {
        for (int j = 0; j < rb; ++j) fh[(size_t) j] = h_sc[(size_t) b * (size_t) rb + (size_t) j];
        fwht_f64_inplace(fh.data(), rb);
        const double inv_rb = 1.0 / (double) rb;
        for (int j = 0; j < rb; ++j) fh[(size_t) j] *= inv_rb;

        float * hdst = plan_out.H_rot_blk.data() + (size_t) b * (size_t) rb * (size_t) rb;
        for (int i = 0; i < rb; ++i) {
            for (int j = 0; j < rb; ++j) {
                const double v = fh[(size_t) (i ^ j)];
                A[(size_t) i * (size_t) rb + (size_t) j] = v;
                hdst[(size_t) i * (size_t) rb + (size_t) j] = (float) v;
            }
        }
        const double block_mean = fh[0];
        const double lam = std::max(1e-12, damp * std::max(block_mean, 0.01 * global_mean));
        for (int i = 0; i < rb; ++i) A[(size_t) i * (size_t) rb + (size_t) i] += lam;

        if (rb == 128) {
            ai4_v3_finalize_chunk_schur_cpu(b, A.data(), lam, plan_out);
        } else {
            // Exact 2-block (128 + 128) reverse Cholesky inside this 256-block
            std::vector<double> S1(128u * 128u), RHS(128u * 128u);
            for (int r = 0; r < 128; ++r) {
                for (int c = 0; c < 128; ++c) {
                    S1[(size_t) r * 128u + (size_t) c]  = A[(size_t) (128 + r) * 256u + (size_t) (128 + c)];
                    RHS[(size_t) r * 128u + (size_t) c] = A[(size_t) (128 + r) * 256u + (size_t) c];
                }
            }
            if (!cholesky_solve_spd_f64(S1, 128, RHS, 128)) {
                for (int r = 0; r < 128; ++r) S1[(size_t) r * 128u + (size_t) r] += lam;
                if (!cholesky_solve_spd_f64(S1, 128, RHS, 128)) return false;
            }
            float * g01 = plan_out.G01_diag.data() + (size_t) b * 128u * 128u;
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    g01[(size_t) i * 128u + (size_t) j] = (float) RHS[(size_t) j * 128u + (size_t) i];
                }
            }
            std::vector<double> S0(128u * 128u);
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    double s = A[(size_t) i * 256u + (size_t) j];
                    for (int k = 0; k < 128; ++k) {
                        s -= (double) g01[(size_t) i * 128u + (size_t) k] * A[(size_t) (128 + k) * 256u + (size_t) j];
                    }
                    S0[(size_t) i * 128u + (size_t) j] = s;
                }
            }
            for (int i = 0; i < 128; ++i) {
                for (int j = i + 1; j < 128; ++j) {
                    const double m = 0.5 * (S0[(size_t) i * 128u + (size_t) j] + S0[(size_t) j * 128u + (size_t) i]);
                    S0[(size_t) i * 128u + (size_t) j] = S0[(size_t) j * 128u + (size_t) i] = m;
                }
            }
            ai4_v3_finalize_chunk_schur_cpu(b * 2 + 0, S0.data(), lam, plan_out);
            ai4_v3_finalize_chunk_schur_cpu(b * 2 + 1, S1.data(), lam, plan_out);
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

    // Step 1: Copy H_orig (symmetrized) with optional pis scaling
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
    plan_out.for_aif25 = ggml_is_aif25_v3(type);

    const int64_t nch = K / 128;
    const int64_t nblk = K / rb;
    plan_out.H_rot_full.resize((size_t) K * (size_t) K);
    for (size_t i = 0; i < (size_t) K * (size_t) K; ++i) plan_out.H_rot_full[i] = (float) A[i];
    plan_out.H_rot_blk.resize((size_t) nblk * (size_t) rb * (size_t) rb);
    for (int64_t b = 0; b < nblk; ++b) {
        float * hdst = plan_out.H_rot_blk.data() + (size_t) b * (size_t) rb * (size_t) rb;
        for (int r = 0; r < rb; ++r) {
            for (int c = 0; c < rb; ++c) {
                hdst[(size_t) r * (size_t) rb + (size_t) c] = (float) A[(size_t) (b * rb + r) * (size_t) K + (size_t) (b * rb + c)];
            }
        }
    }

    // Step 4: Relative-trace + eigenvalue-floor damping in FP64
    double mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) mean_diag += std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
    mean_diag /= (double) K;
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

    std::vector<double> Sk(128u * 128u);
    for (int64_t bk = nch - 1; bk >= 0; --bk) {
        const int64_t k0 = bk * 128;
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                Sk[(size_t) r * 128u + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * (size_t) K + (size_t) (k0 + r)]);
            }
        }
        ai4_v3_finalize_chunk_schur_cpu(bk, Sk.data(), lambda, plan_out);
        if (k0 == 0) break;

        std::vector<double> RHS(128u * (size_t) k0);
        for (int r = 0; r < 128; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   A.data() + (size_t) (k0 + r) * (size_t) K,
                   (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_spd_f64(Sk, 128, RHS, k0)) {
            for (int r = 0; r < 128; ++r) Sk[(size_t) r * 128u + (size_t) r] += lambda;
            if (!cholesky_solve_spd_f64(Sk, 128, RHS, k0)) return false;
        }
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
        if (!ai4_v3_build_hess_plan_fp64(H_orig, K, rb, GGML_TYPE_AI65NL, damp, pis, plan)) return false;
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
    double mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) mean_diag += A[(size_t) i * (size_t) K + (size_t) i];
    mean_diag /= (double) K;
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) A[(size_t) i * (size_t) K + (size_t) i] += lambda;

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
    uint8_t idx0[65536];
    uint8_t idx1[65536];
    float   lev_q[46];
    float   mscr0[2048];
    float   mscr1[2048];
    uint8_t arg[64 * 2048];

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
        int p_lo, int p_end, int st_in, int st_out, uint16_t * out_st) {
    const int L = p_end - p_lo;
    const float INF = 1e30f;
    float * cur = ws.mscr0;
    float * nxt = ws.mscr1;
    for (int t = 0; t < 2048; ++t) cur[t] = (st_in >= 0 && t != st_in) ? INF : 0.0f;

    float em0[46], em1[46];
    for (int s = 0; s < L - 1; ++s) {
        const int p = (p_lo + s) & 63;
        const float y0 = y_pair128[2 * p + 0], y1 = y_pair128[2 * p + 1];
        for (int i = 0; i < 46; ++i) {
            const float e0 = d_scale * ws.lev_q[i] - y0;
            const float e1 = d_scale * ws.lev_q[i] - y1;
            em0[i] = e0 * e0;
            em1[i] = e1 * e1;
        }
        uint8_t * as = ws.arg + (size_t) s * 2048u;
        for (int t = 0; t < 2048; ++t) {
            float bc = INF;
            uint8_t blo = 0;
            const uint32_t base = (uint32_t) t << 5;
            const int mbase = (t & 63) << 5;
            for (int lo = 0; lo < 32; ++lo) {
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
    for (int i = 0; i < 46; ++i) {
        const float e0 = d_scale * ws.lev_q[i] - y0;
        const float e1 = d_scale * ws.lev_q[i] - y1;
        em0[i] = e0 * e0;
        em1[i] = e1 * e1;
    }
    float bc = INF;
    int bs = 0;
    const int t0 = (st_out >= 0) ? st_out : 0;
    const int t1 = (st_out >= 0) ? (st_out + 1) : 2048;
    for (int t = t0; t < t1; ++t) {
        const uint32_t base = (uint32_t) t << 5;
        const int mbase = (t & 63) << 5;
        for (int lo = 0; lo < 32; ++lo) {
            const uint32_t st = base | (uint32_t) lo;
            const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
            if (c < bc) { bc = c; bs = (int) st; }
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
        if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) use_subblk = 16;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) use_subblk = 32;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_AUTO && plan->intra_gain_db[(size_t) ch] > 0.45f) use_subblk = 16;
    }

    uint16_t st_roll[64];
    cpu_aif25_viterbi_window(ws, yp, d_scale, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, st_roll);
    const int ring = (int) (st_roll[63 - AIF25_V3_ROLL] >> 5);

    if (use_subblk > 0 && plan) {
        const float * G_sub = (use_subblk == 16)
            ? (plan->G_sub16.data() + (size_t) ch * 128u * 128u)
            : (plan->G_sub32.data() + (size_t) ch * 128u * 128u);
        float y_work[128];
        memcpy(y_work, yp, sizeof(yp));
        const int spb = use_subblk / 2;
        const int nsb = 128 / use_subblk;
        int cur_in = ring;
        uint16_t win[64];
        float q_p[128];
        for (int sb = 0; sb < nsb; ++sb) {
            const int p_lo  = sb * spb;
            const int p_hi  = p_lo + spb;
            const int p_end = std::min(64, p_hi + 16);
            const int s_out = (p_end == 64) ? ring : -1;
            cpu_aif25_viterbi_window(ws, y_work, d_scale, p_lo, p_end, cur_in, s_out, win);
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
        return;
    }

    // Unbroken circular ring pass
    cpu_aif25_viterbi_window(ws, yp, d_scale, 0, 64, ring, ring, st_out);
    for (int p = 0; p < 64; ++p) {
        const int cp = aif25_pair_to_colpair_cpu(p);
        q_rot128_out[2 * cp + 0] = ws.lev_q[ws.idx0[st_out[p]]];
        q_rot128_out[2 * cp + 1] = ws.lev_q[ws.idx1[st_out[p]]];
    }

    // Optional MM-Viterbi proximal polish on exact S_ch (ZERO broken boundaries, strictly monotonic!)
    if (plan && opts.mm_iters > 0 &&
        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO)) {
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
            cpu_aif25_viterbi_window(ws, zp, d_scale, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, st_r2);
            const int r2 = (int) (st_r2[63 - AIF25_V3_ROLL] >> 5);
            cpu_aif25_viterbi_window(ws, zp, d_scale, 0, 64, r2, r2, st_c);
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
            } else {
                break;
            }
        }
    }
}

// =================================================================================================
// Full-Row Simultaneous Hessian Scale Polish for AIF25_V3 / AIF25_V3_128 (solves (Q^T H Q) d* = Q^T H w)
// =================================================================================================
static void cpu_aif25_polish_row_scales(
        const float * w_rot_row, const float * q_rot_row,
        int64_t K, int span, const ai4_v3_hess_plan * plan,
        uint16_t * d_u16_row) {
    if (!plan) return;
    const int64_t n_sp = K / span;
    if (plan->is_diag_only || plan->H_rot_full.empty()) {
        // Block-diagonal H_rot: each span is independent!
        for (int64_t sp = 0; sp < n_sp; ++sp) {
            const float * wr = w_rot_row + (size_t) sp * (size_t) span;
            const float * qr = q_rot_row + (size_t) sp * (size_t) span;
            const float * Hb = plan->H_rot_blk.data() + (size_t) sp * (size_t) span * (size_t) span;
            double num = 0.0, den = 0.0;
            for (int i = 0; i < span; ++i) {
                double hw = 0.0, hq = 0.0;
                const float * Hi = Hb + (size_t) i * (size_t) span;
                for (int j = 0; j < span; ++j) {
                    hw += (double) Hi[j] * (double) wr[j];
                    hq += (double) Hi[j] * (double) qr[j];
                }
                num += (double) qr[i] * hw;
                den += (double) qr[i] * hq;
            }
            if (den > 1e-18 && num > 0.0) {
                d_u16_row[sp] = cpu_f32_to_f16((float) (num / den));
            }
        }
        return;
    }

    // Full H_rot_full [K x K]: solve exact n_sp x n_sp system (Q^T H Q) d = Q^T H w!
    const float * H = plan->H_rot_full.data();
    std::vector<double> HQ((size_t) K * (size_t) n_sp, 0.0);
    std::vector<double> Hw((size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) {
        const float * Hi = H + (size_t) i * (size_t) K;
        double sw = 0.0;
        for (int64_t sp = 0; sp < n_sp; ++sp) {
            const int64_t c0 = sp * span;
            double sq = 0.0;
            for (int j = 0; j < span; ++j) {
                const double hij = (double) Hi[c0 + j];
                sq += hij * (double) q_rot_row[c0 + j];
                sw += hij * (double) w_rot_row[c0 + j];
            }
            HQ[(size_t) i * (size_t) n_sp + (size_t) sp] = sq;
        }
        Hw[(size_t) i] = sw;
    }

    std::vector<double> G((size_t) n_sp * (size_t) n_sp, 0.0);
    std::vector<double> rhs((size_t) n_sp, 0.0);
    for (int64_t sp = 0; sp < n_sp; ++sp) {
        const int64_t c0 = sp * span;
        double b_sp = 0.0;
        for (int j = 0; j < span; ++j) {
            const double qj = (double) q_rot_row[c0 + j];
            b_sp += qj * Hw[(size_t) (c0 + j)];
            const double * hqj = HQ.data() + (size_t) (c0 + j) * (size_t) n_sp;
            for (int64_t s2 = 0; s2 < n_sp; ++s2) G[(size_t) sp * (size_t) n_sp + (size_t) s2] += qj * hqj[s2];
        }
        rhs[(size_t) sp] = b_sp;
    }

    // Compare old vs new exact full-Hessian quadratic objective before accepting!
    auto eval_d_loss = [&](const std::vector<double> & dv) -> double {
        double loss = 0.0;
        for (int64_t s1 = 0; s1 < n_sp; ++s1) {
            loss -= 2.0 * dv[(size_t) s1] * rhs[(size_t) s1];
            for (int64_t s2 = 0; s2 < n_sp; ++s2) {
                loss += dv[(size_t) s1] * G[(size_t) s1 * (size_t) n_sp + (size_t) s2] * dv[(size_t) s2];
            }
        }
        return loss;
    };
    std::vector<double> d_old((size_t) n_sp);
    for (int64_t sp = 0; sp < n_sp; ++sp) d_old[(size_t) sp] = (double) ai4_fp16_to_fp32(d_u16_row[sp]);
    const double loss_old = eval_d_loss(d_old);

    // Symmetrize & lightly regularize G for numerical safety
    double mean_g = 0.0;
    for (int64_t sp = 0; sp < n_sp; ++sp) mean_g += G[(size_t) sp * (size_t) n_sp + (size_t) sp];
    mean_g /= (double) n_sp;
    for (int64_t i = 0; i < n_sp; ++i) {
        G[(size_t) i * (size_t) n_sp + (size_t) i] += std::max(1e-18, 1e-6 * mean_g);
        for (int64_t j = i + 1; j < n_sp; ++j) {
            const double m = 0.5 * (G[(size_t) i * (size_t) n_sp + (size_t) j] + G[(size_t) j * (size_t) n_sp + (size_t) i]);
            G[(size_t) i * (size_t) n_sp + (size_t) j] = G[(size_t) j * (size_t) n_sp + (size_t) i] = m;
        }
    }
    std::vector<double> sol = rhs;
    if (!cholesky_solve_spd_f64(G, n_sp, sol, 1)) return;

    std::vector<uint16_t> d_cand_u16((size_t) n_sp);
    std::vector<double>   d_cand((size_t) n_sp);
    for (int64_t sp = 0; sp < n_sp; ++sp) {
        float df = (float) sol[(size_t) sp];
        if (!std::isfinite(df) || df < 0.0f) df = (float) d_old[(size_t) sp];
        d_cand_u16[(size_t) sp] = cpu_f32_to_f16(df);
        d_cand[(size_t) sp] = (double) ai4_fp16_to_fp32(d_cand_u16[(size_t) sp]);
    }
    if (eval_d_loss(d_cand) < loss_old) {
        for (int64_t sp = 0; sp < n_sp; ++sp) d_u16_row[sp] = d_cand_u16[(size_t) sp];
    }
}

// Pure-CPU Hessian-LDLQ rotated-basis encoder for all 4 locked formats.
static bool cpu_encode_rotated_ex(
        ggml_type type,
        const float * W_rot, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * U_rot_legacy,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    const size_t sb = ggml_ai4_slab_nbytes(type, K);
    const int64_t n_slabs = M / 16;
    if (sb == 0 || dst_nbytes != (size_t) n_slabs * sb) return false;
    memset(dst, 0, dst_nbytes);

    std::vector<float> Y(W_rot, W_rot + (size_t) M * (size_t) K);

    auto propagate_ldlq_128 = [&](int64_t ch, const std::vector<float> & W_hat_blk) {
        const int64_t col0 = ch * 128;
        const int64_t col_next = col0 + 128;
        if (col_next >= K) return;

        if (plan && plan->is_diag_only) {
            if (plan->rb == 256 && (ch & 1) == 0) {
                const float * G01 = plan->G01_diag.data() + (size_t) (ch / 2) * 128u * 128u;
                for (int64_t r = 0; r < M; ++r) {
                    const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
                    const float * wh = W_hat_blk.data() + (size_t) r * 128u;
                    float *       yr = Y.data() + (size_t) r * (size_t) K + (size_t) col_next;
                    for (int b = 0; b < 128; ++b) {
                        const float err = wr[b] - wh[b];
                        if (err == 0.0f) continue;
                        const float * gb = G01 + (size_t) b * 128u;
                        for (int c = 0; c < 128; ++c) yr[c] += err * gb[c];
                    }
                }
            }
            return;
        }

        const float * U = (plan && !plan->U_rot.empty()) ? plan->U_rot.data() : U_rot_legacy;
        if (!U) return;
        const int64_t rem = K - col_next;
        for (int64_t r = 0; r < M; ++r) {
            const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
            const float * wh = W_hat_blk.data() + (size_t) r * 128u;
            float *       yr = Y.data() + (size_t) r * (size_t) K + (size_t) col_next;
            for (int b = 0; b < 128; ++b) {
                const float err = wr[b] - wh[b];
                if (err == 0.0f) continue;
                const float * ub = U + (size_t) (col0 + b) * (size_t) K + (size_t) col_next;
                for (int64_t c = 0; c < rem; ++c) yr[c] += err * ub[c];
            }
        }
    };

    if (type == GGML_TYPE_AI65NL) {
        const int64_t nch = K / 128;
        std::vector<float> wh_blk((size_t) M * 128u);
        for (int64_t ch = 0; ch < nch; ++ch) {
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * unit = dst + (size_t) g * sb + (size_t) ch * AI65NL_UNIT_BYTES;
                uint16_t * dh = (uint16_t *) (unit + ai65nl_unit_d_off(ch));
                uint32_t * words = (uint32_t *) (unit + ai65nl_unit_words_off(ch));
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                    dh[r] = ai65nl_quantize_block128(
                        y128, words + r, words + AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r, AI65NL_SLAB_ROWS);
                    const float dr = ai4_fp16_to_fp32(dh[r]);
                    float * wh = wh_blk.data() + (size_t) row * 128u;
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
            propagate_ldlq_128(ch, wh_blk);
        }
        return true;
    }

    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        const int sc_n = span / 128; // 2 for AIF25_V3, 1 for AIF25_V3_128
        const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
        const int64_t n_span = K / span;

        cpu_aif25_ws ws;
        std::vector<float>    q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float>    wh_blk((size_t) M * 128u, 0.0f);

        const int n_passes = std::max(1, std::min(2, opts.refine_passes));

        for (int64_t sp = 0; sp < n_span; ++sp) {
            // Save Y[:, sp*span .. (sp+1)*span] entering this span (for clean 2-pass scale refinement!)
            std::vector<float> Y_span_in((size_t) M * (size_t) span);
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_in.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span,
                       (size_t) span * sizeof(float));
            }

            // Initialize per-row scale d_cur from RMS of Y_span_in
            std::vector<float> d_row((size_t) M, 0.0f);
            for (int64_t r = 0; r < M; ++r) {
                const float * ys = Y_span_in.data() + (size_t) r * (size_t) span;
                double e2 = 0.0;
                for (int i = 0; i < span; ++i) e2 += (double) ys[i] * (double) ys[i];
                const float rrms = (float) std::sqrt(e2 / (double) span);
                d_row[(size_t) r] = (rrms > 1e-18f && std::isfinite(rrms)) ? ((rrms * 1.05f) / CPU_IH3_RMS_Q) : 0.0f;
            }

            for (int pass = 0; pass < n_passes; ++pass) {
                // Restore Y[:, sp*span .. (sp+1)*span] for this span pass
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span,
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

                    // Propagate intra-span error (ch0 -> ch1 inside SPAN=256) on every pass!
                    // On the final pass, propagate to all future spans too!
                    if (c_in == 0 && sc_n == 2) {
                        if (pass < n_passes - 1) {
                            // Propagate ONLY into ch1 of this span (don't pollute future spans twice!)
                            const int64_t col0 = ch * 128;
                            const int64_t col1 = col0 + 128;
                            const float * G_loc = nullptr;
                            int64_t G_stride = 128;
                            if (plan && plan->is_diag_only && plan->rb == 256) {
                                G_loc = plan->G01_diag.data() + (size_t) sp * 128u * 128u;
                                G_stride = 128;
                            } else if (plan && !plan->U_rot.empty()) {
                                G_loc = plan->U_rot.data() + (size_t) col0 * (size_t) K + (size_t) col1;
                                G_stride = K;
                            } else if (U_rot_legacy) {
                                G_loc = U_rot_legacy + (size_t) col0 * (size_t) K + (size_t) col1;
                                G_stride = K;
                            }
                            if (G_loc) {
                                for (int64_t r = 0; r < M; ++r) {
                                    const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
                                    const float * wh = wh_blk.data() + (size_t) r * 128u;
                                    float *       y1 = Y.data() + (size_t) r * (size_t) K + (size_t) col1;
                                    for (int b = 0; b < 128; ++b) {
                                        const float err = wr[b] - wh[b];
                                        const float * gb = G_loc + (size_t) b * (size_t) G_stride;
                                        for (int c = 0; c < 128; ++c) y1[c] += err * gb[c];
                                    }
                                }
                            }
                        } else {
                            // Final pass: propagate ch0 -> ch1 + all future spans!
                            propagate_ldlq_128(ch, wh_blk);
                        }
                    } else if (pass == n_passes - 1) {
                        // Last chunk of span on final pass -> propagate after scale refit below
                    }
                }

                // Refit span scale d_row[r] using exact Schur/Hessian-weighted formula!
                for (int64_t r = 0; r < M; ++r) {
                    if (d_row[(size_t) r] <= 0.0f) {
                        d_all[(size_t) r * (size_t) n_span + (size_t) sp] = 0u;
                        continue;
                    }
                    const float * qsp = q_all.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span;
                    const float * ysp = Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span;
                    double num = 0.0, den = 0.0;
                    if (plan && opts.hess_scale) {
                        for (int c_in = 0; c_in < sc_n; ++c_in) {
                            const int64_t ch = sp * sc_n + c_in;
                            const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
                            const float * qc = qsp + c_in * 128;
                            const float * yc = ysp + c_in * 128;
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
                        for (int i = 0; i < span; ++i) {
                            num += (double) ysp[i] * (double) qsp[i];
                            den += (double) qsp[i] * (double) qsp[i];
                        }
                    }
                    float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : d_row[(size_t) r];
                    if (!std::isfinite(df)) df = 0.0f;
                    uint16_t du = cpu_f32_to_f16(df);
                    if ((du & 0x7FFFu) >= 0x7C00u) du = (uint16_t) ((du & 0x8000u) | 0x7BFFu);
                    d_all[(size_t) r * (size_t) n_span + (size_t) sp] = du;
                    d_row[(size_t) r] = ai4_fp16_to_fp32(du);
                }
            }

            // Write span scales to dst & propagate last chunk's exact error (using final FP16 scale) to future spans!
            const int64_t ch_last = sp * sc_n + (sc_n - 1);
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    dh[r] = d_all[(size_t) row * (size_t) n_span + (size_t) sp];
                    const float df = ai4_fp16_to_fp32(dh[r]);
                    const float * ql = q_all.data() + (size_t) row * (size_t) K + (size_t) ch_last * 128u;
                    float * wh = wh_blk.data() + (size_t) row * 128u;
                    for (int i = 0; i < 128; ++i) wh[i] = df * ql[i];
                }
            }
            propagate_ldlq_128(ch_last, wh_blk);
        }

        // Final Full-Row Simultaneous Hessian Scale Polish (pure scale update, strict loss decrease guard!)
        if (plan && opts.hess_scale) {
            for (int64_t r = 0; r < M; ++r) {
                uint16_t * dr = d_all.data() + (size_t) r * (size_t) n_span;
                cpu_aif25_polish_row_scales(
                    W_rot + (size_t) r * (size_t) K,
                    q_all.data() + (size_t) r * (size_t) K,
                    K, span, plan, dr);
                const int64_t g = r >> 4;
                const int rr = (int) (r & 15);
                for (int64_t sp = 0; sp < n_span; ++sp) {
                    uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                    reinterpret_cast<uint16_t *>(blk)[rr] = dr[sp];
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

    if (!ai4_v3_is_v3_type(type)) {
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

    if (!plan) {
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        const int64_t n_slabs = M / 16;
        std::vector<float> slab_buf((size_t) 16 * (size_t) K);
        for (int64_t g = 0; g < n_slabs; ++g) {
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
            else if (type == GGML_TYPE_AI65NL)     ok = ggml_ai65nl_quantize_slab(use_w, K, dslab, sb);
            if (!ok) return false;
        }
        return true;
    }

    std::vector<float> W_rot((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, ai4_v3_rot_size(type, K), pis ? pis_inv.data() : nullptr);
    return cpu_encode_rotated_ex(type, W_rot.data(), M, K, plan, nullptr, opts, dst, dst_nbytes);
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
        bool check_all_slabs) {
    ai4_v3_verify_stats st;
    st.nbytes = encoded_nbytes;
    const size_t expected = ai4_v3_tensor_nbytes(type, M, K);
    if (!W_ref || !encoded || expected == 0 || encoded_nbytes != expected) return st;

    if (ai4_v3_is_v3_type(type)) {
        if (ggml_is_aif25_v3(type)) {
            if (!ggml_aif25_v3_validate_data(type, encoded, encoded_nbytes)) return st;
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
        double worst_cos = 1.0;

        for (int64_t g : slabs) {
            if (!ggml_ai4_dequantize_slab(type, encoded, K, g, deq.data())) return st;
            const float * ref = W_ref + (size_t) g * 16u * (size_t) K;
            double s_sig = 0.0, s_err = 0.0, s_dot = 0.0, s_deq = 0.0;
            for (size_t i = 0; i < (size_t) 16 * (size_t) K; ++i) {
                if (!std::isfinite(deq[i])) { ++st.nan_count; continue; }
                const double r = (double) ref[i];
                const double d = (double) deq[i];
                const double e = r - d;
                s_sig += r * r; s_deq += d * d; s_dot += r * d; s_err += e * e;
            }
            total_sig += s_sig;
            total_err += s_err;
            const double cos_s = (s_sig > 0.0 && s_deq > 0.0) ? (s_dot / std::sqrt(s_sig * s_deq)) : 1.0;
            if (cos_s < worst_cos) worst_cos = cos_s;
        }
        st.min_cos  = worst_cos;
        st.rel_rmse = (total_sig > 0.0) ? std::sqrt(total_err / total_sig) : 0.0;
        st.sqnr_db  = (total_err > 1e-30 && total_sig > 0.0) ? 10.0 * std::log10(total_sig / total_err) : 99.0;
        st.ok       = (st.nan_count == 0) && (st.min_cos >= min_cos_thresh);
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
            if (!std::isfinite(deq[(size_t) c])) { ++st.nan_count; continue; }
            const double rv = (double) ref[c], dv = (double) deq[(size_t) c];
            total_sig += rv * rv; total_deq += dv * dv; total_dot += rv * dv; total_err += (rv - dv) * (rv - dv);
        }
    }
    st.min_cos  = (total_sig > 0.0 && total_deq > 0.0) ? (total_dot / std::sqrt(total_sig * total_deq)) : 1.0;
    st.rel_rmse = (total_sig > 0.0) ? std::sqrt(total_err / total_sig) : 0.0;
    st.sqnr_db  = (total_err > 1e-30 && total_sig > 0.0) ? 10.0 * std::log10(total_sig / total_err) : 99.0;
    st.ok       = (st.nan_count == 0) && (st.min_cos >= min_cos_thresh);
    return st;
}
